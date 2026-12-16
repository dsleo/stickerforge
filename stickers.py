# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["rembg[cpu]", "pillow", "pillow-heif", "opencv-python-headless", "mflux", "mlx-vlm", "pyobjc-framework-Vision; sys_platform == 'darwin'", "pyobjc-framework-Quartz; sys_platform == 'darwin'"]
# ///
"""photo -> die-cut sticker PNG, 100% local (nothing is uploaded).

  uv run --python 3.12 stickers.py PHOTO_OR_DIR [-o out] [--style kawaii] [--facts "a baby with ..."]

Styles: random = a different klein style per photo
        none | flat | cartoon | sketch   (instant, OpenCV)
        kawaii | clay | comic | pixar | anime | pixel | retro   (FLUX.2 klein-4B 4-bit via mflux, ~90 s/photo on an M2 8GB)
"""
import argparse
import gc
import random
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from pillow_heif import register_heif_opener
from rembg import new_session, remove

register_heif_opener()
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


# ---------- instant OpenCV styles ----------
def flat(rgb: np.ndarray, alpha: np.ndarray, k: int = 8) -> np.ndarray:
    """Smooth, then reduce to k colors (k-means on subject pixels only)."""
    for _ in range(3):
        rgb = cv2.bilateralFilter(rgb, 9, 60, 60)
    px = rgb[alpha > 0].astype(np.float32)
    if len(px) < k:
        return rgb
    _, labels, centers = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    out = rgb.copy()
    out[alpha > 0] = centers[labels.flatten()].astype(np.uint8)
    return out


def cartoon(rgb, alpha):
    """flat colors + dark ink lines."""
    out = flat(rgb, alpha)
    gray = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6)
    out[edges == 0] = (30, 30, 40)
    return out


def sketch(rgb, alpha):
    """pencil drawing: colour-dodge of gray against its blurred inverse."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (0, 0), 9)
    return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2RGB)


CV_STYLES = {"none": None, "flat": flat, "cartoon": cartoon, "sketch": sketch}

# ---------- FLUX.2 klein styles (generative, local) ----------
KEEP = "Keep the exact pose, clothes, skin tone, hair color and face of the photo, and any object held in the hands. Plain flat white background with no floor and no shadows. No text, no letters, no words."
KLEIN_STYLES = {
    "kawaii": "Redraw this exact person as a cute kawaii sticker illustration: flat pastel colors, bold clean dark outlines, big expressive eyes.",
    "clay": "Redraw this exact person as a soft claymation figurine with smooth matte plasticine texture, keeping the real proportions.",
    "comic": "Redraw this exact person as a flat vector comic-book illustration with thick ink outlines and light shading, keeping the natural pale skin tone (not orange, not red).",
    "pixar": "Redraw this exact person as a Pixar-style 3D animated character with soft studio lighting and smooth glossy shading.",
    "anime": "Redraw this exact person as a soft hand-painted anime film character with delicate lines and gentle shading.",
    "pixel": "Redraw this exact person as a retro 16-bit pixel art character sprite with a limited color palette; the skin must stay the same natural pale tone as the photo, never orange or red.",
    "retro": "Redraw this exact person as a vintage 1930s rubber-hose retro cartoon character: black ink outlines, simple flat shapes, limited faded color palette, slightly aged print look.",
}
_model = None

# ---------- automatic photo description (small local vision model, ~1.3 GB, Apache-2.0) ----------
VLM = "mlx-community/Qwen2-VL-2B-Instruct-4bit"
# no colors on purpose: the 2B model misjudges them (dark brown -> light brown, green -> gray) and the prompt then overrides the photo
# random picks favour the styles that look best; kawaii recolours clothes pale, pixel loses the face
STYLE_WEIGHTS = {"kawaii": 1, "pixel": 1}
CAPTION_Q = ("Describe the person in one short sentence for an illustrator: their age group (baby, toddler, child, teenager or adult), "
             "their hair style and length, and the type of clothes they wear. Do not mention what they are holding or doing. "
             "Do not mention any colors, and do not mention the background.")


def describe(files, work: Path):
    """Write work/<stem>.caption.txt for each photo from its cut-out; the VLM is freed before klein loads."""
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    model, proc = load(VLM)
    cfg = load_config(VLM)
    for i, f in enumerate(files, 1):
        p = apply_chat_template(proc, cfg, CAPTION_Q, num_images=1)
        r = generate(model, proc, p, image=[str(work / f"{f.stem}.cut.png")], max_tokens=70, verbose=False, temperature=0.0)
        text = getattr(r, "text", r).strip()
        (work / f"{f.stem}.caption.txt").write_text(text)
        print(f"[{i}/{len(files)}] describe {f.name}: {text}", flush=True)
    del model, proc
    gc.collect()
    mx.clear_cache()


COLOR_WORDS = re.compile(
    r"\b(red|orange|yellow|green|blue|purple|pink|brown|black|white|gr[ae]y|silver|gold(en)?|blonde?|dark|light|bright|"
    r"colou?rful|multicolou?red|striped|patterned|spotted)\b[,]?\s*", re.I)


def clean_caption(text: str) -> str:
    """'The person is a baby, with ...' -> 'a baby, with ...' so it reads after 'This is'.
    Colors/patterns are stripped in code: the 2B model gets them wrong and its text would override the photo."""
    for p in ("The person is ", "This is ", "The image shows "):
        if text.startswith(p):
            text = text[len(p):]
    text = re.split(r",? (?:and )?(?:is|are) ", text)[0]  # drop pose/held object: the 2B model names objects wrongly ("rattle" -> "remote control")
    text = COLOR_WORDS.sub("", text)
    # 'short hair' with no color makes klein guess (red/auburn); with no hair mention it copies the photo's hair
    text = re.sub(r"\s*,?\s*(with )?((short|long|curly|straight|wavy|thin|thick|messy)[, ]+)*hair\b,?", "", text)
    text = re.sub(r"(\w),\s+(?=(hair|shirt|pants|overalls|vest|toy|truck|bus|car)\b)", r"\1 ", text)  # 'short, hair' -> 'short hair'
    text = re.sub(r"\s{2,}", " ", text)
    return (text[:1].lower() + text[1:]).rstrip(". ")


def klein(img: Image.Image, style: str, facts: str, seed: int, gen_size: int) -> Image.Image:
    """Stylize img (subject on white) with FLUX.2 klein-4B edit. Model loads once per run."""
    global _model
    if _model is None:
        from mflux.models.flux2.variants import Flux2KleinEdit
        # ponytail: small text encoder = 10 GB download instead of 18 GB, slight prompt-detail drift
        _model = Flux2KleinEdit(quantize=4, small_text_encoder=True)
    s = gen_size / max(img.size)
    w, h = (max(16, round(img.width * s / 16) * 16), max(16, round(img.height * s / 16) * 16))
    prompt = f"This is {facts}. " if facts else ""
    prompt += f"{KLEIN_STYLES[style]} {KEEP}"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.png"
        img.resize((w, h), Image.LANCZOS).save(src)
        return _model.generate_image(seed=seed, prompt=prompt, num_inference_steps=4, width=w, height=h, image_paths=[src]).image.convert("RGB")


# ---------- cut-out + die-cut border ----------
def people(img: Image.Image):
    """(main people's faces as (centre x, centre y, width, height), 0..1 from top-left; one mask per foreground subject), via macOS Vision, on-device.
    Faces under a quarter of the biggest one's area are bystanders. Returns ([], []) off macOS."""
    try:
        import io
        import Quartz
        import Vision
        from Foundation import NSData, NSIndexSet
    except ImportError:
        return [], []
    b = io.BytesIO()
    img.save(b, "PNG")
    raw = b.getvalue()
    h = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None)
    fr, ir = Vision.VNDetectFaceRectanglesRequest.alloc().init(), Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    ok, err = h.performRequests_error_([fr, ir], None)
    if not ok:
        raise RuntimeError(err)
    boxes = [f.boundingBox() for f in fr.results() or []]
    big = max((x.size.width * x.size.height for x in boxes), default=0)
    faces = [(x.origin.x + x.size.width / 2, 1 - x.origin.y - x.size.height / 2, x.size.width, x.size.height) for x in boxes if x.size.width * x.size.height >= big / 4]
    masks = []
    for o in ir.results() or []:
        ids = o.allInstances()
        i = ids.firstIndex()
        while i != 0x7FFFFFFFFFFFFFFF:  # NSNotFound
            pb, err = o.generateScaledMaskForImageForInstances_fromRequestHandler_error_(NSIndexSet.indexSetWithIndex_(i), h, None)
            Quartz.CVPixelBufferLockBaseAddress(pb, 1)
            w, hh, st = Quartz.CVPixelBufferGetWidth(pb), Quartz.CVPixelBufferGetHeight(pb), Quartz.CVPixelBufferGetBytesPerRow(pb)
            buf = Quartz.CVPixelBufferGetBaseAddress(pb).as_buffer(st * hh)
            masks.append(np.frombuffer(buf, np.float32).reshape(hh, st // 4)[:, :w].copy())
            Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)
            i = ids.indexGreaterThanIndex_(i)
    return faces, masks


def with_everyone(img: Image.Image, cut: Image.Image, faces, masks) -> Image.Image:
    """If the rembg cut misses a main person's face (or picked an object), rebuild it from the Vision subjects that contain a face."""
    def at(m, f):
        return m[min(int(f[1] * m.shape[0]), m.shape[0] - 1), min(int(f[0] * m.shape[1]), m.shape[1] - 1)]
    a = np.array(cut.getchannel("A"))
    if all(at(a, f) > 128 for f in faces):
        return cut
    keep = [m for m in masks if any(at(m, f) > 0.5 for f in faces)]
    if not keep:
        return cut
    out = img.convert("RGBA")
    out.putalpha(Image.fromarray((np.max(keep, axis=0) * 255).astype(np.uint8)))
    return out


def keep_largest(cut: Image.Image, min_frac: float = 1.0) -> Image.Image:
    """Drop stray blobs: keep the biggest connected region, and any region at least min_frac of its size."""
    a = np.array(cut.getchannel("A")) > 40
    n, lab, stats, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    if n > 2:
        area = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(area >= min_frac * area.max())
        cut = cut.copy()
        cut.putalpha(Image.fromarray(np.where(np.isin(lab, keep), np.array(cut.getchannel("A")), 0).astype(np.uint8)))
    return cut


def cv_style(cut: Image.Image, style: str) -> Image.Image:
    fn = CV_STYLES[style]
    if not fn:
        return cut
    out = Image.fromarray(fn(np.array(cut.convert("RGB")), np.array(cut.getchannel("A")))).convert("RGBA")
    out.putalpha(cut.getchannel("A"))
    return out


def outline(img: Image.Image, px: int) -> Image.Image:
    """White die-cut border: grow the alpha mask by px, round it, paste the cut-out on top."""
    pad = px * 2
    img = img.convert("RGBA")
    canvas = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    canvas.paste(img, (pad, pad))
    canvas.putalpha(canvas.getchannel("A").point(lambda a: a if a > 40 else 0))  # drop faint rembg specks
    mask = canvas.getchannel("A").point(lambda a: 255 if a else 0)
    mask = mask.filter(ImageFilter.MaxFilter(px * 2 + 1))  # dilate
    mask = mask.filter(ImageFilter.GaussianBlur(px / 3)).point(lambda a: 255 if a > 128 else 0)  # round corners
    out = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    out.paste((255, 255, 255, 255), mask=mask)
    out.alpha_composite(canvas)
    return out.crop(out.getchannel("A").getbbox())


def on_white(cut: Image.Image) -> Image.Image:
    bg = Image.new("RGB", cut.size, (255, 255, 255))
    bg.paste(cut, mask=cut.getchannel("A"))
    return bg


# ---------- real colors measured from the pixels (the 2B vision model misjudges colors) ----------
HAIR_NAMES = {"black": (25, 22, 22), "very dark brown": (45, 32, 26), "dark brown": (70, 48, 34), "brown": (110, 75, 50),
              "light brown": (165, 120, 80), "blond": (215, 185, 120), "red": (150, 70, 40), "grey": (150, 150, 150), "white": (235, 235, 235)}


def _lab(rgb) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[np.clip(rgb, 0, 255)]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)


def _name(rgb, table: dict) -> str:
    lab = _lab(rgb)
    return min(table, key=lambda n: np.linalg.norm(_lab(table[n]) - lab))


def skin_word(rgb) -> str:
    """Individual Typology Angle -> fair / light / medium / tan / dark."""
    lab = _lab(rgb)
    ita = np.degrees(np.arctan2(lab[0] * 100 / 255 - 50, lab[2] - 128))
    ita += 25  # warm indoor light reads babies one-to-two bands too dark; shift so pale skin is called pale
    return "fair" if ita > 41 else "light" if ita > 28 else "medium" if ita > 10 else "tan" if ita > -30 else "dark"


def colors_sentence(cut: Image.Image) -> str:
    """'The real colors in the photo: dark brown hair, fair skin'.
    ponytail: skin = colour-range mask, face = biggest skin blob in the upper 60% of the subject, hair = band above it.
    Misfires if a skin-coloured toy is the biggest blob; a real face detector (YuNet) would be sturdier."""
    rgb = np.array(cut.convert("RGB"))
    a = np.array(cut.getchannel("A")) > 128
    if a.sum() < 500:
        return ""
    ycc, hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    skin = a & (ycc[..., 1] >= 135) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 85) & (ycc[..., 2] <= 127) & (hsv[..., 1] > 25) & (hsv[..., 1] < 190) & (hsv[..., 2] > 80)
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    parts, hair_rgb = [], None
    if skin.sum() > 400:
        parts.append(f"{skin_word(np.median(rgb[skin > 0], axis=0))} skin")
        n, lab, st, _ = cv2.connectedComponentsWithStats(skin)
        ys = np.where(a)[0]
        top, bot = ys.min(), ys.max()
        cands = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] / 2 < top + 0.6 * (bot - top)]
        if cands:
            x, y, w, h = st[max(cands, key=lambda i: st[i, cv2.CC_STAT_AREA]), :4]
            band = (slice(max(0, y - int(0.7 * h)), y + h // 5), slice(x, x + w))
            px = rgb[band][a[band] & (skin[band] == 0)]
            if len(px) > 300:
                hair_rgb = np.median(px, axis=0)
                parts.insert(0, f"{_name(hair_rgb, HAIR_NAMES)} hair")
    # ponytail: clothing colours are NOT measured: naming them from pixels turned sage green into "grey/charcoal" and the sticker followed.
    # klein reads clothing colours fine from the photo itself; only hair and skin need to be pinned down.
    return ("The real colors in the photo: " + ", ".join(parts)) if parts else ""


def group_sentence(cut: Image.Image, faces) -> str:
    """Head count + each person's hair colour, measured just above their face, left to right.
    Without colours klein invents red hair; with a single colour it paints everybody the same."""
    rgb, a = np.array(cut.convert("RGB")), np.array(cut.getchannel("A")) > 128
    H, W = a.shape
    natural = {k: v for k, v in HAIR_NAMES.items() if k not in ("red", "grey", "white")}  # from pixels these are nearly always warm light or a cap
    hair = []
    for cx, cy, w, h in sorted(faces):
        box = (slice(max(0, int((cy - 0.95 * h) * H)), int((cy - 0.55 * h) * H) + 1), slice(int((cx - 0.3 * w) * W), int((cx + 0.3 * w) * W) + 1))
        px = rgb[box][a[box]]
        hair.append(_name(np.median(px, axis=0), natural) if len(px) > 30 else "natural")
    n = len(faces)
    return f"There are exactly {n} people: draw all {n} and nobody else. Their hair colors from left to right: {', '.join(hair)}. Each keeps their own face, skin tone and clothes"


def crop_to_subject(cut: Image.Image) -> Image.Image:
    """Crop to the subject + 6% margin, so the 512 px the model works at are spent on the people."""
    x0, y0, x1, y1 = cut.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox() or (0, 0, *cut.size)
    m = int(0.06 * max(x1 - x0, y1 - y0))
    return cut.crop((max(0, x0 - m), max(0, y0 - m), min(cut.width, x1 + m), min(cut.height, y1 + m)))


def cut_white(img: Image.Image, tol: int = 45, subject: Image.Image | None = None) -> Image.Image:
    """Make the white background transparent: near-white pixels connected to the image border are background.
    Pale clothes/skin inside the drawn outline stay (a segmentation model wrongly punches holes in them).
    subject = the photo's original cut-out mask: grey, low-saturation pixels OUTSIDE it (grown 5%) are ground shadows and go too.
    ponytail: needs the style's outline to close around the subject; a gap would leak into the body."""
    rgb = np.array(img.convert("RGB"))
    bg = (rgb >= 255 - tol).all(axis=2)
    if subject is not None:
        near = np.array(subject.convert("L").resize(img.size)) > 128
        near = cv2.dilate(near.astype(np.uint8), np.ones((2 * int(0.05 * max(img.size)) + 1,) * 2, np.uint8)) > 0
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        bg |= (hsv[..., 1] < 60) & (hsv[..., 2] > 110) & ~near
        # well inside the subject nothing is background: stops a white shirt leaking out and detaching the head
        core = cv2.erode((np.array(subject.convert("L").resize(img.size)) > 128).astype(np.uint8), np.ones((2 * int(0.02 * max(img.size)) + 1,) * 2, np.uint8)) > 0
        bg &= ~(core & (rgb.min(axis=2) < 250))  # pure white is still background (the drawing can be smaller than the mask)
    _, lab = cv2.connectedComponents(bg.astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    alpha = (~np.isin(lab, edge[edge > 0])).astype(np.uint8) * 255
    alpha = cv2.GaussianBlur(cv2.erode(alpha, np.ones((3, 3), np.uint8)), (3, 3), 0)  # drop the white fringe
    out = img.convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    return out


def cutout_session(name: str):
    """rembg session with ONNX's memory arena off: birefnet-portrait drops from ~13 GB to ~6 GB, same output."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return new_session(name, sess_opts=so)


def load_photo(path: Path, size: int) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # iPhone photos are rotated via EXIF
    img.thumbnail((size, size))  # ponytail: caps work size; raise --size for print quality
    return img


def run(a, files):
    """Three phases so the big models never share the 8 GB of RAM: cut-out -> klein -> re-cut + border.
    Each phase caches to OUT/.work, so an interrupted batch resumes where it stopped."""
    work = a.out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    todo = []  # (file, style, final path)
    for f in files:
        # random: one style per photo, deterministic from (seed, filename) so a resumed batch picks the same style
        style = random.Random(f"{a.seed}{f.stem}").choices(list(KLEIN_STYLES), [STYLE_WEIGHTS.get(k, 3) for k in KLEIN_STYLES])[0] if a.style == "random" else a.style
        dest = a.out / f"{f.stem}{'' if style == 'none' else '_' + style}.png"
        if dest.exists():
            print("skip", dest)
        else:
            todo.append((f, style, dest))
    n = len(todo)
    failed = set()

    def fail(f, where):  # one bad photo must not stop a 200-photo batch
        import traceback
        failed.add(f.stem)
        with open(a.out / "errors.txt", "a") as log:
            log.write(f"{f.name} [{where}]\n{traceback.format_exc()}\n")
        print(f"FAILED {f.name} in {where} (see errors.txt), skipping", flush=True)

    # phase 1: heavy cut-out model (birefnet). Instant styles finish here; klein styles save subject-on-white.
    session = cutout_session(a.model)
    for i, (f, style, dest) in enumerate(todo, 1):
        cw = work / f"{f.stem}.cut.png"
        if style in KLEIN_STYLES and cw.exists() and (work / f"{f.stem}.mask.png").exists():
            continue
        try:
            photo = load_photo(f, a.size)
            faces, masks = people(photo)
            first = keep_largest(remove(photo, session=session))
            cut = with_everyone(photo, first, faces, masks)
            if cut is not first:
                cut = keep_largest(cut, 0.1)
            if style in KLEIN_STYLES:
                colors = group_sentence(cut, faces) if len(faces) > 1 else ""  # measured before the crop: faces are in photo coordinates
                cut = crop_to_subject(cut)
                on_white(cut).save(cw)
                cut.getchannel("A").save(work / f"{f.stem}.mask.png")
                if colors:
                    (work / f"{f.stem}.caption.txt").write_text("")
                else:
                    colors = colors_sentence(cut)
                (work / f"{f.stem}.colors.txt").write_text(colors)
                print(f"[{i}/{n}] {f.name}: {colors}", flush=True)
            else:
                outline(cv_style(cut, style), a.border).save(dest)
                print(f"[{i}/{n}]", dest, flush=True)
        except Exception:
            fail(f, "cut-out")
    del session
    gc.collect()  # birefnet must be gone before klein loads

    # phase 1b: describe each photo automatically (skipped if you pass --facts or --no-caption)
    klein_todo = [(f, s, d) for f, s, d in todo if s in KLEIN_STYLES and f.stem not in failed]
    auto = not a.facts and not a.no_caption
    need = [f for f, s, d in klein_todo if auto and not (work / f"{f.stem}_{s}.styled.png").exists() and not (work / f"{f.stem}.caption.txt").exists()]
    if need:
        try:
            describe(need, work)
        except Exception:
            fail(need[0], "description (continuing without descriptions)")
            failed.discard(need[0].stem)

    # phase 2: klein restyle (model loads once)
    for i, (f, style, dest) in enumerate(klein_todo, 1):
        sw = work / f"{f.stem}_{style}.styled.png"
        if not sw.exists():
            print(f"[{i}/{len(klein_todo)}] klein {style}: {f.name}", flush=True)
            cap, col = work / f"{f.stem}.caption.txt", work / f"{f.stem}.colors.txt"
            said = cap.read_text() if auto and cap.exists() else ""
            colors = col.read_text() if auto and col.exists() else ""
            if re.search(r"\b(baby|toddler|child|boy|girl)\b", said, re.I):  # grey/white on a child is a cap or a highlight
                colors = re.sub(r"(grey|white) hair(, )?", "", colors)
            facts = a.facts or ". ".join(t for t in (clean_caption(said), colors) if t)
            try:
                klein(Image.open(work / f"{f.stem}.cut.png"), style, facts, a.seed, a.gen_size).save(sw)
            except Exception:
                fail(f, "klein")

    # phase 3: strip the white background (no ML model needed) + white die-cut border
    for f, style, dest in klein_todo:
        if f.stem in failed:
            continue
        try:
            mk = work / f"{f.stem}.mask.png"
            cut = keep_largest(cut_white(Image.open(work / f"{f.stem}_{style}.styled.png"), subject=Image.open(mk) if mk.exists() else None), 0.15)
            outline(cut, a.border).save(dest)
            print(dest, flush=True)
        except Exception:
            fail(f, "border")
    contact_sheet(a.out)
    if failed:
        print(f"{len(failed)} photo(s) failed: {sorted(failed)}. Details in {a.out / 'errors.txt'}; rerun the same command to retry them.")


def contact_sheet(out: Path, h: int = 260, cols: int = 6):
    """One image with every sticker and its filename, to scan a big batch at a glance."""
    from PIL import ImageDraw
    fs = sorted(out.glob("*.png"))
    if not fs:
        return
    ims = [Image.open(f).convert("RGBA") for f in fs]
    ims = [i.resize((max(1, int(i.width * h / i.height)), h)) for i in ims]
    cw = max(i.width for i in ims) + 20
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGBA", (cw * cols + 20, rows * (h + 40) + 20), (255, 255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, (f, i) in enumerate(zip(fs, ims)):
        x, y = 20 + (k % cols) * cw, 20 + (k // cols) * (h + 40)
        sheet.alpha_composite(i, (x, y + 16))
        d.text((x, y), f.stem, fill=(0, 0, 0, 255))
    sheet.convert("RGB").save(out / "contact_sheet.jpg", quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("stickers"))
    ap.add_argument("--style", choices=[*CV_STYLES, *KLEIN_STYLES, "random"], default="none", help="random = a different klein style per photo")
    ap.add_argument("--facts", default="", help='optional: describe everyone yourself, e.g. "a baby with short dark brown hair and fair skin". Default: each photo is described automatically')
    ap.add_argument("--no-caption", action="store_true", help="skip the automatic photo descriptions")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gen-size", type=int, default=512, help="long side the generative model works at (more = slower, more RAM)")
    ap.add_argument("--border", type=int, default=14)
    ap.add_argument("--size", type=int, default=1024)
    # birefnet-portrait: clean people cut-outs, drops most clutter. isnet-general-use keeps held toys/objects.
    ap.add_argument("--model", default="birefnet-portrait")
    a = ap.parse_args()
    files = sorted(p for p in a.src.iterdir() if p.suffix.lower() in EXTS) if a.src.is_dir() else [a.src]
    a.out.mkdir(parents=True, exist_ok=True)
    run(a, files)


if __name__ == "__main__":
    main()
