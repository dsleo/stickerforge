# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["pillow", "pillow-heif"]
# ///
"""Local web app: pick photos, run the sticker pipeline, review / keep / delete the stickers.

    uv run --python 3.12 app.py                      # photos from ~/Desktop/photos
    uv run --python 3.12 app.py --src ~/Pictures/x   # another folder
    uv run --python 3.12 --with osxphotos app.py --photos   # the Apple Photos library (needs Full Disk Access)

Everything stays on this Mac: the server only listens on 127.0.0.1.
ponytail: stdlib http.server, one job at a time (8 GB RAM), state = files on disk (no database).
"""
import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
HERE = Path(__file__).parent
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
STICKER = re.compile(r"^(.+)_(kawaii|clay|comic|pixar|anime|pixel|retro|flat|cartoon|sketch)\.png$")
JOB = {"running": False, "stems": [], "log": HERE / ".app" / "job.log", "started": 0.0, "code": None}
LOCK = threading.Lock()


# ---------- photo sources: each item = {id, name, date, path (original or None), thumb (path)} ----------
class Folder:
    mode = "folder"

    def __init__(self, root: Path):
        self.root, self.items = root, {}
        self.refresh()

    def refresh(self):
        fs = [p for p in self.root.rglob("*") if p.suffix.lower() in EXTS and not any(x.startswith(".") for x in p.parts)]
        # re-exporting from Photos creates "IMG_1 (1).HEIC": same name minus the (n) and same size = same photo, keep the original only
        uniq = {}
        for p in sorted(fs, key=lambda p: (len(p.name), str(p))):
            uniq.setdefault((re.sub(r"\s*\(\d+\)$", "", p.stem).lower(), p.suffix.lower(), p.stat().st_size), p)
        fs = sorted(uniq.values(), key=lambda p: p.stat().st_mtime, reverse=True)
        self.items = {}
        for p in fs:
            pid = hashlib.sha1(str(p).encode()).hexdigest()[:12]
            self.items[pid] = {"id": pid, "name": p.name, "date": time.strftime("%Y-%m-%d", time.localtime(p.stat().st_mtime)),
                               "path": p, "thumb": p, "people": [], "fav": False, "score": 0}

    def persons(self):
        return []


class Photos:
    mode = "photos"

    def __init__(self, library: Path | None):
        import os
        import osxphotos  # optional dependency: only needed for --photos
        # the library name is localized ("Photothèque.photoslibrary" in French), so find it instead of trusting osxphotos' default
        lib = library or next(iter(sorted((Path.home() / "Pictures").glob("*.photoslibrary"))), None)
        if not lib:
            raise FileNotFoundError("no *.photoslibrary in ~/Pictures; pass --library <path>")
        try:
            os.listdir(lib)
        except PermissionError:
            raise PermissionError(f"macOS blocks reading {lib} (no Full Disk Access)")
        self.db = osxphotos.PhotosDB(dbfile=str(lib))
        self.refresh()

    def refresh(self):
        ps = sorted(self.db.photos(images=True, movies=False), key=lambda p: p.date, reverse=True)
        self.items = {}
        for p in ps:
            if p.screenshot:
                continue
            thumb = next((Path(d) for d in reversed(p.path_derivatives or [])), None) or (Path(p.path) if p.path else None)
            self.items[p.uuid] = {"id": p.uuid, "name": p.original_filename, "date": p.date.strftime("%Y-%m-%d"), "path": Path(p.path) if p.path else None,
                                  "thumb": thumb, "people": list(p.persons), "fav": bool(p.favorite), "score": float(getattr(p.score, "overall", 0) or 0)}

    def persons(self):  # [(name, photo count)], most photographed first
        from collections import Counter
        c = Counter(n for it in self.items.values() for n in it["people"] if n != "_UNKNOWN_")
        return c.most_common()


# ---------- helpers ----------
def matching(src, q: dict) -> list[dict]:
    """Apply the page's filters: person, year, favorites, filename text; sort by date (default) or Photos' quality score."""
    its = [i for i in src.items.values() if (not q.get("person") or q["person"] in i["people"]) and (not q.get("year") or i["date"][:4] == q["year"])
           and (not q.get("fav") or i["fav"]) and q.get("q", "").lower() in i["name"].lower()]
    if q.get("sort") == "score":
        its.sort(key=lambda i: -i["score"])
    return its


def thumb_file(src: Path) -> Path:
    out = HERE / ".app" / "thumbs" / (hashlib.sha1(str(src).encode()).hexdigest() + ".jpg")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        im.thumbnail((360, 360))
        im.save(out, quality=82)
    return out


def outputs(out: Path) -> list[dict]:
    keep = json.loads((out / ".keep.json").read_text()) if (out / ".keep.json").exists() else []
    res = []
    for f in sorted(out.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
        m = STICKER.match(f.name)
        if m:
            res.append({"name": f.name, "stem": m[1], "style": m[2], "keep": f.name in keep})
    return res


def processed(out: Path) -> set[str]:
    """Photos that already went through the pipeline, including those whose sticker was deleted. Only Redo reprocesses them."""
    trashed = {m[1] for f in (out / ".trash").glob("*.png") if (m := STICKER.match(f.name))}
    return trashed | {o["stem"] for o in outputs(out)}


def start_job(a, src, picks: list[dict], seed: int):
    """Symlink the picked originals into inbox/ and run stickers.py on them (caffeinate keeps the Mac awake)."""
    with LOCK:
        if JOB["running"]:
            return "a job is already running"
        inbox = HERE / "inbox"
        shutil.rmtree(inbox, ignore_errors=True)
        inbox.mkdir()
        stems = []
        for it in picks:
            if not it["path"]:
                continue  # iCloud-only original, not on this Mac
            (inbox / (Path(it["name"]).stem + it["path"].suffix)).symlink_to(it["path"])
            stems.append(Path(it["name"]).stem)
        if not stems:
            return "none of the selected photos is stored on this Mac (iCloud-only)"
        JOB.update(running=True, stems=stems, started=time.time(), code=None)
        JOB["log"].parent.mkdir(exist_ok=True)
        cmd = ["caffeinate", "-i"] if shutil.which("caffeinate") else []
        cmd += [shutil.which("uv") or "uv", "run", "--python", "3.12", str(HERE / "stickers.py"), str(inbox), "-o", str(a.out), "--style", "random", "--seed", str(seed)]

        def work():
            with open(JOB["log"], "w") as log:
                code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
            JOB.update(running=False, code=code)
        threading.Thread(target=work, daemon=True).start()
    return None


# ---------- HTTP ----------
class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body: bytes, ctype="application/json", code=200, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if cache:
            self.send_header("Cache-Control", "max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(json.dumps(obj).encode(), code=code)

    def trusted(self) -> bool:  # blocks other web pages (CSRF / DNS rebinding) from driving the app
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin", "")
        return host.split(":")[0] in ("127.0.0.1", "localhost") and (not origin or urlparse(origin).hostname in ("127.0.0.1", "localhost"))

    def do_GET(self):
        if not self.trusted():
            return self.send(b"forbidden", "text/plain", 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        a, src = self.server.a, self.server.src
        if u.path == "/":
            return self.send((HERE / "app.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/source":
            if src.mode == "folder" and not int(q.get("offset", 0)):
                src.refresh()  # pick up photos added to the folder since the app started
            done = processed(a.out)
            items = matching(src, q)
            off, lim = int(q.get("offset", 0)), int(q.get("limit", 120))
            return self.json({"mode": src.mode, "total": len(items), "persons": [{"name": n, "count": c} for n, c in src.persons()],
                              "years": sorted({i["date"][:4] for i in src.items.values()}, reverse=True),
                              "items": [{"id": i["id"], "name": i["name"], "date": i["date"], "local": bool(i["path"]), "done": Path(i["name"]).stem in done} for i in items[off:off + lim]]})
        if u.path == "/api/ids":  # every photo matching the filters, for "select all matching"
            return self.json([i["id"] for i in matching(src, q) if i["path"] and Path(i["name"]).stem not in processed(a.out)])
        if u.path.startswith("/thumb/"):
            it = src.items.get(u.path[7:])
            if not it or not it["thumb"] or not it["thumb"].exists():
                return self.send(b"", code=404)
            return self.send(thumb_file(it["thumb"]).read_bytes(), "image/jpeg", cache=True)
        if u.path == "/api/outputs":
            return self.json(outputs(a.out))
        if u.path.startswith("/sticker/"):
            f = a.out / Path(unquote(u.path[9:])).name
            return self.send(f.read_bytes(), "image/png") if STICKER.match(f.name) and f.exists() else self.send(b"", code=404)
        if u.path == "/api/job":
            log = JOB["log"].read_text().splitlines()[-6:] if JOB["log"].exists() else []
            finals = {o["stem"] for o in outputs(a.out)}
            return self.json({"running": JOB["running"], "code": JOB["code"], "total": len(JOB["stems"]), "done": sum(s in finals for s in JOB["stems"]), "log": [l[-160:] for l in log if "it/s" not in l and "s/it" not in l]})
        self.send(b"", code=404)

    def do_POST(self):
        if not self.trusted() or self.headers.get("Content-Type") != "application/json":
            return self.send(b"forbidden", "text/plain", 403)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        a, src = self.server.a, self.server.src
        if self.path == "/api/refresh":
            src.refresh()
            return self.json({"ok": True})
        if self.path == "/api/run":
            picks = [src.items[i] for i in body.get("ids", []) if i in src.items]
            new = [p for p in picks if Path(p["name"]).stem not in processed(a.out)]
            err = start_job(a, src, new, a.seed) if new else "these photos were already processed (use Redo in Review)" if picks else "nothing selected"
            return self.json({"error": err}, 409 if err else 200)
        if self.path == "/api/redo":  # new random style + seed for one sticker
            m = STICKER.match(body.get("name", ""))
            it = next((i for i in src.items.values() if m and Path(i["name"]).stem == m[1]), None)
            if not it:
                return self.json({"error": "original photo not found"}, 404)
            (a.out / body["name"]).unlink(missing_ok=True)
            kf = a.out / ".keep.json"
            if kf.exists():
                kf.write_text(json.dumps([k for k in json.loads(kf.read_text()) if k != body["name"]]))
            (a.out / ".work" / f"{m[1]}_{m[2]}.styled.png").unlink(missing_ok=True)
            err = start_job(a, src, [it], random.randint(8, 9999))
            return self.json({"error": err}, 409 if err else 200)
        if self.path == "/api/decide":
            m = STICKER.match(body.get("name", ""))
            f = a.out / body.get("name", "")
            if not m or not f.exists():
                return self.json({"error": "unknown sticker"}, 404)
            kf = a.out / ".keep.json"
            keep = set(json.loads(kf.read_text())) if kf.exists() else set()
            if body.get("action") == "delete":  # moved to .trash, never erased
                (a.out / ".trash").mkdir(exist_ok=True)
                shutil.move(f, a.out / ".trash" / f.name)
                keep.discard(f.name)
            else:
                (keep.add if body.get("action") == "keep" else keep.discard)(f.name)
            kf.write_text(json.dumps(sorted(keep)))
            return self.json({"ok": True})
        self.send(b"", code=404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path.home() / "Desktop" / "photos")
    ap.add_argument("--photos", action="store_true", help="use the Apple Photos library instead of a folder")
    ap.add_argument("--library", type=Path, help="path to a .photoslibrary (default: the first one in ~/Pictures)")
    ap.add_argument("-o", "--out", type=Path, default=HERE / "output")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        src = Photos(a.library) if a.photos else Folder(a.src)
    except Exception as e:
        sys.exit(f"Could not open the photos source: {e}\nFor --photos: System Settings > Privacy & Security > Full Disk Access, enable it for the app you run this from, then restart it.")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.a, srv.src = a, src
    print(f"{src.mode}: {len(src.items)} photos. Open http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
