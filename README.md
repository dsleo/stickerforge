# 🏷️ StickerForge

**Forge your photos into die-cut stickers, entirely on your Mac.**

StickerForge takes your photos, cuts each person out of the background, redraws them in a style you choose (kawaii, claymation, comic, Pixar-like, anime, pixel art, retro) and gives them a white die-cut border, ready to print or share. The AI models, your photos and the results never leave the machine: the web app only listens on `127.0.0.1`.

Each person in a photo is cut out of the background, redrawn in a style you pick (kawaii, claymation, comic, Pixar-like, anime, pixel art, retro), and given a white die-cut border. You then review the stickers in the browser and keep, redo or delete them.

## Contents

- [What it does](#what-it-does)
- [Models used](#models-used)
- [Requirements](#requirements)
- [Installation](#installation)
- [Using the app](#using-the-app)
- [Using the command line](#using-the-command-line)
- [Where files go](#where-files-go)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)

## What it does

Two scripts:

| File | Role |
|---|---|
| `app.py` | Local web app. Browse photos, pick some, start a job, review the stickers. Uses only the Python standard library for the server. |
| `stickers.py` | The image pipeline. Can be run on its own from the terminal. |
| `app.html` | The single page the app serves (no build step, no external files). |

Pipeline for each photo:

1. **Cut-out**: the subject is separated from the background (birefnet-portrait). Apple Vision also finds faces so that every person in a group photo is kept.
2. **Description**: a small vision-language model writes one sentence about the person (age group, hair, clothes). Colours of hair and skin are measured from the pixels, because the small model gets colours wrong.
3. **Stylisation**: FLUX.2 klein redraws the cut-out in the chosen style, keeping the pose, clothes and face.
4. **Clean-up and border**: the white background is removed, and a white die-cut outline is added.

Styles:

| Style | Made with | Speed |
|---|---|---|
| `kawaii`, `clay`, `comic`, `pixar`, `anime`, `pixel`, `retro` | FLUX.2 klein (generative) | about 1.5 to 2 min per photo on an 8 GB Apple Silicon Mac |
| `none`, `flat`, `cartoon`, `sketch` | OpenCV (no generative model) | fast; the cut-out model still runs |

In the app, `random` is used: each photo gets one klein style, chosen deterministically from the seed and the file name, so an interrupted batch picks the same styles when it resumes. `kawaii` and `pixel` are picked less often than the others.

## Models used

All models run locally on the Mac through MLX, ONNX Runtime, or the Vision framework.

| Job | Model / library | Notes |
|---|---|---|
| Background cut-out | `birefnet-portrait` through [rembg](https://github.com/danielgatis/rembg) (ONNX) | Gives clean people cut-outs. About 900 MB on disk. Memory arena is turned off so it fits in 8 GB. |
| Faces and subject masks | Apple **Vision** framework (`pyobjc`) | Built into macOS. Runs on-device. Off macOS the face step is skipped. |
| Photo description | `mlx-community/Qwen2-VL-2B-Instruct-4bit` through [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) | 2B vision-language model, 4-bit. Freed from memory before FLUX loads. |
| Stylisation | `black-forest-labs/FLUX.2-klein-4B` through [mflux](https://github.com/filipstrand/mflux) | Edit model with 4-bit quantisation, a small text encoder and 4 inference steps. Works at 512 px by default. |
| Instant styles | OpenCV | Bilateral filter, k-means colour reduction, ink lines, pencil sketch. No model. |

**Local, but not offline on first run.** The models are downloaded once from Hugging Face (and the rembg model from its GitHub release) into their usual caches. After that, the app needs no network connection, and no photo or result is uploaded anywhere. The downloads are large: the FLUX.2 text encoder is about 10 GB, and the Qwen2-VL model is about 1.3 GB.

## Requirements

- A Mac with **Apple Silicon** (M1 or later). MLX and mflux require it.
- **macOS** (for the Vision framework and `caffeinate`).
- **8 GB RAM is enough**: the pipeline runs one big model at a time and the app runs one job at a time. More RAM is faster.
- **At least 15 GB of free disk space** for the models (the FLUX.2 text encoder alone is about 10 GB).
- **Python 3.12**. You do not install it yourself: `uv` fetches it.
- **[uv](https://docs.astral.sh/uv/)**, the Python package and project manager.

## Installation

1. **Install uv** (once):

   ```bash
   brew install uv
   ```

   Or without Homebrew:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Get the project** and go into its folder:

   ```bash
   git clone git@github.com:dsleo/stickerforge.git
   cd stickerforge
   ```

3. **Nothing else to install.** Each script declares its own dependencies at the top (PEP 723 metadata). `uv run` creates an isolated environment with Python 3.12 and the right packages on the first run. There is no `venv` to activate and no `requirements.txt` to maintain.

4. **Check that it works** with the quick style, which does not use FLUX or Qwen:

   ```bash
   uv run --python 3.12 stickers.py samples/test.png --style flat -o stickers
   ```

   The first run downloads the cut-out model and installs the packages, so it takes a few minutes. The result is `stickers/test_flat.png`.

5. **Optional: Apple Photos support.** The `--photos` option reads your Photos library through `osxphotos`, which is not in the script's dependency list. Add it with `--with osxphotos`:

   ```bash
   uv run --python 3.12 --with osxphotos app.py --photos
   ```

   macOS must also allow your terminal (or the app you run this from) under **System Settings → Privacy & Security → Full Disk Access**. Restart the terminal after enabling it.

## Using the app

Start it:

```bash
uv run --python 3.12 app.py
```

By default it reads photos from `~/Desktop/photos`. To use another folder:

```bash
uv run --python 3.12 app.py --src ~/Pictures/holiday
```

Then open **http://127.0.0.1:8765** in a browser. Keep the terminal open while you use it; press Ctrl+C to stop the server.

### 1. Pick photos

The **Pick photos** tab lists your photos, newest first.

- Click photos to select them (a tick appears). The button at the top, **Make stickers (n, ≈ time)**, shows how many you selected and a rough processing time.
- Filter with the **year** menu, the **filename** box and the **favorites** checkbox. In Apple Photos mode you can also filter by **person** and sort by **Best photos first**.
- **Select all new** selects every photo matching the current filters that has not been processed yet. It asks first when there are more than 50.
- Badges: **done** means the photo was already processed. **iCloud** means the original is not on this Mac, so it cannot be processed (open it in Photos first to download it).

### 2. Make the stickers

Press **Make stickers**. The job runs in the background, one photo at a time, and the Mac is kept awake with `caffeinate` while it works. The progress bar and the last log lines appear at the top. You can close the tab; the job keeps going. Photos already processed are skipped.

### 3. Review

The **Review stickers** tab shows every result.

- Click a sticker to see it full size.
- **Keep** marks it as a favourite (green border). Use the filter at the top to show **Undecided**, **Kept** or **All**.
- **Redo** regenerates that one sticker with a new random style and seed. The original photo is reused, so it only takes one photo's time.
- **Delete** moves the sticker to `output/.trash/`. Nothing is erased; delete that folder yourself when you are sure.

## Using the command line

`stickers.py` works without the web app:

```bash
# one photo, one style (instant)
uv run --python 3.12 stickers.py photo.heic --style flat -o stickers

# a whole folder, a random generative style per photo
uv run --python 3.12 stickers.py ~/Pictures/kids -o stickers --style random

# a fixed style, and describe the people yourself
uv run --python 3.12 stickers.py photo.jpg --style kawaii \
  --facts "a baby with short dark brown hair and fair skin"
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `src` | (required) | A photo or a folder of photos (`.jpg`, `.jpeg`, `.png`, `.webp`, `.heic`) |
| `-o`, `--out` | `stickers` | Output folder |
| `--style` | `none` | `none`, `flat`, `cartoon`, `sketch`, `kawaii`, `clay`, `comic`, `pixar`, `anime`, `pixel`, `retro`, or `random` |
| `--facts` | (automatic) | Your own description of the people, instead of the automatic one |
| `--no-caption` | off | Skip the automatic description |
| `--seed` | `7` | Seed for the generative model and for `random` |
| `--gen-size` | `512` | Long side the generative model works at (larger is slower and uses more RAM) |
| `--size` | `1024` | Largest side of the photo that is loaded |
| `--border` | `14` | Width of the white die-cut border, in pixels |
| `--model` | `birefnet-portrait` | rembg cut-out model; `isnet-general-use` keeps held toys and objects better |

Run it again with the same command to resume an interrupted batch: finished stickers are skipped, and intermediate results are reused.

## Where files go

Everything the app writes is inside the project folder (`output/`, `inbox/`, `.app/`) or in the model caches.

```
output/
  IMG_1234_kawaii.png        the stickers: <original name>_<style>.png
  contact_sheet.jpg          every sticker on one image, for a quick scan
  .keep.json                 which stickers you marked Keep
  .trash/                    stickers you deleted (moved, not erased)
  .work/                     intermediate files, so an interrupted run resumes
  errors.txt                 details of any photo that failed
inbox/                       symlinks to the photos of the current job
.app/job.log                 log of the last job
.app/thumbs/                 cached thumbnails for the photo grid
```

`output/`, `stickers/`, `inbox/` and `.app/` are listed in `.gitignore`, so your photos and results are never committed.

## Troubleshooting

- **"macOS blocks reading … (no Full Disk Access)"** (Apple Photos mode): enable Full Disk Access for your terminal, then restart it.
- **"no \*.photoslibrary in ~/Pictures"**: pass the library explicitly with `--library /path/to/Photos Library.photoslibrary`.
- **A photo shows an iCloud badge, or "none of the selected photos is stored on this Mac"**: its original is only in iCloud. Open it in Photos so it downloads, then try again.
- **A photo failed**: open `output/errors.txt` for the traceback. Run the same job again to retry only the failed photos.
- **The Mac is slow or runs out of memory**: close other apps, and process fewer photos at once. Do not run two jobs at the same time; the app refuses to.
- **The first run seems stuck**: it is downloading several GB of models. The progress is shown in the terminal.
- **Faces look wrong or a stranger is drawn**: click **Redo** on the sticker. From the command line, `--facts "…"` lets you write the description yourself.

## Project layout

```
app.py        web server and API (stdlib http.server)
app.html      the web page
stickers.py   the sticker pipeline (cut-out, description, FLUX.2 klein, border)
samples/      a test image for the quick check
```

## Limits

- Designed for Apple Silicon Macs. The generative styles depend on MLX and mflux.
- One job at a time, to stay within 8 GB of RAM.
- Results depend on the photo: the models sometimes change clothes, skin tone or the number of people. Use **Redo** or Delete to pick the best.
- The server is for your own machine only. It checks the `Host` and `Origin` headers, so other web pages cannot drive it, but do not expose its port to a network.
