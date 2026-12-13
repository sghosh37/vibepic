# vibePic — RAW/photo editor

**Documentation:** [About](https://sghosh37.github.io/vibepic/) · [Tutorials](https://sghosh37.github.io/vibepic/tutorials.html) · [Software design](https://sghosh37.github.io/vibepic/design.html)

## Get the code

New to GitHub? You don't need an account. "Cloning" just means downloading a
copy of the project to your computer with a free tool called Git.

1. **Open a terminal.**
   - Windows: press the Start button, type `PowerShell` and press Enter.
   - macOS: press Cmd+Space, type `Terminal` and press Enter.
   - Linux: open your Terminal app.

2. **Install Git and Python** (skip what you already have).

   Windows, one command at a time:
   ```powershell
   winget install -e --id Git.Git
   ```
   ```powershell
   winget install -e --id Python.Python.3.13
   ```
   macOS: run the command below for Git, and get Python from
   [python.org](https://www.python.org/downloads/).
   ```bash
   xcode-select --install
   ```
   Linux (Ubuntu / Debian):
   ```bash
   sudo apt install git python3 python3-venv python3-tk
   ```

   **Then close the terminal and open a new one**, so it finds what you
   installed. `git --version` should now print a version number.

3. **Clone the project.** This creates a folder named `vibepic` inside the
   folder your terminal is in, which is normally your home folder:
   ```
   git clone https://github.com/sghosh37/vibepic.git
   ```

4. **Go into that folder.** All the commands below are run from here:
   ```
   cd vibepic
   ```

**To update later**, open a terminal, go into the folder with `cd vibepic`
and run `git pull`. Your photos and edits are not stored in this folder.

**Without Git:** download the
[ZIP file](https://github.com/sghosh37/vibepic/archive/refs/heads/main.zip),
unzip it, and open a terminal in the unzipped `vibepic-main` folder. To
update, download it again.

## Run it

No compilation or build step of any kind — the backend is pure Python stdlib
(`http.server`), and the frontend is a single static HTML file (vanilla
JS/CSS, no npm/webpack/bundler). You only need Python and the packages in
`requirements.txt`.

1. **Create and activate a virtual environment**, then install dependencies.

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   Windows PowerShell:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
   If PowerShell says that running scripts is disabled, run this once, then
   activate again:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

   Windows Command Prompt:
   ```bat
   py -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install -r requirements.txt
   ```

   The pip dependencies are the same on macOS, Windows, and Linux. Native
   file/folder/save dialogs are selected at runtime: macOS uses built-in
   `osascript`; Windows uses the `tkinter` that ships with standard Python
   installers; Linux may need the OS package first, for example
   `sudo apt install python3-tk`.
2. **(Optional) Enable the AI fill in Remove Object** — install ONNX Runtime:
   ```
   python -m pip install -r requirements-ai.txt
   ```
   Then, in Develop, choose **Fill with: AI fill** and press **Download AI
   Model**. It fetches the 93 MB [LaMa model from OpenCV Zoo](https://huggingface.co/opencv/inpainting_lama)
   (Apache-2.0) into `~/.vibepic/models`; after that it runs offline and no
   photo leaves your computer. The model is not part of vibePic, which stays
   GPLv3 with or without it. It was trained on the Places dataset, offered for
   research and education only; whether that limits paid work is legally
   unsettled, so check that it suits your use. The other fills don't use it.
3. **(Optional) Enable the AI command bar** — install [Ollama](https://ollama.com)
   and pull a tool-calling-capable model:
   ```powershell
   ollama pull qwen2.5:7b
   ```
   Ollama runs as a local background service after install (listening on
   `http://localhost:11434`), so nothing else to start. Everything runs
   locally — no API key, no account, no per-request cost. Without it, the AI
   command bar tells you it's not connected and everything else works as
   normal. Want a different model? Set `VIBEPIC_OLLAMA_MODEL` before starting
   the app.
4. **Start the app** from the activated virtual environment:

   macOS / Linux:
   ```bash
   python run.py
   ```

   Windows PowerShell / Command Prompt:
   ```powershell
   python run.py
   ```
5. It opens automatically at **http://127.0.0.1:8756** in your browser. Leave
   the terminal window running — closing it stops the server.

6. **Shut down gracefully** when you're done:

   macOS / Linux / Windows:
   ```text
   Press Ctrl+C in the terminal running the app.
   ```

7. **Deactivate the virtual environment**:

   macOS / Linux:
   ```bash
   deactivate
   ```

   Windows PowerShell / Command Prompt:
   ```powershell
   deactivate
   ```

Always activate `.venv` before installing dependencies or starting the app.
Installing into the wrong interpreter (for example, global Python instead of
your venv) is the most common cause of "it says a package is missing" after
setup.

## What's here
- **Library tab** — pick a root folder, browse a recursive thumbnail grid
  (RAW files only — see `backend/engine/library.py`), with a folder tree and
  a list of recently-used folders for quick switching. Click a photo to open
  it in Develop. **Export All** renders every photo in the folder (with its
  saved edits) into a mirrored folder structure at a destination you choose.
- **Develop tab** — sliders (Exposure, Contrast, Shadows, Highlights, Temp,
  Tint, Saturation, Sharpen), each editable by drag or typing an exact value,
  non-destructive and live-previewing. Zoom/pan on the preview (buttons, or
  scroll wheel) is a pure client-side transform, so it stays instant
  regardless of decode time. **Photo Info** shows all EXIF metadata for the
  current photo and lets you edit Description/Artist/Copyright (JPEG/TIFF/PNG
  only — RAW is view-only there). **Export Photo** renders full resolution to
  a path you choose.
- **AI command bar** (bottom of Develop) — describe an edit in plain English
  ("make the yellow pop", "brighter and a bit warmer") and a local Ollama
  model maps it to real op calls (`backend/engine/ai_command.py`) — runs
  entirely on your machine, no external API or account. Proposes a preview
  first — Apply commits it, Discard throws it away, nothing touches the photo
  until you confirm. Requires Ollama running locally (see Run it, above).
  Object-aware commands like "make the window glass green" aren't supported
  yet — that needs a segmentation model this app doesn't have.
- **Applied edits history** — AI-command-derived edits, shown separately from
  slider adjustments, each removable individually.
- **Composition grid** — press **g** to toggle a rule-of-thirds grid over
  whichever photo preview you're looking at (Develop's canvas or the Tether
  tab's live preview) — press again to hide it. `frontend/tabs/grid.js` is
  built to take more grid types later without touching the toggle itself.
- **Tether tab** — Lightroom-style live tethered capture for supported Canon
  DSLRs (tested with the Canon 1500D), via
  [digiCamControl](https://digicamcontrol.com/) — see "Tethered Shooting"
  below. Shows the connected camera's live ISO/Aperture/Shutter Speed/White
  Balance/Exposure Comp/Image Quality (RAW vs JPEG) as a strip of dropdowns,
  a shutter-release button, and a large preview — zoomable/pannable exactly
  like Develop's canvas (scroll to zoom, click the zoom % to reset, drag to
  pan) — of whichever capture you're looking at. Clicking a shot in the
  captures strip below just swaps the big preview; it never navigates away
  on its own — hit the explicit **Edit in Develop** button when you actually
  want to edit one.

Edits are non-destructive and persisted automatically (no save button, except
for Photo Info metadata edits): a single photo opened via Browse Photo gets a
`.editstack.json` sidecar next to it; photos opened via the Library tab share
one combined per-library catalog file instead (see `backend/engine/catalog.py`).
Either way, the original source file — RAW especially — is never modified.
Where that catalog and app state live is itself relocatable via **Change
Metadata Location…** in the Develop toolbar.

## Tethered Shooting (Canon, via digiCamControl)

vibePic doesn't talk to camera hardware/SDKs directly — Canon tethering has
no clean pip-installable path on Windows (gphoto2 needs a driver swap that
fights Canon's own driver; Canon's official EDSDK requires registering for
Canon's Developer Program yourself). Instead, vibePic drives
[digiCamControl](https://digicamcontrol.com/) (free, open source, uses
Canon's EDSDK internally) over its built-in remote-control web API:

1. Install digiCamControl and connect your Canon 1500D (or other supported
   Canon EOS body) over USB. **Open the digiCamControl GUI and leave it
   running** — its command-line tool can't run at the same time (it
   requires exclusive access to the camera), so the GUI has to be the one
   holding the connection.
2. In digiCamControl, go to **Settings → Webserver** and enable it (default
   port `5513`). This is what lets vibePic talk to it.
3. In vibePic's **Tether** tab, the connection banner should show
   "Connected: `<camera serial>`" within a couple of seconds. If it doesn't,
   double check step 2, or that nothing else is running on port 5513
   (`VIBEPIC_TETHER_HOST` overrides the URL vibePic looks for it at).
4. **Choose Destination Folder** — where captures get saved. This works
   even before a camera is connected.
5. Adjust ISO/Aperture/Shutter Speed/White Balance/Exposure Comp/Image
   Quality from the strip of dropdowns (only properties your camera actually
   reports get one — **Image Quality is what controls RAW vs JPEG**), then
   hit the round **Capture** button — or the camera's own shutter button,
   either works. The shot downloads straight to the destination folder and
   shows up large in the preview. If your camera is set to shoot RAW+JPEG
   together, vibePic automatically tracks the RAW (`.cr2`, etc.) file, not
   the JPEG side-file — click **Edit in Develop** above the preview to open
   it. Older shots stay in the captures strip below; clicking one just
   brings it back into the big preview (never navigates away on its own).

## Project structure
```
backend/engine/    - decode, ops, non-destructive edit stack, library scanning,
                      combined edit catalog, EXIF metadata, AI command parsing,
                      digiCamControl tethering client
backend/api/        - session state + the stdlib HTTP server/API
frontend/           - single-page GUI (vanilla HTML/CSS/JS, no build step)
tests/              - test_pipeline.py (engine), test_server.py (API),
                      test_ai_command.py (AI command parsing, no network calls),
                      test_tether.py (digiCamControl client, no network calls)
run.py              - entry point
requirements.txt    - pip dependencies (numpy, opencv-python-headless, rawpy,
                      exifread, Pillow) - AI command parsing and tethering
                      both talk out over stdlib urllib, no extra dependency needed
```

## Next up
Object-aware recoloring ("make the window glass green") — needs a
segmentation step this app doesn't have yet, to produce the mask
`recolor_masked` (see `backend/engine/ops.py`) expects.

## License

vibePic is licensed under the GNU General Public License v3.0 — see
[LICENSE](LICENSE) for the full text.

Copyright (C) 2026 Suman Ghosh

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the
Free Software Foundation, version 3 of the License.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
Public License for more details.
