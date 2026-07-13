# vibepic — RAW/photo editor

## Run it

No compilation or build step of any kind — the backend is pure Python stdlib
(`http.server`), and the frontend is a single static HTML file (vanilla
JS/CSS, no npm/webpack/bundler). You only need Python and the packages in
`requirements.txt`.

1. **Install dependencies** (one time, or whenever `requirements.txt` changes):
   ```powershell
   py -m pip install -r requirements.txt
   ```
2. **Start the app**:
   ```powershell
   py run.py
   ```
3. It opens automatically at **http://127.0.0.1:8756** in your browser. Leave
   the terminal window running — closing it stops the server.

If you're using a virtual environment, activate it first and use that
environment's `python`/`pip` instead of `py` for both steps above — installing
into the wrong interpreter (e.g. the global Python instead of your venv) is
the most common cause of "it says a package is missing" after this setup.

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
- **AI command bar** (bottom of Develop) — UI is wired up and ready, but the
  backend is a stub for now (`backend/api/server.py`, the `/api/ai_command`
  handler) — parsing natural-language commands into real edits is future work.
- **Applied edits history** — AI-command-derived edits, shown separately from
  slider adjustments, each removable individually.

Edits are non-destructive and persisted automatically (no save button, except
for Photo Info metadata edits): a single photo opened via Browse Photo gets a
`.editstack.json` sidecar next to it; photos opened via the Library tab share
one combined per-library catalog file instead (see `backend/engine/catalog.py`).
Either way, the original source file — RAW especially — is never modified.
Where that catalog and app state live is itself relocatable via **Change
Metadata Location…** in the Develop toolbar.

## Project structure
```
backend/engine/    - decode, ops, non-destructive edit stack, library scanning,
                      combined edit catalog, EXIF metadata
backend/api/        - session state + the stdlib HTTP server/API
frontend/           - single-page GUI (vanilla HTML/CSS/JS, no build step)
tests/              - test_pipeline.py (engine), test_server.py (API)
run.py              - entry point
requirements.txt    - pip dependencies (numpy, opencv-python-headless, rawpy,
                      exifread, Pillow)
```

## Next up
Claude API integration: parse "make yellow pop" / "make window glass green"
into real op calls, replacing the `/api/ai_command` stub, with a
preview-before-apply confirmation step.
