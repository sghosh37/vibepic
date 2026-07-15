# vibepic — RAW/photo editor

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
2. **(Optional) Enable the AI command bar** — install [Ollama](https://ollama.com)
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
3. **Start the app** from the activated virtual environment:

   macOS / Linux:
   ```bash
   python run.py
   ```

   Windows PowerShell / Command Prompt:
   ```powershell
   python run.py
   ```
4. It opens automatically at **http://127.0.0.1:8756** in your browser. Leave
   the terminal window running — closing it stops the server.

5. **Shut down gracefully** when you're done:

   macOS / Linux / Windows:
   ```text
   Press Ctrl+C in the terminal running the app.
   ```

6. **Deactivate the virtual environment**:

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
                      combined edit catalog, EXIF metadata, AI command parsing
backend/api/        - session state + the stdlib HTTP server/API
frontend/           - single-page GUI (vanilla HTML/CSS/JS, no build step)
tests/              - test_pipeline.py (engine), test_server.py (API),
                      test_ai_command.py (AI command parsing, no network calls)
run.py              - entry point
requirements.txt    - pip dependencies (numpy, opencv-python-headless, rawpy,
                      exifread, Pillow) - AI command parsing talks to Ollama
                      over stdlib urllib, no extra dependency needed
```

## Next up
Object-aware recoloring ("make the window glass green") — needs a
segmentation step this app doesn't have yet, to produce the mask
`recolor_masked` (see `backend/engine/ops.py`) expects.
