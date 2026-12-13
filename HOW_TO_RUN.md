# How to run the website (Windows)

You need **Python 3.11** (python.org, tick "Add Python to PATH"). Python 3.13 will NOT work (MediaPipe has no build for it).

## Easiest: double-click `run_app.bat`
The first run creates `.venv` and installs everything (a few minutes). Then it starts the server.
Open **http://127.0.0.1:8000** in Chrome or Edge. Stop with **Ctrl+C**.

## By hand (PowerShell, in this folder, the one with README.md)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000. If PowerShell blocks Activate.ps1, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Mac/Linux: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && uvicorn app.main:app --reload`

## Check it
```powershell
pytest app/tests -q          # Kainat's tests: 28 passed
```
(`pytest` on everything also runs Sumaira's context tests, which are still her to-do list and fail for now.)

## What you should see
- The camera with a skeleton on your hands and arms (or "No camera found" if no webcam).
- Every 1.5 s a new fake sign arrives (the real model is plugged in later). Watch "drink" at 52%: amber, "Not sure. Did you mean...?"
- Undo, Clear (press twice), Finish (moves the sentence to History), Speak, Copy, Stop/Start camera.
- Stop the server: the page says "Connection lost. Reconnecting..." and recovers by itself when you start it again.
