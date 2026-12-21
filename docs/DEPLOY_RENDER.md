# Put the translator online for free (Render)

How it works online: the visitor's browser opens the camera and runs MediaPipe
(hand + arm skeleton). Only the 144 landmark numbers per frame go to the server.
The server runs the sign model, builds the sentence and (if a key is set) asks
Gemini to polish it. The free Render server is small (0.1 CPU, 512 MB), which is
enough for this, but it **sleeps after 15 minutes without visitors**; the first
visit after that takes about 1 minute to wake up. Open the page a few minutes
before a demo.

## 1. Put the code on GitHub (once)
Render deploys from a GitHub repository. The model and calibration files sit in
`outputs/`, which `.gitignore` skips, so add them on purpose:

```bash
git checkout -b deploy-render
git add -A
git add -f outputs/combined_wrist_relative_experiment/candidate_model.joblib \
           outputs/combined_wrist_relative_experiment/metadata.json \
           outputs/combined_wrist_relative_experiment/calibration.json
git commit -m "Browser camera + Render deployment"
git push -u origin deploy-render
```
(Never add `.env`; it holds your secret key.)

## 2. Create the web service
1. Go to https://render.com and sign up with GitHub (free plan).
2. **New** → **Web Service** → choose the `sign-language-translator` repository.
   If you don't see it, click "Configure account" and give Render access to it.
3. Fill in:
   - **Branch:** `deploy-render`
   - **Language / Runtime:** Python 3
   - **Build Command:** `pip install -r requirements-server.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** Free
4. Under **Environment Variables** add:
   - `LLM_API_KEY` = your Gemini key (optional; without it the rule-based sentences are used)
5. Under **Advanced**, set **Health Check Path** to `/health`.
6. Click **Create Web Service**. The first build takes a few minutes. When the log
   says "Your service is live", open the `https://...onrender.com` address.

The Python version comes from the `.python-version` file (3.11.9).

## 3. Use it
Allow the camera when the browser asks. Start with your hands down, raise them,
sign once, lower them out of the picture. Keep your hands down for 5 seconds to
finish the sentence.

## Run it on the laptop (same code)
```bash
python -m uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000. The browser needs internet the first time to load
the MediaPipe files.
