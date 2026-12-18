# Deploying CausalPulse Live (Option 2: Upload & Click "Run Analysis")

Because Option 2 lets users **upload the 9 Kaggle Olist CSVs (or 1 ZIP ~45 MB)** and run the full **M1 → M6** pipeline live (`DuckDB` + `DoWhy` + `EconML` + `scikit-learn`), **Hugging Face Spaces (Free, 16 GB RAM)** is the best host for the full 95,824-order live button. **Streamlit Community Cloud** also works (especially great for the built-in Synthetic demo), though its free tier has less RAM (~1–2.7 GB).

> **Important:** Never commit the 9 raw Olist CSVs (`data/raw/*.csv`, 121 MB) or any `.env` API keys to GitHub. Keep your 9 CSVs zipped on your computer (or Google Drive) and upload them right inside the app sidebar!

---

## Option A — Hugging Face Spaces (Recommended for Live Upload & ML · Free 16 GB RAM)

1. Create a free account at [huggingface.co](https://huggingface.co) and click **New → Space**.
2. Fill in the Space settings:
   - **Space name:** `causalpulse`
   - **License:** `cc-by-nc-4.0` (matches Olist)
   - **SDK:** **Streamlit**
   - **Hardware:** **CPU basic · 2 vCPU · 16 GB · Free**
   - **Visibility:** Public (so anyone with the link can open it)
3. Click **Create Space**, then open the **Files** tab (or clone the Space locally) and push this repository's files to the Space:
   ```bash
   # Option 1: Add your Space as a second git remote inside your cloned CausalPulse repo
   git remote add hf https://huggingface.co/spaces/<your-hf-username>/causalpulse
   git push hf main
   ```
   *(If Hugging Face asks for a password, create a free **Write** Access Token in HF Settings → Access Tokens.)*
4. Edit the Space's `README.md` top YAML header (via the HF web editor **Files → README.md → Edit**) to pin Python 3.12 and `app/main.py`:
   ```yaml
   ---
   title: CausalPulse
   emoji: 📊
   colorFrom: blue
   colorTo: green
   sdk: streamlit
   sdk_version: 1.67.0
   python_version: 3.12
   app_file: app/main.py
   pinned: false
   ---
   ```
   *(Alternatively, remove the duplicate top header only on the HF branch and keep `python_version: 3.12` + `app_file: app/main.py`.)*
5. *(Optional — for live Gemini/OpenAI Executive Briefs)* Go to **Settings → Variables and secrets → New secret** and add `GEMINI_API_KEY` or `OPENAI_API_KEY`.
6. Wait ~2–4 minutes for the first build (`requirements.txt` installs once and is cached). Your live link is:
   `https://huggingface.co/spaces/<your-hf-username>/causalpulse`

---

## Option B — Streamlit Community Cloud (Fastest 2-Minute GitHub Deploy · Free)

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **Continue with GitHub**.
2. Click **Create app → Deploy a public app from GitHub**.
3. Pick:
   - **Repository:** `MysticMak100/talentsprint-capstone-mystic` *(or `lavanyarajesh1820-ctrl/CausalPulse` once synced)*
   - **Branch:** `main`
   - **Main file path:** `app/main.py`
4. Click **Advanced settings** and verify **Python version = `3.12`**.
   - *(Optional)* Paste your API key inside **Secrets** as:
     ```toml
     GEMINI_API_KEY = "your-key-here"
     ```
5. Click **Deploy!** You'll get a live URL like `https://causalpulse.streamlit.app`.

> **Tip for live demos:** If Streamlit Cloud's free RAM is tight on the full 121 MB real Olist upload, test first with **Built-in Synthetic Olist (5,000 orders)** or deploy on **Hugging Face Spaces (16 GB RAM)** for instant, comfortable runs on all **95,824 real orders**!

---

## How to Run the Analysis Once the App Is Live
1. Open your live link.
2. In the left sidebar, pick **Upload Olist ZIP or 9 CSVs** and drag in Kaggle's single `archive.zip` (~45 MB) — or select all 9 CSVs. *(Or pick **Built-in Synthetic Olist (Demo)** for zero-upload testing!)*
3. Wait for the green **`Ready: 9/9 Olist CSVs staged`** badge.
4. Keep **Use cached weather / holidays / FRED** checked for the fastest run (all 27 Brazilian states are already cached!), or uncheck to query the APIs live.
5. Click **▶ Run Full Analysis (M1 → M6)** and explore all 6 interactive tabs!
