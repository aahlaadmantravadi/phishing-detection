# Phishing Website Detector

Local, single-folder version – no cloud services, no Docker, no command line required.

---

## 1. Quick Start (Windows)

```powershell
# Clone only this folder (or download the ZIP)
git clone https://github.com/<your-username>/<your-repo>.git
cd phishing_website_detector

python -m venv venv          # optional but recommended
venv\Scripts\activate        # .\venv\Scripts\activate for PowerShell
pip install -r requirements.txt

run_gui.bat                  # launches browser at http://localhost:9696
```

The first time you open the page, click **“Train model”** (≈10 s).  After that you can:
• paste any URL and get a legitimacy probability
• inspect example feature sets
• retrain the model whenever you like

---

## 2. Folder Contents

```
phishing_website_detector/
├─ app_gui.py          ← Flask + browser UI (entry-point)
├─ run_gui.bat         ← double-click launcher for Windows
├─ requirements.txt    ← minimal dependency list
├─ data/
│    └─ dataset.arff   ← open-source training data (UCI)
├─ src/
│    ├─ train.py       ← model training script
│    └─ predict.py     ← CLI prediction sample (optional)
└─ models/             ← created automatically after training
```

Everything else from the parent repository (AWS scripts, Dockerfiles, etc.) has been removed.

---

## 3. FAQ

**Port is already in use** → change the port in `app_gui.py` (bottom of the file).

**I’m on Linux / macOS** → run `chmod +x run_gui.sh && ./run_gui.sh` instead of the batch file.

**How accurate is the model?**  ≈90 % on the original dataset.  For higher recall you can retrain with class balancing: open the `/train` endpoint with `balanced=true` (see code comments).

---

## 4. License

MIT – free for educational and non-profit cyber-awareness projects.