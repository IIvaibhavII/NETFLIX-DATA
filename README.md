# Netflix Content Analytics — Streamlit App

A capstone-ready data analytics project: EDA + trend analysis + a predictive
(Random Forest) model + strategic recommendations, built on the public
**Netflix Titles** dataset (8,807 titles, 12 features), styled with a
Netflix-inspired dark theme.

## Project structure
```
netflix-streamlit-app/
├── app.py                     # Streamlit app (5 pages)
├── requirements.txt
└── data/
    └── netflix_titles.csv     # dataset
```

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501

## Get a shareable public link (free, ~5 minutes) — Streamlit Community Cloud
1. Create a free GitHub account if needed, and a new **public** repo
   (e.g. `netflix-content-analytics`).
2. Upload these exact items, **keeping the exact names and folder structure**:
   - `app.py` (not `app (1).py` or similar — GitHub renames on duplicate upload, so
     check the filename in the repo after uploading)
   - `requirements.txt` (not `requirements (1).txt`)
   - a `data` folder containing `netflix_titles.csv`
   Either drag-and-drop via GitHub's web uploader (type `data/netflix_titles.csv`
   as the path while uploading to auto-create the folder), or via git:
   ```bash
   git init
   git add .
   git commit -m "Netflix content analytics app"
   git branch -M main
   git remote add origin https://github.com/<your-username>/netflix-content-analytics.git
   git push -u origin main
   ```
3. Go to **https://share.streamlit.io** → sign in with GitHub → **New app**.
4. Select your repo, branch `main`, main file path `app.py` → **Deploy**.
5. In 1–2 minutes you'll get a public link like:
   `https://<your-username>-netflix-content-analytics.streamlit.app`

## What's in the app
- **Business Problem** — framing: what should content strategy prioritize next?
- **Exploratory Analysis** — content mix, top genres, top countries, ratings, movie runtime distribution
- **Content Trends** — catalog growth over time, top-genre growth curves, release-year patterns, country × genre heatmap
- **Predictive Model** — Random Forest classifier distinguishing Movies from TV Shows, ROC curve, confusion matrix, feature importance
- **Recommendations** — prioritized, data-backed content strategy suggestions

All charts respond to sidebar filters (Content Type, Release Year range, Country).

## Notes for your presentation
- The Random Forest model hits ROC-AUC ≈ 1.0 — call this out explicitly as an
  expected result, not a modeling triumph: it happens because "duration" is
  recorded in *minutes* for movies and *seasons* for TV shows, which perfectly
  separates the two classes by definition. It's a good teaching moment about
  data leakage — mention it and you'll look sharp in front of your professor.
- Talk track: Problem → EDA findings → trend analysis over time → model
  (with the leakage caveat) → recommendations tied back to the findings.
- The app carries a small disclaimer that it's a fan-made analysis, not an
  official Netflix product — keep this in for any public-facing deployment.
