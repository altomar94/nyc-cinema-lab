# nyc-cinema-lab

A personal guide to upcoming NYC repertory and art-house screenings, ranked by
a hybrid taste engine built from a Letterboxd ratings export + TMDB metadata.
Live at **nycfilmscreenings.com** (GitHub Pages).

## How it works

1. **`build_taste_profile.py`** (run manually or via Actions when `ratings.csv`
   changes) processes **every** rated film, normalizes ratings around your
   personal mean and spread (z-score) with gentle recency decay, enriches each
   film via TMDB (crew, genres, keywords, language, decade, and TMDB
   collaborative-filtering recommendations), and writes **`taste_profile.json`**.
2. **`update_screenings.py`** (runs every Friday morning via GitHub Actions,
   anchored to `America/New_York` time) scrapes Google showtimes for 11 tracked
   NYC venues via SerpApi, enriches candidates with TMDB, ranks them with a
   **5-signal hybrid recommender + MMR slate re-ranker**, and writes
   **`screenings.json`**:
   - **Item-Item Collaborative Filtering (±18):** Bidirectional TMDB
     recommendation-graph matching against your rated films, weighted by
     recency-adjusted z-score and rank decay (`1 / log2(rank + 2)`).
   - **Empirical-Bayes Crew & Auteur Affinity (±16):** Shrinkage-regularized
     affinities across directors, cinematographers, writers, composers, and
     lead cast — preventing high-volume mediocre ratings from outranking rare
     5-star favorites.
   - **Ridge Content Classifier + Top-k Multi-Modal k-NN (±16):** Fits a
     `Ridge` linear model over structured tags (`genre`, `keyword`, `language`,
     `decade`, `country`) and clean plot text (`tagline + overview`), blended
     with top-5 nearest-neighbor cosine similarity so distinct taste clusters
     don't smear into one centroid.
   - **Bayesian Quality Prior (±4):** Shrunk TMDB rating (`m = 250`) to break
     ties cleanly toward acclaimed cinema without overriding personal taste.
   - **Theatrical Presentation Context (+4 max):** Modest boost for special
     formats (`70mm`, `35mm Print`, `IMAX`, `Dolby Cinema`).
   - **MMR Slate Diversity Re-Ranking:** Re-ranks the Top 10 unwatched picks
     with Maximal Marginal Relevance (`lambda = 0.82`) so a single director or
     narrow subgenre doesn't crowd the weekend slate.
   - **Explainability:** Generates a one-line `why` rationale per film (matched
     auteur, similar loved films, or format/taste fit).
3. **`index.html`** is a zero-dependency static page that fetches
   `screenings.json` and renders a `#1` hero spotlight, `#2–#10` picks,
   day-grouped showtimes, clickable theater ticket links, celluloid/IMAX format
   badges, interactive day/venue/35mm/watched filters, and client-side SVG
   fallback posters.

## Setup

```bash
pip install -r requirements.txt
```

You need two API keys:

| Key | Where | Used for |
|-----|-------|----------|
| `TMDB_API_KEY` | [themoviedb.org](https://www.themoviedb.org/settings/api) — v4 read access token (recommended) or v3 API key | film metadata, posters, crew, CF neighbors |
| `SERPAPI_API_KEY` | [serpapi.com](https://serpapi.com/) | Google showtimes per venue |

Export your Letterboxd ratings (Settings → Export) and save as `ratings.csv`
in the repo root.

```bash
# rebuild taste profile whenever ratings.csv changes
TMDB_API_KEY=... python build_taste_profile.py

# refresh this week's screenings
TMDB_API_KEY=... SERPAPI_API_KEY=... python update_screenings.py
```

For automated runs, add `TMDB_API_KEY` and `SERPAPI_API_KEY` as
[GitHub Actions secrets](https://docs.github.com/en/actions/security-guides/encrypted-secrets).
After upgrading to v2, trigger **Actions → Build Taste Profile → Run workflow**
once to upgrade `taste_profile.json` and unlock collaborative filtering and
Ridge taste modeling.

## Debugging showtime parsing

Google's showtime markup changes shape often. To capture a raw response:

1. Go to **Actions → Repertory Auto-Update → Run workflow** and tick **debug**.
2. Download the `serpapi-debug` artifact for raw JSON per query.
3. Adjust `extract_times` / `iter_movie_blocks` in `update_screenings.py`, then
   re-run.

## Project layout

| File | Purpose |
|------|---------|
| `index.html` | static site with filters, hero card, format badges, ticket links |
| `screenings.json` | generated weekly screening data (do not hand-edit) |
| `update_screenings.py` | SerpApi → TMDB → hybrid ranker + MMR → `screenings.json` |
| `build_taste_profile.py` | `ratings.csv` → calibrated v2 `taste_profile.json` |
| `tmdb_client.py` | shared TMDB client + title/feature text utilities |
| `ratings.csv` | Letterboxd export (`Date`, `Name`, `Year`, `Rating`) |
| `taste_profile.json` | generated taste model |
| `.github/workflows/` | Friday auto-update + on-demand profile rebuild |
