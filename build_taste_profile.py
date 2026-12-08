"""Build taste_profile.json from a Letterboxd ratings export.

Reads ratings.csv (Date, Name, Year, Rating), normalizes ratings around the
user's personal mean/spread with gentle recency decay, enriches every rated
film with TMDB metadata + collaborative-filtering neighbors, and writes
taste_profile.json consumed by update_screenings.py.

Run manually (or via GitHub Actions) whenever ratings.csv changes:
    TMDB_API_KEY=... python build_taste_profile.py
"""
import csv
import datetime
import json
import math
import os
import statistics
import time
from collections import defaultdict

from tmdb_client import TMDBClient, normalize_name

CSV_PATH = "ratings.csv"
OUTPUT_JSON = "taste_profile.json"
PROFILE_VERSION = 2

# Half-life for recency weighting (in years) and floor so older classics stay
# influential while recent taste shifts get slightly more weight.
RECENCY_HALF_LIFE_YEARS = 3.5
RECENCY_FLOOR = 0.65

# Empirical Bayes shrinkage prior (pseudo-observations at user's neutral mean)
# so 4 mediocre films can't outrank a single 5-star masterpiece, while repeat
# hits earn higher confidence.
BAYES_PRIOR_M = 1.5


def recency_multiplier(date_str, reference_date=None):
    """Return a smooth recency weight in [RECENCY_FLOOR, 1.0]."""
    if not date_str:
        return 0.85
    ref = reference_date or datetime.date.today()
    try:
        watched_date = datetime.date.fromisoformat(date_str.strip()[:10])
    except ValueError:
        return 0.85
    age_days = max(0, (ref - watched_date).days)
    age_years = age_days / 365.25
    decay = math.exp(-math.log(2) * age_years / RECENCY_HALF_LIFE_YEARS)
    return round(RECENCY_FLOOR + (1.0 - RECENCY_FLOOR) * decay, 4)


def compute_bayesian_affinity(weighted_sum, count, prior_m=BAYES_PRIOR_M):
    """Empirical Bayes shrunk affinity score with gentle volume confidence."""
    if count <= 0:
        return 0.0
    shrunk_mean = weighted_sum / (count + prior_m)
    confidence = math.sqrt(min(count, 4))
    return round(shrunk_mean * confidence, 4)


def _compile_role_affinity(stats_dict):
    """Convert raw {name: [weights]} buckets into shrunk affinity scores."""
    compiled = {}
    for name, entries in stats_dict.items():
        if not entries:
            continue
        w_sum = sum(w for w, _ in entries)
        r_avg = sum(r for _, r in entries) / len(entries)
        score = compute_bayesian_affinity(w_sum, len(entries))
        if abs(score) >= 0.05:
            compiled[name] = {
                "score": score,
                "count": len(entries),
                "avg_rating": round(r_avg, 2),
            }
    return compiled


def build_profile():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Could not find {CSV_PATH}.")
        raise SystemExit(1)

    tmdb = TMDBClient(os.environ.get("TMDB_API_KEY", ""))
    if not tmdb.configured:
        print("[Warning] TMDB_API_KEY not set: profile will lack TMDB "
              "metadata, crew affinities, and CF neighbors.")

    print(f"[1/4] Reading {CSV_PATH}...")
    parsed_rows = []
    with open(CSV_PATH, mode="r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            title = (row.get("Name") or "").strip()
            year = (row.get("Year") or "").strip()
            rating_raw = (row.get("Rating") or "").strip()
            date_str = (row.get("Date") or "").strip()
            if not title or not rating_raw:
                continue
            try:
                stars = float(rating_raw)
            except ValueError:
                continue
            parsed_rows.append({
                "title": title,
                "year": int(year) if year.isdigit() else None,
                "rating": stars,
                "date": date_str,
            })

    if not parsed_rows:
        print("Error: no usable ratings found in CSV.")
        raise SystemExit(1)

    all_ratings = [r["rating"] for r in parsed_rows]
    mean_rating = round(statistics.mean(all_ratings), 3)
    std_rating = round(
        statistics.stdev(all_ratings) if len(all_ratings) > 1 else 0.75, 3
    )
    spread = max(std_rating, 0.5)

    print(f"[2/4] Calibrating {len(parsed_rows)} ratings "
          f"(mean={mean_rating:.2f}*, std={std_rating:.2f}) against TMDB...")

    watched_titles = set()
    watched_keys = set()
    watched_tmdb_ids = set()

    role_buckets = {
        "directors": defaultdict(list),
        "dps": defaultdict(list),
        "writers": defaultdict(list),
        "composers": defaultdict(list),
        "cast": defaultdict(list),
    }
    genre_buckets = defaultdict(list)
    language_buckets = defaultdict(list)
    decade_buckets = defaultdict(list)

    films_out = []
    positive_docs = []
    negative_docs = []
    today = datetime.date.today()

    for idx, row in enumerate(parsed_rows, 1):
        title = row["title"]
        year = row["year"]
        stars = row["rating"]

        norm_t = normalize_name(title)
        watched_titles.add(title.lower())
        if year:
            watched_keys.add(f"{norm_t}|{year}")

        # User-centered z-score preference with gentle recency weighting.
        z_pref = max(-2.5, min(2.5, (stars - mean_rating) / spread))
        rec_w = recency_multiplier(row["date"], reference_date=today)
        weight = round(z_pref * rec_w, 4)

        meta = tmdb.fetch_movie(title, year) if tmdb.configured else None
        if meta:
            watched_tmdb_ids.add(meta["tmdb_id"])
            if meta.get("year"):
                watched_keys.add(
                    f"{normalize_name(meta['title'])}|{meta['year']}"
                )
            watched_titles.add(meta["title"].lower())

            for role in ("directors", "dps", "writers", "composers", "cast"):
                for person in meta.get(role) or []:
                    key = normalize_name(person)
                    if key:
                        role_buckets[role][key].append((weight, stars))

            for g in meta.get("genres") or []:
                genre_buckets[g].append((weight, stars))
            if meta.get("language"):
                language_buckets[meta["language"]].append((weight, stars))
            if isinstance(meta.get("year"), int) and meta["year"] >= 1900:
                decade = f"{(meta['year'] // 10) * 10}s"
                decade_buckets[decade].append((weight, stars))

            corpus = meta.get("corpus") or ""
            if corpus:
                if weight >= 0.35:
                    positive_docs.append(corpus)
                elif weight <= -0.35:
                    negative_docs.append(corpus)

            films_out.append({
                "tmdb_id": meta["tmdb_id"],
                "title": meta["title"],
                "year": meta["year"],
                "rating": stars,
                "weight": weight,
                "directors": meta.get("directors") or [],
                "genres": meta.get("genres") or [],
                "language": meta.get("language") or "",
                "corpus": corpus,
                "recommended_ids": meta.get("recommended_ids") or [],
            })
            time.sleep(0.05)  # polite TMDB rate-limit buffer

        if idx % 25 == 0 or idx == len(parsed_rows):
            print(f"  Processed {idx}/{len(parsed_rows)} films...")

    print("[3/4] Compiling Empirical Bayes affinities...")
    director_stats = _compile_role_affinity(role_buckets["directors"])
    dp_stats = _compile_role_affinity(role_buckets["dps"])
    writer_stats = _compile_role_affinity(role_buckets["writers"])
    composer_stats = _compile_role_affinity(role_buckets["composers"])
    cast_stats = _compile_role_affinity(role_buckets["cast"])

    profile_data = {
        "version": PROFILE_VERSION,
        "total_films": len(all_ratings),
        "mean_rating": round(mean_rating, 2),
        "std_rating": round(std_rating, 2),
        "watched_titles": sorted(watched_titles),
        "watched_keys": sorted(watched_keys),
        "watched_tmdb_ids": sorted(watched_tmdb_ids),
        # Flat maps kept for simple inspection / backward compatibility.
        "director_affinity": {k: v["score"] for k, v in director_stats.items()},
        "dp_affinity": {k: v["score"] for k, v in dp_stats.items()},
        "crew_affinities": {
            "directors": director_stats,
            "dps": dp_stats,
            "writers": writer_stats,
            "composers": composer_stats,
            "cast": cast_stats,
        },
        "genre_affinity": _compile_role_affinity(genre_buckets),
        "language_affinity": _compile_role_affinity(language_buckets),
        "decade_affinity": _compile_role_affinity(decade_buckets),
        "films": films_out,
        "positive_corpus_docs": positive_docs,
        "negative_corpus_docs": negative_docs,
    }

    print(f"[4/4] Writing compiled profile to {OUTPUT_JSON}...")
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(profile_data, f, indent=2, ensure_ascii=False)

    print(
        f"Done! {OUTPUT_JSON} v{PROFILE_VERSION} generated "
        f"({len(all_ratings)} ratings, {len(films_out)} TMDB-matched, "
        f"{mean_rating:.2f}* avg)."
    )


if __name__ == "__main__":
    build_profile()
