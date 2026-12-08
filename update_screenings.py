"""Weekly NYC repertory screening updater & hybrid recommendation engine.

Fetches showtimes for tracked NYC art-house venues via SerpApi, enriches each
film with TMDB metadata, ranks candidates with a 5-signal hybrid recommender +
MMR diversity slate re-ranker, and writes screenings.json for index.html.

Required env: SERPAPI_API_KEY
Optional env: TMDB_API_KEY (enrichment + full hybrid scoring degrade gracefully)
              SERPAPI_DEBUG=1 (dumps raw SerpApi responses to debug_serpapi.json)
"""
import datetime
import json
import math
import os
import re
import sys
from collections import defaultdict
from zoneinfo import ZoneInfo

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity

from tmdb_client import TMDBClient, build_feature_text, clean_film_title, normalize_name

# ---------------------------------------------------------------------------
# 1. Configuration & constants
# ---------------------------------------------------------------------------
NYC_TZ = ZoneInfo("America/New_York")
PROFILE_JSON = "taste_profile.json"
OUTPUT_JSON = "screenings.json"

THEATER_MAP = {
    "amc lincoln square": (
        "AMC Lincoln Square 13", "Upper West Side",
        "https://www.amctheatres.com/movie-theatres/new-york-city/amc-lincoln-square-13",
    ),
    "lincoln square 13": (
        "AMC Lincoln Square 13", "Upper West Side",
        "https://www.amctheatres.com/movie-theatres/new-york-city/amc-lincoln-square-13",
    ),
    "lincoln square": (
        "AMC Lincoln Square 13", "Upper West Side",
        "https://www.amctheatres.com/movie-theatres/new-york-city/amc-lincoln-square-13",
    ),
    "film forum": (
        "Film Forum", "Greenwich Village",
        "https://filmforum.org/now_playing",
    ),
    "ifc center": ("IFC Center", "West Village", "https://www.ifccenter.com/"),
    "metrograph": ("Metrograph", "Lower East Side", "https://metrograph.com/nyc/"),
    "paris theater": (
        "The Paris Theater", "Midtown",
        "https://www.paristheaternyc.com/",
    ),
    "the paris": (
        "The Paris Theater", "Midtown",
        "https://www.paristheaternyc.com/",
    ),
    "roxy cinema": (
        "The Roxy Cinema", "Tribeca",
        "https://www.roxycinematribeca.com/",
    ),
    "film at lincoln center": (
        "Film at Lincoln Center", "Upper West Side",
        "https://www.filmlinc.org/now-playing/",
    ),
    "walter reade": (
        "Film at Lincoln Center", "Upper West Side",
        "https://www.filmlinc.org/now-playing/",
    ),
    "bam rose": ("BAM Rose Cinemas", "Brooklyn", "https://www.bam.org/film"),
    "bam": ("BAM Rose Cinemas", "Brooklyn", "https://www.bam.org/film"),
    "nitehawk": ("Nitehawk Cinema", "Brooklyn", "https://nitehawkcinema.com/"),
    "angelika": (
        "Angelika Film Center", "SoHo",
        "https://www.angelikafilmcenter.com/nyc",
    ),
    "cinema village": (
        "Cinema Village", "Greenwich Village",
        "https://www.cinemavillage.com/",
    ),
}

SEARCH_QUERIES = [
    "AMC Lincoln Square 13 showtimes",
    "IFC Center NYC showtimes",
    "Film Forum NYC showtimes",
    "Metrograph NYC showtimes",
    "Film at Lincoln Center showtimes",
    "The Paris Theater NYC showtimes",
    "Roxy Cinema Tribeca showtimes",
    "Angelika Film Center NYC showtimes",
    "Nitehawk Cinema Brooklyn showtimes",
    "BAM Rose Cinemas showtimes",
    "Cinema Village NYC showtimes",
]

LANGUAGE_NAMES = {
    "ko": "Korean", "ja": "Japanese", "zh": "Chinese", "cn": "Cantonese",
    "fr": "French", "it": "Italian", "de": "German", "es": "Spanish",
    "ru": "Russian", "sv": "Swedish", "da": "Danish", "no": "Norwegian",
    "pl": "Polish", "fa": "Iranian", "pt": "Portuguese", "hi": "Hindi",
    "th": "Thai", "el": "Greek", "tr": "Turkish", "cs": "Czech",
}

FORMAT_BONUS = {
    "70mm": 4.0,
    "35mm Print": 3.0,
    "IMAX": 2.0,
    "Dolby Cinema": 1.5,
}

TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)\b")
SKIP_TITLES = {"tickets", "directions", "website", "showtimes"}
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


# ---------------------------------------------------------------------------
# 2. Calendar & showtime parsing
# ---------------------------------------------------------------------------
def get_target_weekend(reference_date=None):
    """Return (today, weekend_dates_set, weekend_label) anchored to NYC time."""
    today = reference_date or datetime.datetime.now(NYC_TZ).date()
    days_until_friday = (4 - today.weekday()) % 7  # 0 on Friday
    friday = today + datetime.timedelta(days=days_until_friday)
    saturday = friday + datetime.timedelta(days=1)
    sunday = friday + datetime.timedelta(days=2)
    label = f"{friday.strftime('%B')} {friday.day} \u2013 {sunday.strftime('%B')} {sunday.day}"
    return today, {friday, saturday, sunday}, label


def resolve_day(day_label, today):
    """Map a SerpApi day label ('Today', 'Tomorrow', 'Fri', ...) to a date."""
    if not day_label:
        return None
    key = day_label.strip().lower()
    if key == "today":
        return today
    if key == "tomorrow":
        return today + datetime.timedelta(days=1)
    if key[:3] in WEEKDAYS:
        delta = (WEEKDAYS[key[:3]] - today.weekday()) % 7
        return today + datetime.timedelta(days=delta)
    return None


def _as_list(value):
    return value if isinstance(value, list) else []


def _parse_time_minutes(time_str):
    """Convert '7:30pm' -> minutes since midnight for chronological sorting."""
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*(am|pm)\s*$", time_str, re.I)
    if not m:
        return 24 * 60
    hour, minute, meridiem = int(m.group(1)), int(m.group(2)), m.group(3).lower()
    if meridiem == "am":
        hour = 0 if hour == 12 else hour
    else:
        hour = 12 if hour == 12 else hour + 12
    return hour * 60 + minute


def iter_movie_blocks(data):
    """Yield (raw_theater_name, day_label, movie_dict) from a SerpApi payload."""
    blocks = []
    if isinstance(data.get("showtimes"), list):
        blocks = data["showtimes"]
    elif isinstance(data.get("knowledge_graph"), dict):
        kg = data["knowledge_graph"]
        blocks = kg.get("movies_results") or kg.get("theaters") or []
    if not blocks:
        blocks = data.get("movies_results") or data.get("local_results") or []

    for block in blocks:
        if not isinstance(block, dict):
            continue
        theater_raw = (
            block.get("theater_name") or block.get("name")
            or block.get("title", "")
        )
        day = block.get("day")
        movies = _as_list(block.get("movies"))
        if not movies and any(
            k in block for k in ("showtimes", "times", "showtime", "showing")
        ):
            movies = [block]
        for movie in movies:
            if isinstance(movie, dict):
                yield theater_raw, day, movie


def _format_rank(format_type):
    """Return (label, rank) for a SerpApi showing type string."""
    fl = (format_type or "").lower()
    if "70mm" in fl:
        return "70mm", 5
    if "imax" in fl:
        return "IMAX", 4
    if "35mm" in fl:
        return "35mm Print", 3
    if "dolby" in fl:
        return "Dolby Cinema", 2
    if fl.strip() and "standard" not in fl:
        return format_type.strip(), 1
    return "Standard DCP", 1


def extract_times(movie):
    """Return ([(day_label_or_None, time_string), ...], best_format_label)."""
    raw = (
        movie.get("showing") or movie.get("showtimes")
        or movie.get("times") or movie.get("showtime")
    )
    pairs = []
    if isinstance(raw, dict):
        if any(isinstance(v, list) for v in raw.values()):
            for day, lst in raw.items():
                for item in _as_list(lst):
                    pairs.append((str(day), item))
        else:
            pairs.append((None, raw))
    else:
        for item in _as_list(raw):
            pairs.append((None, item))

    times = []
    best_fmt, best_rank = "Standard DCP", 0
    for day, item in pairs:
        if isinstance(item, str):
            chunks, ftype, item_day = [item], "", None
        elif isinstance(item, dict):
            t = item.get("time") or item.get("showtime") or ""
            chunks = t if isinstance(t, list) else [t]
            ftype = item.get("type") or ""
            item_day = item.get("day")
        else:
            continue
        fmt_label, rank = _format_rank(ftype)
        if rank > best_rank:
            best_fmt, best_rank = fmt_label, rank
        for chunk in chunks:
            if not isinstance(chunk, str):
                continue
            m = TIME_RE.search(chunk)
            if m:
                times.append((day or item_day, m.group(0)))
    return times, best_fmt


def match_theater(raw_name, query):
    haystacks = [(raw_name or "").lower(), (query or "").lower()]
    for key, venue in THEATER_MAP.items():
        if any(key in h for h in haystacks):
            return venue
    return None


def format_weekend_showtimes(dated_pairs, max_per_day=6):
    """Sort and cap showtimes per day so Sunday times are never truncated."""
    by_day = defaultdict(list)
    for d, tstr in dated_pairs:
        norm_t = re.sub(r"\s+", "", tstr.lower())
        if norm_t not in by_day[d]:
            by_day[d].append(norm_t)

    labels = []
    for d in sorted(by_day.keys()):
        day_times = sorted(by_day[d], key=_parse_time_minutes)[:max_per_day]
        for t in day_times:
            labels.append(f"{d.strftime('%A, %B')} {d.day}: {t}")
    return labels


def fetch_serpapi_showtimes(serpapi_key, today, weekend_dates, debug=False):
    """Fetch and group NYC weekend showtimes per (film, theater)."""
    screenings = defaultdict(lambda: {
        "title": "", "theater": None, "neighborhood": None, "ticket_url": None,
        "summary": "", "format": "Standard DCP", "format_rank": 0,
        "dated_times": [],
    })
    debug_dump = {}
    total_times = 0
    zero_time_movies = 0

    for q in SEARCH_QUERIES:
        print(f"[SerpApi] Querying: '{q}'...")
        params = {
            "engine": "google",
            "q": q,
            "location": "New York, New York, United States",
            "hl": "en",
            "gl": "us",
            "api_key": serpapi_key,
        }
        try:
            resp = requests.get(
                "https://serpapi.com/search.json", params=params, timeout=60
            )
            data = resp.json()
        except Exception as exc:
            print(f"[SerpApi Error] Query '{q}' failed: {exc}")
            continue

        if debug:
            debug_dump[q] = data

        if "error" in data:
            print(f"[SerpApi API Error] '{q}': {data['error']}")
            continue

        n_movies = n_times = 0
        for theater_raw, block_day, movie in iter_movie_blocks(data):
            venue = match_theater(theater_raw, q)
            if not venue:
                continue
            raw_title = movie.get("name") or movie.get("title", "")
            clean_t = clean_film_title(raw_title)
            if len(clean_t) < 2 or clean_t.lower() in SKIP_TITLES:
                continue

            times, fmt = extract_times(movie)
            n_movies += 1
            if not times:
                zero_time_movies += 1

            dated = []
            for day_label, tstr in times:
                d = resolve_day(day_label or block_day, today)
                if d is not None and d in weekend_dates:
                    dated.append((d, tstr))
            n_times += len(dated)
            if not dated:
                continue

            t_name, neigh, t_url = venue
            key = (clean_t.lower(), t_name)
            entry = screenings[key]
            entry["title"] = clean_t
            entry["theater"] = t_name
            entry["neighborhood"] = neigh
            entry["ticket_url"] = t_url
            entry["summary"] = f"Playing at {t_name}."
            _, fmt_rank = _format_rank(fmt)
            if fmt_rank >= entry["format_rank"]:
                entry["format"] = fmt
                entry["format_rank"] = fmt_rank
            entry["dated_times"].extend(dated)

        total_times += n_times
        print(f"  -> {n_movies} movies, {n_times} weekend showtimes parsed")

    if debug:
        with open("debug_serpapi.json", "w", encoding="utf-8") as f:
            json.dump(debug_dump, f, indent=2, ensure_ascii=False)
        print("[Debug] Raw SerpApi responses written to debug_serpapi.json")

    results = []
    for data in screenings.values():
        showtimes = format_weekend_showtimes(data["dated_times"])
        if not showtimes:
            continue
        results.append({
            "title": data["title"],
            "theater": data["theater"],
            "neighborhood": data["neighborhood"],
            "ticket_url": data["ticket_url"],
            "summary": data["summary"],
            "format": data["format"],
            "showtimes": showtimes,
        })

    print(
        f"[SerpApi] {len(results)} screenings, {total_times} showtimes "
        f"total ({zero_time_movies} movies with no parsable times)."
    )
    return results


# ---------------------------------------------------------------------------
# 3. Hybrid 5-Signal Recommender + MMR Slate Re-Ranker
# ---------------------------------------------------------------------------
class HybridRecommender:
    """Netflix-style hybrid ranker combining 5 orthogonal signals + MMR.

    Signals:
      A. Item-Item Collaborative Filtering (TMDB recommendation graph)  [+/-18]
      B. Empirical-Bayes Crew & Auteur Affinity (Dir/DP/Writer/Comp/Cast)[+/-16]
      C. Ridge Content Model + Top-k Multi-Modal k-NN Similarity        [+/-16]
      D. Bayesian Quality Prior (shrunk TMDB vote average)              [+/-4]
      E. Theatrical Presentation Context (70mm / 35mm / IMAX / Dolby)   [+4]

    Followed by Stage-2 Maximal Marginal Relevance (MMR) re-ranking over the
    top unwatched slate to prevent a single director or subgenre from crowding
    the Top 10.
    """

    def __init__(self, profile):
        self.profile = profile or {}
        self.version = int(self.profile.get("version") or 1)
        self.watched_titles = {
            t.lower() for t in self.profile.get("watched_titles") or []
        }
        self.watched_keys = set(self.profile.get("watched_keys") or [])
        self.watched_tmdb_ids = set(self.profile.get("watched_tmdb_ids") or [])

        # Rated film bank (v2 schema)
        self.rated_films = self.profile.get("films") or []
        self.rated_by_id = {
            int(f["tmdb_id"]): f
            for f in self.rated_films
            if f.get("tmdb_id") is not None
        }

        # Reverse collaborative-filtering index:
        # target_tmdb_id -> [(rated_film, rank_index), ...]
        self.cf_inbound = defaultdict(list)
        for rf in self.rated_films:
            for rank_idx, rec_id in enumerate(rf.get("recommended_ids") or []):
                self.cf_inbound[int(rec_id)].append((rf, rank_idx))

        # Crew affinities (support both v2 structured stats and v1 flat dicts)
        crew = self.profile.get("crew_affinities") or {}
        self.role_lookups = {
            "directors": self._extract_lookup(
                crew.get("directors") or self.profile.get("director_affinity") or {}
            ),
            "dps": self._extract_lookup(
                crew.get("dps") or self.profile.get("dp_affinity") or {}
            ),
            "writers": self._extract_lookup(crew.get("writers") or {}),
            "composers": self._extract_lookup(crew.get("composers") or {}),
            "cast": self._extract_lookup(crew.get("cast") or {}),
        }
        self.genre_lookup = self._extract_lookup(
            self.profile.get("genre_affinity") or {}
        )
        self.language_lookup = self._extract_lookup(
            self.profile.get("language_affinity") or {}
        )

    @staticmethod
    def _extract_lookup(raw_dict):
        out = {}
        for name, val in (raw_dict or {}).items():
            key = normalize_name(name)
            if not key:
                continue
            if isinstance(val, dict):
                out[key] = float(val.get("score") or 0.0)
            else:
                out[key] = float(val)
        return out

    def is_watched(self, title, year=None, tmdb_id=None, raw_title=None):
        if tmdb_id is not None and int(tmdb_id) in self.watched_tmdb_ids:
            return True
        norm_t = normalize_name(title)
        if year and f"{norm_t}|{year}" in self.watched_keys:
            return True
        if title.lower() in self.watched_titles:
            return True
        if raw_title and raw_title.lower() in self.watched_titles:
            return True
        return False

    # --- Signal A: Item-Item Collaborative Filtering -------------------------
    def _cf_signal(self, candidate):
        cid = candidate.get("tmdb_id")
        if cid is None or not self.rated_films:
            return 0.0, []

        cid = int(cid)
        evidence = defaultdict(float)  # rated_title -> signed contribution
        rated_meta = {}

        # 1. Inbound: films the user rated recommend this candidate
        for rf, rank_idx in self.cf_inbound.get(cid, ()):
            decay = 1.0 / math.log2(rank_idx + 2.0)
            contrib = float(rf["weight"]) * decay * 1.15
            evidence[rf["title"]] += contrib
            rated_meta[rf["title"]] = rf

        # 2. Outbound: candidate recommends films the user rated
        for rank_idx, rec_id in enumerate(candidate.get("recommended_ids") or []):
            rf = self.rated_by_id.get(int(rec_id))
            if rf:
                decay = 1.0 / math.log2(rank_idx + 2.0)
                contrib = float(rf["weight"]) * decay * 0.85
                evidence[rf["title"]] += contrib
                rated_meta[rf["title"]] = rf

        if not evidence:
            return 0.0, []

        raw_sum = sum(evidence.values())
        score = round(18.0 * math.tanh(raw_sum / 2.2), 2)

        # Positive anchors for "Similar to X & Y" explainability
        pos_anchors = sorted(
            (
                (t, c) for t, c in evidence.items()
                if c > 0.25 and rated_meta[t].get("rating", 0) >= 4.0
            ),
            key=lambda x: -x[1],
        )
        return score, [t for t, _ in pos_anchors[:3]]

    # --- Signal B: Empirical-Bayes Crew & Auteur Affinity --------------------
    def _crew_signal(self, candidate):
        # Role multipliers tuned for v2 z-score affinities; gently scaled for v1.
        scale = 1.0 if self.version >= 2 else 0.45
        role_cfg = [
            ("directors", 7.0 * scale, 12.0, "Directed by"),
            ("dps", 4.5 * scale, 7.0, "Shot by"),
            ("writers", 3.5 * scale, 5.0, "Written by"),
            ("composers", 3.0 * scale, 4.0, "Scored by"),
            ("cast", 2.0 * scale, 3.5, "Starring"),
        ]
        total = 0.0
        highlights = []  # (abs_impact, label)
        for role, mult, cap, verb in role_cfg:
            lookup = self.role_lookups.get(role) or {}
            role_sum = 0.0
            seen = set()
            for person in candidate.get(role) or []:
                key = normalize_name(person)
                if not key or key in seen or key not in lookup:
                    continue
                seen.add(key)
                w = lookup[key]
                impact = w * mult
                role_sum += impact
                if w > 0.25:
                    highlights.append((impact, f"{verb} {person}"))
            total += max(-cap, min(cap, role_sum))

        highlights.sort(key=lambda x: -x[0])
        clamped = round(max(-16.0, min(16.0, total)), 2)
        return clamped, [lbl for _, lbl in highlights[:2]]

    # --- Signal C: Ridge Content Classifier + Multi-Modal Top-k k-NN ---------
    def _content_signals_batch(self, candidates):
        """Return (scores, knn_anchors, candidate_tfidf_matrix)."""
        n = len(candidates)
        if n == 0:
            return [], [[] for _ in range(n)], None

        cand_texts = [c.get("_corpus") or "" for c in candidates]

        # Full v2 path: Ridge regression + top-k nearest neighbors over all rated films
        if self.rated_films:
            train_texts = [rf.get("corpus") or "" for rf in self.rated_films]
            train_weights = np.array(
                [float(rf.get("weight") or 0.0) for rf in self.rated_films],
                dtype=float,
            )
            try:
                vec = TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=6000,
                    sublinear_tf=True,
                )
                X_all = vec.fit_transform(train_texts + cand_texts)
            except ValueError:
                return [0.0] * n, [[] for _ in range(n)], None

            n_train = len(train_texts)
            X_train = X_all[:n_train]
            X_cand = X_all[n_train:]

            # 1) Ridge linear preference model (learns positive + negative features)
            ridge = Ridge(alpha=1.5, random_state=42)
            ridge.fit(X_train, train_weights)
            ridge_preds = ridge.predict(X_cand)

            # 2) Multi-modal Top-k (k=5) cosine k-NN over rated films
            sims = cosine_similarity(X_cand, X_train)
            k = min(5, n_train)
            scores = []
            anchors = []
            for idx in range(n):
                row_sims = sims[idx]
                top_idx = np.argsort(row_sims)[-k:][::-1]
                top_s = row_sims[top_idx]
                denom = float(np.sum(top_s))
                knn_pred = (
                    float(np.dot(top_s, train_weights[top_idx]) / denom)
                    if denom > 1e-6 else 0.0
                )
                blended = 0.60 * float(ridge_preds[idx]) + 0.40 * knn_pred
                scores.append(round(16.0 * math.tanh(blended / 1.15), 2))

                # Extract nearest loved films for explainability
                near_loved = []
                for ti in top_idx:
                    rf = self.rated_films[int(ti)]
                    if row_sims[ti] >= 0.14 and rf.get("rating", 0) >= 4.0:
                        near_loved.append(rf["title"])
                anchors.append(near_loved[:2])

            return scores, anchors, X_cand

        # Legacy v1 fallback: positive vs negative corpus TF-IDF
        pos_docs = self.profile.get("positive_corpus_docs") or []
        neg_docs = self.profile.get("negative_corpus_docs") or []
        if not pos_docs:
            return [0.0] * n, [[] for _ in range(n)], None
        try:
            X_all = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
                max_features=5000,
                sublinear_tf=True,
            ).fit_transform(pos_docs + neg_docs + cand_texts)
        except ValueError:
            return [0.0] * n, [[] for _ in range(n)], None

        n_pos, n_neg = len(pos_docs), len(neg_docs)
        X_pos = X_all[:n_pos]
        X_neg = X_all[n_pos:n_pos + n_neg] if n_neg else None
        X_cand = X_all[n_pos + n_neg:]

        # Use top-5 positive similarity instead of smeared single centroid
        pos_sims = cosine_similarity(X_cand, X_pos)
        k_pos = min(5, n_pos)
        pos_top = np.sort(pos_sims, axis=1)[:, -k_pos:].mean(axis=1)
        if X_neg is not None:
            neg_sims = cosine_similarity(X_cand, X_neg)
            k_neg = min(3, n_neg)
            neg_top = np.sort(neg_sims, axis=1)[:, -k_neg:].mean(axis=1)
        else:
            neg_top = np.zeros(n)

        scores = [
            round(max(-14.0, min(14.0, float(p - q) * 28.0)), 2)
            for p, q in zip(pos_top, neg_top)
        ]
        return scores, [[] for _ in range(n)], X_cand

    # --- Signal D: Bayesian Quality Prior ------------------------------------
    @staticmethod
    def _quality_signal(candidate):
        v = float(candidate.get("vote_count") or 0)
        r = float(candidate.get("vote_average") or 0.0)
        if v <= 0 or r <= 0:
            return 0.0
        m, c_prior = 250.0, 6.8
        bayesian_r = (v / (v + m)) * r + (m / (v + m)) * c_prior
        return round(max(-4.0, min(4.0, (bayesian_r - c_prior) * 2.5)), 2)

    # --- Signal E: Theatrical Presentation Context ---------------------------
    @staticmethod
    def _format_signal(candidate):
        best = 0.0
        best_fmt = None
        for v in candidate.get("venues") or []:
            fmt = v.get("format") or ""
            bonus = FORMAT_BONUS.get(fmt, 0.0)
            if bonus > best:
                best = bonus
                best_fmt = fmt
        return best, best_fmt

    # --- Explainability builder ----------------------------------------------
    def _build_explanation(self, candidate, crew_hits, cf_anchors, knn_anchors,
                           best_fmt):
        parts = []
        if crew_hits:
            parts.append(crew_hits[0])

        similar = list(dict.fromkeys(cf_anchors + knn_anchors))
        # Don't say "Similar to <itself>"
        cand_norm = normalize_name(candidate.get("title", ""))
        similar = [t for t in similar if normalize_name(t) != cand_norm][:2]
        if similar:
            joined = " & ".join(similar)
            parts.append(f"Similar to {joined}")

        if not parts:
            lang = candidate.get("language") or ""
            genres = candidate.get("genres") or []
            lang_name = LANGUAGE_NAMES.get(lang, "")
            if lang_name and genres and self.language_lookup.get(lang, 0) > 0.2:
                parts.append(f"Matches your taste in {lang_name} {genres[0].lower()}")
            elif genres:
                top_g = [g for g in genres if self.genre_lookup.get(normalize_name(g), 0) > 0.15]
                if top_g:
                    parts.append(f"Matches your affinity for {' / '.join(top_g[:2]).lower()}")

        if best_fmt in ("70mm", "35mm Print") and len(parts) < 2:
            parts.append(f"Special {best_fmt} screening")

        if not parts and (candidate.get("vote_average") or 0) >= 7.6 and (candidate.get("vote_count") or 0) >= 300:
            parts.append("Critically acclaimed repertory pick")

        return " \u00b7 ".join(parts[:2]), similar

    # --- Stage 2: MMR Slate Diversity Re-Ranking -----------------------------
    @staticmethod
    def _mmr_rerank(films, X_cand, top_n=10, lam=0.82):
        """Re-rank top unwatched slate via Maximal Marginal Relevance."""
        if len(films) <= 2:
            return films

        raw_scores = np.array([f["_score"] for f in films], dtype=float)
        s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
        norm_scores = (
            (raw_scores - s_min) / (s_max - s_min)
            if s_max > s_min + 1e-6 else np.ones(len(films))
        )

        # Pairwise content similarity matrix
        if X_cand is not None and X_cand.shape[0] == len(films):
            sim_mat = cosine_similarity(X_cand)
        else:
            sim_mat = np.zeros((len(films), len(films)))

        # Pool of candidates to diversify (top 25 unwatched)
        pool_indices = sorted(
            range(len(films)), key=lambda i: -films[i]["_score"]
        )
        selected = []
        remaining = list(pool_indices)

        while remaining and len(selected) < min(top_n, len(films)):
            best_i = None
            best_mmr = -1e9
            for i in remaining[:25]:
                if not selected:
                    mmr = norm_scores[i]
                else:
                    max_sim = 0.0
                    dir_i = normalize_name(films[i].get("director", ""))
                    for j in selected:
                        c_sim = float(sim_mat[i, j])
                        dir_j = normalize_name(films[j].get("director", ""))
                        same_dir = (
                            0.65
                            if dir_i and dir_i != "unknown" and dir_i == dir_j
                            else 0.0
                        )
                        max_sim = max(max_sim, min(1.0, c_sim + same_dir))
                    mmr = lam * norm_scores[i] - (1.0 - lam) * max_sim
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_i = i
            selected.append(best_i)
            remaining.remove(best_i)

        ordered_idx = selected + remaining
        return [films[i] for i in ordered_idx]

    def score_and_rank(self, unique_films):
        """Score all unique films, apply MMR to unwatched top-10, and annotate."""
        if not unique_films:
            return []

        content_scores, knn_anchors, X_cand = self._content_signals_batch(
            unique_films
        )

        for idx, film in enumerate(unique_films):
            cf_s, cf_anchors = self._cf_signal(film)
            crew_s, crew_hits = self._crew_signal(film)
            content_s = content_scores[idx]
            qual_s = self._quality_signal(film)
            fmt_s, best_fmt = self._format_signal(film)

            total = round(50.0 + cf_s + crew_s + content_s + qual_s + fmt_s, 2)
            why, similar = self._build_explanation(
                film, crew_hits, cf_anchors, knn_anchors[idx], best_fmt
            )

            film["_score"] = total
            film["_idx"] = idx
            film["why"] = why
            if similar:
                film["similar_to"] = similar

            if total >= 63.0:
                film["match_tier"] = "Strong Match"
            elif total >= 55.0:
                film["match_tier"] = "Great Fit"
            else:
                film["match_tier"] = "Wildcard"

        unwatched = [f for f in unique_films if not f["seen"]]
        watched = sorted(
            [f for f in unique_films if f["seen"]],
            key=lambda f: -f["_score"],
        )

        if X_cand is not None and unwatched:
            unwatched_indices = [f["_idx"] for f in unwatched]
            X_unwatched = X_cand[unwatched_indices]
        else:
            X_unwatched = None

        ranked_unwatched = self._mmr_rerank(unwatched, X_unwatched, top_n=10)
        ranked = ranked_unwatched + watched

        cleaned = []
        for rank, film in enumerate(ranked, 1):
            cleaned.append({
                "rank": rank,
                "title": film["title"],
                "director": film["director"],
                "year": film["year"],
                "runtime": film.get("runtime"),
                "genres": (film.get("genres") or [])[:3],
                "language": film.get("language") or "",
                "summary": film["summary"],
                "why": film.get("why") or "",
                "match_tier": film.get("match_tier") or "",
                "similar_to": film.get("similar_to") or [],
                "poster": film["poster"],
                "seen": film["seen"],
                "venues": film["venues"],
            })
        return cleaned


# ---------------------------------------------------------------------------
# 4. Enrichment, deduplication & execution
# ---------------------------------------------------------------------------
def enrich_and_dedupe(raw_screenings, tmdb, recommender):
    """Enrich raw SerpApi screenings with TMDB metadata and merge by film."""
    films = {}
    for item in raw_screenings:
        clean_t = clean_film_title(item["title"])
        tmdb_info = tmdb.fetch_movie(clean_t) if tmdb.configured else None

        display_title = tmdb_info["title"] if tmdb_info else clean_t
        director = tmdb_info["director"] if tmdb_info else "Unknown"
        year = (
            tmdb_info["year"]
            if tmdb_info and tmdb_info.get("year") else None
        )
        raw_summary = (
            tmdb_info["overview"]
            if tmdb_info and tmdb_info.get("overview") else item["summary"]
        )
        clean_summary = (raw_summary or "").strip()

        dedupe_key = f"{normalize_name(display_title)}|{year or 'unknown'}"
        venue = {
            "theater": item["theater"],
            "neighborhood": item["neighborhood"],
            "format": item["format"],
            "showtimes": item["showtimes"],
            "ticketUrl": item["ticket_url"],
        }

        if dedupe_key not in films:
            seen = recommender.is_watched(
                display_title,
                year=year,
                tmdb_id=tmdb_info.get("tmdb_id") if tmdb_info else None,
                raw_title=clean_t,
            )
            meta_for_corpus = tmdb_info or {
                "overview": clean_summary, "year": year
            }
            films[dedupe_key] = {
                "tmdb_id": tmdb_info.get("tmdb_id") if tmdb_info else None,
                "title": display_title,
                "director": director,
                "directors": (
                    tmdb_info.get("directors") or [director]
                    if tmdb_info else [director]
                ),
                "dps": tmdb_info.get("dps", []) if tmdb_info else [],
                "writers": tmdb_info.get("writers", []) if tmdb_info else [],
                "composers": tmdb_info.get("composers", []) if tmdb_info else [],
                "cast": tmdb_info.get("cast", []) if tmdb_info else [],
                "year": year or "Classic",
                "runtime": tmdb_info.get("runtime") if tmdb_info else None,
                "genres": tmdb_info.get("genres", []) if tmdb_info else [],
                "language": tmdb_info.get("language", "") if tmdb_info else "",
                "vote_average": (
                    tmdb_info.get("vote_average", 0.0) if tmdb_info else 0.0
                ),
                "vote_count": (
                    tmdb_info.get("vote_count", 0) if tmdb_info else 0
                ),
                "recommended_ids": (
                    tmdb_info.get("recommended_ids", []) if tmdb_info else []
                ),
                "summary": clean_summary,
                "poster": tmdb_info.get("poster") if tmdb_info else None,
                "seen": seen,
                "_corpus": build_feature_text(meta_for_corpus),
                "venues": [venue],
            }
        else:
            film = films[dedupe_key]
            for existing in film["venues"]:
                if existing["theater"] == venue["theater"]:
                    merged = list(dict.fromkeys(
                        existing["showtimes"] + venue["showtimes"]
                    ))
                    existing["showtimes"] = merged
                    if _format_rank(venue["format"])[1] > _format_rank(existing["format"])[1]:
                        existing["format"] = venue["format"]
                    break
            else:
                film["venues"].append(venue)

    return list(films.values())


def load_profile(path=PROFILE_JSON):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    serpapi_key = os.environ.get("SERPAPI_API_KEY", "").strip()
    tmdb_key = os.environ.get("TMDB_API_KEY", "").strip()
    debug_serpapi = os.environ.get("SERPAPI_DEBUG", "").lower() in (
        "1", "true", "yes"
    )

    if not serpapi_key:
        print(
            "[Error] SERPAPI_API_KEY environment variable is missing. "
            "Check your workflow secrets."
        )
        sys.exit(1)

    today, weekend_dates, weekend_label = get_target_weekend()
    print(f"[Calendar] Targeting NYC weekend: {weekend_label}")

    profile = load_profile(PROFILE_JSON)
    if profile and int(profile.get("version") or 1) < 2:
        print(
            "[Notice] taste_profile.json is v1; running in compatibility mode. "
            "Re-run build_taste_profile.py to unlock collaborative filtering "
            "and Ridge taste modeling."
        )

    tmdb = TMDBClient(tmdb_key)
    if not tmdb.configured:
        print(
            "[Warning] TMDB_API_KEY not set: enrichment and scoring will be "
            "limited to SerpApi data."
        )

    raw_screenings = fetch_serpapi_showtimes(
        serpapi_key, today, weekend_dates, debug=debug_serpapi
    )
    if not raw_screenings:
        print(
            "[Engine Notice] 0 screenings retrieved. "
            "Verify API responses in the logs above."
        )
        sys.exit(1)

    recommender = HybridRecommender(profile)
    unique_films = enrich_and_dedupe(raw_screenings, tmdb, recommender)
    ranked = recommender.score_and_rank(unique_films)

    payload = {
        "generated_at": datetime.datetime.now(
            datetime.timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC"),
        "weekend": weekend_label,
        "films": ranked,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[Engine] Wrote {len(ranked)} unique films to {OUTPUT_JSON}.")


if __name__ == "__main__":
    main()
