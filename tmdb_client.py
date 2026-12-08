"""Shared TMDB client and film-title text utilities.

Used by both build_taste_profile.py (taste profile builder) and
update_screenings.py (weekly screening refresh) so TMDB access and title
normalization live in one place.
"""
import re

import requests

BASE_URL = "https://api.themoviedb.org/3"


def clean_film_title(raw_title):
    """Strip repertory-screening suffixes (35mm, restoration, Q&A, ...) so the
    title can be matched against TMDB and de-duplicated."""
    t = (raw_title or "").strip()
    t = re.sub(r"\(.*?\)|\[.*?\]", "", t)
    t = re.sub(
        r"\b(35mm|70mm|16mm|4k|restoration|restored|dcp|q&a|in person|"
        r"repertory|special screening|preview|staff picks|with live score|"
        r"waverly midnights|imax|rpx|3d)\b",
        "",
        t,
        flags=re.I,
    )
    if " - " in t:
        t = t.split(" - ")[0]
    if " \u2013 " in t:
        t = t.split(" \u2013 ")[0]
    return re.sub(r"\s+", " ", t).strip()


def normalize_name(name):
    """Normalize a person or title string for exact punctuation-free matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(name or "").lower()).strip()


def build_feature_text(meta):
    """Build a structured + semantic text representation for TF-IDF / Ridge.

    Prefixed structured tokens (genre:, kw:, lang:, decade:, country:) let a
    regularized linear model learn precise taste weights without conflating
    unrelated words, while tagline + overview supply semantic plot context.
    """
    tokens = []
    for g in meta.get("genres") or []:
        slug = re.sub(r"[^a-z0-9]+", "_", g.lower()).strip("_")
        if slug:
            tokens.extend([f"genre_{slug}"] * 2)
    for kw in meta.get("keywords") or []:
        slug = re.sub(r"[^a-z0-9]+", "_", kw.lower()).strip("_")
        if slug:
            tokens.extend([f"kw_{slug}"] * 2)
    lang = (meta.get("language") or "").lower().strip()
    if lang:
        tokens.extend([f"lang_{lang}"] * 2)
    for country in meta.get("countries") or []:
        slug = re.sub(r"[^a-z0-9]+", "_", country.lower()).strip("_")
        if slug:
            tokens.append(f"country_{slug}")
    year = meta.get("year")
    if isinstance(year, int) and year >= 1900:
        tokens.extend([f"decade_{(year // 10) * 10}s"] * 2)

    tagline = (meta.get("tagline") or "").strip()
    overview = (meta.get("overview") or "").strip()
    return " ".join(tokens + [tagline, overview]).strip()


class TMDBClient:
    """Thin wrapper around the TMDB v3 API with in-memory result caching.

    Auth: a v4 read-access token (JWT, starts with "eyJ") is sent as a Bearer
    header (TMDB's preferred method); a legacy v3 API key falls back to the
    api_key query parameter.
    """

    def __init__(self, api_key):
        self.api_key = (api_key or "").strip()
        self._cache = {}
        self._session = requests.Session()
        if self.api_key.startswith("eyJ"):
            self._session.headers["Authorization"] = f"Bearer {self.api_key}"
            self._use_param = False
        else:
            self._use_param = True

    @property
    def configured(self):
        return bool(self.api_key)

    def _get(self, path, params=None):
        params = dict(params or {})
        if self._use_param and self.api_key:
            params["api_key"] = self.api_key
        resp = self._session.get(BASE_URL + path, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def _pick_best_search_result(self, results, clean_search, year=None):
        """Prefer exact title + year match over raw TMDB popularity order."""
        target_norm = normalize_name(clean_search)
        target_year = int(year) if year and str(year).isdigit() else None

        def score_hit(m):
            m_title = normalize_name(m.get("title", ""))
            m_orig = normalize_name(m.get("original_title", ""))
            exact = 2.0 if target_norm in (m_title, m_orig) else 0.0
            rel = (m.get("release_date") or "").split("-")[0]
            m_year = int(rel) if rel.isdigit() else None
            year_bonus = 0.0
            if target_year and m_year:
                diff = abs(target_year - m_year)
                if diff == 0:
                    year_bonus = 2.0
                elif diff == 1:
                    year_bonus = 1.0
            votes = min(float(m.get("vote_count") or 0), 5000.0) / 5000.0
            return exact + year_bonus + votes

        return max(results[:5], key=score_hit)

    def fetch_movie(self, title, year=None):
        """Return enriched metadata for a film title, or None.

        Uses two API calls (/search/movie + /movie/{id} with appended credits,
        keywords, and recommendations) to capture crew, structured tags, and
        collaborative-filtering neighbors.
        """
        clean_search = clean_film_title(title)
        if not self.configured or len(clean_search) < 2:
            return None

        year_key = str(year).strip() if year and str(year).isdigit() else ""
        cache_key = (clean_search.lower(), year_key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            params = {"query": clean_search}
            if year_key:
                params["year"] = year_key
            search = self._get("/search/movie", params)
            results = search.get("results", [])
            if not results and year_key:
                # Retry without year filter in case festival vs theatrical year differs.
                search = self._get("/search/movie", {"query": clean_search})
                results = search.get("results", [])
            if not results:
                self._cache[cache_key] = None
                return None

            movie = self._pick_best_search_result(results, clean_search, year)
            movie_id = movie["id"]

            details = self._get(
                f"/movie/{movie_id}",
                {"append_to_response": "credits,keywords,recommendations"},
            )
            credits = details.get("credits") or {}
            crew = credits.get("crew") or []
            cast = credits.get("cast") or []

            directors = list(dict.fromkeys(
                c["name"] for c in crew if c.get("job") == "Director" and c.get("name")
            ))
            dps = list(dict.fromkeys(
                c["name"] for c in crew
                if c.get("job") in ("Director of Photography", "Cinematographer")
                and c.get("name")
            ))
            writers = list(dict.fromkeys(
                c["name"] for c in crew
                if c.get("job") in ("Screenplay", "Writer", "Story") and c.get("name")
            ))
            composers = list(dict.fromkeys(
                c["name"] for c in crew
                if c.get("job") in ("Original Music Composer", "Music") and c.get("name")
            ))
            lead_cast = list(dict.fromkeys(
                c["name"] for c in cast[:5] if c.get("name")
            ))

            genres = [g["name"] for g in details.get("genres") or [] if g.get("name")]
            keywords = [
                k["name"].lower()
                for k in (details.get("keywords") or {}).get("keywords") or []
                if k.get("name")
            ]
            countries = [
                c["iso_3166_1"]
                for c in details.get("production_countries") or []
                if c.get("iso_3166_1")
            ]
            recommended_ids = [
                int(r["id"])
                for r in (details.get("recommendations") or {}).get("results") or []
                if r.get("id") is not None
            ][:20]

            release_date = details.get("release_date") or movie.get("release_date") or ""
            year_str = release_date.split("-")[0]
            year_out = int(year_str) if year_str.isdigit() else None

            poster_path = details.get("poster_path") or movie.get("poster_path")
            poster = (
                f"https://image.tmdb.org/t/p/w500{poster_path}"
                if poster_path else None
            )

            data = {
                "tmdb_id": int(movie_id),
                "title": details.get("title") or movie.get("title") or clean_search,
                "original_title": details.get("original_title") or "",
                "director": directors[0] if directors else "Unknown",
                "directors": directors,
                "dps": dps,
                "writers": writers,
                "composers": composers,
                "cast": lead_cast,
                "year": year_out,
                "runtime": details.get("runtime") or None,
                "genres": genres,
                "keywords": keywords,
                "language": (details.get("original_language") or "").lower(),
                "countries": countries,
                "tagline": (details.get("tagline") or "").strip(),
                "overview": (details.get("overview") or "").strip(),
                "vote_average": float(details.get("vote_average") or 0.0),
                "vote_count": int(details.get("vote_count") or 0),
                "recommended_ids": recommended_ids,
                "poster": poster,
            }
            data["corpus"] = build_feature_text(data)
            self._cache[cache_key] = data
            return data
        except Exception as exc:
            print(f"[TMDB] Skipping '{title}': {exc}")
            self._cache[cache_key] = None
            return None
