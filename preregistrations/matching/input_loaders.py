"""Build `MatchQuery` objects from study-preregistrations crawler record dicts.

Each platform's `to_dict()` shape differs (different field names, different
identifier conventions), so dispatch is by `platform` string. Returns a
single `MatchQuery` with the identifiers we know how to extract for matching.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import AsyncIterator, Iterator, Optional

from models import MatchQuery
from normalize import normalize_doi, parse_authors, surnames_of_many


PLATFORMS = ("aspredicted", "osf", "zenodo", "clinicaltrials", "aea-rct")


def from_prereg(platform: str, record: dict) -> MatchQuery:
    if platform == "aspredicted":
        return _from_aspredicted(record)
    if platform == "osf":
        return _from_osf(record)
    if platform == "zenodo":
        return _from_zenodo(record)
    if platform == "clinicaltrials":
        return _from_clinicaltrials(record)
    if platform == "aea-rct":
        return _from_aea_rct(record)
    raise ValueError(f"Unknown platform: {platform!r} (expected one of {PLATFORMS})")


def iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def iter_json_dir(directory: Path) -> Iterator[dict]:
    for p in sorted(directory.glob("*.json")):
        with p.open("r", encoding="utf-8") as f:
            yield json.load(f)


async def iter_postgres(platform: str, conn) -> AsyncIterator[dict]:
    """Stream records from the study-preregistrations crawler's Postgres table.

    Reads only the columns we need for matching, mapped back into the
    crawler's `to_dict()` shape so `from_prereg` can stay platform-only.
    """
    if platform == "aspredicted":
        sql = (
            "SELECT id, url, title, authors, created_date, source, wayback_timestamp "
            "FROM aspredicted_registrations"
        )
        async with conn.cursor() as cur:
            await cur.execute(sql)
            async for row in cur:
                yield {
                    "id": row[0],
                    "url": row[1],
                    "title": row[2],
                    "authors": row[3],
                    "created_date": row[4],
                    "source": row[5],
                    "wayback_timestamp": row[6],
                }
        return
    if platform == "osf":
        sql = (
            "SELECT id, title, description, date_registered, provider, url "
            "FROM registrations"
        )
        async with conn.cursor() as cur:
            await cur.execute(sql)
            async for row in cur:
                yield {
                    "id": row[0],
                    "title": row[1],
                    "description": row[2],
                    "date_registered": row[3],
                    "provider": row[4],
                    "url": row[5],
                }
        return
    if platform == "aea-rct":
        sql = (
            "SELECT id, title, abstract, principal_investigators, "
            "first_registered_on, keywords, url "
            "FROM trials"
        )
        async with conn.cursor() as cur:
            await cur.execute(sql)
            async for row in cur:
                yield {
                    "id": row[0],
                    "title": row[1],
                    "abstract": row[2],
                    "principal_investigators": row[3],
                    "first_registered_on": row[4],
                    "keywords": row[5],
                    "url": row[6],
                }
        return
    raise ValueError(
        f"Platform {platform!r} has no Postgres table in this repo; "
        "use --input or --input-dir instead."
    )


# --- Platform-specific builders -----------------------------------------------


def _from_aspredicted(rec: dict) -> MatchQuery:
    rid = str(rec["id"])
    url = rec.get("url")
    identifiers: dict[str, str] = {}
    canonical = _canonical_aspredicted_url(url, rid)
    if canonical:
        identifiers["prereg_url"] = canonical
    return MatchQuery(
        prereg_platform="aspredicted",
        prereg_id=rid,
        prereg_url=url,
        title=rec.get("title"),
        authors=parse_authors(rec.get("authors")),
        registration_date=_parse_date(rec.get("created_date")),
        identifiers=identifiers,
        raw=rec,
    )


def _canonical_aspredicted_url(url: Optional[str], rid: str) -> Optional[str]:
    """Strip scheme/trailing-slash/.pdf so Google CSE matches both forms.

    Papers cite either "aspredicted.org/abc12" or "aspredicted.org/abc12.pdf";
    a quoted Google search for the no-.pdf form matches both (the dot in
    .pdf is non-word so Google's tokenizer treats the slug as a phrase).
    """
    if not url:
        return f"aspredicted.org/{rid}" if rid else None
    bare = re.sub(r"^https?://", "", url).rstrip("/")
    bare = re.sub(r"\.pdf$", "", bare, flags=re.IGNORECASE)
    return bare or None


def _from_osf(rec: dict) -> MatchQuery:
    rid = str(rec["id"])
    identifiers: dict[str, str] = {"osf_guid": rid}
    doi = _osf_doi(rec)
    if doi:
        identifiers["doi"] = doi
    return MatchQuery(
        prereg_platform="osf",
        prereg_id=rid,
        prereg_url=rec.get("url"),
        title=rec.get("title"),
        authors=[],
        registration_date=_parse_date(rec.get("date_registered")),
        identifiers=identifiers,
        raw=rec,
    )


def _from_zenodo(rec: dict) -> MatchQuery:
    rid = str(rec["id"])
    identifiers: dict[str, str] = {}
    doi = normalize_doi(rec.get("doi"))
    if doi:
        identifiers["doi"] = doi
    concept_doi = normalize_doi(rec.get("concept_doi"))
    if concept_doi and concept_doi != doi:
        identifiers.setdefault("doi", concept_doi)
    creators = rec.get("creators") or []
    surnames = surnames_of_many(c.get("name") for c in creators if isinstance(c, dict))
    return MatchQuery(
        prereg_platform="zenodo",
        prereg_id=rid,
        prereg_url=rec.get("url"),
        title=rec.get("title"),
        authors=surnames,
        registration_date=_parse_date(rec.get("publication_date")),
        identifiers=identifiers,
        keywords=list(rec.get("keywords") or []),
        raw=rec,
    )


def _from_clinicaltrials(rec: dict) -> MatchQuery:
    nct = rec["nct_id"]
    title = rec.get("official_title") or rec.get("brief_title")
    return MatchQuery(
        prereg_platform="clinicaltrials",
        prereg_id=nct,
        prereg_url=rec.get("url"),
        title=title,
        authors=[],
        registration_date=_parse_date(
            rec.get("study_first_submit_date") or rec.get("start_date")
        ),
        identifiers={"nct": nct},
        keywords=list(rec.get("conditions") or []),
        raw=rec,
    )


def _from_aea_rct(rec: dict) -> MatchQuery:
    rid = str(rec["id"])
    aea_id = _normalize_aea_id(rid)
    return MatchQuery(
        prereg_platform="aea-rct",
        prereg_id=rid,
        prereg_url=rec.get("url"),
        title=rec.get("title"),
        authors=parse_authors(rec.get("principal_investigators")),
        registration_date=_parse_date(rec.get("first_registered_on")),
        identifiers={"aea_rct": aea_id},
        keywords=_split_csv(rec.get("keywords")),
        raw=rec,
    )


# --- Helpers ------------------------------------------------------------------


_AEA_ID_RE = re.compile(r"^(AEARCTR-?)?(\d+)$", re.IGNORECASE)


def _normalize_aea_id(raw: str) -> str:
    """Return "AEARCTR-0001234" form regardless of how the input is shaped."""
    s = raw.strip()
    m = _AEA_ID_RE.match(s)
    if m:
        return f"AEARCTR-{int(m.group(2)):07d}"
    return s


def _osf_doi(rec: dict) -> Optional[str]:
    raw = rec.get("raw") or {}
    if isinstance(raw, dict):
        attrs = raw.get("attributes") or {}
        for key in ("doi", "preprint_doi", "article_doi"):
            doi = normalize_doi(attrs.get(key))
            if doi:
                return doi
        ids = attrs.get("identifiers")
        if isinstance(ids, dict):
            doi = normalize_doi(ids.get("doi"))
            if doi:
                return doi
    return None


def _parse_date(value) -> Optional[date]:
    if not value:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    s = str(value).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # Last resort: take the leading YYYY-MM-DD
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    # Year-only
    m = re.match(r"^(\d{4})$", s)
    if m:
        return date(int(m.group(1)), 1, 1)
    return None


def _split_csv(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [str(x) for x in value if x]
    return [p.strip() for p in str(value).split(",") if p.strip()]
