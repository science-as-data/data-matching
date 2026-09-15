#!/usr/bin/env python3
"""Offline test suite for the matching subproject.

No network: source adapters' HTTP layers are not exercised; only the
response-shape parsers are. The orchestrator e2e test monkey-patches every
source module's `search_*` functions with canned coroutines.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import input_loaders
import sources
from dedupe import cluster, drop_below, score, within_source_collapse
from models import MatchMethod, MatchQuery, PaperCandidate
from normalize import (
    author_overlap,
    normalize_doi,
    normalize_title,
    parse_authors,
    surname_of,
)
from orchestrator import match_one
from sources import core as core_src
from sources import duckduckgo as duckduckgo_src
from sources import google as google_src
from sources import openalex as openalex_src
from sources import scholar as scholar_src
from sources import scopus as scopus_src


FIXTURES = Path(__file__).resolve().parent / "tests" / "fixtures"


def _load_json(name: str) -> dict:
    with (FIXTURES / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_text(name: str) -> str:
    with (FIXTURES / name).open("r", encoding="utf-8") as f:
        return f.read()


# --- Models -------------------------------------------------------------------


def test_paper_candidate_to_dict_excludes_raw_by_default():
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W1", title="t", match_method=MatchMethod.TITLE_ONLY,
        raw={"big": "object"},
    )
    d = cand.to_dict()
    assert "raw" not in d
    json.dumps(d)
    d2 = cand.to_dict(include_raw=True)
    assert d2["raw"] == {"big": "object"}
    print("[PASS] PaperCandidate.to_dict include_raw")
    return True


def test_match_query_to_dict_round_trip():
    q = MatchQuery(
        prereg_platform="osf", prereg_id="abc12",
        title="Foo", authors=["doe"], identifiers={"doi": "10.1/x"},
    )
    json.dumps(q.to_dict())
    print("[PASS] MatchQuery.to_dict is JSON-serializable")
    return True


# --- input_loaders ------------------------------------------------------------


def test_from_prereg_aspredicted():
    rec = _load_json("prereg_aspredicted_sample.json")
    q = input_loaders.from_prereg("aspredicted", rec)
    assert q.prereg_platform == "aspredicted"
    assert q.prereg_id == "22dq47"
    assert q.title.startswith("Effects of social media")
    assert "doe" in q.authors
    assert "smith" in q.authors
    assert "roe" in q.authors
    assert q.identifiers == {"prereg_url": "aspredicted.org/22dq47"}
    assert q.registration_date.isoformat() == "2021-03-15"
    print("[PASS] from_prereg aspredicted")
    return True


def test_aspredicted_canonical_url_strips_pdf_and_scheme():
    rec = {"id": "cvcg-3h7x", "url": "https://aspredicted.org/cvcg-3h7x.pdf",
           "title": "x", "authors": "Jane Doe"}
    q = input_loaders.from_prereg("aspredicted", rec)
    assert q.identifiers["prereg_url"] == "aspredicted.org/cvcg-3h7x"
    print("[PASS] aspredicted canonical url strips .pdf and scheme")
    return True


def test_from_prereg_osf_extracts_doi_from_raw():
    rec = _load_json("prereg_osf_sample.json")
    q = input_loaders.from_prereg("osf", rec)
    assert q.identifiers.get("osf_guid") == "abc12"
    assert q.identifiers.get("doi") == "10.17605/osf.io/abc12"
    assert q.authors == []
    print("[PASS] from_prereg osf extracts DOI from raw.attributes")
    return True


def test_from_prereg_zenodo_creators_to_surnames():
    rec = _load_json("prereg_zenodo_sample.json")
    q = input_loaders.from_prereg("zenodo", rec)
    assert q.identifiers.get("doi") == "10.5281/zenodo.987654"
    assert "garcia" in q.authors
    assert "lee" in q.authors
    assert q.keywords == ["clinical trial", "pre-analysis"]
    print("[PASS] from_prereg zenodo surnames + DOI")
    return True


def test_from_prereg_clinicaltrials():
    rec = _load_json("prereg_clinicaltrials_sample.json")
    q = input_loaders.from_prereg("clinicaltrials", rec)
    assert q.identifiers == {"nct": "NCT04123456"}
    assert q.title.startswith("A randomized double-blind")
    assert q.authors == []
    print("[PASS] from_prereg clinicaltrials extracts NCT id")
    return True


def test_from_prereg_aea_rct():
    rec = _load_json("prereg_aea_rct_sample.json")
    q = input_loaders.from_prereg("aea-rct", rec)
    assert q.identifiers.get("aea_rct") == "AEARCTR-0003456"
    assert "duflo" in q.authors
    assert "banerjee" in q.authors
    print("[PASS] from_prereg aea-rct")
    return True


# --- Normalization ------------------------------------------------------------


def test_normalize_title_strips_punctuation_and_leading_the():
    assert normalize_title("The Quick, Brown Fox!") == "quick brown fox"
    assert normalize_title("  Effects of X (Pilot)  ") == "effects of x pilot"
    assert normalize_title("") == ""
    assert normalize_title(None) == ""
    print("[PASS] normalize_title")
    return True


def test_normalize_doi_strips_prefix_and_lowercases():
    assert normalize_doi("https://doi.org/10.1234/AB") == "10.1234/ab"
    assert normalize_doi("doi:10.1234/AB") == "10.1234/ab"
    assert normalize_doi(None) is None
    assert normalize_doi("") is None
    print("[PASS] normalize_doi")
    return True


def test_parse_authors_freeform_string():
    surnames = parse_authors("Jane Doe, John Smith and Alice Roe")
    assert surnames == ["doe", "smith", "roe"]
    surnames2 = parse_authors("Esther Duflo (MIT); Abhijit Banerjee (MIT)")
    assert surnames2 == ["duflo", "banerjee"]
    assert parse_authors("") == []
    assert parse_authors(None) == []
    print("[PASS] parse_authors freeform")
    return True


def test_surname_handles_last_first_and_unicode():
    assert surname_of("Doe, Jane") == "doe"
    assert surname_of("Renée Müller") == "muller"
    assert surname_of("") is None
    print("[PASS] surname_of last-first + unicode")
    return True


def test_author_overlap():
    assert author_overlap([], ["whoever"]) == 0.0
    assert author_overlap(["doe", "smith"], ["Jane Doe"]) == 0.5
    assert author_overlap(["doe", "smith"], ["Doe, J.", "Smith, J."]) == 1.0
    print("[PASS] author_overlap")
    return True


# --- Source parsers -----------------------------------------------------------


def test_openalex_search_response_parses():
    data = _load_json("openalex_works_search.json")
    cands = openalex_src._results_to_candidates(
        data, "clinicaltrials", "NCT04123456",
        method=MatchMethod.IDENTIFIER_NCT, query_string="search:NCT04123456",
    )
    assert len(cands) == 2
    a, b = cands
    assert a.source == "openalex"
    assert a.source_paper_id == "W2741809807"
    assert a.doi == "10.1234/example.2021.001"
    assert a.publication_year == 2021
    assert "Jane Doe" in a.authors and "John Smith" in a.authors
    assert a.venue == "Journal of Examples"
    assert a.pdf_url and "pdf" in a.pdf_url
    assert b.doi is None
    print("[PASS] openalex search response parses")
    return True


def test_openalex_fulltext_query_for_prereg_url_uses_slug_plus_preregistered():
    """For AsPredicted URLs, the fulltext query collapses to '<slug> preregistered'.
    Empirically established: the URL form and the tokenized 'aspredicted org <slug>'
    both return zero hits in OpenAlex; pairing the slug with the participle
    "preregistered" is the only form that recovers true matches."""
    q = openalex_src._fulltext_query_for_scheme("prereg_url", "aspredicted.org/22dq47")
    assert q == "22dq47 preregistered"
    q = openalex_src._fulltext_query_for_scheme("prereg_url", "aspredicted.org/cvcg-3h7x/")
    assert q == "cvcg-3h7x preregistered"
    # Other schemes are uniquely keyed (AEARCTR-, NCT, OSF GUID) - pass through.
    assert openalex_src._fulltext_query_for_scheme("aea_rct", "AEARCTR-0001234") == "AEARCTR-0001234"
    assert openalex_src._fulltext_query_for_scheme("nct", "NCT04123456") == "NCT04123456"
    print("[PASS] openalex fulltext query: prereg_url -> '<slug> preregistered'")
    return True


def test_openalex_work_by_doi_parses():
    data = _load_json("openalex_work_by_doi.json")
    cand = openalex_src._work_to_candidate(
        data, "zenodo", "987654",
        method=MatchMethod.IDENTIFIER_DOI, query_string="doi:10.1234/example.2021.001",
    )
    assert cand is not None
    assert cand.source_paper_id == "W2741809807"
    assert cand.doi == "10.1234/example.2021.001"
    print("[PASS] openalex single-work-by-doi parses")
    return True


def test_core_response_parses():
    data = _load_json("core_search.json")
    cands = core_src._results_to_candidates(
        data, "clinicaltrials", "NCT04123456",
        method=MatchMethod.IDENTIFIER_NCT, query_string='fullText:"NCT04123456"',
    )
    assert len(cands) == 1
    c = cands[0]
    assert c.source == "core"
    assert c.source_paper_id == "987654"
    assert c.doi == "10.1234/example.2021.001"
    assert c.publication_year == 2021
    assert c.pdf_url and "pdf" in c.pdf_url
    print("[PASS] core search response parses")
    return True


def test_scholar_serpapi_response_parses():
    data = _load_json("scholar_serpapi_sample.json")
    cands = scholar_src._serpapi_results_to_candidates(
        data, "clinicaltrials", "NCT04123456",
        method=MatchMethod.IDENTIFIER_NCT, query_string='"NCT04123456"',
    )
    assert len(cands) == 1
    c = cands[0]
    assert c.source == "scholar"
    assert c.source_paper_id == "abc123cluster"
    assert "Jane Doe" in c.authors
    assert c.publication_year == 2021
    assert c.pdf_url and "pdf" in c.pdf_url
    print("[PASS] scholar serpapi response parses")
    return True


def test_google_cse_response_parses():
    data = _load_json("google_cse_sample.json")
    cands = google_src.cse_items_to_candidates(
        data, "aspredicted", "7gd8p",
        method=MatchMethod.IDENTIFIER_PREREG_URL,
        query_string='"aspredicted.org/7gd8p"',
    )
    assert len(cands) == 3
    a = cands[0]
    assert a.source == "google"
    assert "sciencedirect" in a.paper_url
    assert a.publication_year == 2020
    # The second hit has a DOI in the snippet -- extract it
    assert cands[1].doi == "10.1016/j.chb.2019.08.028"
    # The third hit's URL ends in .html (not .pdf), so pdf_url should be None
    assert cands[2].pdf_url is None
    # The second hit IS a .pdf
    assert cands[1].pdf_url and cands[1].pdf_url.endswith(".pdf")
    print("[PASS] google cse response parses")
    return True


def test_duckduckgo_response_parses():
    data = _load_json("duckduckgo_sample.json")
    cands = duckduckgo_src.ddgs_results_to_candidates(
        data, "aspredicted", "7gd8p",
        method=MatchMethod.IDENTIFIER_PREREG_URL,
        query_string='"aspredicted.org/7gd8p"',
    )
    assert len(cands) == 3
    a = cands[0]
    assert a.source == "duckduckgo"
    assert "sciencedirect" in a.paper_url
    assert a.publication_year == 2020
    assert a.venue == "www.sciencedirect.com"
    # Second hit has a DOI in the snippet and is a .pdf URL
    assert cands[1].doi == "10.1016/j.chb.2019.08.028"
    assert cands[1].pdf_url and cands[1].pdf_url.endswith(".pdf")
    # Third hit is an .html URL -> pdf_url should be None
    assert cands[2].pdf_url is None
    print("[PASS] duckduckgo response parses")
    return True


def test_scopus_html_table_parses():
    html = _load_text("scopus_results_table.html")
    cands = scopus_src.parse_results_html(
        html, "clinicaltrials", "NCT04123456",
        method=MatchMethod.IDENTIFIER_NCT, query_string='TITLE-ABS-KEY("NCT04123456")',
    )
    assert len(cands) == 2
    a, b = cands
    assert a.source == "scopus"
    assert a.source_paper_id == "2-s2.0-85099999999"
    assert a.publication_year == 2021
    assert a.venue == "Journal of Examples"
    assert a.doi == "10.1234/example.2021.001"
    assert any("Doe" in name for name in a.authors)
    assert b.publication_year == 2018
    print("[PASS] scopus results table parses")
    return True


# --- Scoring ------------------------------------------------------------------


def _query(**kw) -> MatchQuery:
    base = dict(
        prereg_platform="x", prereg_id="1", title="Effects of X on Y",
        authors=["doe", "smith"],
    )
    base.update(kw)
    return MatchQuery(**base)


def test_score_identifier_dominates():
    q = _query(identifiers={"nct": "NCT04123456"})
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W1",
        title="Some unrelated heading mentioning NCT04123456 in the abstract",
        match_method=MatchMethod.IDENTIFIER_NCT,
        raw={"abstract": "...NCT04123456..."},
    )
    score(q, cand)
    assert cand.score_components["identifier_hit"] == 1.0
    assert cand.match_score > 0.85
    print("[PASS] identifier method scores high on hit")
    return True


def test_score_fulltext_identifier_trusts_method():
    """Fulltext-indexed identifier hits are trusted: ID lives in the body, not
    title/abstract, so the haystack check would miss it -- the method label
    alone is enough to set identifier_hit=1.0 and earn the higher weight."""
    q = _query(identifiers={"nct": "NCT04123456"})
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W1",
        title="A wholly unrelated heading without the ID",
        match_method=MatchMethod.IDENTIFIER_FULLTEXT_NCT,
        raw={"abstract_inverted_index": {"unrelated": [0]}},
    )
    score(q, cand)
    assert cand.score_components["identifier_hit"] == 1.0
    assert cand.match_score > 0.9
    print("[PASS] fulltext identifier method trusts source's body index")
    return True


def test_score_title_author_year():
    from datetime import date
    q = _query(registration_date=date(2020, 1, 1))
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W2",
        title="Effects of X on Y",
        authors=["Jane Doe", "John Smith"],
        publication_year=2021,
        match_method=MatchMethod.TITLE_AUTHOR,
    )
    score(q, cand)
    assert cand.score_components["title_sim"] > 0.99
    assert cand.score_components["author_overlap"] == 1.0
    assert cand.score_components["year_ok"] == 1.0
    assert cand.match_score > 0.95
    print("[PASS] title_author scoring composes correctly")
    return True


def test_score_year_grace_window():
    from datetime import date
    q = _query(registration_date=date(2020, 6, 1))
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W3",
        title="Effects of X on Y",
        authors=["Doe", "Smith"],
        publication_year=2019,
        match_method=MatchMethod.TITLE_AUTHOR,
    )
    score(q, cand)
    assert cand.score_components["year_ok"] == 0.5
    cand.publication_year = 2017
    score(q, cand)
    assert cand.score_components["year_ok"] == 0.0
    print("[PASS] year_ok grace window")
    return True


def test_score_drops_when_no_authors_in_query():
    q = _query(authors=[])
    cand = PaperCandidate(
        prereg_platform="x", prereg_id="1", source="openalex",
        source_paper_id="W4",
        title="Effects of X on Y",
        authors=["Doe"],
        publication_year=2024,
        match_method=MatchMethod.TITLE_YEAR,
    )
    score(q, cand)
    assert "author_overlap" not in cand.score_components
    print("[PASS] no-author query renormalizes weights")
    return True


def test_drop_below_filters():
    cands = [
        PaperCandidate(
            prereg_platform="x", prereg_id="1", source="s",
            source_paper_id=str(i), match_score=s,
            match_method=MatchMethod.TITLE_ONLY,
        )
        for i, s in enumerate([0.1, 0.4, 0.7])
    ]
    kept = drop_below(cands, 0.3)
    assert [c.source_paper_id for c in kept] == ["1", "2"]
    print("[PASS] drop_below threshold")
    return True


# --- Dedupe / cluster ---------------------------------------------------------


def test_within_source_doi_collapse_keeps_best():
    cands = [
        PaperCandidate(prereg_platform="x", prereg_id="1", source="openalex",
                       source_paper_id="W1", doi="10.1/a", title="A",
                       match_method=MatchMethod.TITLE_AUTHOR, match_score=0.5),
        PaperCandidate(prereg_platform="x", prereg_id="1", source="openalex",
                       source_paper_id="W2", doi="10.1/a", title="A v2",
                       match_method=MatchMethod.TITLE_AUTHOR, match_score=0.9),
    ]
    out = within_source_collapse(cands)
    assert len(out) == 1
    assert out[0].source_paper_id == "W2"
    print("[PASS] within-source collapse keeps higher score")
    return True


def test_cluster_by_doi_across_sources():
    cands = [
        PaperCandidate(prereg_platform="x", prereg_id="1", source="openalex",
                       source_paper_id="W1", doi="10.1/A", title="A",
                       match_method=MatchMethod.IDENTIFIER_DOI, match_score=0.9),
        PaperCandidate(prereg_platform="x", prereg_id="1", source="core",
                       source_paper_id="123", doi="10.1/a", title="A",
                       match_method=MatchMethod.IDENTIFIER_DOI, match_score=0.8),
    ]
    out = cluster(cands)
    keys = {c.cluster_key for c in out}
    assert len(keys) == 1
    assert next(iter(keys)).startswith("doi:")
    print("[PASS] cluster across sources by DOI")
    return True


def test_cluster_by_title_when_no_doi():
    cands = [
        PaperCandidate(prereg_platform="x", prereg_id="1", source="openalex",
                       source_paper_id="W1", title="Effects of X on Y",
                       authors=["Doe"], match_method=MatchMethod.TITLE_AUTHOR,
                       match_score=0.7),
        PaperCandidate(prereg_platform="x", prereg_id="1", source="scholar",
                       source_paper_id="abc",
                       title="The Effects of X on Y!",
                       authors=["Doe"], match_method=MatchMethod.TITLE_AUTHOR,
                       match_score=0.6),
        PaperCandidate(prereg_platform="x", prereg_id="1", source="scholar",
                       source_paper_id="def",
                       title="A totally unrelated paper",
                       authors=["Roe"], match_method=MatchMethod.TITLE_AUTHOR,
                       match_score=0.4),
    ]
    out = cluster(cands)
    by_id = {c.source_paper_id: c for c in out}
    assert by_id["W1"].cluster_key == by_id["abc"].cluster_key
    assert by_id["W1"].cluster_key != by_id["def"].cluster_key
    print("[PASS] cluster by title+author overlap")
    return True


# --- Orchestrator e2e (mocked) -----------------------------------------------


def test_match_one_dispatches_and_skips_scopus_without_driver():
    async def runner():
        from datetime import date
        from aiolimiter import AsyncLimiter

        called: dict[str, list[tuple]] = {n: [] for n in sources.ALL_SOURCES}

        async def _fake_identifier(name, kind):
            async def inner(session, scheme, value, **kw):
                called[name].append(("id", scheme, value))
                if name == "openalex" and scheme == "nct":
                    return [PaperCandidate(
                        prereg_platform="clinicaltrials",
                        prereg_id="NCT04123456",
                        source="openalex", source_paper_id="W42",
                        doi="10.1/x",
                        title="Trial NCT04123456 results",
                        authors=["Doe"], publication_year=2022,
                        match_method=MatchMethod.IDENTIFIER_NCT,
                        raw={"abstract": "NCT04123456"},
                    )]
                if name == "core" and scheme == "nct":
                    return [PaperCandidate(
                        prereg_platform="clinicaltrials",
                        prereg_id="NCT04123456",
                        source="core", source_paper_id="999",
                        doi="10.1/X",
                        title="Trial NCT04123456 results (CORE)",
                        authors=["Doe"], publication_year=2022,
                        match_method=MatchMethod.IDENTIFIER_NCT,
                        raw={"snippet": "NCT04123456"},
                    )]
                return []
            return inner

        async def _fake_title(name):
            async def inner(session, title, authors, from_year, **kw):
                called[name].append(("title", title))
                return []
            return inner

        async def _fake_identifier_fulltext(name):
            async def inner(session, scheme, value, **kw):
                called[name].append(("id_fulltext", scheme, value))
                if name == "openalex" and scheme == "nct":
                    return [PaperCandidate(
                        prereg_platform="clinicaltrials",
                        prereg_id="NCT04123456",
                        source="openalex", source_paper_id="W_FT",
                        doi="10.1/x",  # same DOI -> same cluster as W42
                        title="Body-fulltext-only mention of trial",
                        authors=["Doe"], publication_year=2022,
                        match_method=MatchMethod.IDENTIFIER_FULLTEXT_NCT,
                        raw={"abstract_inverted_index": {"unrelated": [0]}},
                    )]
                return []
            return inner

        # Patch every adapter module
        for name in sources.ALL_SOURCES:
            mod = sources.get(name)
            mod.search_by_identifier = await _fake_identifier(name, "id")
            mod.search_by_title_author = await _fake_title(name)
            if getattr(mod, "SUPPORTS_BODY_FULLTEXT_ID_SEARCH", False):
                mod.search_by_identifier_fulltext = await _fake_identifier_fulltext(name)

        query = MatchQuery(
            prereg_platform="clinicaltrials",
            prereg_id="NCT04123456",
            title="Trial NCT04123456 results",
            authors=["doe"],
            registration_date=date(2020, 1, 1),
            identifiers={"nct": "NCT04123456"},
        )
        rate_limiters = {n: AsyncLimiter(100, 1) for n in sources.ALL_SOURCES}
        cands = await match_one(
            query,
            selected_sources=list(sources.ALL_SOURCES),
            session=None,  # patched adapters ignore it
            rate_limiters=rate_limiters,
            scopus_driver=None,
            min_score=0.3,
        )
        # Both id-searches and title-searches dispatched for everyone
        for n in sources.ALL_SOURCES:
            assert any(c[0] == "title" for c in called[n]), f"{n} title not called"
        # Scopus identifier search only fires for DOI; query has no DOI -> none.
        assert all(c[0] != "id" for c in called["scopus"])
        # OpenAlex opts into fulltext.search; the orchestrator must dispatch it
        # for non-DOI schemes. Sources that don't opt in must not be called.
        assert any(c[0] == "id_fulltext" and c[1] == "nct" for c in called["openalex"])
        assert all(c[0] != "id_fulltext" for c in called["core"])
        # Two candidates survive after within-source collapse (openalex + core),
        # both clustered by DOI. (Which openalex row wins within-source depends
        # on per-row title_sim and isn't load-bearing for this feature.)
        assert len(cands) == 2
        keys = {c.cluster_key for c in cands}
        assert len(keys) == 1 and next(iter(keys)).startswith("doi:")
        # Sorted descending by score
        scores = [c.match_score for c in cands]
        assert scores == sorted(scores, reverse=True)

    asyncio.run(runner())
    print("[PASS] match_one dispatches + clusters + handles missing scopus")
    return True


# --- Runner -------------------------------------------------------------------


def run_all_tests():
    print("\n" + "=" * 50)
    print("Running matching subproject tests")
    print("=" * 50 + "\n")
    tests = [
        test_paper_candidate_to_dict_excludes_raw_by_default,
        test_match_query_to_dict_round_trip,
        test_from_prereg_aspredicted,
        test_aspredicted_canonical_url_strips_pdf_and_scheme,
        test_from_prereg_osf_extracts_doi_from_raw,
        test_from_prereg_zenodo_creators_to_surnames,
        test_from_prereg_clinicaltrials,
        test_from_prereg_aea_rct,
        test_normalize_title_strips_punctuation_and_leading_the,
        test_normalize_doi_strips_prefix_and_lowercases,
        test_parse_authors_freeform_string,
        test_surname_handles_last_first_and_unicode,
        test_author_overlap,
        test_openalex_search_response_parses,
        test_openalex_fulltext_query_for_prereg_url_uses_slug_plus_preregistered,
        test_openalex_work_by_doi_parses,
        test_core_response_parses,
        test_scholar_serpapi_response_parses,
        test_google_cse_response_parses,
        test_duckduckgo_response_parses,
        test_scopus_html_table_parses,
        test_score_identifier_dominates,
        test_score_fulltext_identifier_trusts_method,
        test_score_title_author_year,
        test_score_year_grace_window,
        test_score_drops_when_no_authors_in_query,
        test_drop_below_filters,
        test_within_source_doi_collapse_keeps_best,
        test_cluster_by_doi_across_sources,
        test_cluster_by_title_when_no_doi,
        test_match_one_dispatches_and_skips_scopus_without_driver,
    ]
    passed = failed = 0
    for t in tests:
        try:
            if t():
                passed += 1
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e}")
            failed += 1
    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50 + "\n")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run_all_tests() else 1)
