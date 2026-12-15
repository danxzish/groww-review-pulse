"""Retrieval tests: right facts retrieved, every bullet cited, unknown fees refused."""
from pathlib import Path

import pytest

from pulse.analyze import FEE_ISSUES, analyze
from pulse.generate import build_fee_explainer, build_pulse, theme_evidence, word_count
from pulse.retriever import load_fee_corpus, retrieve_fee_facts

CSV = Path(__file__).resolve().parent.parent / "data" / "groww_reviews.csv"


@pytest.fixture(scope="module")
def ins():
    return analyze(CSV)


def _issue(key):
    return {"key": key, "label": FEE_ISSUES[key]["label"], "examples": []}


def test_stock_fee_issue_retrieves_stock_facts_only(ins):
    ids = {h["id"] for h in retrieve_fee_facts(ins.fee_issue)["hits"]}
    assert {"brokerage", "dp_charge", "where_transactions"} <= ids
    assert not ids & {"mtf_interest", "pledge", "mtf_convert"}


def test_mtf_issue_retrieves_mtf_facts():
    ids = {h["id"] for h in retrieve_fee_facts(_issue("mtf_pledge"))["hits"]}
    assert "pledge" in ids and "brokerage" not in ids


@pytest.mark.parametrize("key", ["fno_charges", "modification_fee"])
def test_uncovered_fee_is_refused(key):
    assert retrieve_fee_facts(_issue(key))["refused"]


def test_explainer_is_grounded_and_cited(ins):
    fee = build_fee_explainer(ins)
    corpus_texts = {c["text"] for c in load_fee_corpus()["chunks"]}
    assert 1 <= len(fee["bullets"]) <= 6
    assert len(fee["sources"]) == 2 and all(u.startswith("https://groww.in/") for u in fee["sources"])
    for b in fee["bullets"]:
        text, cite = b.rsplit(" [", 1)
        assert text in corpus_texts                    # verbatim retrieved fact, nothing generated
        assert 1 <= int(cite.rstrip("]")) <= len(fee["sources"])
    assert "Last checked" in fee["markdown"]


def test_explainer_refuses_when_nothing_retrieved(ins):
    ins.fee_issue = {**ins.fee_issue, "key": "fno_charges", "label": FEE_ISSUES["fno_charges"]["label"],
                     "examples": []}
    with pytest.raises(KeyError):
        build_fee_explainer(ins)


def test_review_evidence_and_pulse_cap():
    ins = analyze(CSV)
    ev = theme_evidence(ins)
    assert set(ev) == set(ins.top_themes) and all(1 <= len(v) <= 3 for v in ev.values())
    assert all(r["rating"] <= 3 for v in ev.values() for r in v)
    assert word_count(build_pulse(ins, "16 Dec 2026")) <= 250
