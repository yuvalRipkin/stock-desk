"""Fake edgartools, replaying EDGAR responses recorded in tests/fixtures/edgar
(scripts/record_edgar_fixtures.py). Shared by test_edgar.py and test_live.py; no network."""

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from stockdesk import edgar_source

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"
TENQ = json.loads((FIXTURES / "aapl_10q.json").read_text())
FACTS = json.loads((FIXTURES / "aapl_facts.json").read_text())
TICKERS = [tuple(t) for t in json.loads((FIXTURES / "tickers.json").read_text())]


def d(value):
    return None if value is None else date.fromisoformat(value)


# --- fake edgartools, built from the recordings ------------------------------------------------


class FakeSection:
    def __init__(self, row):
        self.name, self.title, self.start_offset = row["name"], row["title"], row["start_offset"]
        self._text = row["text"]

    def text(self):
        return self._text


def fake_filing(record=TENQ, form=None, filing_date=None):
    fiscal = record["entity_info"]
    return SimpleNamespace(
        company=record["company"],
        cik=record["cik"],
        form=form or record["form"],
        accession_no=record["accession_no"],
        filing_date=d(filing_date or record["filing_date"]),
        period_of_report=record["period_of_report"],
        document=SimpleNamespace(url=record["url"]),
        url=record["url"],
        xbrl=lambda: SimpleNamespace(entity_info=fiscal),
        obj=lambda: SimpleNamespace(
            sections={s["name"]: FakeSection(s) for s in record["sections"]}
        ),
        text=lambda: "whole document",
    )


class FakeQuery:
    def __init__(self, facts):
        self.facts = facts

    def by_concept(self, concept, exact=False):
        local = concept.split(":")[-1]
        return FakeQuery([f for f in self.facts if f.concept.split(":")[-1] == local])

    def by_fiscal_year(self, year):
        return FakeQuery([f for f in self.facts if f.fiscal_year == year])

    def by_fiscal_period(self, period):
        return FakeQuery([f for f in self.facts if f.fiscal_period == period])

    def execute(self):
        return self.facts


def fact_objects():
    rows = FACTS["revenue"]["facts"] + FACTS["net_income"]["facts"]
    return [
        SimpleNamespace(
            **{**r, "period_start": d(r["period_start"]), "period_end": d(r["period_end"])},
            filing_date_=None,
        )
        for r in rows
    ]


class FakeFacts:
    def __init__(self):
        self.facts = fact_objects()
        for f in self.facts:
            f.filing_date = d(f.filing_date)

    def get_concept(self, name, period=None, return_metadata=False):
        return {"tag_used": FACTS[name]["tag_used"]} if name in FACTS else None

    def query(self):
        return FakeQuery(self.facts)


class FakeFilings(list):
    pass


@pytest.fixture
def edgar(monkeypatch):
    """A fake edgar module; returns a dict of what it was asked for."""
    calls: dict[str, list] = {"company": [], "accession": []}
    older = {
        **TENQ,
        "accession_no": "0000320193-26-000010",
        "entity_info": {"fiscal_year": "2026", "fiscal_period": "Q2"},
    }

    class Company:
        def __init__(self, ticker):
            if ticker not in {"AAPL"}:
                raise ValueError("unknown ticker")
            calls["company"].append(ticker)

        def get_filings(self, form, amendments=False):
            if form == "8-K" or form == ["8-K"]:
                return FakeFilings(
                    [
                        fake_filing(form="8-K", filing_date="2026-10-30"),
                        fake_filing(form="8-K", filing_date="2026-07-31"),
                    ]
                )
            return FakeFilings([fake_filing(), fake_filing(older)])

        def get_facts(self):
            return FakeFacts()

    def by_accession(accession):
        calls["accession"].append(accession)
        return fake_filing()

    module = SimpleNamespace(
        Company=Company,
        get_by_accession_number=by_accession,
        get_company_tickers=lambda: {
            "ticker": [t for t, _ in TICKERS],
            "company": [c for _, c in TICKERS],
        },
    )
    monkeypatch.setattr(edgar_source, "_edgar", lambda: module)
    edgar_source.company_tickers.cache_clear()
    yield calls
    edgar_source.company_tickers.cache_clear()
