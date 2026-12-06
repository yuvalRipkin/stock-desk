"""Record real EDGAR responses (through edgartools) as test fixtures in tests/fixtures/edgar/.

    uv run python scripts/record_edgar_fixtures.py

Needs EDGAR_IDENTITY. Records what the tests replay at the edgartools boundary: a 10-Q's filing
metadata and dei fiscal fields, its sections (names and the first EXCERPT characters of each),
the competing XBRL facts of a fiscal period (3-month vs year-to-date, this year vs last), and a
slice of the SEC ticker list. Unit tests never touch the network.
"""

import json
from pathlib import Path
from typing import Any

from stockdesk import edgar_source

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "edgar"
EXCERPT = 1500
TICKER = "AAPL"


def iso(value: Any) -> str | None:
    return None if value is None else str(value)[:10]


def fact_row(f: Any) -> dict[str, Any]:
    return {
        "concept": str(f.concept),
        "label": str(f.label),
        "numeric_value": f.numeric_value,
        "unit": str(f.unit),
        "fiscal_year": int(f.fiscal_year),
        "fiscal_period": str(f.fiscal_period),
        "period_start": iso(f.period_start),
        "period_end": iso(f.period_end),
        "form_type": str(f.form_type),
        "accession": str(f.accession),
        "filing_date": iso(f.filing_date),
    }


def main() -> None:
    edgar = edgar_source._edgar()
    OUT.mkdir(parents=True, exist_ok=True)

    filings = edgar.Company(TICKER).get_filings(form="10-Q", amendments=False)
    filing = filings[0]
    info = filing.xbrl().entity_info
    report = filing.obj()
    sections = sorted(report.sections.values(), key=lambda s: s.start_offset)
    record = {
        "company": str(filing.company),
        "cik": int(filing.cik),
        "form": str(filing.form),
        "accession_no": str(filing.accession_no),
        "filing_date": iso(filing.filing_date),
        "period_of_report": iso(filing.period_of_report),
        "url": str(filing.document.url),
        "entity_info": {k: info.get(k) for k in ("fiscal_year", "fiscal_period")},
        "sections": [
            {
                "name": s.name,
                "title": s.title,
                "start_offset": s.start_offset,
                "text": s.text()[:EXCERPT],
            }
            for s in sections
        ],
    }
    (OUT / "aapl_10q.json").write_text(json.dumps(record, indent=1) + "\n")

    facts = edgar.Company(TICKER).get_facts()
    facts._suppress_warnings = True
    year, period = int(info["fiscal_year"]), str(info["fiscal_period"])
    meta = facts.get_concept("revenue", period=f"{year}-{period}", return_metadata=True)
    tag = meta["tag_used"]
    rows = facts.query().by_concept(tag, exact=True).by_fiscal_year(year)
    rows = rows.by_fiscal_period(period).execute()
    fy = facts.query().by_concept("NetIncomeLoss", exact=True).by_fiscal_year(year - 2)
    (OUT / "aapl_facts.json").write_text(
        json.dumps(
            {
                "revenue": {
                    "period": f"{year}-{period}",
                    "tag_used": tag,
                    "facts": [fact_row(f) for f in rows],
                },
                "net_income": {
                    "period": f"{year - 2}-FY",
                    "tag_used": "us-gaap:NetIncomeLoss",
                    "facts": [fact_row(f) for f in fy.by_fiscal_period("FY").execute()],
                },
            },
            indent=1,
        )
        + "\n"
    )

    tickers = edgar_source.company_tickers()
    wanted = {"AAPL", "MSFT", "NVDA", "AXP", "AMD", "BA", "GOOGL", "GOOG", "AMZN", "META"}
    (OUT / "tickers.json").write_text(
        json.dumps([[t, c] for t, c in tickers if t in wanted], indent=1) + "\n"
    )
    print(f"recorded {filing.accession_no} ({len(sections)} sections), {len(rows)} facts")


if __name__ == "__main__":
    main()
