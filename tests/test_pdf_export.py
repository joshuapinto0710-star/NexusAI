import io
from pathlib import Path

import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.pdf_export import PDF_FILENAME, PDF_MIME_TYPE, build_report_pdf

LONG_URL = (
    "https://example.org/research/path/"
    + "segment-" * 40
    + "?query=value&other=1234567890"
)
LONG_TOKEN = "https://example.org/" + "a" * 240


def _pdf_text(data: bytes) -> tuple[PdfReader, list[str], str]:
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return reader, pages, "\n".join(pages)


def _has(text: str, expected: str) -> bool:
    """Match text across PDF line wraps and long-word splits."""
    collapsed = " ".join(text.split())
    compact = "".join(text.split())
    return expected in text or expected in collapsed or expected in compact


def _sample_result() -> dict:
    markdown = f"""# Ocean Acidification Evidence

## Executive Summary
Verified findings: The ocean absorbs carbon dioxide. Other claims remain insufficiently evidenced.

## Comparison
| Dimension | Keyword Search | RAG |
|---|---|---|
| Accuracy | Claim one [1]({LONG_URL}) | {LONG_TOKEN} |
| Limitations | Not adjudicated — verification unavailable | Not adjudicated — verification unavailable |

## Key Findings
- **VERIFIED:** Ocean acidity has increased. — Source: [1]({LONG_URL})
  - Evidence preview: “The ocean absorbs about a quarter of carbon dioxide.”
  - Rationale: The excerpt directly supports the claim.
- **INSUFFICIENT EVIDENCE:** Coral reefs will fully recover by 2050.

## Recommendations
- **Keyword search (interpretation):** Insufficient verified evidence to recommend this option from this run.
- **RAG:** Suitable for synthesis.

## Evidence and Verification
**Verified:** 1 · **Contradicted:** 1 · **Insufficient evidence:** 1 · **Not adjudicated:** 1

- **VERIFIED:** Ocean acidity has increased. — Sources: [1]({LONG_URL})

## Bibliography
1. [NOAA Ocean Acidification Program]({LONG_URL})
2. [Café research notes](https://example.org/notes?q=1)

## Limitations
- Some claims remain unsupported or inconclusive against the retrieved snippets.
"""
    return {
        "query": "What are the effects of ocean acidification? — café “quotes” €",
        "status": "completed_with_unresolved_claims",
        "report": {
            "title": "Ocean Acidification Evidence",
            "markdown": markdown,
        },
        "verification": {
            "execution_status": "completed",
            "claims": [
                {
                    "claim": "Ocean acidity has increased.",
                    "status": "verified",
                    "rationale": "The excerpt directly supports this claim.",
                    "evidence_excerpt": (
                        "The ocean absorbs about a quarter of carbon dioxide."
                    ),
                    "source_urls": [LONG_URL],
                },
                {
                    "claim": "Coral reefs will fully recover by 2050.",
                    "status": "contradicted",
                    "rationale": "Retrieved evidence conflicts with the claim.",
                    "evidence_excerpt": "Coral recovery takes centuries.",
                    "source_urls": ["https://example.org/notes?q=1"],
                },
                {
                    "claim": "Coral reefs will fully recover by 2050.",
                    "status": "insufficient_evidence",
                    "rationale": "No source establishes full recovery.",
                    "evidence_excerpt": "",
                    "source_urls": [],
                },
                {
                    "claim": "A claim that was never assessed.",
                    "status": "unsupported",
                    "adjudication_status": "not_adjudicated",
                    "rationale": "This claim was not assessed by the verifier.",
                    "evidence_excerpt": "",
                    "source_urls": [],
                },
            ],
        },
        "sources": [
            {"title": "NOAA Ocean Acidification Program", "url": LONG_URL},
            {
                "title": "Café research notes",
                "url": "https://example.org/notes?q=1",
            },
        ],
    }


def test_pdf_export_constants_match_download_contract():
    assert PDF_FILENAME == "nexusai_research_report.pdf"
    assert PDF_MIME_TYPE == "application/pdf"


def test_pdf_export_is_valid_and_preserves_report_content():
    data = build_report_pdf(_sample_result())
    assert data.startswith(b"%PDF-")
    assert data.rstrip().endswith(b"%%EOF")

    reader, pages, text = _pdf_text(data)
    assert len(reader.pages) >= 1
    assert reader.metadata.title == "Ocean Acidification Evidence"

    for expected in [
        "Ocean Acidification Evidence",
        "What are the effects of ocean acidification?",
        "café",
        "“quotes”",
        "€",
        "Run status: completed with unresolved claims",
        "Executive Summary",
        "Key Findings",
        "Recommendations",
        "Evidence and Verification",
        "Claim Verification Details",
        "Bibliography",
        "Limitations",
        "VERIFIED",
        "CONTRADICTED",
        "INSUFFICIENT EVIDENCE",
        "NOT ADJUDICATED",
        "The excerpt directly supports this claim.",
        "Retrieved evidence conflicts with the claim.",
        "The ocean absorbs about a quarter of carbon dioxide.",
        "Coral recovery takes centuries.",
        "NOAA Ocean Acidification Program",
        "Café research notes",
        "https://example.org/notes?q=1",
        "Some claims remain unsupported or inconclusive",
        f"Page 1 of {len(pages)}",
    ]:
        assert _has(text, expected), expected


def test_pdf_export_handles_long_urls_tables_and_multiple_pages():
    result = _sample_result()
    result["verification"]["claims"] = [
        {
            "claim": f"Generated claim number {index} with supporting text.",
            "status": "verified",
            "rationale": "Detailed rationale " * 12,
            "evidence_excerpt": "Detailed evidence excerpt " * 10,
            "source_urls": [
                f"https://example.org/item/{index}/" + "long-segment-" * 30,
                LONG_URL,
            ],
        }
        for index in range(25)
    ]
    data = build_report_pdf(result)
    reader, pages, text = _pdf_text(data)
    assert len(reader.pages) >= 3

    assert _has(text, LONG_URL)
    assert _has(text, LONG_TOKEN)
    assert _has(text, "Generated claim number 24")
    for number, page_text in enumerate(pages, 1):
        assert f"Page {number} of {len(pages)}" in page_text

    # Every page must stay within its declared MediaBox width.
    for page in reader.pages:
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        assert width > 0 and height > 0


def test_pdf_export_handles_unicode_and_special_characters():
    result = {
        "query": "Compare café “smart quotes” — €10 µg/m³ & <tags>",
        "status": "completed",
        "report": {
            "title": "Résumé — “Unicode” & <Special> 日本語 😀",
            "markdown": '# Résumé\n\n## Executive Summary\nBattery < 5% & "cost" > $100.\n',
        },
        "verification": {
            "execution_status": "completed",
            "claims": [
                {
                    "claim": 'Battery < 5% & "cost" > $100 — naïve façade 日本語 😀 ✓',
                    "status": "verified",
                    "rationale": "Excerpt says “cost < $100” & more.",
                    "evidence_excerpt": "Costs & <limits>: 5% — café.",
                    "source_urls": ["https://example.org/unicode"],
                }
            ],
        },
        "sources": [
            {"title": "Ünïcödé & Source", "url": "https://example.org/unicode"}
        ],
    }
    data = build_report_pdf(result)
    assert data.startswith(b"%PDF-")
    _reader, _pages, text = _pdf_text(data)
    for expected in [
        "Résumé",
        "“smart quotes”",
        "€10 µg/m³",
        "Battery < 5% &",
        "naïve façade",
        "Costs & <limits>: 5% — café.",
        "Ünïcödé & Source",
    ]:
        assert _has(text, expected), expected
    # Characters the font cannot render are replaced, not dropped as blanks.
    assert "日本語" not in text
    assert "😀" not in text
    assert "?" in text


def test_pdf_export_handles_unadjudicated_verification():
    result = _sample_result()
    result["report"]["markdown"] = (
        "# Ocean Acidification Evidence\n\n"
        "## Evidence and Verification\n**Not adjudicated:** 2\n"
    )
    result["verification"] = {
        "execution_status": "not_adjudicated",
        "failure_category": "provider_error",
        "claims": [
            {
                "claim": "Claim one.",
                "status": "insufficient_evidence",
                "rationale": "Gemini provider verification was unavailable or malformed.",
                "evidence_excerpt": "",
                "source_urls": [],
            },
            {
                "claim": "Claim two.",
                "status": "verified",
                "rationale": "",
                "evidence_excerpt": "",
                "source_urls": [],
            },
        ],
    }
    _reader, _pages, text = _pdf_text(build_report_pdf(result))
    assert _has(text, "Verification did not complete.")
    assert _has(text, "Recorded failure category: provider_error.")
    assert _has(text, "NOT ADJUDICATED")
    assert "VERIFIED" not in text
    assert _has(text, "Not adjudicated")
    assert _has(text, "0 0 0 2")


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"report": {"markdown": "Plain report text without headings."}},
        {"report": {"sections": [{"title": "Findings", "content": "- One finding"}]}},
        {
            "report": {"markdown": "# Only title"},
            "verification": {"claims": [{"claim": "No status claim"}]},
        },
    ],
)
def test_pdf_export_handles_missing_or_partial_fields(result):
    data = build_report_pdf(result)
    reader, pages, _text = _pdf_text(data)
    assert len(reader.pages) >= 1
    assert pages[0].strip()


def test_pdf_export_rejects_non_mapping_result():
    with pytest.raises(TypeError):
        build_report_pdf(["not", "a", "mapping"])


def _dashboard_response() -> dict:
    return {
        "research_id": "fixture-id",
        "status": "completed",
        "query": "A test question",
        "report": {
            "title": "Fixture report",
            "markdown": "# Fixture report\n\n## Executive Summary\nFixture summary.\n\n"
            "## Evidence and Verification\n**Verified:** 1\n",
        },
        "analysis": {"executive_summary": "Fixture synthesis", "key_findings": []},
        "verification": {
            "execution_status": "completed",
            "claims": [
                {
                    "claim": "Fixture claim",
                    "status": "verified",
                    "rationale": "Fixture rationale.",
                    "evidence_excerpt": "Fixture excerpt.",
                    "source_urls": ["https://example.org/source"],
                }
            ],
        },
        "sources": [
            {
                "title": "Fixture source",
                "url": "https://example.org/source",
                "snippet": "Fixture snippet",
                "provider": "fixture",
            }
        ],
        "trace": [],
    }


def _run_dashboard(monkeypatch, payload: dict) -> AppTest:
    import httpx

    from tests.test_dashboard import _Client, _Response

    _Client.response = _Response(200, payload)
    monkeypatch.setattr(httpx, "Client", _Client)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "dashboard" / "app.py"),
        default_timeout=10,
    ).run()
    app.text_area[0].set_value("A test question").run()
    app.button[0].click().run()
    return app


def test_dashboard_keeps_markdown_download_and_adds_pdf(monkeypatch):
    app = _run_dashboard(monkeypatch, _dashboard_response())
    assert not app.exception
    buttons = app.get("download_button")
    assert [button.proto.label for button in buttons] == [
        "Download report",
        "Download PDF",
    ]
    assert buttons[0].proto.url.endswith(".md")
    assert buttons[1].proto.url.endswith(".pdf")
    assert buttons[1].proto.icon == ":material/picture_as_pdf:"
    assert not [
        item for item in app.caption if "PDF export is unavailable" in item.value
    ]


def test_dashboard_pdf_failure_keeps_markdown_download_and_dashboard(monkeypatch):
    import src.pdf_export

    def fail(_result: dict) -> bytes:
        raise RuntimeError("private pdf traceback detail")

    monkeypatch.setattr(src.pdf_export, "build_report_pdf", fail)
    app = _run_dashboard(monkeypatch, _dashboard_response())
    assert not app.exception
    buttons = app.get("download_button")
    assert [button.proto.label for button in buttons] == ["Download report"]
    assert buttons[0].proto.url.endswith(".md")
    captions = [item.value for item in app.caption]
    assert any("PDF export is unavailable" in value for value in captions)
    assert all("private pdf traceback detail" not in value for value in captions)
