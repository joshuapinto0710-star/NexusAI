from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_file_exists_and_has_download():
    dashboard_path = Path(__file__).parents[1] / "dashboard" / "app.py"
    text = dashboard_path.read_text(encoding="utf-8")
    assert "Download report" in text
    assert "st.run_research" not in text


class _Response:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = "private transport detail"

    def json(self):
        return self._payload


class _Client:
    response = None

    def __init__(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, *args, **kwargs):
        return self.response


def test_dashboard_renders_mocked_results_and_sources(monkeypatch):
    import httpx

    _Client.response = _Response(
        200,
        {
            "research_id": "fixture-id",
            "status": "completed",
            "report": {
                "markdown": "# Fixture report\n\n[Source](https://example.org/source)"
            },
            "analysis": {"executive_summary": "Fixture synthesis", "key_findings": []},
            "verification": {
                "claims": [
                    {
                        "claim": "Fixture claim",
                        "status": "insufficient_evidence",
                        "rationale": "Evidence was limited.",
                        "source_urls": [],
                    }
                ]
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
        },
    )
    monkeypatch.setattr(httpx, "Client", _Client)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "dashboard" / "app.py"),
        default_timeout=5,
    ).run()
    app.text_area[0].set_value("A test question").run()
    app.button[0].click().run()
    rendered = "\n".join(item.value for item in app.markdown)
    assert not app.exception
    assert "Fixture report" in rendered
    assert "Fixture claim" in rendered
    assert "Fixture source" in rendered
    assert app.get("download_button")


def test_dashboard_hides_api_error_details_and_rejects_bad_payload(monkeypatch):
    import httpx

    _Client.response = _Response(502, {"detail": "private provider traceback"})
    monkeypatch.setattr(httpx, "Client", _Client)
    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "dashboard" / "app.py"),
        default_timeout=5,
    ).run()
    app.text_area[0].set_value("A test question").run()
    app.button[0].click().run()
    assert any("Check the API logs" in item.value for item in app.error)
    assert all("private provider traceback" not in item.value for item in app.error)

    _Client.response = _Response(200, {"unexpected": "payload"})
    app.button[0].click().run()
    assert any("Could not reach FastAPI" in item.value for item in app.error)
