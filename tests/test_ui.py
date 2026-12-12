from pathlib import Path

from fastapi.testclient import TestClient

from smart_document_assistant.api import create_app


def test_home_page_and_static_assets_are_served(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "documents"))

    page_response = client.get("/")
    script_response = client.get("/static/app.js")
    style_response = client.get("/static/styles.css")

    assert page_response.status_code == 200
    assert "Smart Document Assistant" in page_response.text
    assert '/static/app.js' in page_response.text
    assert script_response.status_code == 200
    assert "textContent" in script_response.text
    assert style_response.status_code == 200
    assert ".workspace-grid" in style_response.text
