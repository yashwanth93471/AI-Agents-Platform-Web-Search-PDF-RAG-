"""End-to-end API tests using FastAPI's TestClient.

The `client` fixture lives in conftest.py and uses `app.dependency_overrides`
to inject services preconfigured with the fakes from conftest.
"""
from __future__ import annotations

import io


def test_search_validation(client):
    r = client.post("/search", json={"query": "x"})  # too short
    assert r.status_code == 422


def test_search_returns_answer(client):
    r = client.post("/search", json={"query": "what is python"})
    assert r.status_code == 200
    body = r.json()
    assert "answer" in body
    assert "summary" in body
    assert isinstance(body["sources"], list)


def test_upload_rejects_non_pdf_content_type(client):
    r = client.post(
        "/upload-pdf",
        files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert r.status_code == 400


def test_upload_rejects_invalid_pdf_bytes(client):
    r = client.post(
        "/upload-pdf",
        files={"file": ("fake.pdf", io.BytesIO(b"not a pdf"), "application/pdf")},
    )
    assert r.status_code == 400


def test_ask_with_empty_index(client):
    r = client.post("/ask", json={"query": "Anything in the docs?"})
    assert r.status_code == 200
    body = r.json()
    assert body["used_context"] is False
    assert body["sources"] == []
    # citation_check is always present, even when no sources.
    assert "citation_check" in body
    assert body["citation_check"]["cited_indices"] == []


def test_documents_list_initially_empty(client):
    r = client.get("/documents")
    assert r.status_code == 200
    assert r.json() == {"documents": []}


def test_delete_unknown_document_returns_404(client):
    r = client.delete("/documents/unknown")
    assert r.status_code == 404


def test_response_includes_request_id_header(client):
    r = client.post("/search", json={"query": "anything works"})
    assert r.status_code == 200
    assert r.headers.get("X-Request-ID")
