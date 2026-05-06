"""Tests for the expanded /health endpoint."""
from __future__ import annotations


def test_health_returns_status_and_checks(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()

    assert body["status"] in {"ok", "degraded", "unhealthy"}
    assert body["app_name"]
    assert body["version"]
    assert body["llm_provider"]
    assert body["vector_store"]

    # Each check must have a name and ok flag.
    assert isinstance(body["checks"], list)
    assert body["checks"], "expected at least one runtime check"
    names = {c["name"] for c in body["checks"]}
    assert {"llm", "search", "vector_store", "uploads"}.issubset(names)

    # Stats are populated even when empty.
    assert isinstance(body["stats"], dict)
    assert "documents" in body["stats"]
    assert "chunks" in body["stats"]


def test_health_request_id_header_is_propagated(client):
    r = client.get("/health", headers={"X-Request-ID": "test-rid-123"})
    assert r.status_code == 200
    assert r.headers.get("X-Request-ID") == "test-rid-123"


def test_health_generates_request_id_when_absent(client):
    r = client.get("/health")
    assert r.status_code == 200
    rid = r.headers.get("X-Request-ID")
    assert rid and len(rid) >= 8
