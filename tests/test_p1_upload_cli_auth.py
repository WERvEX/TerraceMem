"""P1 tests: multipart file upload, CLI ingest, API key auth, and tenant isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from terracemem import cli
from terracemem.api.app import create_app
from terracemem.config import Settings, get_settings
from terracemem.ingestion.docling_parser import DoclingParser


def test_document_upload_happy_empty_oversize_and_missing_docling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(Settings(storage_backend="memory", max_upload_bytes=1280))
    md_bytes = (
        b"# Upload Spec\n\n## Token\nUploaded token protocol UPLOAD_EDDSA_555.\n"
    )
    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("upload_spec.md", md_bytes, "text/markdown")},
            data={"tenant_id": "t_up", "namespace": "docs"},
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["action"] == "created"
        assert body1["tenant_id"] == "t_up"

        # Idempotent re-upload returns unchanged
        r2 = client.post(
            "/api/v1/documents/upload",
            files={"file": ("upload_spec.md", md_bytes, "text/markdown")},
            data={"tenant_id": "t_up", "namespace": "docs"},
        )
        assert r2.status_code == 200
        assert r2.json()["action"] == "unchanged"

        # Searchable immediately
        sr = client.post(
            "/api/v1/search",
            json={
                "query": "UPLOAD_EDDSA_555",
                "tenant_id": "t_up",
                "namespace": "docs",
                "mode": "lexical_only",
            },
        )
        assert sr.status_code == 200
        assert any("UPLOAD_EDDSA_555" in ev["raw_text"] for ev in sr.json()["evidence"])

        # Empty upload rejected with 400
        empty_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.md", b"", "text/markdown")},
        )
        assert empty_resp.status_code == 400

        # Oversized upload rejected with 413
        big_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("big.md", b"a" * 2048, "text/markdown")},
        )
        assert big_resp.status_code == 413

        # Missing optional Docling dependency returns 422
        def _fake_parse_file(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise ImportError(
                "Docling is not installed. Install optional extra: uv sync --extra docling"
            )

        monkeypatch.setattr(DoclingParser, "parse_file", _fake_parse_file)
        pdf_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("spec.pdf", b"%PDF-1.4 mock bytes", "application/pdf")},
        )
        assert pdf_resp.status_code == 422
        assert "docling" in pdf_resp.json()["detail"].lower()


def test_cli_ingest_single_file_directory_and_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("TERRACEMEM_STORAGE_BACKEND", "memory")
    get_settings.cache_clear()
    try:
        md_file = tmp_path / "guide.md"
        md_file.write_text("# Guide\n\nHello CLI ingest.", encoding="utf-8")

        rc_single = cli.main(
            ["ingest", str(md_file), "--tenant", "t1", "--namespace", "ns1", "--json"]
        )
        assert rc_single == 0
        out_single = json.loads(capsys.readouterr().out)
        assert out_single["succeeded"] == 1
        assert out_single["failed"] == 0
        assert out_single["tenant_id"] == "t1"
        assert out_single["namespace"] == "ns1"

        docs_dir = tmp_path / "repo"
        (docs_dir / "sub").mkdir(parents=True)
        (docs_dir / ".git").mkdir(parents=True)
        (docs_dir / "a.md").write_text("# A\nDoc A.", encoding="utf-8")
        (docs_dir / "sub" / "b.py").write_text('"""Module B."""\nx = 1\n', encoding="utf-8")
        (docs_dir / ".git" / "ignored.md").write_text("# Ignored\n", encoding="utf-8")

        rc_dir = cli.main(["ingest", str(docs_dir), "--json"])
        assert rc_dir == 0
        out_dir = json.loads(capsys.readouterr().out)
        assert out_dir["total"] == 2
        assert out_dir["succeeded"] == 2
        assert out_dir["failed"] == 0

        rc_missing = cli.main(["ingest", str(tmp_path / "does_not_exist.md")])
        assert rc_missing == 1
    finally:
        get_settings.cache_clear()


def test_api_key_auth_disabled_by_default() -> None:
    app = create_app(Settings(storage_backend="memory", api_keys=""))
    with TestClient(app) as client:
        info = client.get("/api/v1/info")
        assert info.status_code == 200
        assert info.json()["auth_enabled"] is False
        assert client.get("/api/v1/documents").status_code == 200


def test_api_key_auth_and_tenant_isolation() -> None:
    app = create_app(
        Settings(
            storage_backend="memory",
            api_keys="admin-secret:*,acme-secret:acme",
        )
    )
    with TestClient(app) as client:
        # Public paths bypass auth
        assert client.get("/health").status_code == 200
        assert client.get("/ui").status_code == 200

        # Protected paths reject missing / wrong API key
        assert client.get("/api/v1/info").status_code == 401
        assert client.get("/api/v1/documents").status_code == 401
        assert client.post("/api/v1/ask", json={"question": "hi"}).status_code == 401
        assert client.post("/mcp", json={}).status_code == 401
        assert (
            client.get("/api/v1/info", headers={"X-API-Key": "wrong-key"}).status_code == 401
        )

        # Wildcard key works via both X-API-Key and Authorization: Bearer
        admin_hdr = {"X-API-Key": "admin-secret"}
        bearer_hdr = {"Authorization": "Bearer admin-secret"}
        info_resp = client.get("/api/v1/info", headers=admin_hdr)
        assert info_resp.status_code == 200
        assert info_resp.json()["auth_enabled"] is True
        assert (
            client.get("/api/v1/documents?tenant_id=other", headers=bearer_hdr).status_code == 200
        )

        # Admin creates a trace inside tenant 'other'
        ask_other = client.post(
            "/api/v1/ask",
            headers=admin_hdr,
            json={"question": "What is TerraceMem?", "tenant_id": "other"},
        )
        assert ask_other.status_code == 200
        other_trace_id = ask_other.json()["trace_id"]

        # MCP passes auth middleware with valid key (non-401)
        mcp_resp = client.post(
            "/mcp",
            headers={
                **admin_hdr,
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert mcp_resp.status_code != 401

        # Tenant-scoped key succeeds for tenant 'acme'
        acme_hdr = {"X-API-Key": "acme-secret"}
        assert (
            client.post(
                "/api/v1/documents",
                headers=acme_hdr,
                json={
                    "title": "Acme Doc",
                    "external_key": "acme-1",
                    "content": "# Acme\nSecret token ACME_777.",
                    "tenant_id": "acme",
                },
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/documents/upload",
                headers=acme_hdr,
                files={"file": ("acme.md", b"# Acme Upload\nHello", "text/markdown")},
                data={"tenant_id": "acme"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/search",
                headers=acme_hdr,
                json={"query": "ACME_777", "tenant_id": "acme"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/ask",
                headers=acme_hdr,
                json={"question": "ACME_777", "tenant_id": "acme"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/memory/commit",
                headers=acme_hdr,
                json={
                    "user_id": "u1",
                    "content": "Project uses PostgreSQL [slot:project.db].",
                    "tenant_id": "acme",
                },
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v1/memory/recall",
                headers=acme_hdr,
                json={"user_id": "u1", "query": "database", "tenant_id": "acme"},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/v1/memory/timeline?user_id=u1&tenant_id=acme",
                headers=acme_hdr,
            ).status_code
            == 200
        )
        assert (
            client.get("/api/v1/traces?tenant_id=acme", headers=acme_hdr).status_code == 200
        )

        # Tenant-scoped key blocked with 403 when targeting another tenant
        assert (
            client.get("/api/v1/documents?tenant_id=other", headers=acme_hdr).status_code == 403
        )
        assert (
            client.post(
                "/api/v1/documents",
                headers=acme_hdr,
                json={
                    "title": "Nope",
                    "external_key": "nope",
                    "content": "nope",
                    "tenant_id": "other",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/documents/upload",
                headers=acme_hdr,
                files={"file": ("nope.md", b"# Nope", "text/markdown")},
                data={"tenant_id": "other"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/search",
                headers=acme_hdr,
                json={"query": "x", "tenant_id": "other"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/memory/recall",
                headers=acme_hdr,
                json={"user_id": "u1", "query": "db", "tenant_id": "other"},
            ).status_code
            == 403
        )
        assert (
            client.get("/api/v1/traces?tenant_id=other", headers=acme_hdr).status_code == 403
        )

        # Cross-tenant trace lookup auto-scoped -> 404
        assert (
            client.get(f"/api/v1/traces/{other_trace_id}", headers=acme_hdr).status_code == 404
        )
