"""Command-line interface for running TerraceMem server, MCP bridge, worker & diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import signal
import sys
from pathlib import Path
from typing import Any

import uvicorn

from terracemem import __version__
from terracemem.config import get_settings
from terracemem.ingestion.docling_parser import DoclingParser
from terracemem.ingestion.markdown_parser import MarkdownTreeParser
from terracemem.mcp_server.server import create_mcp_server
from terracemem.runtime import TerraceMemRuntime

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache"})
_SUPPORTED_EXTENSIONS = (
    MarkdownTreeParser.SUPPORTED_EXTENSIONS | DoclingParser.SUPPORTED_EXTENSIONS
)


def _collect_ingest_files(
    target: Path,
    *,
    recursive: bool,
    glob_pattern: str | None,
) -> list[Path]:
    if target.is_file():
        return [target]
    if glob_pattern:
        candidates = target.rglob(glob_pattern) if recursive else target.glob(glob_pattern)
    else:
        candidates = target.rglob("*") if recursive else target.iterdir()
    files: list[Path] = []
    for item in candidates:
        if not item.is_file():
            continue
        rel_parts = item.relative_to(target).parts
        if any(part in _SKIP_DIRS for part in rel_parts[:-1]):
            continue
        if not glob_pattern and item.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            continue
        files.append(item)
    return sorted(files)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="terracemem",
        description="TerraceMem: Trustworthy Agentic Retrieval & Bi-temporal Tiered Memory Engine",
    )
    parser.add_argument("--version", action="version", version=f"terracemem {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Start FastAPI (REST/SSE + Streamable HTTP /mcp + /ui Inspector).",
    )
    serve_cmd.add_argument("--host", type=str, default=None)
    serve_cmd.add_argument("--port", type=int, default=None)
    serve_cmd.add_argument("--reload", action="store_true")

    ingest_cmd = subparsers.add_parser(
        "ingest",
        help="Ingest a document file or directory into TerraceMem.",
    )
    ingest_cmd.add_argument("path", type=Path, help="File or directory path to ingest.")
    ingest_cmd.add_argument("--tenant", type=str, default="default")
    ingest_cmd.add_argument("--namespace", type=str, default="default")
    ingest_cmd.add_argument("--external-key", type=str, default=None)
    ingest_cmd.add_argument("--no-recursive", action="store_true", default=False)
    ingest_cmd.add_argument("--glob", type=str, default=None, help="Glob pattern (e.g. '*.md').")
    ingest_cmd.add_argument("--max-chunk-tokens", type=int, default=450)
    ingest_cmd.add_argument("--enrich", action="store_true", default=False)
    ingest_cmd.add_argument("--no-graph", action="store_true", default=False)
    ingest_cmd.add_argument("--skip-embeddings", action="store_true", default=False)
    ingest_cmd.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=False,
        help="Print structured JSON summary.",
    )

    mcp_cmd = subparsers.add_parser("mcp", help="Run standalone MCP server.")
    mcp_cmd.add_argument(
        "--stdio",
        action="store_true",
        default=True,
        help="Run over stdio transport for Claude Code / Codex local integration.",
    )

    worker_cmd = subparsers.add_parser(
        "worker",
        help="Run standalone PostgreSQL FOR UPDATE SKIP LOCKED Outbox worker.",
    )
    worker_cmd.add_argument("--poll-interval", type=float, default=1.0)

    subparsers.add_parser("info", help="Print resolved runtime configuration summary.")
    return parser


async def _run_ingest(
    path: Path,
    *,
    tenant: str,
    namespace: str,
    external_key: str | None,
    recursive: bool,
    glob_pattern: str | None,
    max_chunk_tokens: int,
    enrich: bool,
    no_graph: bool,
    skip_embeddings: bool,
    json_output: bool,
) -> int:
    if not path.exists():
        print(f"Error: path does not exist: {path}", file=sys.stderr)
        return 1

    files = _collect_ingest_files(path, recursive=recursive, glob_pattern=glob_pattern)
    if not files:
        print(f"Error: no supported files found at: {path}", file=sys.stderr)
        return 1

    is_dir = path.is_dir()
    rt = TerraceMemRuntime(get_settings())
    log_ctx: contextlib.AbstractContextManager[object] = (
        contextlib.redirect_stdout(sys.stderr) if json_output else contextlib.nullcontext()
    )
    succeeded: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    with log_ctx:
        await rt.startup()
        try:
            for file_path in files:
                key = (
                    external_key
                    if (external_key and not is_dir)
                    else (file_path.relative_to(path).as_posix() if is_dir else file_path.name)
                )
                try:
                    res = await rt.ingestion.ingest_file(
                        file_path,
                        external_key=key,
                        source_uri=str(file_path.resolve()),
                        tenant_id=tenant,
                        namespace=namespace,
                        max_chunk_tokens=max_chunk_tokens,
                        enable_enrichment=True if enrich else None,
                        enable_graph=False if no_graph else None,
                        skip_embeddings=skip_embeddings,
                    )
                    succeeded.append(res.model_dump(mode="json"))
                    if not json_output:
                        print(
                            f"[OK] {key} ({res.action}, v{res.version}, "
                            f"{res.section_count} sections, {res.chunk_count} chunks)"
                        )
                except Exception as exc:
                    failed.append({"path": str(file_path), "error": str(exc)})
                    if not json_output:
                        print(f"[ERR] {file_path}: {exc}", file=sys.stderr)
        finally:
            await rt.shutdown()

    if json_output:
        print(
            json.dumps(
                {
                    "tenant_id": tenant,
                    "namespace": namespace,
                    "total": len(files),
                    "succeeded": len(succeeded),
                    "failed": len(failed),
                    "results": succeeded,
                    "errors": failed,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(f"Summary: {len(succeeded)}/{len(files)} succeeded, {len(failed)} failed.")
    return 0 if not failed else 1


async def _run_worker(poll_interval: float) -> int:
    settings = get_settings().model_copy(update={"enable_background_worker": False})
    rt = TerraceMemRuntime(settings)
    await rt.startup()
    if rt.outbox_worker is None:
        print(
            "Error: PostgreSQL Outbox worker requires an active PostgreSQL connection.",
            file=sys.stderr,
        )
        await rt.shutdown()
        return 1

    rt.outbox_worker._poll_interval_seconds = max(0.1, poll_interval)
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, rt.outbox_worker.request_stop)

    try:
        await rt.outbox_worker.run_forever()
    finally:
        await rt.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "serve":
        uvicorn.run(
            "terracemem.api.app:create_app",
            factory=True,
            host=args.host or settings.host,
            port=args.port or settings.port,
            reload=args.reload,
            log_level=settings.log_level.lower(),
        )
        return 0

    if args.command == "ingest":
        return asyncio.run(
            _run_ingest(
                args.path,
                tenant=args.tenant,
                namespace=args.namespace,
                external_key=args.external_key,
                recursive=not args.no_recursive,
                glob_pattern=args.glob,
                max_chunk_tokens=args.max_chunk_tokens,
                enrich=args.enrich,
                no_graph=args.no_graph,
                skip_embeddings=args.skip_embeddings,
                json_output=args.json_output,
            )
        )

    if args.command == "mcp":
        server = create_mcp_server()
        server.run(transport="stdio")
        return 0

    if args.command == "worker":
        return asyncio.run(_run_worker(args.poll_interval))

    if args.command == "info":
        summary = {
            "version": __version__,
            "storage_backend": settings.storage_backend,
            "lexical_backend": settings.lexical_backend,
            "embedding_dim": settings.embedding_dim,
            "enable_write_time_enrichment": settings.enable_write_time_enrichment,
            "enable_graph_expansion": settings.enable_graph_expansion,
            "strict_citation_mode": settings.strict_citation_mode,
            "enable_inspector_ui": settings.enable_inspector_ui,
            "auth_enabled": bool(settings.api_keys.strip()),
        }
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
