"""Reproducible 7-group Agentic RAG ablation suite (B0..B5 + B_kw_only).

Supports ``hardset``, ``rgb``, and ``multihop`` (MultiHop-RAG) datasets in
``--dry-run``, ``--simulate``, and ``--live`` modes with Faithfulness scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

try:
    from evals.metrics import (
        abstention_f1,
        answer_term_match,
        citation_validity,
        claim_faithfulness_lexical,
        mrr_at_k,
        ndcg_at_k,
        percentile_ms,
        recall_at_k,
    )
    from evals.simulators import (
        SimulatedCrossEncoderReranker,
        SimulatedEvalLLM,
        SimulatedSemanticEmbeddingProvider,
        build_simulated_multihop_dataset,
        build_simulated_rgb_dataset,
    )
except ModuleNotFoundError:
    from metrics import (
        abstention_f1,
        answer_term_match,
        citation_validity,
        claim_faithfulness_lexical,
        mrr_at_k,
        ndcg_at_k,
        percentile_ms,
        recall_at_k,
    )
    from simulators import (
        SimulatedCrossEncoderReranker,
        SimulatedEvalLLM,
        SimulatedSemanticEmbeddingProvider,
        build_simulated_multihop_dataset,
        build_simulated_rgb_dataset,
    )

from terracemem.config import Settings
from terracemem.db.repositories import RetrievalMode
from terracemem.domain.models import ChunkRecord, ParsedDocument, RagDecisionStatus, RetrievalFilter
from terracemem.llm.providers import EmbeddingProvider, LLMProvider, RerankerProvider
from terracemem.rag.fsm import RagRequest
from terracemem.runtime import TerraceMemRuntime
from terracemem.utils.ids import new_uuid7
from terracemem.utils.tokens import estimate_tokens

DatasetFormat = Literal["auto", "hardset", "rgb", "multihop"]


class _FaithfulnessJudgeDraft(BaseModel):
    supported_claims: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)
    score: float = Field(default=0.0, ge=0.0, le=1.0)


@dataclass(frozen=True)
class AblationConfig:
    """Configuration defining one row of the 7-group RAG ablation matrix."""

    name: str
    flat_chunking: bool
    retrieval_mode: RetrievalMode
    enable_enrichment: bool
    skip_embeddings: bool
    enable_rerank: bool
    enable_parent_expand: bool
    enable_graph: bool
    enable_outline_nav: bool
    enable_crag: bool
    strict_citation: bool


ABLATION_MATRIX: dict[str, AblationConfig] = {
    "B0": AblationConfig(
        name="B0",
        flat_chunking=True,
        retrieval_mode="dense_only",
        enable_enrichment=False,
        skip_embeddings=False,
        enable_rerank=False,
        enable_parent_expand=False,
        enable_graph=False,
        enable_outline_nav=False,
        enable_crag=False,
        strict_citation=False,
    ),
    "B1": AblationConfig(
        name="B1",
        flat_chunking=False,
        retrieval_mode="dense_only",
        enable_enrichment=False,
        skip_embeddings=False,
        enable_rerank=False,
        enable_parent_expand=False,
        enable_graph=False,
        enable_outline_nav=False,
        enable_crag=False,
        strict_citation=False,
    ),
    "B_kw_only": AblationConfig(
        name="B_kw_only",
        flat_chunking=False,
        retrieval_mode="lexical_only",
        enable_enrichment=True,
        skip_embeddings=True,
        enable_rerank=False,
        enable_parent_expand=False,
        enable_graph=False,
        enable_outline_nav=False,
        enable_crag=False,
        strict_citation=False,
    ),
    "B2": AblationConfig(
        name="B2",
        flat_chunking=False,
        retrieval_mode="hybrid",
        enable_enrichment=False,
        skip_embeddings=False,
        enable_rerank=False,
        enable_parent_expand=False,
        enable_graph=False,
        enable_outline_nav=False,
        enable_crag=False,
        strict_citation=False,
    ),
    "B3": AblationConfig(
        name="B3",
        flat_chunking=False,
        retrieval_mode="hybrid",
        enable_enrichment=False,
        skip_embeddings=False,
        enable_rerank=True,
        enable_parent_expand=True,
        enable_graph=False,
        enable_outline_nav=False,
        enable_crag=False,
        strict_citation=False,
    ),
    "B4": AblationConfig(
        name="B4",
        flat_chunking=False,
        retrieval_mode="hybrid",
        enable_enrichment=True,
        skip_embeddings=False,
        enable_rerank=True,
        enable_parent_expand=True,
        enable_graph=True,
        enable_outline_nav=True,
        enable_crag=False,
        strict_citation=False,
    ),
    "B5": AblationConfig(
        name="B5",
        flat_chunking=False,
        retrieval_mode="hybrid",
        enable_enrichment=True,
        skip_embeddings=False,
        enable_rerank=True,
        enable_parent_expand=True,
        enable_graph=True,
        enable_outline_nav=True,
        enable_crag=True,
        strict_citation=True,
    ),
}

_DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "tech_docs_hardset.json"


def _read_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").strip()
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _balanced_limit(queries: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0 or len(queries) <= limit:
        return queries
    ans = [q for q in queries if q.get("answerable")]
    unans = [q for q in queries if not q.get("answerable")]
    if not ans or not unans:
        return queries[:limit]
    selected: list[dict[str, Any]] = []
    i = 0
    while len(selected) < limit and (i < len(ans) or i < len(unans)):
        if i < len(ans) and len(selected) < limit:
            selected.append(ans[i])
        if i < len(unans) and len(selected) < limit:
            selected.append(unans[i])
        i += 1
    return selected


def _normalize_rgb(raw_items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    passage_to_key: dict[str, str] = {}
    documents: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []

    def ensure_doc(passage: str) -> str:
        clean = passage.strip()
        if clean not in passage_to_key:
            key = f"rgb_doc_{len(passage_to_key) + 1:04d}"
            passage_to_key[clean] = key
            documents.append(
                {
                    "external_key": key,
                    "title": f"RGB Passage {len(passage_to_key)}",
                    "content": f"# RGB Passage {len(passage_to_key)}\n\n{clean}",
                }
            )
        return passage_to_key[clean]

    for idx, item in enumerate(raw_items, start=1):
        positives = [str(p) for p in item.get("positive", []) if str(p).strip()]
        negatives = [str(n) for n in item.get("negative", []) if str(n).strip()]
        rel_keys = [ensure_doc(p) for p in positives]
        for neg in negatives:
            ensure_doc(neg)
        answerable = bool(positives)
        raw_ans = item.get("answer", [])
        if isinstance(raw_ans, list):
            expected = [str(a) for a in raw_ans if str(a).strip()]
        else:
            expected = [str(raw_ans)] if str(raw_ans).strip() else []
        queries.append(
            {
                "id": str(item.get("id", f"rgb_{idx:03d}")),
                "category": "noise_robust" if answerable else "negative_rejection",
                "question": str(item.get("query", "")),
                "answerable": answerable,
                "expected_terms": expected if answerable else [],
                "relevant_external_keys": list(dict.fromkeys(rel_keys)),
            }
        )
    return {"name": name, "format": "rgb", "documents": documents, "queries": queries}


def _normalize_multihop(raw_data: Any, name: str) -> dict[str, Any]:
    if isinstance(raw_data, dict):
        corpus = list(raw_data.get("corpus", []))
        raw_queries = list(raw_data.get("queries", []))
    else:
        corpus = []
        raw_queries = list(raw_data)

    title_to_key: dict[str, str] = {}
    documents: list[dict[str, Any]] = []
    for idx, art in enumerate(corpus, start=1):
        title = str(art.get("title", f"Article {idx}")).strip()
        body = str(art.get("body", "")).strip()
        key = str(art.get("url") or f"mh_doc_{idx:04d}")
        title_to_key[title] = key
        documents.append(
            {
                "external_key": key,
                "title": title,
                "content": f"# {title}\n\n{body}",
            }
        )

    queries: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_queries, start=1):
        q_type = str(item.get("question_type", "inference_query"))
        ev_list = item.get("evidence_list", []) or []
        rel_keys: list[str] = []
        for ev in ev_list:
            ev_title = str(ev.get("title", "")).strip()
            ev_fact = str(ev.get("fact", "")).strip()
            if ev_title in title_to_key:
                rel_keys.append(title_to_key[ev_title])
            elif ev_title and ev_fact:
                key = f"mh_ev_{len(title_to_key) + 1:04d}"
                title_to_key[ev_title] = key
                documents.append(
                    {
                        "external_key": key,
                        "title": ev_title,
                        "content": f"# {ev_title}\n\n{ev_fact}",
                    }
                )
                rel_keys.append(key)
        answerable = q_type != "null_query" and bool(rel_keys)
        ans = str(item.get("answer", "")).strip()
        queries.append(
            {
                "id": str(item.get("id", f"mh_{idx:03d}")),
                "category": q_type,
                "question": str(item.get("query", "")),
                "answerable": answerable,
                "expected_terms": [ans] if (answerable and ans) else [],
                "relevant_external_keys": list(dict.fromkeys(rel_keys)),
            }
        )
    return {"name": name, "format": "multihop", "documents": documents, "queries": queries}


def load_rag_dataset(
    dataset_path: Path,
    *,
    dataset_format: DatasetFormat = "auto",
    limit: int | None = None,
) -> dict[str, Any]:
    """Load and normalize a hardset, RGB, or MultiHop-RAG dataset file."""
    raw = _read_json_or_jsonl(dataset_path)
    resolved = dataset_format
    if resolved == "auto":
        if isinstance(raw, dict) and "documents" in raw and "queries" in raw:
            resolved = "hardset"
        elif isinstance(raw, dict) and "corpus" in raw and "queries" in raw:
            resolved = "multihop"
        elif isinstance(raw, list) and raw:
            first = raw[0]
            if isinstance(first, dict) and "evidence_list" in first:
                resolved = "multihop"
            elif isinstance(first, dict) and ("positive" in first or "negative" in first):
                resolved = "rgb"
            else:
                resolved = "hardset"
        else:
            resolved = "hardset"

    if resolved == "rgb":
        normalized = _normalize_rgb(raw if isinstance(raw, list) else [], dataset_path.stem)
    elif resolved == "multihop":
        normalized = _normalize_multihop(raw, dataset_path.stem)
    else:
        normalized = {
            "name": str(raw.get("name", dataset_path.stem)),
            "format": "hardset",
            "documents": list(raw["documents"]),
            "queries": list(raw["queries"]),
        }
    normalized["queries"] = _balanced_limit(normalized["queries"], limit)
    return normalized


def _make_flat_document(
    *,
    external_key: str,
    title: str,
    content: str,
    chunk_chars: int = 240,
) -> ParsedDocument:
    """Naive fixed-window flat chunker used strictly for B0 baseline comparison."""
    doc_id = new_uuid7()
    cleaned = content.replace("#", "").strip()
    chunks: list[ChunkRecord] = []
    for idx, start in enumerate(range(0, len(cleaned), chunk_chars)):
        piece = cleaned[start : start + chunk_chars].strip()
        if not piece:
            continue
        chunks.append(
            ChunkRecord(
                document_id=doc_id,
                section_id=None,
                chunk_index=idx,
                raw_text=piece,
                contextual_text=piece,
                token_count=estimate_tokens(piece),
            )
        )
    return ParsedDocument(
        id=doc_id,
        external_key=external_key,
        title=title,
        content_hash=f"flat:{hash(content)}",
        sections=[],
        chunks=chunks,
    )


async def _score_faithfulness(
    *,
    claims: list[tuple[str, list[str]]],
    evidence_by_id: dict[str, str],
    llm: LLMProvider,
    use_llm_judge: bool,
) -> float:
    if not claims:
        return 0.0
    if use_llm_judge and llm.is_configured:
        try:
            claim_lines = "\n".join(f"- {stmt}" for stmt, _ in claims)
            cited_set = list(dict.fromkeys(cid for _, cids in claims for cid in cids))
            ev_text = "\n\n".join(
                f"[{cid}] {evidence_by_id[cid]}" for cid in cited_set if cid in evidence_by_id
            )
            res = await llm.complete_structured(
                [
                    {
                        "role": "system",
                        "content": (
                            "Score faithfulness: fraction of claims strictly entailed by "
                            "the cited evidence snippets."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Claims:\n{claim_lines}\n\nEvidence:\n{ev_text}",
                    },
                ],
                _FaithfulnessJudgeDraft,
                use_fast_model=True,
                max_tokens=160,
            )
            return max(0.0, min(1.0, float(res.parsed.score)))
        except Exception:
            pass
    return claim_faithfulness_lexical(claims, evidence_by_id)


async def run_rag_ablation(
    *,
    dataset_path: Path,
    config_names: list[str],
    output_dir: Path,
    dry_run: bool = True,
    resume: bool = False,
    dataset_format: DatasetFormat = "auto",
    limit: int | None = None,
    llm: LLMProvider | None = None,
    embedder: EmbeddingProvider | None = None,
    reranker: RerankerProvider | None = None,
    mode_label: str | None = None,
) -> dict[str, Any]:
    normalized = load_rag_dataset(dataset_path, dataset_format=dataset_format, limit=limit)
    docs = normalized["documents"]
    queries = normalized["queries"]

    output_dir.mkdir(parents=True, exist_ok=True)
    json_out = output_dir / "rag_ablation_latest.json"
    md_out = output_dir / "rag_ablation_latest.md"

    existing_by_name: dict[str, dict[str, Any]] = {}
    if resume and json_out.exists():
        prev = json.loads(json_out.read_text(encoding="utf-8"))
        for row in prev.get("results", []):
            existing_by_name[str(row["config"])] = row

    injected_sim = llm is not None or embedder is not None or reranker is not None
    if dry_run:
        settings = Settings(
            storage_backend="memory",
            llm_api_key="",
            embedding_api_key="",
            reranker_enabled=False,
        )
    elif injected_sim:
        emb_dim = int(getattr(embedder, "dim", 256)) if embedder is not None else 256
        settings = Settings(
            storage_backend="memory",
            embedding_dim=emb_dim,
            reranker_enabled=reranker is not None,
        )
    else:
        settings = Settings()

    runtime = TerraceMemRuntime(settings, llm=llm, embedder=embedder, reranker=reranker)
    await runtime.startup()

    results: list[dict[str, Any]] = []
    try:
        for cfg_name in config_names:
            if resume and cfg_name in existing_by_name:
                results.append(existing_by_name[cfg_name])
                continue

            cfg = ABLATION_MATRIX[cfg_name]
            namespace = f"eval_{cfg.name.lower()}"
            doc_id_to_ext_key: dict[str, str] = {}
            ingest_tokens = 0

            for doc in docs:
                ext_key = str(doc["external_key"])
                title = str(doc["title"])
                content = str(doc["content"])
                ingest_tokens += estimate_tokens(content)

                if cfg.flat_chunking:
                    parsed = _make_flat_document(
                        external_key=ext_key,
                        title=title,
                        content=content,
                    )
                    res = await runtime.ingestion.ingest_parsed(
                        parsed,
                        namespace=namespace,
                        enable_enrichment=False,
                        enable_graph=False,
                        skip_embeddings=cfg.skip_embeddings,
                    )
                else:
                    res = await runtime.ingestion.ingest_text(
                        content,
                        title=title,
                        external_key=ext_key,
                        namespace=namespace,
                        max_chunk_tokens=180,
                        enable_enrichment=cfg.enable_enrichment,
                        enable_graph=cfg.enable_graph,
                        skip_embeddings=cfg.skip_embeddings,
                    )
                doc_id_to_ext_key[str(res.document_id)] = ext_key

            recall5_scores: list[float] = []
            recall10_scores: list[float] = []
            mrr10_scores: list[float] = []
            ndcg10_scores: list[float] = []
            cit_scores: list[float] = []
            faith_scores: list[float] = []
            abstain_pairs: list[tuple[bool, bool]] = []
            latencies_ms: list[float] = []
            query_tokens: list[int] = []
            term_hits = 0
            answerable_count = 0

            for q in queries:
                question = str(q["question"])
                answerable = bool(q["answerable"])
                rel_keys = [str(k) for k in q.get("relevant_external_keys", [])]
                expected_terms = [str(t) for t in q.get("expected_terms", [])]

                t0 = time.monotonic()
                search_res = await runtime.retrieval.search(
                    question,
                    RetrievalFilter(namespace=namespace),
                    mode=cfg.retrieval_mode,
                    top_k=10,
                    enable_graph=cfg.enable_graph,
                    enable_rerank=cfg.enable_rerank,
                    enable_parent_expand=cfg.enable_parent_expand,
                )
                rag_res = await runtime.rag.run(
                    RagRequest(
                        question=question,
                        namespace=namespace,
                        top_k=6,
                        retrieval_mode=cfg.retrieval_mode,
                        enable_rerank=cfg.enable_rerank,
                        enable_parent_expand=cfg.enable_parent_expand,
                        enable_graph_expansion=cfg.enable_graph,
                        enable_outline_navigation=cfg.enable_outline_nav,
                        enable_crag=cfg.enable_crag,
                        strict_citation_mode=cfg.strict_citation,
                        channel="eval",
                    )
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                trace = await runtime.trace_repo.get_trace(rag_res.trace_id)
                total_tok = (
                    trace.total_prompt_tokens + trace.total_completion_tokens
                    if trace is not None
                    else 0
                )
                if total_tok > 0:
                    query_tokens.append(total_tok)
                else:
                    query_tokens.append(
                        estimate_tokens(question)
                        + sum(estimate_tokens(ev.raw_text) for ev in search_res.evidence)
                    )

                retrieved_ext_keys = [
                    doc_id_to_ext_key.get(str(ev.document_id), "") for ev in search_res.evidence
                ]
                if answerable and rel_keys:
                    answerable_count += 1
                    recall5_scores.append(recall_at_k(retrieved_ext_keys, rel_keys, 5))
                    recall10_scores.append(recall_at_k(retrieved_ext_keys, rel_keys, 10))
                    mrr10_scores.append(mrr_at_k(retrieved_ext_keys, rel_keys, 10))
                    ndcg10_scores.append(ndcg_at_k(retrieved_ext_keys, rel_keys, 10))

                    if rag_res.status == RagDecisionStatus.ANSWERED:
                        allowed: list[str] = []
                        if trace is not None:
                            for sp in trace.spans:
                                if sp.node_name == "rerank_and_expand":
                                    raw_ids = sp.output_meta.get("chunk_ids", [])
                                    allowed = [str(cid) for cid in raw_ids]
                        if not allowed:
                            allowed = [str(ev.chunk_id) for ev in search_res.evidence]
                        cited = [str(c.chunk_id) for c in rag_res.citations]
                        cit_scores.append(citation_validity(cited, allowed))

                        evidence_by_id = {
                            str(ev.chunk_id): (ev.expanded_text or ev.raw_text)
                            for ev in search_res.evidence
                        }
                        for cit in rag_res.citations:
                            if cit.quote and str(cit.chunk_id) not in evidence_by_id:
                                evidence_by_id[str(cit.chunk_id)] = cit.quote
                        claim_pairs = (
                            [
                                (cl.statement, [str(cid) for cid in cl.cited_chunk_ids])
                                for cl in rag_res.claims
                            ]
                            if rag_res.claims
                            else [(rag_res.answer, cited)]
                        )
                        faith_scores.append(
                            await _score_faithfulness(
                                claims=claim_pairs,
                                evidence_by_id=evidence_by_id,
                                llm=runtime.llm,
                                use_llm_judge=not dry_run,
                            )
                        )
                        if answer_term_match(rag_res.answer, expected_terms):
                            term_hits += 1
                    else:
                        cit_scores.append(0.0)
                        faith_scores.append(0.0)

                did_abstain = rag_res.status == RagDecisionStatus.ABSTAINED
                abstain_pairs.append((not answerable, did_abstain))

            abs_f1, far = abstention_f1(abstain_pairs)
            row_summary = {
                "config": cfg.name,
                "queries_evaluated": len(queries),
                "recall_at_5": round(sum(recall5_scores) / max(1, len(recall5_scores)), 4),
                "recall_at_10": round(sum(recall10_scores) / max(1, len(recall10_scores)), 4),
                "mrr_at_10": round(sum(mrr10_scores) / max(1, len(mrr10_scores)), 4),
                "ndcg_at_10": round(sum(ndcg10_scores) / max(1, len(ndcg10_scores)), 4),
                "citation_validity": round(sum(cit_scores) / max(1, len(cit_scores)), 4),
                "faithfulness": round(sum(faith_scores) / max(1, len(faith_scores)), 4),
                "answer_term_match": round(term_hits / max(1, answerable_count), 4),
                "abstention_f1": round(abs_f1, 4),
                "false_answer_rate": round(far, 4),
                "p50_latency_ms": round(percentile_ms(latencies_ms, 50), 2),
                "p95_latency_ms": round(percentile_ms(latencies_ms, 95), 2),
                "avg_ingest_tokens": round(ingest_tokens / max(1, len(docs)), 1),
                "avg_query_tokens": round(sum(query_tokens) / max(1, len(query_tokens)), 1),
            }
            results.append(row_summary)

        resolved_mode = mode_label or ("dry_run_deterministic" if dry_run else "live_llm")
        report = {
            "benchmark": "rag_ablation",
            "dataset": normalized["name"],
            "dataset_format": normalized["format"],
            "mode": resolved_mode,
            "query_count": len(queries),
            "results": results,
        }
        json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        md_out.write_text(_render_markdown(report), encoding="utf-8")
        return report
    finally:
        await runtime.shutdown()


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# TerraceMem RAG Ablation Report ({report['dataset']} — {report['mode']})",
        "",
        (
            "| Config | Recall@5 | MRR@10 | NDCG@10 | Citation Validity | Faithfulness "
            "| Term Match | Abstention F1 | FAR | P95 (ms) |"
        ),
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| `{r['config']}` "
            f"| {r['recall_at_5']:.3f} "
            f"| {r['mrr_at_10']:.3f} "
            f"| {r['ndcg_at_10']:.3f} "
            f"| {r['citation_validity']:.3f} "
            f"| {r.get('faithfulness', 0.0):.3f} "
            f"| {r['answer_term_match']:.3f} "
            f"| {r['abstention_f1']:.3f} "
            f"| {r['false_answer_rate']:.3f} "
            f"| {r['p95_latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run TerraceMem 7-group RAG ablation.")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument(
        "--format",
        dest="dataset_format",
        choices=("auto", "hardset", "rgb", "multihop"),
        default="auto",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--configs", type=str, default="B0,B1,B_kw_only,B2,B3,B4,B5")
    parser.add_argument("--output-dir", type=Path, default=Path("evals/reports"))
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument("--live", action="store_true", help="Use configured LLM/Embedding APIs.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run simulated live evaluation offline with deterministic mock providers.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg_names = [c.strip() for c in args.configs.split(",") if c.strip() in ABLATION_MATRIX]
    if not cfg_names:
        print("Error: no valid configs selected.", file=sys.stderr)
        return 1

    dataset_path = args.dataset
    tmp_file: Path | None = None
    try:
        if args.simulate and dataset_path == _DEFAULT_DATASET:
            if args.dataset_format == "rgb":
                tmp_file = args.output_dir / "_sim_rgb.json"
                args.output_dir.mkdir(parents=True, exist_ok=True)
                tmp_file.write_text(
                    json.dumps(build_simulated_rgb_dataset(), ensure_ascii=False),
                    encoding="utf-8",
                )
                dataset_path = tmp_file
            elif args.dataset_format == "multihop":
                tmp_file = args.output_dir / "_sim_multihop.json"
                args.output_dir.mkdir(parents=True, exist_ok=True)
                tmp_file.write_text(
                    json.dumps(build_simulated_multihop_dataset(), ensure_ascii=False),
                    encoding="utf-8",
                )
                dataset_path = tmp_file

        if args.simulate:
            report = asyncio.run(
                run_rag_ablation(
                    dataset_path=dataset_path,
                    config_names=cfg_names,
                    output_dir=args.output_dir,
                    dry_run=False,
                    resume=args.resume,
                    dataset_format=args.dataset_format,
                    limit=args.limit,
                    llm=SimulatedEvalLLM(),
                    embedder=SimulatedSemanticEmbeddingProvider(dim=256),
                    reranker=SimulatedCrossEncoderReranker(),
                    mode_label="simulated_live",
                )
            )
        else:
            use_dry = not args.live
            report = asyncio.run(
                run_rag_ablation(
                    dataset_path=dataset_path,
                    config_names=cfg_names,
                    output_dir=args.output_dir,
                    dry_run=use_dry,
                    resume=args.resume,
                    dataset_format=args.dataset_format,
                    limit=args.limit,
                )
            )
        print(_render_markdown(report))
        return 0
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
