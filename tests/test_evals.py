"""Tests for offline evaluation metrics, ablation runner, memory benchmark & eval reports API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evals.memory_benchmark import _load_longmemeval, run_memory_benchmark
from evals.metrics import (
    abstention_f1,
    answer_term_match,
    citation_validity,
    claim_faithfulness_lexical,
    false_invalidation_rate,
    mrr_at_k,
    ndcg_at_k,
    percentile_ms,
    prompt_token_reduction_pct,
    recall_at_k,
)
from evals.rag_ablation import run_rag_ablation
from evals.simulators import (
    SimulatedCrossEncoderReranker,
    SimulatedEvalLLM,
    SimulatedSemanticEmbeddingProvider,
    build_simulated_longmemeval_dataset,
    build_simulated_multihop_dataset,
    build_simulated_rgb_dataset,
)
from fastapi.testclient import TestClient

from terracemem.api.app import create_app
from terracemem.config import Settings


def test_eval_metric_calculators() -> None:
    assert recall_at_k(["a", "a", "b", "c"], ["b", "d"], k=3) == pytest.approx(0.5)
    assert mrr_at_k(["x", "b", "b"], ["b"], k=5) == pytest.approx(0.5)
    assert ndcg_at_k(["a", "a", "b"], ["a"], k=5) == pytest.approx(1.0)
    assert citation_validity(["c1", "c2"], ["c1", "c2", "c3"]) == pytest.approx(1.0)
    assert citation_validity(["c1", "fake"], ["c1"]) == pytest.approx(0.5)
    assert citation_validity([], ["c1"]) == 0.0

    f1, far = abstention_f1([(True, True), (True, False), (False, False), (False, False)])
    assert f1 == pytest.approx(2 / 3, rel=1e-4)
    assert far == pytest.approx(0.5)
    assert percentile_ms([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert prompt_token_reduction_pct(1000, 350) == pytest.approx(65.0)
    assert false_invalidation_rate(4, 1) == pytest.approx(0.25)

    ev_map = {
        "c1": "ParadeDB configures the jieba tokenizer on lexical_text for BM25.",
    }
    assert claim_faithfulness_lexical(
        [
            ("ParadeDB configures jieba tokenizer on lexical_text", ["c1"]),
            ("Quantum warp engine compiles Fortran shaders", ["c1"]),
        ],
        ev_map,
    ) == pytest.approx(0.5)
    assert claim_faithfulness_lexical([], ev_map) == 0.0

    assert answer_term_match("Uses DuckDB and Valkey", ["duckdb", "valkey"], require_all=True)
    assert not answer_term_match("Uses DuckDB only", ["duckdb", "valkey"], require_all=True)
    assert answer_term_match("Uses DuckDB only", ["duckdb", "valkey"], require_all=False)
    assert not answer_term_match("Uses DuckDB", [])


async def test_dry_run_rag_and_memory_evals_and_reports_endpoint(tmp_path: Path) -> None:
    dataset = Path("evals/datasets/tech_docs_hardset.json")
    rag_report = await run_rag_ablation(
        dataset_path=dataset,
        config_names=["B2", "B5"],
        output_dir=tmp_path,
        dry_run=True,
    )
    assert rag_report["benchmark"] == "rag_ablation"
    assert len(rag_report["results"]) == 2
    assert "faithfulness" in rag_report["results"][0]
    assert (tmp_path / "rag_ablation_latest.json").exists()
    assert (tmp_path / "rag_ablation_latest.md").exists()

    mem_report = await run_memory_benchmark(
        longmemeval_path=None,
        output_dir=tmp_path,
        dry_run=True,
    )
    assert mem_report["benchmark"] == "memory_benchmark"
    assert len(mem_report["results"]) == 4
    assert (tmp_path / "memory_benchmark_latest.json").exists()

    app = create_app(Settings(storage_backend="memory", eval_reports_dir=str(tmp_path)))
    with TestClient(app) as client:
        resp = client.get("/api/v1/eval-reports")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 2


async def test_simulated_live_rag_ablation_hardset_rgb_and_multihop(tmp_path: Path) -> None:
    embedder = SimulatedSemanticEmbeddingProvider(dim=256)
    reranker = SimulatedCrossEncoderReranker()

    # 1) Hardset with resume check
    llm_hard = SimulatedEvalLLM()
    hard_out = tmp_path / "hardset"
    hard_report = await run_rag_ablation(
        dataset_path=Path("evals/datasets/tech_docs_hardset.json"),
        config_names=["B2", "B5"],
        output_dir=hard_out,
        dry_run=False,
        llm=llm_hard,
        embedder=embedder,
        reranker=reranker,
        mode_label="simulated_live",
    )
    assert hard_report["mode"] == "simulated_live"
    assert llm_hard.structured_calls > 0
    by_cfg = {r["config"]: r for r in hard_report["results"]}
    assert by_cfg["B5"]["citation_validity"] == pytest.approx(1.0)
    assert by_cfg["B5"]["faithfulness"] > 0.7
    assert by_cfg["B5"]["abstention_f1"] > 0.5
    assert by_cfg["B5"]["avg_query_tokens"] > 0

    calls_before_resume = llm_hard.structured_calls
    resumed = await run_rag_ablation(
        dataset_path=Path("evals/datasets/tech_docs_hardset.json"),
        config_names=["B2", "B5"],
        output_dir=hard_out,
        dry_run=False,
        resume=True,
        llm=llm_hard,
        embedder=embedder,
        reranker=reranker,
        mode_label="simulated_live",
    )
    assert len(resumed["results"]) == 2
    assert llm_hard.structured_calls == calls_before_resume

    # 2) Simulated RGB dataset (noise robustness + negative rejection)
    rgb_path = tmp_path / "rgb.json"
    rgb_path.write_text(json.dumps(build_simulated_rgb_dataset()), encoding="utf-8")
    rgb_report = await run_rag_ablation(
        dataset_path=rgb_path,
        config_names=["B2", "B5"],
        output_dir=tmp_path / "rgb",
        dry_run=False,
        dataset_format="auto",
        llm=SimulatedEvalLLM(),
        embedder=embedder,
        reranker=reranker,
        mode_label="simulated_live",
    )
    assert rgb_report["dataset_format"] == "rgb"
    rgb_cfg = {r["config"]: r for r in rgb_report["results"]}
    assert rgb_cfg["B5"]["abstention_f1"] > 0.5
    assert rgb_cfg["B5"]["false_answer_rate"] <= rgb_cfg["B2"]["false_answer_rate"]

    # 3) Simulated MultiHop-RAG dataset
    mh_path = tmp_path / "multihop.json"
    mh_path.write_text(json.dumps(build_simulated_multihop_dataset()), encoding="utf-8")
    mh_report = await run_rag_ablation(
        dataset_path=mh_path,
        config_names=["B2", "B5"],
        output_dir=tmp_path / "multihop",
        dry_run=False,
        dataset_format="auto",
        llm=SimulatedEvalLLM(),
        embedder=embedder,
        reranker=reranker,
        mode_label="simulated_live",
    )
    assert mh_report["dataset_format"] == "multihop"
    mh_cfg = {r["config"]: r for r in mh_report["results"]}
    assert mh_cfg["B5"]["recall_at_5"] > 0.5
    assert mh_cfg["B5"]["faithfulness"] > 0.5


async def test_simulated_live_longmemeval_benchmark_and_stratified_sampling(tmp_path: Path) -> None:
    lme_path = tmp_path / "longmemeval_s.json"
    lme_path.write_text(json.dumps(build_simulated_longmemeval_dataset()), encoding="utf-8")

    sampled = _load_longmemeval(lme_path, limit=6, stratified=True)
    assert len(sampled) == 6
    assert len({c.category for c in sampled}) >= 4

    llm = SimulatedEvalLLM()
    embedder = SimulatedSemanticEmbeddingProvider(dim=256)
    report = await run_memory_benchmark(
        longmemeval_path=lme_path,
        output_dir=tmp_path / "mem",
        dry_run=False,
        llm=llm,
        embedder=embedder,
        mode_label="simulated_live",
    )
    assert report["dataset"] == "LongMemEval-S"
    assert report["mode"] == "simulated_live"
    assert llm.text_calls > 0
    assert llm.structured_calls > 0

    by_base = {r["baseline"]: r for r in report["results"]}
    assert by_base["M3"]["knowledge_update_accuracy"] > by_base["M0"]["knowledge_update_accuracy"]
    assert by_base["M3"]["knowledge_update_accuracy"] > by_base["M2"]["knowledge_update_accuracy"]
    assert by_base["M3"]["token_reduction_pct"] > 0.0
    assert by_base["M3"]["false_invalidation_rate"] == pytest.approx(0.0)
