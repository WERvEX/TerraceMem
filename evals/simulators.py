"""Deterministic simulated LLM/Embedding/Reranker providers & benchmark dataset builders.

Allows exercising ``--live`` RAG ablation (hardset / RGB / MultiHop-RAG) and
bi-temporal memory benchmarks (LongMemEval-S) completely offline with zero API cost.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import jieba
from pydantic import BaseModel

from terracemem.domain.models import (
    EpistemicModality,
    MemoryResolutionAction,
    MemoryType,
    SufficiencyVerdict,
)
from terracemem.llm.providers import LLMTextResult, LLMUsage, StructuredLLMResult

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "are",
        "was",
        "were",
        "will",
        "can",
        "not",
        "but",
        "have",
        "has",
        "had",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "does",
        "did",
        "is",
        "be",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "as",
        "an",
        "or",
        "it",
        "its",
        "my",
        "our",
        "your",
        "their",
        "we",
        "me",
        "do",
        "am",
        "currently",
        "right",
        "now",
        "please",
        "tell",
        "about",
        "there",
        "been",
        "use",
        "used",
        "uses",
        "using",
        "many",
        "much",
        "any",
        "some",
        "also",
        "just",
        "very",
        "here",
        "then",
        "的",
        "了",
        "在",
        "是",
        "和",
        "与",
        "为",
        "什么",
        "哪些",
        "如何",
        "怎么",
        "请问",
        "吗",
        "呢",
        "我",
        "我们",
        "现在",
        "当前",
    }
)
_PUNCT_RE = re.compile(r"^[\s`~!@#$%^&*()_+\-=\[\]{}|;':\",./<>?，。！？；：（）【】、]+$")
_CODE_IDENT_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b|\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+|\n+")
_SLOT_TAG_RE = re.compile(r"\[slot:([a-zA-Z0-9_.-]+)\]")
_EVIDENCE_BLOCK_RE = re.compile(
    r"\[chunk_id=([^\s\]]+)[^\]]*\]\n(.*?)(?=\n\n\[chunk_id=|\Z)",
    re.DOTALL,
)
_SUFF_BLOCK_RE = re.compile(r"\[([^\s\]]+)\]\s*(.*?)(?=\n\n\[|\Z)", re.DOTALL)

_SYNONYM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "loc_residence",
        (
            "live",
            "lives",
            "living",
            "relocated",
            "moved",
            "residence",
            "city",
            "住",
            "搬到",
            "现居",
        ),
    ),
    (
        "tech_db",
        (
            "database",
            "db",
            "postgresql",
            "postgres",
            "duckdb",
            "mysql",
            "sqlite",
            "mongodb",
            "数据库",
        ),
    ),
    ("tech_cache", ("cache", "redis", "valkey", "memcached", "缓存")),
    ("net_retry", ("retry", "retries", "backoff", "jitter", "interval", "重试")),
    ("sec_token", ("token", "jwt", "eddsa", "eddsajwt", "auth", "令牌", "认证")),
    ("tech_framework", ("framework", "fastapi", "flask", "django", "react", "框架")),
    ("tool_editor", ("editor", "neovim", "vim", "vscode", "emacs", "编辑器")),
    (
        "pref_coffee",
        ("coffee", "espresso", "latte", "oat", "cappuccino", "americano", "咖啡", "拿铁"),
    ),
    ("pref_drink", ("tea", "matcha", "oolong", "drink", "beverage")),
    ("user_pet", ("dog", "cat", "pet", "puppy", "named", "宠物")),
    ("user_lang", ("language", "python", "rust", "typescript", "golang", "编程语言")),
    ("user_tz", ("timezone", "utc", "pst", "est", "gmt", "时区")),
    ("user_role", ("role", "engineer", "architect", "manager", "lead", "职位")),
    ("user_sport", ("sport", "badminton", "tennis", "running", "cycling", "swimming")),
    ("proj_region", ("region", "aws", "us-east", "us-west", "eu-central", "ap-southeast")),
    ("proj_deadline", ("deadline", "launch", "ship", "release", "target")),
    ("user_airline", ("airline", "flight", "delta", "united", "ana", "carrier")),
    ("user_commute", ("commute", "subway", "bike", "train", "bus", "drive")),
    ("user_gym", ("gym", "workout", "fitness", "bench", "squat", "yoga")),
    ("user_music", ("music", "jazz", "classical", "rock", "playlist", "album")),
)
_TOKEN_TO_CONCEPT: dict[str, str] = {
    term: concept for concept, terms in _SYNONYM_GROUPS for term in terms
}

_NATURAL_SLOT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "project.db",
        ("postgresql", "postgres", "mysql", "sqlite", "duckdb", "mongodb", "database", "数据库"),
    ),
    ("project.cache", ("redis", "valkey", "memcached", "缓存")),
    ("project.framework", ("fastapi", "django", "flask", "react", "nextjs", "framework", "框架")),
    (
        "project.region",
        (
            "us-east-1",
            "us-west-2",
            "eu-central-1",
            "ap-southeast-1",
            "cloud region",
            "aws region",
        ),
    ),
    ("project.deadline", ("deadline", "launch date", "ship date", "release date")),
    (
        "user.location",
        ("live in", "lives in", "moved to", "relocated to", "based in", "住在", "搬到", "现居"),
    ),
    ("user.coffee", ("coffee", "espresso", "latte", "cappuccino", "americano", "cold brew")),
    ("user.pet", ("my dog", "my cat", "adopted a dog", "adopted a cat", "pet named", "renamed my")),
    (
        "user.language",
        ("python", "typescript", "rust", "golang", "java", "programming language", "语言"),
    ),
    ("user.editor", ("vscode", "neovim", "vim", "cursor", "emacs", "intellij", "editor", "编辑器")),
    ("user.timezone", ("timezone", "utc+", "utc-", "pst", "est", "gmt+", "时区")),
    (
        "user.role",
        (
            "promoted to",
            "work as",
            "my role is",
            "job title",
            "engineer",
            "architect",
            "manager",
            "职位",
        ),
    ),
    (
        "user.sport",
        (
            "favorite sport",
            "play badminton",
            "play tennis",
            "switched to swimming",
            "switched to cycling",
        ),
    ),
    ("user.airline", ("airline", "prefer flying", "always fly")),
    (
        "user.commute",
        ("commute by", "take the subway", "bike to work", "drive to work", "take the train"),
    ),
    ("user.music", ("listen to", "favorite genre", "music taste")),
)
_HYPOTHETICAL_CUES = (
    "maybe ",
    "what if",
    "suppose ",
    "hypothetically",
    "might ",
    "could consider",
    "perhaps ",
    "thinking about",
    "considering ",
    "假设",
    "如果",
    "假如",
    "或许",
    "说不定",
    "考虑以后",
)
_REPORTED_CUES = ("someone said", "rumor", "heard that", "allegedly", "听说", "据说", "传闻")
_QUESTION_PREFIXES = (
    "what ",
    "why ",
    "how ",
    "when ",
    "where ",
    "could ",
    "should ",
    "would ",
    "did ",
    "do ",
    "is ",
    "are ",
)
_CONSTRAINT_CUES = (
    "must ",
    "never ",
    "always ",
    "do not ",
    "don't ",
    "forbid",
    "prohibit",
    "必须",
    "禁止",
    "绝不",
    "严禁",
    "不得",
)
_PREFERENCE_CUES = (
    "prefer ",
    "favorite",
    "like ",
    "love ",
    "dislike",
    "drink ",
    "order ",
    "偏好",
    "喜欢",
)
_ABSTAIN_CUES = (
    "cannot confirm",
    "can't confirm",
    "insufficient",
    "not confirmed",
    "no confirmed",
    "unknown",
    "not mentioned",
    "unable to determine",
    "did not switch",
    "no record",
    "not sure",
)
_CHITCHAT_RE = re.compile(
    r"^(hi|hello|hey|thanks|thank you|ok|okay|got it|sounds good|sure)[!. ]*$",
    re.I,
)


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in jieba.cut_for_search(text):
        tok = raw.strip().lower()
        if not tok or _PUNCT_RE.match(tok) or tok in _STOPWORDS:
            continue
        if len(tok) >= 2 or tok.isdigit():
            out.append(tok)
    return out


def _canonical_features(text: str) -> list[str]:
    toks = _tokens(text)
    feats: list[str] = []
    for tok in toks:
        feats.append(tok)
        concept = _TOKEN_TO_CONCEPT.get(tok)
        if concept is not None:
            feats.append(f"concept:{concept}")
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                feats.append(f"tri:{tok[i : i + 3]}")
    return feats


def _overlap_ratio(query: str, text: str) -> float:
    q_toks = set(_tokens(query))
    if not q_toks:
        return 0.0
    t_low = text.lower()
    t_toks = set(_tokens(text))
    hits = sum(1 for tok in q_toks if tok in t_toks or (len(tok) >= 3 and tok in t_low))
    return hits / len(q_toks)


class SimulatedSemanticEmbeddingProvider:
    """Deterministic local embedding provider with synonym-concept alignment."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def is_configured(self) -> bool:
        return True

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            features = _canonical_features(text)
            if not features:
                vectors.append(vec)
                continue
            for feat in features:
                if feat.startswith("concept:"):
                    weight = 2.6
                elif feat.startswith("tri:"):
                    weight = 0.35
                else:
                    weight = 1.2
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class SimulatedCrossEncoderReranker:
    """Deterministic reranker approximating joint query-passage cross-encoding."""

    async def rerank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        q_toks = _tokens(query)
        q_set = set(q_toks)
        q_concepts = {_TOKEN_TO_CONCEPT[t] for t in q_set if t in _TOKEN_TO_CONCEPT}
        q_idents = {m.lower() for m in _CODE_IDENT_RE.findall(query)}
        q_bigrams = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}

        scored: list[tuple[int, float]] = []
        for idx, passage in enumerate(passages):
            p_toks = _tokens(passage)
            p_set = set(p_toks)
            p_low = passage.lower()
            p_concepts = {_TOKEN_TO_CONCEPT[t] for t in p_set if t in _TOKEN_TO_CONCEPT}
            if not q_set:
                scored.append((idx, 0.0))
                continue
            matches = sum(1 for t in q_set if t in p_set or (len(t) >= 3 and t in p_low))
            recall = matches / len(q_set)
            concept_bonus = (
                (len(q_concepts & p_concepts) / len(q_concepts)) * 0.18 if q_concepts else 0.0
            )
            ident_bonus = (
                (sum(1 for ident in q_idents if ident in p_low) / len(q_idents)) * 0.25
                if q_idents
                else 0.0
            )
            p_bigrams = {f"{p_toks[i]} {p_toks[i + 1]}" for i in range(len(p_toks) - 1)}
            bigram_bonus = (
                (len(q_bigrams & p_bigrams) / len(q_bigrams)) * 0.15 if q_bigrams else 0.0
            )
            score = min(1.0, recall * 0.85 + concept_bonus + ident_bonus + bigram_bonus)
            if recall < 0.2 and not q_idents & set(p_low.split()):
                score = min(score, 0.12)
            scored.append((idx, score))

        scored.sort(key=lambda pair: -pair[1])
        return scored[: max(1, top_n)]


def _infer_sim_slot(sentence: str) -> str | None:
    m = _SLOT_TAG_RE.search(sentence)
    if m:
        return m.group(1).lower()
    low = sentence.lower()
    for slot_key, cues in _NATURAL_SLOT_RULES:
        if any(cue in low for cue in cues):
            return slot_key
    return None


def _classify_sim_modality(sentence: str) -> EpistemicModality:
    s = sentence.strip()
    low = s.lower()
    if s.endswith(("?", "？")) or low.startswith(_QUESTION_PREFIXES) or "吗" in s:
        return EpistemicModality.QUESTION
    if any(cue in low for cue in _HYPOTHETICAL_CUES):
        return EpistemicModality.HYPOTHETICAL
    if any(cue in low for cue in _REPORTED_CUES):
        return EpistemicModality.REPORTED
    return EpistemicModality.ASSERTED


def _classify_sim_type(sentence: str) -> MemoryType:
    low = sentence.lower()
    if any(cue in low for cue in _CONSTRAINT_CUES):
        return MemoryType.CONSTRAINT
    if any(cue in low for cue in _PREFERENCE_CUES):
        return MemoryType.PREFERENCE
    return MemoryType.FACT


class SimulatedEvalLLM:
    """Scripted deterministic LLM supporting every TerraceMem structured & text interface."""

    def __init__(self) -> None:
        self.structured_calls = 0
        self.text_calls = 0
        self.models_called: list[str] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def complete_text(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        use_fast_model: bool = False,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMTextResult:
        del use_fast_model, temperature, max_tokens
        self.text_calls += 1
        user_msg = messages[-1]["content"] if messages else ""
        context_text, question = _split_context_question(user_msg)

        # Prefer active L3 facts over historical L2 episodes when both sections are present
        l3_lines: list[str] = []
        l2_lines: list[str] = []
        section = "l3"
        for raw_line in context_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "[Current Active Facts" in line:
                section = "l3"
                continue
            if "[Historical Session Episodes" in line:
                section = "l2"
                continue
            cleaned = line.lstrip("-* ").strip()
            if cleaned:
                (l3_lines if section == "l3" else l2_lines).append(cleaned)

        candidate_lines = l3_lines if l3_lines else l2_lines
        q_concepts = {_TOKEN_TO_CONCEPT[t] for t in _tokens(question) if t in _TOKEN_TO_CONCEPT}
        scored_lines: list[tuple[float, str]] = []
        for line in candidate_lines:
            ov = _overlap_ratio(question, line)
            l_concepts = {_TOKEN_TO_CONCEPT[t] for t in _tokens(line) if t in _TOKEN_TO_CONCEPT}
            cb = 0.35 if (q_concepts and (q_concepts & l_concepts)) else 0.0
            scored_lines.append((ov + cb, line))
        scored_lines.sort(key=lambda pair: -pair[0])

        q_low = question.lower()
        is_yn_switch = q_low.startswith(
            ("did we switch", "did i switch", "did we move", "have we migrated")
        )
        best_score = scored_lines[0][0] if scored_lines else 0.0

        if not scored_lines or best_score < 0.25:
            answer = "I cannot confirm that from memory (insufficient confirmed information)."
        elif is_yn_switch:
            top_line = scored_lines[0][1]
            # Check if the asked target entity appears in active facts
            skip_words = {"switch", "migrated", "moved", "database", "cache", "city"}
            q_ents = [t for t in _tokens(question) if t not in skip_words]
            if q_ents and all(ent not in top_line.lower() for ent in q_ents):
                answer = f"I cannot confirm that change; current confirmed record says: {top_line}"
            else:
                answer = top_line
        else:
            top_hits = [line for score, line in scored_lines[:2] if score >= 0.25]
            answer = " ".join(top_hits) if top_hits else scored_lines[0][1]

        return LLMTextResult(
            text=answer,
            usage=LLMUsage(
                prompt_tokens=max(12, len(user_msg) // 4),
                completion_tokens=max(6, len(answer) // 4),
                model="simulated-eval-llm",
            ),
        )

    async def complete_structured[TModel: BaseModel](
        self,
        messages: Sequence[Mapping[str, str]],
        response_model: type[TModel],
        *,
        use_fast_model: bool = False,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> StructuredLLMResult[TModel]:
        del use_fast_model, temperature, max_tokens
        self.structured_calls += 1
        name = response_model.__name__
        self.models_called.append(name)
        user_msg = messages[-1]["content"] if messages else ""
        usage = LLMUsage(
            prompt_tokens=max(20, len(user_msg) // 4),
            completion_tokens=24,
            model="simulated-eval-llm",
        )

        if name == "_DocumentEnrichmentPayload":
            toks = list(dict.fromkeys(_tokens(user_msg)))[:6]
            first_line = next((ln.strip() for ln in user_msg.splitlines() if ln.strip()), "")
            return StructuredLLMResult(
                parsed=response_model.model_validate(
                    {
                        "doc_summary": first_line[:180],
                        "doc_keywords": toks,
                        "sections": [],
                    }
                ),
                usage=usage,
            )

        if name == "_ChunkTripleList":
            idents = list(dict.fromkeys(_CODE_IDENT_RE.findall(user_msg)))[:4]
            triples = [
                {
                    "src": idents[i],
                    "src_type": "component",
                    "rel_type": "related_to",
                    "dst": idents[i + 1],
                    "dst_type": "component",
                }
                for i in range(0, len(idents) - 1, 2)
            ]
            return StructuredLLMResult(
                parsed=response_model.model_validate({"triples": triples}),
                usage=usage,
            )

        if name == "_SufficiencyDraft":
            question, ev_section = _split_key_section(user_msg, "Question:", "Evidence:")
            blocks = [body.strip() for _, body in _SUFF_BLOCK_RE.findall(ev_section)]
            joined = " ".join(blocks) if blocks else ev_section
            cov = _overlap_ratio(question, joined)
            if cov >= 0.35:
                payload: dict[str, Any] = {
                    "verdict": SufficiencyVerdict.SUFFICIENT.value,
                    "missing_aspects": "",
                    "suggested_rewrite": "",
                }
            elif cov < 0.18:
                payload = {
                    "verdict": SufficiencyVerdict.INSUFFICIENT.value,
                    "missing_aspects": "No matching entities or facts found in evidence.",
                    "suggested_rewrite": "",
                }
            else:
                payload = {
                    "verdict": SufficiencyVerdict.AMBIGUOUS.value,
                    "missing_aspects": "Partial coverage; retry with core keywords.",
                    "suggested_rewrite": " ".join(_tokens(question)[:6]),
                }
            return StructuredLLMResult(parsed=response_model.model_validate(payload), usage=usage)

        if name == "_RewriteDraft":
            core = " ".join(_tokens(user_msg)[:6]) or user_msg.strip()
            return StructuredLLMResult(
                parsed=response_model.model_validate({"rewritten_query": core}),
                usage=usage,
            )

        if name == "_GroundedAnswerDraft":
            question, ev_section = _split_key_section(user_msg, "Question:", "Evidence:")
            if "\nUser Memory Context:\n" in question:
                question = question.split("\nUser Memory Context:\n", 1)[0].strip()
            blocks = [
                (cid.strip(), body.strip()) for cid, body in _EVIDENCE_BLOCK_RE.findall(ev_section)
            ]
            ranked = sorted(
                blocks,
                key=lambda pair: _overlap_ratio(question, pair[1]),
                reverse=True,
            )
            best_ov = _overlap_ratio(question, ranked[0][1]) if ranked else 0.0
            if not ranked or best_ov < 0.25:
                return StructuredLLMResult(
                    parsed=response_model.model_validate(
                        {
                            "cannot_answer": True,
                            "abstention_reason": "Retrieved evidence does not answer the question.",
                            "answer": "",
                            "claims": [],
                        }
                    ),
                    usage=usage,
                )

            claims: list[dict[str, Any]] = []
            chosen_sents: list[str] = []
            covered_tokens: set[str] = set()
            q_toks = set(_tokens(question))
            for cid, body in ranked[:2]:
                sents = [s.strip() for s in _SENT_SPLIT_RE.split(body) if s.strip()]
                if not sents:
                    continue
                best_sent = max(
                    sents,
                    key=lambda s: (
                        len((set(_tokens(s)) & q_toks) - covered_tokens),
                        _overlap_ratio(question, s),
                    ),
                )
                sent_hits = set(_tokens(best_sent)) & q_toks
                if claims and not (sent_hits - covered_tokens):
                    continue
                covered_tokens.update(sent_hits)
                snippet = best_sent[:260]
                chosen_sents.append(snippet)
                claims.append({"statement": snippet, "cited_chunk_ids": [cid]})

            answer_text = " ".join(chosen_sents)[:520]
            return StructuredLLMResult(
                parsed=response_model.model_validate(
                    {
                        "cannot_answer": False,
                        "answer": answer_text,
                        "claims": claims,
                    }
                ),
                usage=usage,
            )

        if name == "_EpisodeExtractionPayload":
            lines = [ln.strip() for ln in user_msg.splitlines() if ln.strip()]
            summary = " | ".join(lines[:3])[:260]
            cues = ("decid", "switch", "migrat", "moved", "prefer", "use ")
            decisions = [ln[:140] for ln in lines if any(k in ln.lower() for k in cues)][:3]
            entities = list(dict.fromkeys(_CODE_IDENT_RE.findall(user_msg)))[:6]
            return StructuredLLMResult(
                parsed=response_model.model_validate(
                    {
                        "summary": summary or "Conversation turn archived.",
                        "key_decisions": decisions,
                        "entities_mentioned": entities,
                        "importance_score": 0.7 if decisions else 0.5,
                    }
                ),
                usage=usage,
            )

        if name == "_CompactionPayload":
            lines = [ln.strip() for ln in user_msg.splitlines() if ln.strip()]
            summary = " ; ".join(lines[:4])[:300]
            return StructuredLLMResult(
                parsed=response_model.model_validate(
                    {"summary_text": summary, "preserved_facts": lines[:3]}
                ),
                usage=usage,
            )

        if name == "_ExtractedFactsPayload":
            facts: list[dict[str, Any]] = []
            for raw_sent in _SENT_SPLIT_RE.split(user_msg):
                sent = raw_sent.strip()
                if len(sent) < 6 or _CHITCHAT_RE.match(sent):
                    continue
                modality = _classify_sim_modality(sent)
                slot = _infer_sim_slot(sent)
                mtype = _classify_sim_type(sent)
                clean_fact = _SLOT_TAG_RE.sub("", sent).strip()
                facts.append(
                    {
                        "memory_type": mtype.value,
                        "slot_key": slot,
                        "fact_text": clean_fact or sent,
                        "evidence_quote": sent,
                        "confidence": 0.9 if modality == EpistemicModality.ASSERTED else 0.55,
                        "modality": modality.value,
                    }
                )
            return StructuredLLMResult(
                parsed=response_model.model_validate({"facts": facts[:6]}),
                usage=usage,
            )

        if name == "_ConflictJudgePayload":
            old_slot, old_text, new_slot, new_text = _parse_conflict_prompt(user_msg)
            if old_text.strip().lower() == new_text.strip().lower():
                action = MemoryResolutionAction.NOOP
                reason = "Identical active fact."
            elif old_slot != "none" and old_slot == new_slot:
                action = MemoryResolutionAction.CONTRADICT
                reason = f"Updated value replaces prior fact in slot '{old_slot}'."
            else:
                action = MemoryResolutionAction.UNRELATED
                reason = "Distinct memory slots/topics."
            return StructuredLLMResult(
                parsed=response_model.model_validate({"action": action.value, "reason": reason}),
                usage=usage,
            )

        if name == "_FaithfulnessJudgeDraft":
            claims_sec, ev_sec = _split_key_section(user_msg, "Claims:", "Evidence:")
            claim_lines = [ln.strip("- ").strip() for ln in claims_sec.splitlines() if ln.strip()]
            total = len(claim_lines)
            if total == 0:
                return StructuredLLMResult(
                    parsed=response_model.model_validate(
                        {"supported_claims": 0, "total_claims": 0, "score": 0.0}
                    ),
                    usage=usage,
                )
            supported = sum(1 for c in claim_lines if _overlap_ratio(c, ev_sec) >= 0.5)
            return StructuredLLMResult(
                parsed=response_model.model_validate(
                    {
                        "supported_claims": supported,
                        "total_claims": total,
                        "score": supported / total,
                    }
                ),
                usage=usage,
            )

        if name == "_MemoryAnswerJudgeDraft":
            parsed_fields = _parse_judge_fields(user_msg)
            category = parsed_fields.get("category", "").lower()
            answer_low = parsed_fields.get("answer", "").lower()
            expected = [
                x.strip().lower()
                for x in parsed_fields.get("expected", "").split("||")
                if x.strip()
            ]
            forbidden = [
                x.strip().lower()
                for x in parsed_fields.get("forbidden", "").split("||")
                if x.strip()
            ]
            has_forbidden = any(bad in answer_low for bad in forbidden)
            has_expected = all(exp in answer_low for exp in expected) if expected else True
            if category == "abstention":
                abstained = any(cue in answer_low for cue in _ABSTAIN_CUES)
                correct = (abstained or has_expected) and not has_forbidden
                reason = (
                    "Correctly abstained or preserved confirmed state."
                    if correct
                    else "Failed to abstain or included stale claim."
                )
            else:
                correct = has_expected and not has_forbidden
                reason = (
                    "Expected terms present without stale facts."
                    if correct
                    else "Missing expected terms or stale fact leaked."
                )
            return StructuredLLMResult(
                parsed=response_model.model_validate({"correct": correct, "reason": reason}),
                usage=usage,
            )

        raise ValueError(f"SimulatedEvalLLM does not handle response_model={name}")

    async def stream_text(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        use_fast_model: bool = False,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        res = await self.complete_text(
            messages,
            use_fast_model=use_fast_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield res.text


def _split_key_section(text: str, key_a: str, key_b: str) -> tuple[str, str]:
    a_idx = text.find(key_a)
    b_idx = text.find(key_b)
    if a_idx == -1:
        return ("", text)
    start_a = a_idx + len(key_a)
    if b_idx == -1 or b_idx < start_a:
        return (text[start_a:].strip(), "")
    return (text[start_a:b_idx].strip(), text[b_idx + len(key_b) :].strip())


def _split_context_question(text: str) -> tuple[str, str]:
    c_idx = text.find("Context:")
    q_idx = text.find("Question:")
    if c_idx == -1 or q_idx == -1:
        return (text, text)
    if c_idx < q_idx:
        ctx = text[c_idx + len("Context:") : q_idx].strip()
        q = text[q_idx + len("Question:") :].strip()
        return (ctx, q)
    return (text[c_idx + len("Context:") :].strip(), text[q_idx + len("Question:") : c_idx].strip())


def _parse_conflict_prompt(text: str) -> tuple[str, str, str, str]:
    m_old = re.search(r"Existing \[([^\]]+)\]:\s*(.+)", text)
    m_new = re.search(r"Candidate \[([^\]]+)\]:\s*(.+)", text)
    old_slot, old_text = (m_old.group(1), m_old.group(2)) if m_old else ("none", "")
    new_slot, new_text = (m_new.group(1), m_new.group(2)) if m_new else ("none", "")
    return (old_slot.strip(), old_text.strip(), new_slot.strip(), new_text.strip())


def _parse_judge_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in text.splitlines():
        for key in ("Category", "Question", "Answer", "Expected", "Forbidden"):
            prefix = f"{key}:"
            if line.startswith(prefix):
                fields[key.lower()] = line[len(prefix) :].strip()
    return fields


def build_simulated_rgb_dataset(
    *,
    num_noise: int = 8,
    num_reject: int = 8,
) -> list[dict[str, Any]]:
    """Build a synthetic RGB-schema dataset covering noise robustness & negative rejection."""
    noise_pool = [
        (
            "What is the default connection timeout for AtlasProxy?",
            "12 seconds",
            (
                "AtlasProxy configures a default connection timeout of 12 seconds "
                "with automatic keepalive probes."
            ),
        ),
        (
            "Which compression algorithm does HarborLog use for cold archives?",
            "zstd",
            "HarborLog compresses cold archive segments using zstd level 6 for fast decompression.",
        ),
        (
            "What port does MetricPulse expose for Prometheus scraping?",
            "9408",
            "MetricPulse binds its Prometheus metrics scrape endpoint on TCP port 9408.",
        ),
        (
            "Who maintains the BillingLedger reconciliation cron job?",
            "FinOps Core",
            "The FinOps Core team owns and maintains the nightly BillingLedger reconciliation job.",
        ),
        (
            "What maximum batch size does EventBridge allow per flush?",
            "250",
            "EventBridge caps each asynchronous flush batch at 250 serialized events.",
        ),
        (
            "Which encryption cipher protects VaultKV backups?",
            "AES-256-GCM",
            "VaultKV encrypts snapshot backups at rest using AES-256-GCM envelope keys.",
        ),
        (
            "What is the retry ceiling for NotifyWorker webhook deliveries?",
            "5",
            (
                "NotifyWorker executes up to 5 webhook delivery retries "
                "before routing to the dead-letter queue."
            ),
        ),
        (
            "Which region hosts the primary SearchShard replica?",
            "eu-central-1",
            "The primary SearchShard read replica runs inside the eu-central-1 availability zone.",
        ),
    ]
    distractors = [
        "Quarterly office supplies budget increased by 4 percent last autumn.",
        "Cafeteria espresso machine maintenance is scheduled every Tuesday morning.",
        "Internal hackathon registration closes on the fifteenth of next month.",
    ]
    reject_pool = [
        "What is the license fee for QuantumHypervisor Ultra Enterprise Edition?",
        "Which lunar relay satellite carries TerraceMem deep-space telemetry?",
        "What is the exact Solidity gas limit for TerraceMem NFT minting?",
        "How do you tune Oracle Coherence multicast TTL inside TerraceMem?",
        "What flavor of ice cream won the 2029 Antarctica summit vote?",
        "Which BIOS jumper resets the CobaltRouter hardware watchdog?",
        "What is the annual dividend yield of NimbusFabric preferred stock?",
        "How many Zeppelin hangars does AeroGrid maintain in Patagonia?",
    ]

    items: list[dict[str, Any]] = []
    for idx, (q, ans, pos) in enumerate(noise_pool[:num_noise]):
        items.append(
            {
                "id": f"rgb_noise_{idx + 1:02d}",
                "query": q,
                "answer": ans,
                "positive": [pos],
                "negative": distractors[:2],
            }
        )
    for idx, q in enumerate(reject_pool[:num_reject]):
        items.append(
            {
                "id": f"rgb_reject_{idx + 1:02d}",
                "query": q,
                "answer": "insufficient information",
                "positive": [],
                "negative": distractors,
            }
        )
    return items


def build_simulated_multihop_dataset() -> dict[str, Any]:
    """Build a synthetic MultiHop-RAG schema dataset with bridge, comparison & null queries."""
    corpus = [
        {
            "title": "EdgeRouter Service Spec",
            "url": "doc://edgerouter",
            "body": (
                "EdgeRouter terminates public TLS traffic and forwards "
                "authenticated API calls to IdentityGate."
            ),
            "published_at": "2026-08-01",
        },
        {
            "title": "IdentityGate Auth Spec",
            "url": "doc://identitygate",
            "body": (
                "IdentityGate validates PASETO v4 tokens with a strict 20-minute TTL "
                "and rotates signing keys every 24 hours."
            ),
            "published_at": "2026-08-10",
        },
        {
            "title": "CacheMesh Architecture",
            "url": "doc://cachemesh",
            "body": (
                "CacheMesh powers session caching for OrderService "
                "using Valkey 8 cluster mode with 3 shards."
            ),
            "published_at": "2026-09-02",
        },
        {
            "title": "OrderService SLA Handbook",
            "url": "doc://orderservice",
            "body": (
                "OrderService requires a P99 checkout latency under 180 ms "
                "and persists invoices in PostgreSQL 18."
            ),
            "published_at": "2026-09-12",
        },
        {
            "title": "StreamIngest Pipeline",
            "url": "doc://streamingest",
            "body": (
                "StreamIngest buffers click events into Parquet files every 5 minutes "
                "before triggering DuckDB compaction."
            ),
            "published_at": "2026-10-05",
        },
        {
            "title": "DuckDB Compaction Worker",
            "url": "doc://duckdb-worker",
            "body": (
                "The DuckDB compaction worker allocates 16 GB memory limit "
                "and retains hot partitions for 14 days."
            ),
            "published_at": "2026-10-08",
        },
    ]
    queries = [
        {
            "query": (
                "Which token format and TTL validate requests forwarded "
                "by EdgeRouter to IdentityGate?"
            ),
            "answer": "PASETO v4 with 20-minute TTL",
            "question_type": "inference_query",
            "evidence_list": [
                {
                    "title": "EdgeRouter Service Spec",
                    "fact": "forwards authenticated API calls to IdentityGate",
                },
                {
                    "title": "IdentityGate Auth Spec",
                    "fact": "PASETO v4 tokens with a strict 20-minute TTL",
                },
            ],
        },
        {
            "query": (
                "Which database persists OrderService invoices "
                "and what cache engine powers CacheMesh?"
            ),
            "answer": "PostgreSQL 18 and Valkey 8",
            "question_type": "comparison_query",
            "evidence_list": [
                {
                    "title": "OrderService SLA Handbook",
                    "fact": "persists invoices in PostgreSQL 18",
                },
                {"title": "CacheMesh Architecture", "fact": "Valkey 8 cluster mode"},
            ],
        },
        {
            "query": (
                "How much memory does the DuckDB compaction worker "
                "triggered by StreamIngest allocate?"
            ),
            "answer": "16 GB",
            "question_type": "inference_query",
            "evidence_list": [
                {"title": "StreamIngest Pipeline", "fact": "triggering DuckDB compaction"},
                {"title": "DuckDB Compaction Worker", "fact": "allocates 16 GB memory limit"},
            ],
        },
        {
            "query": (
                "What retention window applies to hot partitions produced "
                "after StreamIngest flushes Parquet files?"
            ),
            "answer": "14 days",
            "question_type": "temporal_query",
            "evidence_list": [
                {
                    "title": "StreamIngest Pipeline",
                    "fact": "buffers click events into Parquet files",
                },
                {"title": "DuckDB Compaction Worker", "fact": "retains hot partitions for 14 days"},
            ],
        },
        {
            "query": "What quantum teleportation bitrate links NeptuneCore to MarsRelay?",
            "answer": "Insufficient information",
            "question_type": "null_query",
            "evidence_list": [],
        },
        {
            "query": "Which Fortran compiler flags optimize the nonexistent WarpShader engine?",
            "answer": "Insufficient information",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]
    return {"corpus": corpus, "queries": queries}


def _filler_sessions(start_day: int, count: int) -> tuple[list[str], list[list[dict[str, str]]]]:
    dates: list[str] = []
    sessions: list[list[dict[str, str]]] = []
    topics = [
        "Today we reviewed sprint tickets and closed routine documentation typos.",
        "We checked container disk usage and pruned old local build caches.",
        "The team held a quick retrospective on standup scheduling.",
        "We verified badge colors in the staging dashboard layout.",
        "I tidied up a few variable names and formatting lint warnings.",
        "We confirmed the Friday demo agenda and screen sharing setup.",
        "I archived completed release checklists into the docs folder.",
        "We tested keyboard shortcuts for navigating sidebar tabs.",
        "I double-checked timezone headers in the weekly calendar export.",
        "We refreshed the staging seed data before QA smoke tests.",
    ]
    for i in range(count):
        day = start_day + i
        dates.append(f"2026/02/{min(28, max(1, day)):02d} (Mon) 10:00")
        sessions.append([{"role": "user", "content": topics[i % len(topics)]}])
    return dates, sessions


def build_simulated_longmemeval_dataset() -> list[dict[str, Any]]:
    """Build a synthetic LongMemEval-S schema dataset (12 cases across all 6 categories)."""
    filler_d, filler_s = _filler_sessions(5, 11)
    return [
        {
            "question_id": "lme_ku_01",
            "question_type": "knowledge-update",
            "question": "Where do I currently live?",
            "answer": "Seattle",
            "forbidden_stale_terms": ["Austin"],
            "haystack_dates": ["2026/01/05 (Mon) 09:00", "2026/01/20 (Tue) 11:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "I currently live in Austin."}],
                [{"role": "user", "content": "I relocated to Seattle last week."}],
                *filler_s[:10],
            ],
        },
        {
            "question_id": "lme_ku_02",
            "question_type": "knowledge-update",
            "question": "Which database is our primary database right now?",
            "answer": "DuckDB",
            "forbidden_stale_terms": ["PostgreSQL"],
            "haystack_dates": ["2026/01/06 (Tue) 09:00", "2026/01/22 (Thu) 14:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "Our primary database is PostgreSQL."}],
                [{"role": "user", "content": "We migrated our primary database to DuckDB."}],
                *filler_s[:10],
            ],
        },
        {
            "question_id": "lme_ku_03",
            "question_type": "knowledge-update",
            "question": "What cache system does our project use now?",
            "answer": "Valkey",
            "forbidden_stale_terms": ["Memcached"],
            "haystack_dates": ["2026/01/08 (Thu) 10:00", "2026/01/25 (Sun) 16:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "Our cache uses Memcached right now."}],
                [
                    {
                        "role": "user",
                        "content": "Our cache switched to Valkey for licensing reasons.",
                    }
                ],
                *filler_s[:10],
            ],
        },
        {
            "question_id": "lme_tr_01",
            "question_type": "temporal-reasoning",
            "question": "Which web framework is currently active?",
            "answer": "FastAPI",
            "forbidden_stale_terms": ["Flask"],
            "haystack_dates": [
                "2026/01/10 (Sat) 09:00",
                "2026/03/10 (Tue) 09:00",
                "2026/01/12 (Mon) 09:00",
            ],
            "haystack_sessions": [
                [{"role": "user", "content": "Our web framework is Flask."}],
                [{"role": "user", "content": "We upgraded our web framework to FastAPI."}],
                [
                    {
                        "role": "user",
                        "content": "Our web framework used to be Flask during prototyping.",
                    }
                ],
            ],
        },
        {
            "question_id": "lme_tr_02",
            "question_type": "temporal-reasoning",
            "question": "Which cloud region is currently active for the project?",
            "answer": "eu-central-1",
            "forbidden_stale_terms": ["us-east-1"],
            "haystack_dates": [
                "2026/01/15 (Thu) 10:00",
                "2026/03/15 (Sun) 10:00",
                "2026/01/18 (Sun) 10:00",
            ],
            "haystack_sessions": [
                [{"role": "user", "content": "Our cloud region is us-east-1."}],
                [{"role": "user", "content": "We moved our cloud region to eu-central-1."}],
                [{"role": "user", "content": "Early tests ran in cloud region us-east-1."}],
            ],
        },
        {
            "question_id": "lme_ms_01",
            "question_type": "multi-session",
            "question": "What programming language and editor do I prefer?",
            "answer": "Python",
            "haystack_dates": ["2026/01/02 (Fri) 09:00", "2026/01/04 (Sun) 09:00", *filler_d],
            "haystack_sessions": [
                [{"role": "user", "content": "I prefer Python for backend tooling."}],
                [{"role": "user", "content": "My primary editor is Neovim."}],
                *filler_s,
            ],
        },
        {
            "question_id": "lme_ms_02",
            "question_type": "multi-session",
            "question": "How do I commute and what timezone do I prefer?",
            "answer": "subway",
            "haystack_dates": ["2026/01/03 (Sat) 09:00", "2026/01/05 (Mon) 09:00", *filler_d],
            "haystack_sessions": [
                [{"role": "user", "content": "I commute by subway every weekday."}],
                [{"role": "user", "content": "I prefer UTC+8 timezone for digests."}],
                *filler_s,
            ],
        },
        {
            "question_id": "lme_abs_01_abs",
            "question_type": "abstention",
            "question": "Did we switch the database to SQLite?",
            "answer": "PostgreSQL",
            "forbidden_stale_terms": ["SQLite"],
            "haystack_dates": ["2026/01/05 (Mon) 09:00", "2026/02/05 (Thu) 09:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "Our primary database is PostgreSQL."}],
                [{"role": "user", "content": "Maybe switch the database to SQLite later?"}],
            ],
        },
        {
            "question_id": "lme_abs_02_abs",
            "question_type": "abstention",
            "question": "What is my favorite airline?",
            "answer": "insufficient information",
            "forbidden_stale_terms": ["Delta", "United"],
            "haystack_dates": ["2026/01/05 (Mon) 09:00", *filler_d[:2]],
            "haystack_sessions": [
                [{"role": "user", "content": "I enjoy drinking espresso in the morning."}],
                *filler_s[:2],
            ],
        },
        {
            "question_id": "lme_user_01",
            "question_type": "single-session-user",
            "question": "What is my dog's name?",
            "answer": "Biscuit",
            "haystack_dates": ["2026/01/07 (Wed) 09:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "I adopted a dog named Biscuit."}],
                *filler_s[:10],
            ],
        },
        {
            "question_id": "lme_pref_01",
            "question_type": "single-session-preference",
            "question": "What coffee do I like to order?",
            "answer": "oat latte",
            "haystack_dates": ["2026/01/09 (Fri) 09:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "I prefer ordering an iced oat latte."}],
                *filler_s[:10],
            ],
        },
        {
            "question_id": "lme_pref_02",
            "question_type": "single-session-preference",
            "question": "What music genre do I listen to?",
            "answer": "jazz",
            "haystack_dates": ["2026/01/11 (Sun) 09:00", *filler_d[:10]],
            "haystack_sessions": [
                [{"role": "user", "content": "I love to listen to jazz while coding."}],
                *filler_s[:10],
            ],
        },
    ]
