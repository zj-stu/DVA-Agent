#!/usr/bin/env python3
"""Full end-to-end reproduction of the formal pipeline without thresholds.

The original prompts, retrieval, auxiliary generation, isolated workers,
world-context generation, and constrained orchestrator are retained.  Only
confidence-based acceptance is replaced by categorical status plus mandatory
semantic fields.  Model-reported confidence is saved for audit and may shape
explanatory fit scores, but it cannot change the selected class.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import isolated_orchestrator_world_model_pipeline as method


FORMAL_RECORDS = (
    ROOT
    / "output_isolated_orchestrator"
    / "full1000_val_v9_cached"
    / "merged"
    / "results_records.jsonl"
)


class FrozenFormalEvidenceRetriever:
    """Caption-keyed, label-blind replay of the formal retrieval evidence."""

    def __init__(self, *args, **kwargs) -> None:
        self._evidence: dict[str, str] = {}
        with FORMAL_RECORDS.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                caption = str(record.get("caption", ""))
                evidence = str(record.get("evidence_block", ""))
                if not caption or not evidence:
                    raise ValueError("formal evidence source has an empty field")
                self._evidence[caption] = evidence
        if len(self._evidence) != 1000:
            raise ValueError("formal evidence source must contain 1000 unique captions")

    async def search(self, caption: str) -> Dict[str, str]:
        if caption not in self._evidence:
            raise KeyError("caption absent from formal evidence source")
        return {
            "query": caption,
            "frozen_evidence_block": self._evidence[caption],
        }

    def format_evidence(self, result: Dict[str, str], max_chars=None) -> str:
        return str(result["frozen_evidence_block"])

    async def aclose(self) -> None:
        return None


class SilentWikiRetriever:
    """Preserve the entity-extraction call; formal evidence already includes Wiki."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def search(self, entity: str) -> Dict[str, str]:
        return {"entity": entity, "knowledge": ""}

    def format_evidence(self, result: Dict[str, str], max_chars=1200) -> str:
        return ""

    async def aclose(self) -> None:
        return None


def parse_knowledge(raw: Any) -> Dict[str, Any]:
    obj = method._obj(raw)
    status = method._enum(
        obj.get("status"),
        ("supported", "contradicted", "unverified"),
    )
    corrected = method._text(obj.get("corrected_fact"), 240)
    if status == "contradicted" and not corrected:
        raise ValueError("knowledge contradiction lacks corrected_fact")
    return {
        "status": status,
        "confidence": method._confidence(obj.get("confidence")),
        "corrected_fact": corrected,
        "conclusion": method._text(obj.get("conclusion"), 240),
    }


def parse_evidence_alignment(raw: Any) -> Dict[str, Any]:
    obj = method._obj(raw)
    support_raw = (
        method._text(obj.get("evidence_support"), 60)
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    support = {
        "supported": "yes",
        "confirmed": "yes",
        "independent_confirmation": "yes",
        "unsupported": "no",
        "not_supported": "no",
        "irrelevant": "no",
        "uncertain": "unclear",
        "unknown": "unclear",
    }.get(support_raw, support_raw)
    if support not in ("yes", "no", "unclear"):
        raise ValueError(f"invalid evidence support: {support_raw!r}")

    status_raw = (
        method._text(obj.get("status"), 60)
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    status = {
        "match": "aligned",
        "consistent": "aligned",
        "compatible": "aligned",
        "different": "mismatch",
        "inconsistent": "mismatch",
        "conflict": "mismatch",
        "uncertain": "unknown",
        "unclear": "unknown",
    }.get(status_raw, status_raw)
    if status not in ("aligned", "mismatch", "unknown"):
        raise ValueError(f"invalid evidence alignment status: {status_raw!r}")

    alternative = method._text(obj.get("positive_alternative"), 200)
    if status == "mismatch" and (support != "yes" or not alternative):
        status = "unknown"
        alternative = ""
    return {
        "evidence_support": support,
        "status": status,
        "confidence": method._confidence(obj.get("confidence")),
        "positive_alternative": alternative,
        "conclusion": method._text(obj.get("conclusion"), 240),
    }


def causal_selected_world(worker_board: Dict[str, Any]) -> str:
    """Categorical source attribution with no confidence comparison."""
    fact = worker_board["fact"]
    knowledge = worker_board["knowledge"]
    risk = worker_board["claim_risk"]
    authenticity = worker_board["authenticity"]
    relation = worker_board["relation"]
    alignment = worker_board["evidence_alignment"]
    reference = worker_board["reference_image"]

    if fact["status"] == "contradicted":
        return "textual"
    if (
        fact["status"] == "suspicious_unsupported"
        and fact["claim_kind"] in ("subjective_rumor", "extraordinary")
        and fact["evidence_mode"] in ("headline_repetition", "irrelevant")
        and risk["risk"] in ("rumor_like", "extraordinary")
    ):
        return "textual"
    if (
        risk["risk"] in ("rumor_like", "extraordinary")
        and (
            fact["claim_kind"] in ("subjective_rumor", "extraordinary")
            or (
                risk["risk"] == "rumor_like"
                and fact["evidence_mode"] == "headline_repetition"
            )
        )
        and not (
            fact["status"] == "supported"
            and fact["evidence_mode"] == "independent_confirmation"
        )
    ):
        return "textual"
    if (
        knowledge["status"] == "contradicted"
        and bool(knowledge.get("corrected_fact"))
        and fact["status"] != "supported"
    ):
        return "textual"
    if authenticity["status"] == "manipulated":
        return "visual"
    if relation["status"] == "mismatch":
        return "cross"
    if (
        alignment["status"] == "mismatch"
        and fact["status"] == "supported"
        and fact["evidence_mode"] == "independent_confirmation"
    ):
        return "cross"
    if (
        reference["status"] == "mismatch"
        and reference["reference_quality"] == "relevant"
    ):
        return "cross"
    return "original"


def install_threshold_free_policy() -> None:
    method.infra.SerperRetriever = FrozenFormalEvidenceRetriever
    method.infra.WikiRetriever = SilentWikiRetriever
    method.parse_knowledge = parse_knowledge
    method.parse_evidence_alignment = parse_evidence_alignment
    method.causal_selected_world = causal_selected_world


def main() -> None:
    install_threshold_free_policy()
    method.main()


if __name__ == "__main__":
    main()
