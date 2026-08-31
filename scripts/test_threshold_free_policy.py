#!/usr/bin/env python3
"""Regression test: confidence values cannot change threshold-free labels."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import isolated_orchestrator_world_model_pipeline as method
from supplementary_experiments.threshold_free_e2e_pipeline import (
    causal_selected_world,
)


def base_board() -> dict:
    return {
        "fact": method.fallback_fact(),
        "knowledge": method.fallback_knowledge(),
        "claim_risk": method.fallback_claim_risk(),
        "authenticity": method.fallback_authenticity(),
        "relation": method.fallback_relation(),
        "evidence_alignment": method.fallback_evidence_alignment(),
        "reference_image": method.fallback_reference_image(),
    }


def vary_confidence(board: dict, value: float) -> dict:
    varied = deepcopy(board)
    for record in varied.values():
        if isinstance(record, dict) and "confidence" in record:
            record["confidence"] = value
    return varied


def main() -> None:
    cases = []

    original = base_board()
    cases.append(("original", original))

    textual = base_board()
    textual["fact"]["status"] = "contradicted"
    cases.append(("textual", textual))

    visual = base_board()
    visual["authenticity"]["status"] = "manipulated"
    cases.append(("visual", visual))

    cross = base_board()
    cross["relation"]["status"] = "mismatch"
    cases.append(("cross", cross))

    for expected, board in cases:
        for confidence in (0.0, 0.01, 0.5, 0.99, 1.0):
            actual = causal_selected_world(vary_confidence(board, confidence))
            assert actual == expected, (expected, confidence, actual)
    print("threshold-free confidence-invariance test passed")


if __name__ == "__main__":
    main()
