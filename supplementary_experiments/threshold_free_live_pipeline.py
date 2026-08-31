#!/usr/bin/env python3
"""Run the threshold-free policy with live, authorized retrieval.

Worker prompts and message construction come from the released method file.
This entry point changes only the evidence source: unlike the paper-exact
frozen-evidence runner, it leaves the retrievers selected by command-line
arguments intact.  Google retrieval therefore requires ``SERPER_API_KEY``.
"""

from __future__ import annotations

import os

import isolated_orchestrator_world_model_pipeline as method
from supplementary_experiments import threshold_free_e2e_pipeline as policy


def main() -> None:
    if "--online_serper" in os.sys.argv and not os.environ.get("SERPER_API_KEY"):
        raise SystemExit(
            "SERPER_API_KEY is required for --online_serper. "
            "Export it in the shell; never write it into source files."
        )
    method.parse_knowledge = policy.parse_knowledge
    method.parse_evidence_alignment = policy.parse_evidence_alignment
    method.causal_selected_world = policy.causal_selected_world
    method.main()


if __name__ == "__main__":
    main()
