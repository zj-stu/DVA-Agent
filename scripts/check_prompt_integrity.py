#!/usr/bin/env python3
"""Verify that the released worker prompts match the frozen SHA-256 list."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import isolated_orchestrator_world_model_pipeline as method
import auxiliary_joint_agent_pipeline as infra


def main() -> None:
    expected = json.loads((ROOT / "PROMPT_HASHES.json").read_text(encoding="utf-8"))
    actual = {}
    for prefix, module in (("method", method), ("infra", infra)):
        for name, value in vars(module).items():
            if name.endswith("PROMPT") and isinstance(value, str):
                actual[f"{prefix}.{name}"] = hashlib.sha256(
                    value.encode("utf-8")
                ).hexdigest()
    actual = dict(sorted(actual.items()))
    if actual != expected:
        print(json.dumps({"expected": expected, "actual": actual}, indent=2))
        raise SystemExit("prompt integrity check failed")
    print("prompt integrity check passed")
    print(json.dumps(actual, indent=2))


if __name__ == "__main__":
    main()
