# DVA-Agent: Threshold-Free Reproduction Package

This directory is a self-contained release of the latest threshold-free DVA-Agent inference pipeline. It performs four-class multimodal misinformation attribution with a frozen vision-language model and does not train or update task parameters.

The six verifier prompts and their multimodal message construction are copied unchanged from the evaluated implementation. The threshold-free entry point changes only the acceptance and attribution policy: categorical statuses, mandatory semantic fields, and required cross-record corroboration determine the final class. Model-generated `confidence` fields are retained in output records for auditing, but no numerical confidence threshold is used to select the class.

## 1. Released entry points

- `supplementary_experiments/threshold_free_e2e_pipeline.py`: paper-exact MMFakeBench-Val reproduction with the frozen, label-free evidence snapshot included in this release.
- `supplementary_experiments/threshold_free_live_pipeline.py`: inference on new data with optional live Google retrieval through Serper.
- `scripts/run_mmfakebench_val_4gpu.sh`: complete four-GPU reproduction, including prompt checking, an eight-sample smoke test, four 250-sample shards, merging, and evaluation.
- `scripts/run_live_google.sh`: inference against an already running OpenAI-compatible model server with authorized Google retrieval.
- `scripts/check_prompt_integrity.py`: verifies SHA-256 hashes for all six verifier prompts before inference.

Historical source filenames are retained because changing the module structure could change imports or execution behavior. Use the entry points above rather than invoking the internal method files directly.

## 2. Environment

The verified configuration used Linux, Python 3.10, four NVIDIA RTX 4090 GPUs, vLLM, and a locally deployed Qwen3-VL-8B-Instruct-compatible model. Install the Python dependencies in the inference environment:

```bash
cd /path/to/DVA-Agent-threshold-free-20260831
python -m pip install -r requirements.txt
```

vLLM is intentionally not pinned in `requirements.txt` because its compatible build depends on the installed CUDA and PyTorch versions. Install a vLLM build compatible with the target GPU environment and confirm that the following command works:

```bash
python -m vllm.entrypoints.openai.api_server --help
```

## 3. Dataset layout

Download MMFakeBench separately and set the paths to the 1,000-record validation JSON and its image root. The expected layout is:

```text
MMFakeBench/
├── MMFakeBench_val.json
└── MMFakeBench_val/
    ├── real/
    └── fake/
```

The input JSON must contain the original MMFakeBench fields, including `text`, `image_path`, and the evaluation label fields. Ground-truth labels are read only by the evaluator after predictions have been produced; they are never inserted into an agent prompt.

## 4. Exact four-GPU reproduction

Set the model and dataset paths, and distinguish the Python environment used to serve vLLM from the environment used for inference if necessary:

```bash
cd /path/to/DVA-Agent-threshold-free-20260831

export SERVER_PYTHON=/path/to/vllm_environment/bin/python
export JOB_PYTHON=/path/to/inference_environment/bin/python
export MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct
export MODEL_NAME=Qwen3-VL-8B-Instruct
export DATA_JSON=/path/to/MMFakeBench/MMFakeBench_val.json
export IMAGE_ROOT=/path/to/MMFakeBench/MMFakeBench_val
export OUTPUT_ROOT="$PWD/outputs/mmfakebench_val_threshold_free"

bash scripts/run_mmfakebench_val_4gpu.sh
```

The script binds one model server to each of GPUs 0, 1, 2, and 3. Change `CUDA_VISIBLE_DEVICES` externally if different physical devices should be exposed. The primary outputs are:

```text
outputs/mmfakebench_val_threshold_free/
├── supervisor.log
├── shard0/ ... shard3/
└── merged/
    ├── metrics.json
    └── results_records.jsonl
```

The earlier verified reference result stored in `expected_results/published_reference_metrics.json` is:

| Metric | Value |
|---|---:|
| Accuracy | 65.90% |
| Macro Precision | 67.45% |
| Macro Recall | 68.08% |
| Macro F1 | 64.99% |
| Invalid predictions | 0 / 1,000 |

We also reran all 1,000 samples directly from this release directory after packaging. The independent package verification stored in `expected_results/release_verification_metrics.json` obtained 66.30% Accuracy, 67.38% Macro Precision, 68.25% Macro Recall, 65.19% Macro F1, and zero invalid predictions. This verifies that the packaged code, sanitized evidence snapshot, and run script remain executable and preserve the reported performance level.

Small numerical differences can arise from model-serving versions or nondeterministic GPU kernels even at decoding temperature zero. A result should not be compared unless the same checkpoint, dataset ordering, prompt hashes, frozen evidence snapshot, image preprocessing, and message order are used.

## 5. Frozen external evidence and leakage control

Exact reproduction does not perform a new Web search. It uses `output_isolated_orchestrator/full1000_val_v9_cached/merged/results_records.jsonl`, a sanitized caption-to-evidence snapshot containing only `caption` and `evidence_block`. Historical predictions, labels, class fields, and reasoning outputs were removed from this snapshot before release. This avoids search-engine drift and allows the published run to be reproduced without a Google API key.

The snapshot is used only to recover textual evidence by exact caption lookup. The runner checks that it contains exactly 1,000 unique captions. A missing caption raises an error rather than silently changing the evidence condition.

## 6. Live Google retrieval on new data

Live Google retrieval is implemented through the Serper API at `https://google.serper.dev`. It requires a valid Serper API key. The key is not included in this package and must never be committed to source code.

1. Create a Serper account and obtain an API key.
2. Export it only in the current shell:

```bash
export SERPER_API_KEY='your_serper_key'
```

3. Start an OpenAI-compatible vision-language model server, then run:

```bash
cd /path/to/DVA-Agent-threshold-free-20260831
export JOB_PYTHON=/path/to/inference_environment/bin/python
export VLLM_URL=http://127.0.0.1:8000/v1
export MODEL_NAME=Qwen3-VL-8B-Instruct
export DATA_JSON=/path/to/input.json
export IMAGE_ROOT=/path/to/images
export OUTPUT_ROOT="$PWD/outputs/live_google"
export MAX_SAMPLES=0

bash scripts/run_live_google.sh
```

The live runner sends caption-derived text queries to Serper and writes responses to `OUTPUT_ROOT/serper_cache.jsonl`. It does not send images, labels, or previous predictions to the search service. Live search results can change over time and are therefore not expected to reproduce the frozen-evidence paper result exactly.

## 7. Prompt integrity

Before running inference, verify that the six released verifier prompts still match the evaluated version:

```bash
python scripts/check_prompt_integrity.py
```

The expected digests are stored in `PROMPT_HASHES.json`. The check covers every prompt constant in the released method and infrastructure modules, including auxiliary generation, verification, and final orchestration prompts. Both provided run scripts execute this check automatically. Do not edit prompt strings, change the image-before-text message order, or rewrite prompt templates if exact reproduction is required.

## 8. Threshold-free attribution policy

The final attribution policy evaluates accepted categorical records in source order. A validated caption contradiction or corroborated unsupported high-risk claim yields textual-veracity distortion. Otherwise, a localized manipulated-image status yields visual-veracity distortion. Otherwise, a direct image-caption mismatch, or an externally supported event-alignment mismatch with a named positive alternative, yields cross-modal-consistency distortion. If none of these conditions is satisfied, the output is original.

No comparison against a scalar confidence threshold occurs in this mapping. Schema validation and required semantic fields remain active because they prevent malformed or content-free model responses from being interpreted as evidence.

The following regression test assigns multiple confidence values to identical categorical evidence states and confirms that the selected source is unchanged:

```bash
python scripts/test_threshold_free_policy.py
```

## 9. Security and reproducibility checklist

- Do not place `SERPER_API_KEY` or any model-provider key in a source file.
- Keep `PROMPT_HASHES.json` and run `scripts/check_prompt_integrity.py` after copying the project.
- Use the included frozen evidence for exact reproduction and live Serper only for new-data experiments.
- Preserve the original MMFakeBench record order and use `--no_shuffle`, as done by the provided script.
- Record the model checkpoint hash, vLLM version, CUDA version, and generated `MANIFEST.sha256` when publishing a result.

## 10. License

The release code is provided under the MIT License. Dataset files, model checkpoints, and third-party dependencies are governed by their respective licenses and are not redistributed here.
