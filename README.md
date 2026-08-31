# DVA-Agent

DVA-Agent is a training-free agent framework for four-class multimodal misinformation attribution. It uses a frozen vision-language model to classify an image-caption pair as original content, textual-veracity distortion, visual-veracity distortion, or cross-modal-consistency distortion.

## Installation

```bash
git clone https://github.com/zj-stu/DVA-Agent.git
cd DVA-Agent
pip install -r requirements.txt
```

Install a vLLM version compatible with the local CUDA and PyTorch environment separately.

## MMFakeBench-Val Evaluation

The verified configuration uses Qwen3-VL-8B-Instruct and four NVIDIA RTX 4090 GPUs. Set the local model and dataset paths before running:

```bash
export SERVER_PYTHON=/path/to/vllm_environment/bin/python
export JOB_PYTHON=/path/to/inference_environment/bin/python
export MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct
export MODEL_NAME=Qwen3-VL-8B-Instruct
export DATA_JSON=/path/to/MMFakeBench_val.json
export IMAGE_ROOT=/path/to/MMFakeBench_val_images
export OUTPUT_ROOT="$PWD/outputs/mmfakebench_val"

bash scripts/run_mmfakebench_val_4gpu.sh
```





## Google Search

Live Google retrieval is provided through the Serper API. Obtain a Serper API key and export it through the environment before running:

```bash
export SERPER_API_KEY='your_serper_api_key'
export JOB_PYTHON=/path/to/inference_environment/bin/python
export VLLM_URL=http://127.0.0.1:8000/v1
export MODEL_NAME=Qwen3-VL-8B-Instruct
export DATA_JSON=/path/to/input.json
export IMAGE_ROOT=/path/to/images
export OUTPUT_ROOT="$PWD/outputs/live_google"

bash scripts/run_live_google.sh
```

Do not write the API key into the source code or commit it to the repository.

## Prompt Check

```bash
python scripts/check_prompt_integrity.py
```

## License

This project is released under the MIT License.
