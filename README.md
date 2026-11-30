# SimuScene

**Training and Benchmarking Code Generation for Physics-Inspired Animations**

[Paper](https://arxiv.org/abs/2602.10840) · [Project page](https://yanan-wang-cs.github.io/SimuScene/) · [Dataset on Hugging Face](https://huggingface.co/datasets/yananwang-MBZUAI/SimuScene)

SimuScene tests whether a language model can turn a written physical scenario into Python code whoserendered animation shows what the text describes.


| Scenarios | 7,659, each with 4–12 verification questions |
|---|---|
| Coverage | 52 concepts in 5 domains: Mechanics, Electromagnetism, Optics, Fluid Mechanics, Thermodynamics |
| Test set | 334 scenarios, all checked and corrected by human annotators |
| Training set | 7,325 scenarios: 3,000 for supervised fine-tuning (with 8,903 verified responses) and 4,325 for reinforcement learning |

This repository contains the dataset files, the evaluation pipeline, and the pipeline used to construct
the dataset. Training code (SFT, RL) is not part of this repository.

## Contents

1. [Get the data](#1-get-the-data)
2. [Data format](#2-data-format)
3. [Evaluate a model](#3-evaluate-a-model)
4. [Rebuild or extend the dataset](#4-rebuild-or-extend-the-dataset)
5. [Repository layout](#5-repository-layout)
6. [License and citation](#6-license-and-citation)

## 1. Get the data

The three files are hosted on Hugging Face. Download them into `data/`:

```bash
git clone https://github.com/Yanan-Wang-cs/SimuScene.git
cd SimuScene
pip install -U huggingface_hub
huggingface-cli download yananwang-MBZUAI/SimuScene --repo-type dataset --local-dir data
```

| File | Rows | Size | Use |
|---|---|---|---|
| `data/val.jsonl` | 334 scenarios | 0.9 MB | Test set (human-verified). Use this for benchmarking. |
| `data/SFT.jsonl` | 8,903 responses for 3,000 scenarios | 363 MB | Supervised fine-tuning: each row is a scenario with one response whose video passed verification. |
| `data/RL.jsonl` | 4,325 scenarios | 12 MB | Reinforcement learning: scenarios and verification questions, no reference response. |

The three splits share no scenario. Each file is JSON Lines and can be read without any special tooling:

```python
import json

with open("data/val.jsonl", encoding="utf-8") as f:
    test = [json.loads(line) for line in f]

item = test[0]
print(item["domain"], item["type"])          # Mechanics Simple_Pendulum
print(item["question"])                      # the scenario description
for q in item["vlm_questions"]["vlm_questions"]:
    print(q["index"], q["question"])         # the True/False verification questions
```

With the `datasets` library, load each file separately (the files have different columns):

```python
from datasets import load_dataset

test = load_dataset("yananwang-MBZUAI/SimuScene", data_files="val.jsonl", split="train")
rl   = load_dataset("yananwang-MBZUAI/SimuScene", data_files="RL.jsonl",  split="train")
sft  = load_dataset("yananwang-MBZUAI/SimuScene", data_files="SFT.jsonl", split="train")
```

## 2. Data format

One row of `val.jsonl` (shortened):

```json
{
  "data_index": 25018,
  "domain": "Mechanics",
  "type": "Simple_Pendulum",
  "Level": 2,
  "question": "Inside a transparent 2.5-meter-tall chamber, a simple pendulum with a light string of length 1.2 meters and a bob of mass 0.25 kg is used to compare small and larger swing angles. First, the bob is released from rest at a 10° angle ... Next, the bob is released from rest at a 45° angle ...",
  "vlm_questions": {
    "enableAnnotator": "Yes",
    "summarize": "A pendulum is tested at a small angle and a larger angle; the larger-angle swing has a longer period ...",
    "vlm_questions": [
      {"index": "1", "question": "A pendulum bob hangs from a fixed point by a string."},
      {"index": "2", "question": "The bob is released from a small initial angle in the first trial."},
      {"index": "3", "question": "The bob is released from a larger initial angle in the second trial."},
      {"index": "4", "question": "The pendulum swings along an arc in both trials."},
      {"index": "5", "question": "The period for second trial is longer than the first trial."},
      {"index": "6", "question": "The entire motion stays within the screen or within the drawn boundaries."}
    ]
  },
  "prompt": "Inside a transparent 2.5-meter-tall chamber, ... \n\nYou are to construct Python code that simulates the described physical phenomenon or motion. Use numpy for numerical calculations and opencv for frame-by-frame rendering/visualization. ..."
}
```

| Field | Meaning |
|---|---|
| `data_index` | Scenario id. In `SFT.jsonl` it is `<scenario id>_<response id>`, because one scenario can have up to 8 verified responses. |
| `domain` | `Mechanics`, `Electromagnetism`, `Optics`, `Fluid_Mechanics` or `Thermodynamics`. |
| `type` | One of the 52 concepts, e.g. `Simple_Pendulum`, `Magnetic_Flux`, `Lens`. |
| `Level` | Number of extra conditions (1–3) added to the basic scenario when it was generated. It adds variety; it is not a difficulty rating. |
| `question` | The scenario description. **This is the input for benchmarking.** |
| `vlm_questions.vlm_questions` | The verification questions. A video is correct only if every one is true. |
| `vlm_questions.summarize` | One-sentence summary of the scenario written by the question reviewer. |
| `vlm_questions.enableAnnotator` | Result of the question-sufficiency check; always `"Yes"` in the released files. |
| `prompt` | The scenario wrapped in a short, varied instruction. It is the model input used for training (SFT and RL) and for evaluating the fine-tuned models. |
| `think` (`SFT.jsonl` only) | The target response: a `<think>…</think>` reasoning trace followed by the Python program. |

Which field to feed to a model:

- **Benchmarking an off-the-shelf model**: use `question` with the detailed code-generation prompt in
  `evaluation/step1_gencode.py`. This is the setting of the main benchmark table in the paper.
- **Fine-tuning**: use `prompt` as the input and, for SFT, `think` as the target.
- **Evaluating a model fine-tuned on this data**: use `prompt`.

## 3. Evaluate a model

### Setup

```bash
bash install.sh               # Python 3.11 venv in ./.venv; add --conda for a conda env, --no-system to skip apt packages
source .venv/bin/activate
```

The script installs `ffmpeg`, `libgl1`, `libglib2.0-0` (needed by OpenCV) and the Python packages
`openai pandas numpy tqdm opencv-python psutil pillow datasets qwen-vl-utils`.

Generated programs are untrusted code. Step 2 strips package-install and blocking GUI calls, and limits
each program to 3.5 GB of memory and 300 seconds, but you should still run it in a sandbox or container.

### Steps

Run everything from `evaluation/`. `<MODEL>` is any name you choose for the model under test.

**Step 0 — unpack the test set**

```bash
cd evaluation
python step0_prepare_val.py          # writes human_modify/val/video_<data_index>.json
```

**Step 1 — build the prompts**

```bash
python step1_gencode.py              # writes simuscene_val_getcode.jsonl
```

Each line holds `messages` (system and user prompt) and `video_index`. Send every prompt to your model
**8 times** and save the answers as `evaluation/data/simuphy_genvideo_trained_responses8_<MODEL>.jsonl`,
one line per scenario:

```json
{"video_index": 25018, "responses": ["<response 1>", "<response 2>", "...", "<response 8>"]}
```

A response is the raw model output. Reasoning inside `<think>…</think>` is removed automatically, and the
program is taken from the longest ```` ```python ```` block.

**Step 2 — run the programs and render the videos**

```bash
python step2_execute_code.py --process_batch <MODEL>
```

Videos are written to `video/save_video/<MODEL>/video_<id>/video_<id>_<k>.mp4`, the executed scripts to
`video/code/<MODEL>/`, and logs to `video/log/`.

**Step 3 — judge the videos**

The paper uses GPT-5 Mini as the judge, through an OpenAI-compatible API:

```bash
export OPENAI_API_KEY=sk-...         # optionally OPENAI_API_URL=<.../v1/chat/completions>
python step3_vlmjudge_api.py --video_dir video/save_video/<MODEL> --model gpt-5-mini \
    --output data/simuphy_vlm_<MODEL>_responses.jsonl --workers 8
python step3_vlmjudge.py --process process_jsonl --model <MODEL>
```

Each video is sampled at 5 fps (at most 50 frames, the first and last always included, long side 768 px)
and the frames are sent with the judge prompt in `judge_prompt.py`. The first command can be re-run to
resume or to retry failed requests. The second command parses the answers into
`result/valresult/<MODEL>/`.

**Step 4 — compute the metrics**

```bash
python step5_getresult.py <MODEL>    # prints the scores and writes result/output/<MODEL>.txt
```

### Metrics

All four metrics are reported as **Avg@8** (over all 334 × 8 responses) and **Pass@8** (a scenario counts
if at least one of its 8 responses qualifies). They are nested: E.R. ≥ R.R. ≥ P.R. ≥ Acc.

| Metric | A response counts if |
|---|---|
| E.R. (executable rate) | a syntactically valid Python program was extracted and launched |
| R.R. (render rate) | it also wrote a non-empty video file |
| P.R. (playable rate) | the video can also be decoded |
| Acc. (accuracy, primary metric) | the judge also answered every verification question as true |

The output file also lists accuracy per domain and the number of solved scenarios per concept.

### Other judges and files

| File | Purpose |
|---|---|
| `step3_vlmjudge.py --process main` | Builds judge requests for a self-hosted Qwen2.5-VL-72B-Instruct server (the judge used to label the training data). It relies on the cluster client in `utils.py`, which expects your own vLLM/SGLang servers; the batch driver that sends the requests is not included. |
| `step3_llmjudge_api.py` | Text-only baseline judge that reads the code without running it (the "LLM-as-judge" comparison in the paper). |
| `step4_remove_empty.py` | Optional: removes empty output folders. |

## 4. Rebuild or extend the dataset

The construction pipeline is in `data_construction/`. Steps 1 and 2 call GPT-4o through the OpenAI API
(`export OPENAI_API_KEY=sk-...`); step 3 uses DeepSeek-R1-0528.

```bash
cd data_construction
python step1_scenarios_generation.py              # basic scenarios + conditions -> dynamic scenarios
python step2_plausibility_and_vlm_question.py     # plausibility filter + verification questions
python step3_sufficiency.py main                  # writes run.jsonl: one sufficiency-check request per scenario
#   send run.jsonl to DeepSeek-R1-0528 and save the answers as run_responses.jsonl
python step3_sufficiency.py process_jsonl         # writes result/verify/batch_<b>/video_<id>/video_<id>.json
```

| Step | Output |
|---|---|
| 1 | `generated/basicquestions/<Topic>.csv`, `generated/conditions/<Topic>.csv`, `generated/questions/questions_<Topic>.csv` (columns `Questions`, `Level`) |
| 2 | `generated/filtered_questions_<Topic>.csv` (adds `VisionQuestions`); scenarios judged implausible are dropped |
| 3 | one JSON per scenario with `question`, `Level`, `vlm_questions`, `type`, `domain`; keep those with `enableAnnotator == "Yes"` |

The basic scenarios, conditions and dynamic scenarios generated for the paper are included under
`data_construction/generated/`, so steps 2 and 3 can be run without repeating step 1. To add a concept,
append it to the `topic` list in steps 1 and 2 and to `TOPIC_DOMAIN` in step 3.

Question sets that failed the sufficiency check were revised or regenerated by hand, and the 334 test
scenarios were then verified by human annotators; these manual steps are not scripted.

## 5. Repository layout

```
data/                    dataset files (downloaded from Hugging Face)
evaluation/              benchmark pipeline (section 3)
  step0_prepare_val.py     split val.jsonl into per-scenario files
  step1_gencode.py         code-generation prompts
  step2_execute_code.py    sandboxed execution and rendering
  step3_vlmjudge_api.py    VLM judge through an OpenAI-compatible API
  step3_vlmjudge.py        self-hosted Qwen2.5-VL judge; parsing of judge answers
  step3_llmjudge_api.py    text-only judge baseline
  step5_getresult.py       metrics
  judge_prompt.py          judge prompts
  code_utils.py            code extraction and sanitizing
data_construction/       dataset construction pipeline (section 4)
docs/                    project page
```

## 6. License and citation

The dataset is released under CC BY 4.0.

```bibtex
@misc{simuscene2026,
  title         = {Training and Benchmarking Code Generation for Physics-Inspired Animations},
  author        = {Yanan Wang and Renxi Wang and Yongxin Wang and Xuezhi Liang and Fajri Koto and Timothy Baldwin and Xiaodan Liang and Haonan Li},
  year          = {2026},
  eprint        = {2602.10840},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2602.10840}
}
```
