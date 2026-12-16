<div align="center">

# MiniMe

### The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents

**A 4B on-device GUI agent that knows which app *you* mean — at 724 prompt tokens per step.**

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white">
<img alt="vLLM" src="https://img.shields.io/badge/serving-vLLM-6E56CF">
<img alt="Backbone" src="https://img.shields.io/badge/backbone-Qwen3--VL--4B-5B4BB7">
<img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p>
<a href="#-highlights">Highlights</a> •
<a href="#-how-it-works">How it works</a> •
<a href="#-results">Results</a> •
<a href="#-quick-start">Quick start</a> •
<a href="#-repository-layout">Layout</a> •
<a href="#-citation">Citation</a>
</p>

<img src="assets/fig_teaser.png" width="92%" alt="MiniMe teaser: the first tap is personal">

</div>

---

## ✨ Highlights

Users talk to their phones in short, vague requests — *"check the feed"*, *"see updates"*. Which app they mean depends on **who** is asking. We analyze 82 real users and find that a small agent's personalization gap sits almost entirely in **the first tap**: once the right app is open, every later step is generic GUI execution.

**MiniMe** turns this observation into a stage-aware agent:

- 🎯 **Personal where it matters.** Recalls five of the user's own past episodes **only at step 0**, the app-choice step.
- ⚡ **Lean everywhere else.** Every later step relies on weights alone — a shared intent adapter trained on hindsight-relabeled vague requests — so the context stays at a **constant 724 tokens per step**, independent of history length.
- 🏆 **Best on the same backbone.** **50.95** user-macro cumulative success rate on AndroidIntent, ahead of all reproduced baselines on Qwen3-VL-4B, including RAG that reads **4.3× the context**.
- ☁️ **Close to the cloud.** Within two points of a frontier cloud model (GPT-6.2-astra) given the same retrieval — from a 4B model that fits on a phone.
- 🚀 **Fast and robust.** **5.4× faster per step** than retrieval at batch size 1, and **unaffected by 4-bit quantization** (retrieval loses 2.8 points).

## 🧭 How it works

<div align="center">
<img src="assets/fig_pipeline.png" width="95%" alt="MiniMe pipeline">
</div>

**Offline (once per user population, then once per user)**

1. **Hindsight intent relabeling.** A 32B VLM teacher rewrites each logged episode into the *vague* request a user would actually say, plus an explicit instruction and a short principle; app names are verified not to leak.
2. **Shared intent adapter.** A rank-64 LoRA, trained on other users' relabeled episodes and merged into the 4B backbone, learns to act on vague requests.
3. **Personal adapter (optional).** A rank-8 LoRA per user, with a validation-selected scale.
4. **Episode index.** The user's history as compact records — `[app] task -> actions` — searched with BM25.

**Online (one episode)**

- **Step 0:** screen + request + the top-5 recalled episodes → `open_app(...)`.
- **Steps 1…T:** screen + request + previous actions → action. No recall, no history in the prompt.

## 📊 Results

All numbers: AndroidIntent test split, 82 users, 7,915 steps, user-macro cumulative success rate (CSR, %), Qwen3-VL-4B, identical harness for every method.

### Main comparison

| Method | Type | CSR ↑ | Prompt tokens / step ↓ |
|:--|:--|:--:|:--:|
| Zero-shot | context | 23.32 | 2,104 |
| FingerTip LoRA | parametric | 29.34 | 636 |
| AWM | memory | 32.59 | 2,555 |
| OPPU | parametric | 34.02 | 636 |
| LLM-Profile | context | 36.12 | 2,923 |
| HIM-Agent | memory | 37.41 | 2,552 |
| TIPO | parametric | 39.44 | 779 |
| TAP-PER | parametric | 40.48 | 670 |
| Full-History | context | 44.27 | 8,446 |
| Mobile-Agent-E | memory | 44.51 | 3,239 |
| IFRAgent | memory | 47.72 | 2,781 |
| RAG top-k | context | 47.72 | 3,131 |
| **MiniMe (ours)** | **stage-aware** | **50.95** | **724** |

<div align="center">
<img src="assets/fig_tradeoff.png" width="92%" alt="Accuracy vs. cost, and first tap vs. later steps">
</div>

### Across backbones

| Backbone | Best baseline | **MiniMe** | Gain |
|:--|:--:|:--:|:--:|
| Qwen3-VL-4B | 47.72 | **50.95** | +3.23 |
| Qwen3-VL-8B | 47.65 | **52.31** | +4.66 |
| Qwen2.5-VL-3B | 37.72 | **49.22** | +11.50 |
| InternVL3.5-4B | 40.09 | **50.45** | +10.36 |

### Versus the cloud

| Method | Params | CSR |
|:--|:--:|:--:|
| GPT-6.2-astra + RAG (cloud) | frontier | 52.87 |
| GPT-6-luna + RAG (cloud) | — | 50.50 |
| **MiniMe** (on-device) | **4B** | **50.95** |

### Built for the device

| | MiniMe | RAG top-k |
|:--|:--:|:--:|
| Median latency / step (batch 1, A40) | **320 ms** | 1,730 ms |
| Prompt tokens at step 0 | **1,524** | 3,015 |
| CSR with 4-bit (NF4) weights | **51.30** | 44.88 |
| General GUI skill (AndroidControl SSR; base model 42.2) | **44.7** | — |

The lead also holds on a held-out, test-style validation split (+6.47 over RAG top-k), and swapping in **another user's** history removes the gain — the improvement comes from *your own* history.

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/<your-account>/MiniMe.git && cd MiniMe
pip install -e ".[core,train,serve]"
```

### 2. Data

MiniMe uses the public **AndroidIntent** benchmark (from [PersonalAlign](https://arxiv.org/abs/2601.09636)) and **FingerTip-20K**. Download them under `data/repos/`, then build the user-level 3-fold cross-fit split (train history / validation / test per user, in time order):

```bash
python -m minime.data.build_splits --mode crossfit_v1 \
    --personal-align-root data/repos/ACL26-PersonalAlign \
    --output-root data/datasets/splits
```

### 3. Train (relabel → shared adapter → personal adapters)

```bash
python scripts/pipeline/run_s3_full82_train.py --stage all \
    --crossfit-dir data/datasets/splits/crossfit_v1 \
    --relabel-dir  data/relabel \
    --checkpoints-dir data/checkpoints \
    --backbone Qwen/Qwen3-VL-4B-Instruct \
    --teacher-model QuantTrio/Qwen3-VL-32B-Instruct-AWQ
```

Stages can also be run one at a time: `relabel_full82`, `train_c1_folds` (shared adapter), `train_c3_and_val_fallback` (personal adapters + scale selection).

### 4. Evaluate

```bash
bash scripts/run_eval.sh v3_ep5 0 test     # MiniMe on fold 0 (repeat for folds 1, 2)
python scripts/stage3/dev_metrics.py --ref minime \
    --logs minime=outputs/test/eval_logs/by_fold/fold0/v3_ep5_steps.jsonl \
           rag=outputs/test/eval_logs/rag_topk_4b_steps.jsonl
```

`dev_metrics.py` reports CSR, user-macro CSR, step success, step-0 app accuracy and tokens per step, with paired per-user permutation tests.

## 🗂️ Repository layout

```
MiniMe/
├── minime/
│   ├── relabel/        # hindsight intent relabeling with a VLM teacher
│   ├── train/          # shared intent adapter (C1) and personal adapters (C3)
│   ├── stage3/         # MiniMe agent: step-0 episode recall + weights-only execution
│   ├── agent/          # vLLM backend, constrained JSON action decoding, schemas
│   ├── baselines/      # 12 baselines: context, memory and parametric agents
│   ├── eval/           # AndroidIntent CSR / SSR metrics and the episode runner
│   └── data/           # loaders, normalizer, leak-free user-level splits
├── scripts/
│   ├── pipeline/       # end-to-end training and evaluation pipelines
│   ├── stage3/         # MiniMe evaluation, baselines, metrics
│   └── run_eval.sh     # one-line evaluation entry point
├── configs/            # selected method configuration
├── data/splits/        # user-level 3-fold cross-fit split spec
└── assets/             # figures
```

## 📖 Citation

```bibtex
@inproceedings{minime2027,
  title     = {The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

## 🙏 Acknowledgements

We build on [AndroidIntent / PersonalAlign](https://arxiv.org/abs/2601.09636), FingerTip-20K, [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [vLLM](https://github.com/vllm-project/vllm).

## 📄 License

Released under the [MIT License](LICENSE).
