<div align="center">

<img src="assets/banner.png" width="100%" alt="MiniMe — The First Tap Is Personal">

<h3>A 4B on-device GUI agent that knows which app <i>you</i> mean — at 724 prompt tokens per step.</h3>

<p>
<a href="#-demo"><img alt="Demo" src="https://img.shields.io/badge/%E2%96%B6%20demo-video-6C5CE7?style=for-the-badge"></a>
<a href="#-results"><img alt="Results" src="https://img.shields.io/badge/CSR-50.95-6C5CE7?style=for-the-badge"></a>
<a href="#-minime-vs-gpt"><img alt="vs GPT" src="https://img.shields.io/badge/%E2%89%88-GPT--6.2--astra-1f1d36?style=for-the-badge"></a>
<a href="#-quick-start"><img alt="Quick start" src="https://img.shields.io/badge/quick-start-22a06b?style=for-the-badge"></a>
</p>
<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white">
<img alt="vLLM" src="https://img.shields.io/badge/serving-vLLM-6E56CF">
<img alt="Backbone" src="https://img.shields.io/badge/backbone-Qwen3--VL--4B-5B4BB7">
<img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

</div>

## 🎬 Demo

<div align="center">
<a href="assets/MiniMe_demo.mp4"><img src="assets/demo_preview.gif" width="90%" alt="MiniMe demo: same request, a generic guess vs. this user's habit"></a>
<br>
<sub>A real user from the AndroidIntent test set says <b>“查看运动步数”</b> (<i>check my step count</i>). Retrieval at every step opens the generic Health app; MiniMe recalls this user's own history once and opens Alipay.<br><b><a href="assets/MiniMe_demo.mp4">▶ Watch the full 2-minute video with narration (MP4)</a></b></sub>
</div>


https://github.com/user-attachments/assets/190dc85f-f718-40d1-8fde-fbe23eb8d6bb



## ✨ Highlights

<table>
<tr>
<td align="center" valign="top" width="25%"><h1>50.95</h1><b>CSR on AndroidIntent</b><br><sub>best of 12 baselines on the same 4B backbone</sub></td>
<td align="center" valign="top" width="25%"><h1>724</h1><b>prompt tokens / step</b><br><sub>4.3× less than retrieval, constant in history length</sub></td>
<td align="center" valign="top" width="25%"><h1>5.4×</h1><b>faster per step</b><br><sub>320 ms vs. 1.73 s at batch size 1</sub></td>
<td align="center" valign="top" width="25%"><h1>≈ GPT</h1><b>on par with GPT-6.2-astra</b><br><sub>a frontier cloud model reading retrieval at every step</sub></td>
</tr>
</table>

Users talk to their phones in short, vague requests — *"check the feed"*, *"check my step count"*. Which app they mean depends on **who** is asking. Across 82 real users we find that a small agent's personalization gap sits almost entirely in **the first tap**: once the right app is open, every later step is generic GUI skill.

**MiniMe** turns this into a stage-aware agent: it recalls the user's own past episodes **only at step 0**, and acts from weights alone afterwards.

## 💡 The first tap is personal

<div align="center"><img src="assets/scene_insight.png" width="90%" alt="The personalization gap lives in the first tap"></div>

## 🧭 How it works

<div align="center"><img src="assets/fig_pipeline.png" width="95%" alt="MiniMe pipeline"></div>

| | |
|:--|:--|
| **① Hindsight intent relabeling** | A 32B VLM teacher rewrites each logged episode into the *vague* request a user would actually say (plus an explicit instruction and a principle); app names are verified not to leak. |
| **② Shared intent adapter** | A rank-64 LoRA, trained on other users' relabeled episodes and merged into the 4B backbone, learns to act on vague requests. |
| **③ Personal refinement** *(optional)* | A rank-8 LoRA per user with a validation-selected scale. |
| **④ Step-0 recall** | BM25 over the user's own history (`[app] task -> actions`) — the top-5 episodes are read **once**, at step 0. |
| **⑤ Steps 1…T** | Screen + request + previous actions → action. No history in the prompt. |

## 📊 Results

<div align="center"><img src="assets/scene_results.png" width="90%" alt="MiniMe vs. 12 baselines"></div>

<details>
<summary><b>Full table</b> — AndroidIntent test, 82 users, 7,915 steps, user-macro CSR (%), Qwen3-VL-4B</summary>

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

</details>

<div align="center"><img src="assets/fig_tradeoff.png" width="90%" alt="Accuracy vs. cost, and first tap vs. later steps"></div>

## 🆚 MiniMe vs. GPT

<div align="center"><img src="assets/scene_vs_gpt.png" width="90%" alt="A 4B phone model on par with a frontier cloud model"></div>

A **4B model that runs on your phone** and recalls its user's history **once** is statistically on par with OpenAI's frontier **GPT-6.2-astra**, which retrieves history **at every step** — with a quarter of the context.

| | **MiniMe** (4B, on-device) | GPT-6.2-astra + RAG (cloud) | GPT-6-luna + RAG (cloud) |
|:--|:--:|:--:|:--:|
| CSR | **50.95** | 52.87 *(n.s., p = 0.20)* | 50.50 |
| Retrieval | once, at step 0 | every step | every step |
| Prompt tokens / step | **724** | 2,775 | 2,775 |
| Success after the first tap | **36.2** | 29.3 | 24.9 |

Without retrieval, GPT-6.2-astra drops to 30.19 CSR.

## 🌐 Across backbones

<div align="center"><img src="assets/scene_backbones.png" width="90%" alt="Gains across backbones"></div>

| Backbone | Best baseline | **MiniMe** | Gain |
|:--|:--:|:--:|:--:|
| Qwen3-VL-4B | 47.72 | **50.95** | +3.23 |
| Qwen3-VL-8B | 47.65 | **52.31** | +4.66 |
| Qwen2.5-VL-3B | 37.72 | **49.22** | +11.50 |
| InternVL3.5-4B | 40.09 | **50.45** | +10.36 |

## 📱 Built for the device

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
git clone https://github.com/BaiCubed/MiniMe.git && cd MiniMe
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
└── assets/             # figures and demo video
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

We build on [AndroidIntent / PersonalAlign](https://arxiv.org/abs/2601.09636), FingerTip-20K, [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [InternVL](https://github.com/OpenGVLab/InternVL) and [vLLM](https://github.com/vllm-project/vllm).

## 📄 License

Released under the [MIT License](LICENSE).
