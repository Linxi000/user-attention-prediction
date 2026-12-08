<div align="center">

<p align="center">
  <img src="assets/hero_banner.svg" width="100%" alt="What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction">
</p>

<p align="center">
  <a href="#-citation"><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="data"><img src="https://img.shields.io/badge/Dataset-40%2C375%20Turns-0969DA?style=for-the-badge&logo=databricks&logoColor=white" alt="40,375 Turns"></a>
  <a href="#-quickstart"><img src="https://img.shields.io/badge/Sources-20%20Corpora-0D9488?style=for-the-badge" alt="20 Corpora"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=for-the-badge" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="#-overview">🔍 Overview</a> •
  <a href="#-key-findings--contributions">💡 Findings &amp; Contributions</a> •
  <a href="#-quickstart">🚀 Quickstart</a> •
  <a href="#-citation">📝 Citation</a>
</p>

</div>

---

## 🔍 Overview

<img src="assets/fig1_attention_misalignment.png" align="right" width="380" alt="Real-world case of attention misalignment in human-AI collaboration">

AI assistants often produce accurate, on-topic responses packed with content outside a user's immediate attention, forcing users to sift for what matters. This **attention misalignment** creates substantial communication friction and collaborative cost. In human-to-human collaboration, by contrast, effective communication relies on anticipating a partner's immediate focus of attention so that information stays aligned with what they need right now. Most prior AI studies, however, still assume that users read and absorb every assistant response in full. Whether models can anticipate **what matters to the user right now**—and how missing this immediate focus affects collaboration—remains largely unexplored.

To study this problem in real interactions, we introduce the **User Attention Prediction** task. Given prior context and the current response, a model predicts where user attention will focus, verified against the *explicit focus* addressed in the user's actual follow-up. We view this task as a proxy for attention alignment, since forming expectations about human attention is a necessary condition for aligning with it. From real-world multi-turn interaction records centered on SWE-chat coding collaboration and multi-domain public datasets, we construct a **40,375-turn** benchmark (`data/`) alongside an official evaluation toolkit.

> <sub><b>Figure 1 (Right).</b> A real-world case of attention misalignment in human-AI collaboration from SWE-chat: burying a direct status update inside a 310-word report triggers immediate friction, whereas a 13-word aligned reply resolves the handoff cleanly.</sub>

<br clear="right"/>

<p align="center">
  <img src="assets/fig2_benchmark_overview.png" width="100%" alt="Overview of the User Attention Prediction benchmark and task">
</p>
<p align="center">
  <sub><b>Figure 2.</b> Overview of the <b>User Attention Prediction</b> benchmark and task. Dual-run consistency filtering identifies the exact lines addressed in the user's next turn; during closed-book evaluation, that reply is masked and models rank candidate focus groups from prior context and the current response alone.</sub>
</p>

---

## 💡 Key Findings & Contributions

Controlled multi-turn experiments where a simulated user absorbs only part of each reply show that attention constraints consistently hurt task completion, driving success from **60.5%** down to **14.0%** as limits tighten. Conversely, when predicted focus is front-loaded without altering reply wording, more accurate focus prediction directly cuts dialogue turns by up to **42%** and restores completion toward full-attention levels. Our study reveals four key findings:

1. **Much trailing output goes unused.** User focus spans only a few lines and lands before the end of the reply in nearly half of all turns. Interaction friction concentrates in these turns, and new content after the focus point sees under **1%** proactive uptake.
2. **Mainstream models struggle to predict user focus.** All evaluated LLMs score below **47%** in top-1 hit rate, and mid-response accuracy fails to scale reliably with general capability.
3. **Targeted fine-tuning captures partial signal with clear trade-offs.** In-domain SFT lifts mid-response accuracy to about **50%** and learns genuine focus patterns, yet introduces position shortcuts and catastrophic forgetting.
4. **Existing user-modeling remedies yield limited gains.** Role replay, explicit goals, user simulators, and a dozen profiling and memory methods bring little gain. Static profiles and session-level goals miss immediate reactions triggered by the current reply.

**Main Contributions:**
- We formulate the **User Attention Prediction** task and construct a **40,375-turn** real-world benchmark, making immediate user focus measurable in multi-turn human-AI interaction.
- In controlled multi-turn experiments, we show that bounded attention hurts collaboration whereas accurate focus prediction restores it, confirming the utility of attention alignment and the value of our task as a proxy.
- We systematically evaluate mainstream LLMs, targeted fine-tuning, and over a dozen profiling, memory, and user-simulation methods. Our analysis diagnoses why general capability scaling, standard supervision, and static user modeling miss dynamic, response-triggered focus, providing an empirical basis for attention-aligned interactive AI.

*For complete experimental results, controlled ablations, and case analyses, please refer to the [paper](#-citation).*

---

## 🚀 Quickstart

All **40,375 benchmark turns** (`31,545` train / `4,547` validation / `4,283` test, session-disjoint across 20 open-source corpora) are included in `data/*.jsonl.gz`.

<details>
<summary><b>Dataset JSONL fields (<code>data/*.jsonl.gz</code>)</b></summary>

Each record in `train_part1.jsonl.gz` + `train_part2.jsonl.gz`, `validation.jsonl.gz`, and `test.jsonl.gz` contains:
- `id`, `source_repo`, `session_id`: turn ID, upstream corpus, and session ID
- `history`: prior messages `[{"role": ..., "text": ...}]` (next user reply excluded)
- `assistant_lines`: 1-based lines `[[1, "..."], [2, "..."], ...]` of the current assistant response
- `focus_lines`: ground-truth 1-based explicit focus line numbers
- `is_terminal`, `is_multi`: whether focus reaches the final non-empty line / spans multiple lines

</details>

```bash
pip install -r requirements.txt

# 1. Run closed-book LLM evaluation (--provider: openai | anthropic | gemini; pass --base-url for local vLLM/SGLang)
export OPENAI_API_KEY="your-api-key"
python src/run_inference.py \
  --data data \
  --split test \
  --provider openai \
  --model gpt-4o \
  --output predictions/gpt-4o/preds.jsonl \
  --eval-output predictions/gpt-4o/metrics.json

# 2. Or score your own saved JSONL predictions directly
python src/evaluate.py \
  --data data \
  --split test \
  --predictions predictions/gpt-4o/preds.jsonl \
  --output predictions/gpt-4o/metrics.json
```

---

## 📝 Citation

Code is released under **Apache-2.0** ([LICENSE](LICENSE)); benchmark annotations and splits are released under **CC BY 4.0** (underlying dialogue excerpts remain subject to their upstream open-research licenses).

```bibtex
@article{attention_misalignment_2026,
  title   = {What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction},
  author  = {Anonymous / Preprint Authors},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```
