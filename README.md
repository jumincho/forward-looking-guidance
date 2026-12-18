<div align="center">

🇺🇸 **English** | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

# Forward-Looking Guidance for Iterative RAG in Multi-Hop Question Answering

[Jumin Cho](https://jumincho.github.io/juminwho/)<sup>1</sup>,
[Chanjun Park](https://parkchanjun.github.io/)<sup>2</sup>,
[Seung-Hoon Na](https://nlp.unist.ac.kr/faculty.html)<sup>3</sup>,
[Hyun-Je Song](https://sites.google.com/site/songhyunje/Home)<sup>1</sup>

<sup>1</sup>Jeonbuk National University &nbsp; <sup>2</sup>Soongsil University &nbsp; <sup>3</sup>Ulsan National Institute of Science and Technology

**CIKM 2026**, Rome, Italy

![CIKM 2026](https://img.shields.io/badge/Venue-CIKM_2026-6f42c1)
[![Paper](https://img.shields.io/badge/ACM_DL-10.1145%2F3799682.3840073-1f6feb)](https://dl.acm.org/doi/10.1145/3799682.3840073)
[![Project Page](https://img.shields.io/badge/Project-Page-0f8a62)](https://jumincho.github.io/juminwho/forward-looking-guidance/)
[![License](https://img.shields.io/badge/License-Apache_2.0-lightgrey)](LICENSE)

[Overview](#-overview) | [Results](#-results) | [Code](#-code) | [Citation](#-citation)

<img src="assets/overview.svg" alt="A planner writes operations o1 to o5. While o2 runs through the retriever, the extractor and the reasoner, the remaining operations G2 = (o3, o4, o5) are added to the inputs of the extractor and the reasoner." width="880">
<br>
<sub><b>Figure 1.</b> While o₂ runs, its extractor and reasoner also read the operations still ahead in the plan, G₂ = (o₃, o₄, o₅).</sub>

</div>

## 🔥 News

- **[2026.11]** 🎉 The paper is published in the CIKM 2026 proceedings. Read it in the [ACM Digital Library](https://dl.acm.org/doi/10.1145/3799682.3840073) or on the [project page](https://jumincho.github.io/juminwho/forward-looking-guidance/).

## 📖 Overview

Planning-based iterative RAG first writes a plan of operations *o*<sub>1</sub>, …, *o*<sub>n</sub>, then
carries it out one operation at a time: a retriever fetches documents, an extractor keeps the relevant
facts, and a reasoner writes the intermediate output. Each step sees only its own operation, so its output
can be right for that step and still leave out what a later step needs.

**Forward-looking guidance (FG)** adds the remaining operations
*G*<sub>i</sub> = (*o*<sub>i+1</sub>, …, *o*<sub>n</sub>) to the input of a chosen stage.

- **Free:** the planner has already written *G*<sub>i</sub>, so FG needs no extra model calls and no extra retrieval.
- **Where it helps:** in extraction and reasoning. In the retrieval query it mixes later information needs into the current one and hurts.
- **Consistent:** added to SelfAsk, DualRAG and STRIDE, FG raises EM in 16 of 18 settings, and STRIDE+FG is the strongest system overall.

<details>
<summary><b>Abstract</b></summary>
<br>

Multi-hop question answering aims to answer complex queries by identifying and integrating evidence
distributed across multiple documents. Existing iterative RAG approaches address this task by decomposing
complex questions into plans or sub-questions, followed by repeated retrieval, evidence extraction, and
reasoning to accumulate the information needed for the final answer. Nevertheless, intermediate outputs
produced during this iterative process are often optimized locally rather than guided by future reasoning
needs, making them useful for the current iteration but suboptimal for the overall multi-hop reasoning
process. We empirically investigate the potential of forward-looking guidance in iterative RAG, where the
remaining planned reasoning trajectory is incorporated into each iteration. We analyze its effect across
retrieval, evidence extraction, and reasoning, and find that such guidance is especially beneficial for
evidence extraction and reasoning, leading to more effective intermediate outputs and consistent
improvements over iterative RAG baselines.

</details>

## 📊 Results

### Where the guidance goes

Change in EM over STRIDE when *G*<sub>i</sub> is added at each stage (MuSiQue development subset, Qwen3-8B).
Every +FG variant below uses extraction and reasoning together.

| Guidance added to | ΔEM |
|---|---:|
| Retrieval query | −0.035 |
| Extraction | +0.035 |
| Reasoning | +0.023 |
| **Extraction + Reasoning** | **+0.087** |

### Main results

EM and F1 on 1,000 test questions per benchmark. Best in **bold** and second best <ins>underlined</ins>,
within each backbone. The paper also reports precision and recall.

**Qwen3-8B**

| Method | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
|---|---:|---:|---:|---:|---:|---:|
| CoT | 0.308 | 0.361 | 0.220 | 0.303 | 0.045 | 0.123 |
| RAG w/ CoT | 0.397 | 0.460 | 0.501 | 0.602 | 0.144 | 0.227 |
| SelfAsk | 0.299 | 0.362 | 0.449 | 0.520 | 0.166 | 0.240 |
| Iter-RetGen | 0.413 | 0.455 | 0.519 | 0.619 | 0.148 | 0.239 |
| GenGround | 0.621 | 0.717 | 0.523 | 0.628 | 0.218 | 0.325 |
| DualRAG | 0.622 | 0.691 | 0.552 | 0.658 | 0.229 | 0.316 |
| STRIDE | <ins>0.692</ins> | <ins>0.773</ins> | 0.549 | 0.653 | <ins>0.288</ins> | <ins>0.401</ins> |
| SelfAsk+FG | 0.316 | 0.387 | 0.452 | 0.545 | 0.223 | 0.312 |
| DualRAG+FG | 0.622 | 0.720 | <ins>0.582</ins> | **0.689** | 0.238 | 0.374 |
| **STRIDE+FG** | **0.701** | **0.775** | **0.587** | <ins>0.681</ins> | **0.375** | **0.474** |

**GPT-4o-mini**

| Method | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
|---|---:|---:|---:|---:|---:|---:|
| CoT | 0.385 | 0.436 | 0.346 | 0.441 | 0.120 | 0.223 |
| RAG w/ CoT | 0.484 | 0.552 | 0.522 | 0.633 | 0.186 | 0.308 |
| SelfAsk | 0.340 | 0.420 | 0.490 | 0.570 | 0.210 | 0.310 |
| Iter-RetGen | 0.446 | 0.517 | 0.551 | 0.668 | 0.156 | 0.289 |
| GenGround | 0.467 | 0.628 | 0.480 | 0.623 | 0.230 | 0.372 |
| DualRAG | 0.660 | 0.720 | <ins>0.578</ins> | **0.679** | 0.277 | 0.399 |
| STRIDE | 0.661 | <ins>0.777</ins> | 0.564 | 0.671 | <ins>0.330</ins> | <ins>0.467</ins> |
| SelfAsk+FG | 0.360 | 0.491 | 0.510 | 0.640 | 0.227 | 0.353 |
| DualRAG+FG | <ins>0.700</ins> | 0.733 | **0.628** | <ins>0.675</ins> | 0.257 | 0.381 |
| **STRIDE+FG** | **0.740** | **0.795** | 0.576 | 0.673 | **0.390** | **0.500** |

### Harder questions, small cost

On MuSiQue, STRIDE+FG improves EM by about 30% relative to STRIDE at every reasoning depth (Qwen3-8B):

| Hops | Questions | STRIDE | STRIDE+FG | Relative gain |
|---|---:|---:|---:|---:|
| 2-hop | 619 | 0.328 | 0.426 | +29.9% |
| 3-hop | 257 | 0.260 | 0.339 | +30.4% |
| 4-hop | 124 | 0.149 | 0.194 | +30.2% |
| Overall | 1,000 | 0.288 | 0.375 | +30.2% |

The extractor and the reasoner together use 2 to 5% more LLM tokens per question with FG.

<details>
<summary><b>Example: a HotpotQA trace</b></summary>
<br>

**Question:** Which person that recorded the album “Focus Plays Focus” was born on 24 December 1946?
(answer: Jan Akkerman)

**Plan:**

- *o*<sub>1</sub> Who recorded the album “Focus Plays Focus”?
- *o*<sub>2</sub> What is the birth date of each person who recorded “Focus Plays Focus”?
- *o*<sub>3</sub> Which person among them was born on 24 December 1946?

Both systems retrieve the same evidence for *o*<sub>1</sub>: the album was recorded by the Dutch rock band
Focus, with the original line-up of Thijs van Leer, Jan Akkerman, Martin Dresden and Hans Cleuver.

| Step | STRIDE | STRIDE+FG |
|---|---|---|
| Output of *o*<sub>1</sub> | Focus (the band) | Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| Query for *o*<sub>2</sub> | birth date of Focus | birth date of Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| Output of *o*<sub>2</sub> | not resolved | 24 December 1946 |
| Final answer | None ✗ | Jan Akkerman ✓ |

STRIDE+FG can see that *o*<sub>2</sub> asks about each person, so it keeps the band’s members.

</details>

## 🧩 Code

This repository contains the STRIDE+FG implementation with Qwen3-8B. SelfAsk+FG, DualRAG+FG and the
GPT-4o-mini runs are not included.

```text
flg/
├── pipeline.py     STRIDE: planner, supervisor, extractor and reasoner, with stage-local guidance
├── guidance.py     the remaining operations G_i and the text added to a stage
├── parsing.py      plans, supervisor actions and answers, parsed as data
├── prompts/        planner, supervisor, extractor and reasoner prompts
├── retrieval.py    Contriever encoder, FAISS index and per-question candidate retrieval
├── backends.py     batched vLLM generation and a resumable call cache
├── data.py         test splits, passage corpus and candidate pools from the IRCoT data
├── metrics.py      EM, F1, precision and recall
└── io.py           JSON and hashing helpers
assets/             figures
third_party/        STRIDE license and notices
```

- **Guidance stages:** `RunConfig(guidance=...)` takes `none`, `retrieval`, `extraction`, `reasoning`,
  `extraction+reasoning` (the +FG setting) or `all`.
- **Shared plans:** plans are generated once and reused by STRIDE and every guidance setting, so the
  comparison isolates the guidance.
- **Backbone:** Qwen3-8B through vLLM with thinking disabled, temperature 1.0, top-p 0.95, top-k 20 and
  up to 512 new tokens per call.
- **Retrieval:** Contriever with masked mean pooling and FAISS inner product over candidate passages
  (the IRCoT contexts of each question, pooled within groups of 32 questions), top 3 passages (top 5 for
  HotpotQA), and at most 5 iterations per question.
- **Data:** the [IRCoT processed data](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view)
  for 2WikiMultiHopQA, HotpotQA and MuSiQue. Each test split has the 500 IRCoT test questions plus 500
  drawn from the training split.

## 📝 Citation

```bibtex
@inproceedings{cho2026forward,
  author    = {Cho, Jumin and Park, Chanjun and Na, Seung-Hoon and Song, Hyun-Je},
  title     = {Forward-Looking Guidance for Iterative {RAG} in Multi-Hop Question Answering},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  series    = {CIKM '26},
  year      = {2026},
  location  = {Rome, Italy},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  numpages  = {6},
  doi       = {10.1145/3799682.3840073}
}
```

## 🙏 Acknowledgements

The planner, supervisor, extractor and reasoner prompts are adapted from
[STRIDE](https://github.com/MINE-USTC/STRIDE) (Apache-2.0), with details in [third_party/](third_party). The test
splits are built from the IRCoT processed data for 2WikiMultiHopQA, HotpotQA and MuSiQue.

## 📄 License

The code is released under the [Apache License 2.0](LICENSE). The paper is licensed under CC BY 4.0.
Datasets and model weights keep their own licenses and are not distributed here.

## ✨ Credits

The December 2026 reorganization of this repository, including these READMEs, was done by Claude in
Claude Duet, using the [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer).
