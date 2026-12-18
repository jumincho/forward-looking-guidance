<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 **简体中文** | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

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

[概述](#-概述) | [结果](#-结果) | [代码](#-代码) | [引用](#-引用)

<img src="assets/overview.svg" alt="规划器写出操作 o1 到 o5。o2 依次经过检索器、抽取器和推理器时，剩余操作 G2 = (o3, o4, o5) 被加入抽取器和推理器的输入。" width="880">
<br>
<sub><b>图 1.</b> 执行 o₂ 时，抽取器和推理器还会读取计划中剩余的操作 G₂ = (o₃, o₄, o₅)。</sub>

</div>

## 🔥 动态

- **[2026.11]** 🎉 论文已收录于 CIKM 2026 论文集，可在 [ACM Digital Library](https://dl.acm.org/doi/10.1145/3799682.3840073) 或[项目主页](https://jumincho.github.io/juminwho/forward-looking-guidance/)阅读。

## 📖 概述

基于规划的迭代式 RAG 先写出由操作 *o*<sub>1</sub>, …, *o*<sub>n</sub> 组成的计划，再逐个执行：检索器取回文档，
抽取器保留相关事实，推理器写出中间结果。每一步只看得到自己的操作，所以它的输出对当前一步可能是对的，却仍会漏掉
后续步骤需要的信息。

**前瞻引导（Forward-looking guidance，FG）** 把剩余操作 *G*<sub>i</sub> = (*o*<sub>i+1</sub>, …, *o*<sub>n</sub>)
加入所选阶段的输入。

- **零额外开销：** *G*<sub>i</sub> 由规划器事先写好，FG 不需要额外的模型调用，也不需要额外的检索。
- **在哪里有效：** 抽取和推理。放进检索查询时，后续的信息需求会混入当前需求，反而降低效果。
- **稳定提升：** 加到 SelfAsk、DualRAG 和 STRIDE 上，FG 在 18 个设置中的 16 个提高了 EM，STRIDE+FG 是整体最强的系统。

<details>
<summary><b>摘要</b></summary>
<br>

多跳问答旨在识别并整合分布在多篇文档中的证据，以回答复杂问题。现有的迭代式 RAG 方法将复杂问题分解为计划或子问题，
再反复进行检索、证据抽取和推理，逐步积累得出最终答案所需的信息。然而，这一迭代过程产生的中间结果往往是局部优化的，
而不是由后续推理需求引导，因此对当前迭代有用，对整个多跳推理过程却并非最优。我们通过实验研究了前瞻引导在迭代式
RAG 中的潜力，即把剩余的计划推理轨迹纳入每一次迭代。我们分析了它在检索、证据抽取和推理中的作用，发现这种引导对证据
抽取和推理尤其有益，能够产生更有效的中间结果，并相对迭代式 RAG 基线带来一致的提升。

</details>

## 📊 结果

### 引导放在哪里

在各阶段加入 *G*<sub>i</sub> 后相对 STRIDE 的 EM 变化（MuSiQue 开发子集，Qwen3-8B）。下文所有 +FG 变体都同时用于
抽取和推理。

| 加入引导的阶段 | ΔEM |
|---|---:|
| 检索查询 | −0.035 |
| 抽取 | +0.035 |
| 推理 | +0.023 |
| **抽取 + 推理** | **+0.087** |

### 主要结果

每个基准 1,000 道测试题上的 EM 和 F1。在同一骨干模型内，最好的结果为**粗体**，第二好的加<ins>下划线</ins>。
论文中还报告了精确率和召回率。

**Qwen3-8B**

| 方法 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

| 方法 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

### 更难的问题，更小的代价

在 MuSiQue 上，无论推理深度如何，STRIDE+FG 相对 STRIDE 的 EM 都提高约 30%（Qwen3-8B）：

| 跳数 | 问题数 | STRIDE | STRIDE+FG | 相对提升 |
|---|---:|---:|---:|---:|
| 2-hop | 619 | 0.328 | 0.426 | +29.9% |
| 3-hop | 257 | 0.260 | 0.339 | +30.4% |
| 4-hop | 124 | 0.149 | 0.194 | +30.2% |
| 总体 | 1,000 | 0.288 | 0.375 | +30.2% |

使用 FG 后，抽取器和推理器每道题合计多用 2% 至 5% 的 LLM token。

<details>
<summary><b>示例：一道 HotpotQA 题的执行过程</b></summary>
<br>

**问题：** Which person that recorded the album “Focus Plays Focus” was born on 24 December 1946?
（答案：Jan Akkerman）

**计划：**

- *o*<sub>1</sub> Who recorded the album “Focus Plays Focus”?
- *o*<sub>2</sub> What is the birth date of each person who recorded “Focus Plays Focus”?
- *o*<sub>3</sub> Which person among them was born on 24 December 1946?

两个系统为 *o*<sub>1</sub> 取回的证据相同：这张专辑由荷兰摇滚乐队 Focus 录制，阵容是 Thijs van Leer、
Jan Akkerman、Martin Dresden 和 Hans Cleuver 组成的初代成员。

| 步骤 | STRIDE | STRIDE+FG |
|---|---|---|
| *o*<sub>1</sub> 的输出 | Focus (the band) | Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> 的检索查询 | birth date of Focus | birth date of Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> 的输出 | 未能解决 | 24 December 1946 |
| 最终答案 | None ✗ | Jan Akkerman ✓ |

STRIDE+FG 能看到 *o*<sub>2</sub> 问的是每一个人，所以保留了乐队成员。

</details>

## 🧩 代码

本仓库包含使用 Qwen3-8B 的 STRIDE+FG 实现，不包含 SelfAsk+FG、DualRAG+FG 和 GPT-4o-mini 的实验。

```text
flg/
├── pipeline.py     STRIDE：规划器、监督器、抽取器和推理器，以及按阶段加入的引导
├── guidance.py     剩余操作 G_i 以及加到各阶段的文字
├── parsing.py      把计划、监督器动作和答案作为数据解析
├── prompts/        规划器、监督器、抽取器和推理器的提示词
├── retrieval.py    Contriever 编码器、FAISS 索引和按问题的候选文档检索
├── backends.py     vLLM 批量生成和可续跑的调用缓存
├── data.py         由 IRCoT 数据构建测试划分、段落语料和候选文档池
├── metrics.py      EM、F1、精确率和召回率
└── io.py           JSON 与哈希工具
assets/             图片
third_party/        STRIDE 许可证与声明
```

- **引导阶段：** `RunConfig(guidance=...)` 可取 `none`、`retrieval`、`extraction`、`reasoning`、
  `extraction+reasoning`（+FG 设置）或 `all`。
- **共享计划：** 计划只生成一次，由 STRIDE 和所有引导设置共用，因此比较只反映引导本身的作用。
- **骨干模型：** 通过 vLLM 运行的 Qwen3-8B，关闭 thinking，temperature 1.0、top-p 0.95、top-k 20，每次调用最多
  生成 512 个新 token。
- **检索：** 使用 masked mean pooling 的 Contriever 和 FAISS 内积检索，在候选段落（每道题的 IRCoT 段落，按 32 道题
  一组合并）中取前 3 篇（HotpotQA 取前 5 篇），每道题最多迭代 5 次。
- **数据：** 2WikiMultiHopQA、HotpotQA 和 MuSiQue 的
  [IRCoT 预处理数据](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view)。每个测试划分包含
  IRCoT 的 500 道测试题，以及从训练划分抽取的 500 道题。

## 📝 引用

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

## 🙏 鸣谢

规划器、监督器、抽取器和推理器的提示词改编自 [STRIDE](https://github.com/MINE-USTC/STRIDE)（Apache-2.0），
详见 [third_party/](third_party)。测试划分由 2WikiMultiHopQA、HotpotQA 和 MuSiQue 的 IRCoT 预处理数据构建。

## 📄 许可证

代码以 [Apache License 2.0](LICENSE) 发布。论文采用 CC BY 4.0 许可。数据集和模型权重沿用各自的许可证，本仓库不分发。

## ✨ 致谢

本仓库 2026 年 12 月的整理（包括这些 README）由 Claude 在 Claude Duet 中完成，使用了 [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)。
