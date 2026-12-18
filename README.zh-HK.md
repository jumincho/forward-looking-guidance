<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 **繁體中文** | 🇯🇵 [日本語](README.ja.md)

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

[概覽](#-概覽) | [結果](#-結果) | [代碼](#-代碼) | [引用](#-引用)

<img src="assets/overview.svg" alt="規劃器寫出操作 o1 至 o5。o2 依次經過檢索器、抽取器和推理器時，餘下的操作 G2 = (o3, o4, o5) 會加入抽取器和推理器的輸入。" width="880">
<br>
<sub><b>圖 1.</b> 執行 o₂ 時，抽取器和推理器還會讀取計劃中餘下的操作 G₂ = (o₃, o₄, o₅)。</sub>

</div>

## 🔥 最新消息

- **[2026.11]** 🎉 論文已收錄於 CIKM 2026 論文集，可在 [ACM Digital Library](https://dl.acm.org/doi/10.1145/3799682.3840073) 或[項目主頁](https://jumincho.github.io/juminwho/forward-looking-guidance/)閱讀。

## 📖 概覽

以規劃為基礎的迭代式 RAG 先寫出由操作 *o*<sub>1</sub>, …, *o*<sub>n</sub> 組成的計劃，再逐一執行：檢索器取回文件，
抽取器保留相關事實，推理器寫出中間結果。每一步只看到自己的操作，所以它的輸出對當前一步可能是對的，卻仍會遺漏
後續步驟需要的資訊。

**前瞻引導（Forward-looking guidance，FG）** 把餘下的操作 *G*<sub>i</sub> = (*o*<sub>i+1</sub>, …, *o*<sub>n</sub>)
加入所選階段的輸入。

- **零額外開銷：** *G*<sub>i</sub> 由規劃器預先寫好，FG 不需要額外的模型呼叫，也不需要額外的檢索。
- **在哪裏有效：** 抽取和推理。放進檢索查詢時，後續的資訊需求會混入當前需求，反而降低效果。
- **穩定提升：** 加到 SelfAsk、DualRAG 和 STRIDE 上，FG 在 18 個設定中的 16 個提高了 EM，STRIDE+FG 是整體最強的系統。

<details>
<summary><b>摘要</b></summary>
<br>

多跳問答旨在識別並整合分佈於多份文件中的證據，以回答複雜問題。現有的迭代式 RAG 方法將複雜問題分解為計劃或子問題，
再反覆進行檢索、證據抽取和推理，逐步累積得出最終答案所需的資訊。然而，這個迭代過程產生的中間結果往往只作局部優化，
而不是由後續推理需求引導，因此對當前迭代有用，對整個多跳推理過程卻並非最佳。我們以實驗探討前瞻引導在迭代式 RAG
中的潛力，即把餘下的計劃推理軌跡納入每一次迭代。我們分析了它在檢索、證據抽取和推理中的作用，發現這種引導對證據
抽取和推理尤其有益，能產生更有效的中間結果，並相對迭代式 RAG 基線帶來一致的提升。

</details>

## 📊 結果

### 引導放在哪裏

在各階段加入 *G*<sub>i</sub> 後相對 STRIDE 的 EM 變化（MuSiQue 開發子集，Qwen3-8B）。下文所有 +FG 變體都同時用於
抽取和推理。

| 加入引導的階段 | ΔEM |
|---|---:|
| 檢索查詢 | −0.035 |
| 抽取 | +0.035 |
| 推理 | +0.023 |
| **抽取 + 推理** | **+0.087** |

### 主要結果

每個基準 1,000 條測試題上的 EM 和 F1。在同一骨幹模型內，最佳結果為**粗體**，次佳的加<ins>底線</ins>。
論文亦報告了精確率和召回率。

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

### 更難的問題，更小的代價

在 MuSiQue 上，無論推理深度如何，STRIDE+FG 相對 STRIDE 的 EM 都提高約 30%（Qwen3-8B）：

| 跳數 | 問題數 | STRIDE | STRIDE+FG | 相對提升 |
|---|---:|---:|---:|---:|
| 2-hop | 619 | 0.328 | 0.426 | +29.9% |
| 3-hop | 257 | 0.260 | 0.339 | +30.4% |
| 4-hop | 124 | 0.149 | 0.194 | +30.2% |
| 整體 | 1,000 | 0.288 | 0.375 | +30.2% |

使用 FG 後，抽取器和推理器每條題目合計多用 2% 至 5% 的 LLM token。

<details>
<summary><b>示例：一條 HotpotQA 題目的執行過程</b></summary>
<br>

**問題：** Which person that recorded the album “Focus Plays Focus” was born on 24 December 1946?
（答案：Jan Akkerman）

**計劃：**

- *o*<sub>1</sub> Who recorded the album “Focus Plays Focus”?
- *o*<sub>2</sub> What is the birth date of each person who recorded “Focus Plays Focus”?
- *o*<sub>3</sub> Which person among them was born on 24 December 1946?

兩個系統為 *o*<sub>1</sub> 取回的證據相同：這張專輯由荷蘭搖滾樂隊 Focus 錄製，陣容是 Thijs van Leer、
Jan Akkerman、Martin Dresden 和 Hans Cleuver 組成的初代成員。

| 步驟 | STRIDE | STRIDE+FG |
|---|---|---|
| *o*<sub>1</sub> 的輸出 | Focus (the band) | Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> 的檢索查詢 | birth date of Focus | birth date of Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> 的輸出 | 未能解決 | 24 December 1946 |
| 最終答案 | None ✗ | Jan Akkerman ✓ |

STRIDE+FG 看得到 *o*<sub>2</sub> 問的是每一個人，所以保留了樂隊成員。

</details>

## 🧩 代碼

本儲存庫包含使用 Qwen3-8B 的 STRIDE+FG 實現，不包含 SelfAsk+FG、DualRAG+FG 和 GPT-4o-mini 的實驗。

```text
flg/
├── pipeline.py     STRIDE：規劃器、監督器、抽取器和推理器，以及按階段加入的引導
├── guidance.py     餘下的操作 G_i 以及加到各階段的文字
├── parsing.py      把計劃、監督器動作和答案作為數據解析
├── prompts/        規劃器、監督器、抽取器和推理器的提示詞
├── retrieval.py    Contriever 編碼器、FAISS 索引和按問題的候選文件檢索
├── backends.py     vLLM 批量生成和可續跑的呼叫快取
├── data.py         由 IRCoT 數據建立測試劃分、段落語料和候選文件池
├── metrics.py      EM、F1、精確率和召回率
└── io.py           JSON 與雜湊工具
assets/             圖片
third_party/        STRIDE 授權與聲明
```

- **引導階段：** `RunConfig(guidance=...)` 可取 `none`、`retrieval`、`extraction`、`reasoning`、
  `extraction+reasoning`（+FG 設定）或 `all`。
- **共用計劃：** 計劃只生成一次，由 STRIDE 和所有引導設定共用，因此比較只反映引導本身的作用。
- **骨幹模型：** 透過 vLLM 運行的 Qwen3-8B，關閉 thinking，temperature 1.0、top-p 0.95、top-k 20，每次呼叫最多
  生成 512 個新 token。
- **檢索：** 使用 masked mean pooling 的 Contriever 和 FAISS 內積檢索，在候選段落（每條題目的 IRCoT 段落，按 32 條
  題目一組合併）中取前 3 篇（HotpotQA 取前 5 篇），每條題目最多迭代 5 次。
- **數據：** 2WikiMultiHopQA、HotpotQA 和 MuSiQue 的
  [IRCoT 預處理數據](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view)。每個測試劃分包含
  IRCoT 的 500 條測試題，以及從訓練劃分抽取的 500 條題目。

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

## 🙏 致謝

規劃器、監督器、抽取器和推理器的提示詞改編自 [STRIDE](https://github.com/MINE-USTC/STRIDE)（Apache-2.0），
詳見 [third_party/](third_party)。測試劃分由 2WikiMultiHopQA、HotpotQA 和 MuSiQue 的 IRCoT 預處理數據建立。

## 📄 授權

代碼以 [Apache License 2.0](LICENSE) 發佈。論文採用 CC BY 4.0 授權。數據集和模型權重沿用各自的授權，本儲存庫不分發。

## ✨ 鳴謝

本儲存庫 2026 年 12 月的整理（包括這些 README）由 Claude 在 Claude Duet 中完成，使用了 [Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)。
