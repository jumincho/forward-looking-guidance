<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 [한국어](README.ko.md) | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 **日本語**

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

[概要](#-概要) | [結果](#-結果) | [コード](#-コード) | [引用](#-引用)

<img src="assets/overview.svg" alt="プランナーが操作 o1 から o5 を書きます。o2 が検索器、抽出器、推論器を通る間、残りの操作 G2 = (o3, o4, o5) が抽出器と推論器の入力に加わります。" width="880">
<br>
<sub><b>図 1.</b> o₂ を実行する間、抽出器と推論器は計画に残る操作 G₂ = (o₃, o₄, o₅) も読みます。</sub>

</div>

## 🔥 ニュース

- **[2026.11]** 🎉 論文が CIKM 2026 のプロシーディングスに掲載されました。[ACM Digital Library](https://dl.acm.org/doi/10.1145/3799682.3840073) または[プロジェクトページ](https://jumincho.github.io/juminwho/forward-looking-guidance/)で読めます。

## 📖 概要

計画ベースの反復型 RAG は、まず操作 *o*<sub>1</sub>, …, *o*<sub>n</sub> からなる計画を書き、それを一つずつ実行します。
検索器が文書を取り出し、抽出器が関連する事実を残し、推論器が中間出力を書きます。各ステップは自分の操作しか
見ないため、そのステップとしては正しい出力でも、後のステップに必要な情報が抜け落ちることがあります。

**Forward-looking guidance（FG）** は、残りの操作 *G*<sub>i</sub> = (*o*<sub>i+1</sub>, …, *o*<sub>n</sub>) を
選んだ段階の入力に加えます。

- **追加コストなし：** *G*<sub>i</sub> はプランナーがすでに書いているので、モデル呼び出しも検索も増えません。
- **効く場所：** 抽出と推論です。検索クエリに入れると、後で必要な情報が今必要な情報に混ざり、かえって性能が落ちます。
- **一貫した改善：** SelfAsk、DualRAG、STRIDE に加えると 18 設定中 16 設定で EM が上がり、STRIDE+FG が全体で最も強いシステムになります。

<details>
<summary><b>アブストラクト</b></summary>
<br>

マルチホップ質問応答は、複数の文書に散らばった根拠を特定し、統合して複雑な質問に答えることを目指します。既存の反復型
RAG の手法は、複雑な質問を計画やサブ質問に分解し、検索、根拠抽出、推論を繰り返して最終回答に必要な情報を積み上げて
いきます。しかし、この反復過程で生まれる中間出力は、この先の推論で必要になるものに導かれるのではなく局所的に最適化
されることが多く、現在の反復には役立っても、マルチホップ推論全体としては最適ではありません。本研究では、残りの計画
された推論の道筋を各反復に取り込む forward-looking guidance が反復型 RAG にもたらす可能性を実験的に調べます。検索、
根拠抽出、推論のそれぞれでその効果を分析した結果、このガイダンスは特に根拠抽出と推論に有効であり、より効果的な中間
出力と、反復型 RAG のベースラインに対する一貫した改善につながることがわかりました。

</details>

## 📊 結果

### ガイダンスを入れる場所

各段階に *G*<sub>i</sub> を加えたときの STRIDE からの EM の変化です（MuSiQue 開発サブセット、Qwen3-8B）。
以下の +FG はすべて、抽出と推論の両方に入れる設定を使います。

| ガイダンスを加えた段階 | ΔEM |
|---|---:|
| 検索クエリ | −0.035 |
| 抽出 | +0.035 |
| 推論 | +0.023 |
| **抽出 + 推論** | **+0.087** |

### 主な結果

各ベンチマークのテスト問題 1,000 問での EM と F1 です。同じバックボーンの中で最良を**太字**、2 番目を
<ins>下線</ins>で示します。論文では適合率と再現率も報告しています。

**Qwen3-8B**

| 手法 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

| 手法 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

### 難しい質問でも、小さなコストで

MuSiQue では、推論の深さにかかわらず、STRIDE+FG は STRIDE に比べて EM を相対的に約 30% 高めます（Qwen3-8B）。

| ホップ数 | 問題数 | STRIDE | STRIDE+FG | 相対改善 |
|---|---:|---:|---:|---:|
| 2-hop | 619 | 0.328 | 0.426 | +29.9% |
| 3-hop | 257 | 0.260 | 0.339 | +30.4% |
| 4-hop | 124 | 0.149 | 0.194 | +30.2% |
| 全体 | 1,000 | 0.288 | 0.375 | +30.2% |

FG を使うと、抽出器と推論器が 1 問あたりに使う LLM トークンは合わせて 2〜5% 増えます。

<details>
<summary><b>例：HotpotQA の実行トレース</b></summary>
<br>

**質問：** Which person that recorded the album “Focus Plays Focus” was born on 24 December 1946?
（正解：Jan Akkerman）

**計画：**

- *o*<sub>1</sub> Who recorded the album “Focus Plays Focus”?
- *o*<sub>2</sub> What is the birth date of each person who recorded “Focus Plays Focus”?
- *o*<sub>3</sub> Which person among them was born on 24 December 1946?

両システムとも *o*<sub>1</sub> で同じ根拠を取り出します。このアルバムはオランダのロックバンド Focus が、
Thijs van Leer、Jan Akkerman、Martin Dresden、Hans Cleuver のオリジナルメンバーで録音したものです。

| ステップ | STRIDE | STRIDE+FG |
|---|---|---|
| *o*<sub>1</sub> の出力 | Focus (the band) | Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> の検索クエリ | birth date of Focus | birth date of Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub> の出力 | 解決できず | 24 December 1946 |
| 最終回答 | None ✗ | Jan Akkerman ✓ |

STRIDE+FG は *o*<sub>2</sub> がメンバー一人ひとりについて尋ねていることを見られるので、バンドのメンバーを残します。

</details>

## 🧩 コード

このリポジトリには Qwen3-8B を使う STRIDE+FG の実装が入っています。SelfAsk+FG、DualRAG+FG、GPT-4o-mini の
実験は含まれていません。

```text
flg/
├── pipeline.py     STRIDE：プランナー、スーパーバイザー、抽出器、推論器と段階ごとのガイダンス
├── guidance.py     残りの操作 G_i と各段階に加える文言
├── parsing.py      計画、スーパーバイザーの行動、回答をデータとして解析
├── prompts/        プランナー、スーパーバイザー、抽出器、推論器のプロンプト
├── retrieval.py    Contriever エンコーダー、FAISS インデックス、質問ごとの候補文書検索
├── backends.py     vLLM のバッチ生成と再開できる呼び出しキャッシュ
├── data.py         IRCoT データから作るテスト分割、パッセージコーパス、候補文書プール
├── metrics.py      EM、F1、適合率、再現率
└── io.py           JSON とハッシュのヘルパー
assets/             図
third_party/        STRIDE のライセンスと表示
```

- **ガイダンスの段階：** `RunConfig(guidance=...)` には `none`、`retrieval`、`extraction`、`reasoning`、
  `extraction+reasoning`（+FG の設定）、`all` を指定できます。
- **共有された計画：** 計画は一度だけ作り、STRIDE とすべてのガイダンス設定で使い回すので、比較ではガイダンスの効果だけを見られます。
- **バックボーン：** vLLM で動かす Qwen3-8B、thinking 無効、temperature 1.0、top-p 0.95、top-k 20、1 回の呼び出しで
  最大 512 新規トークン。
- **検索：** masked mean pooling の Contriever と FAISS の内積検索。候補パッセージ（各質問の IRCoT パッセージを 32 問
  単位でまとめたもの）から上位 3 件（HotpotQA は 5 件）を取り出し、1 問あたり最大 5 回反復します。
- **データ：** 2WikiMultiHopQA、HotpotQA、MuSiQue の
  [IRCoT 前処理済みデータ](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view)。各テスト分割には
  IRCoT のテスト問題 500 問と、学習分割から選んだ 500 問が入ります。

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

## 🙏 謝辞

プランナー、スーパーバイザー、抽出器、推論器のプロンプトは [STRIDE](https://github.com/MINE-USTC/STRIDE)
（Apache-2.0）をもとに改変したものです。詳しくは [third_party/](third_party) を参照してください。テスト分割は
2WikiMultiHopQA、HotpotQA、MuSiQue の IRCoT 前処理済みデータから作ります。

## 📄 ライセンス

コードは [Apache License 2.0](LICENSE) で公開しています。論文は CC BY 4.0 でライセンスされています。データセットと
モデルの重みはそれぞれのライセンスに従い、このリポジトリでは配布していません。

## ✨ クレジット

このリポジトリの 2026 年 12 月の整理（これらの README を含む）は Claude が Claude Duet で行い、[Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer) を利用しました。
