<div align="center">

🇺🇸 [English](README.md) | 🇰🇷 **한국어** | 🇨🇳 [简体中文](README.zh-CN.md) | 🇭🇰 [繁體中文](README.zh-HK.md) | 🇯🇵 [日本語](README.ja.md)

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

[개요](#-개요) | [결과](#-결과) | [코드](#-코드) | [인용](#-인용)

<img src="assets/overview.svg" alt="플래너가 연산 o1부터 o5까지를 작성합니다. o2가 검색기, 추출기, 추론기를 거치는 동안 남은 연산 G2 = (o3, o4, o5)가 추출기와 추론기의 입력에 더해집니다." width="880">
<br>
<sub><b>그림 1.</b> o₂를 실행하는 동안 추출기와 추론기는 계획에 남은 연산 G₂ = (o₃, o₄, o₅)도 함께 읽습니다.</sub>

</div>

## 🔥 소식

- **[2026.11]** 🎉 논문이 CIKM 2026 프로시딩에 실렸습니다. [ACM Digital Library](https://dl.acm.org/doi/10.1145/3799682.3840073)나 [프로젝트 페이지](https://jumincho.github.io/juminwho/forward-looking-guidance/)에서 읽을 수 있습니다.

## 📖 개요

계획 기반 반복 RAG는 먼저 연산 *o*<sub>1</sub>, …, *o*<sub>n</sub>으로 이루어진 계획을 세우고, 이를 한 번에
하나씩 실행합니다. 검색기가 문서를 가져오고, 추출기가 필요한 사실을 골라내고, 추론기가 중간 결과를 씁니다.
각 단계는 자기 연산만 보기 때문에, 그 단계에서는 맞는 결과라도 뒤 단계에 필요한 정보를 빠뜨릴 수 있습니다.

**Forward-looking guidance(FG)** 는 남은 연산 *G*<sub>i</sub> = (*o*<sub>i+1</sub>, …, *o*<sub>n</sub>)을
선택한 단계의 입력에 더합니다.

- **추가 비용 없음:** *G*<sub>i</sub>는 플래너가 이미 써 둔 것이라, 모델 호출도 검색도 더 필요하지 않습니다.
- **효과가 있는 곳:** 추출과 추론입니다. 검색 질의에 넣으면 뒤에 필요한 정보가 지금 필요한 정보와 섞여서 오히려 성능이 떨어집니다.
- **일관된 향상:** SelfAsk, DualRAG, STRIDE에 더했을 때 18개 설정 중 16개에서 EM이 올랐고, STRIDE+FG가 전체에서 가장 강한 시스템입니다.

<details>
<summary><b>초록</b></summary>
<br>

멀티홉 질의응답은 여러 문서에 흩어진 근거를 찾아 통합해 복잡한 질의에 답하는 것을 목표로 합니다. 기존의 반복
RAG 접근법은 복잡한 질문을 계획이나 하위 질문으로 분해한 뒤, 검색, 근거 추출, 추론을 반복하며 최종 답에 필요한
정보를 쌓아 갑니다. 그러나 이 반복 과정에서 만들어지는 중간 결과는 앞으로의 추론에 필요한 것에 맞춰지기보다
국소적으로 최적화되는 경우가 많아, 현재 반복에는 쓸모가 있어도 멀티홉 추론 전체로 보면 최선이 아닙니다. 본 연구는
남은 계획된 추론 경로를 각 반복에 반영하는 forward-looking guidance가 반복 RAG에서 어떤 가능성을 가지는지 실험적으로
살펴봅니다. 검색, 근거 추출, 추론 각각에서 그 효과를 분석한 결과, 이러한 안내는 특히 근거 추출과 추론에 유익하며,
더 효과적인 중간 결과와 반복 RAG 기준 모델 대비 일관된 성능 향상으로 이어짐을 확인했습니다.

</details>

## 📊 결과

### 안내를 넣는 위치

각 단계에 *G*<sub>i</sub>를 넣었을 때 STRIDE 대비 EM 변화입니다(MuSiQue 개발 부분집합, Qwen3-8B).
아래의 모든 +FG 변형은 추출과 추론에 함께 넣는 설정을 씁니다.

| 안내를 넣은 단계 | ΔEM |
|---|---:|
| 검색 질의 | −0.035 |
| 추출 | +0.035 |
| 추론 | +0.023 |
| **추출 + 추론** | **+0.087** |

### 주요 결과

벤치마크마다 테스트 질문 1,000개에 대한 EM과 F1입니다. 같은 백본 안에서 최고 성능은 **굵게**, 두 번째는
<ins>밑줄</ins>로 표시했습니다. 논문에는 정밀도와 재현율도 함께 실려 있습니다.

**Qwen3-8B**

| 방법 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

| 방법 | 2Wiki EM | 2Wiki F1 | HotpotQA EM | HotpotQA F1 | MuSiQue EM | MuSiQue F1 |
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

### 어려운 질문에서도, 적은 비용으로

MuSiQue에서 STRIDE+FG는 추론 깊이와 관계없이 STRIDE 대비 EM을 상대적으로 약 30% 높입니다(Qwen3-8B).

| 홉 수 | 질문 수 | STRIDE | STRIDE+FG | 상대 향상 |
|---|---:|---:|---:|---:|
| 2-hop | 619 | 0.328 | 0.426 | +29.9% |
| 3-hop | 257 | 0.260 | 0.339 | +30.4% |
| 4-hop | 124 | 0.149 | 0.194 | +30.2% |
| 전체 | 1,000 | 0.288 | 0.375 | +30.2% |

FG를 쓰면 추출기와 추론기가 질문 하나에 쓰는 LLM 토큰이 합쳐서 2~5% 늘어납니다.

<details>
<summary><b>예시: HotpotQA 실행 과정</b></summary>
<br>

**질문:** Which person that recorded the album “Focus Plays Focus” was born on 24 December 1946?
(정답: Jan Akkerman)

**계획:**

- *o*<sub>1</sub> Who recorded the album “Focus Plays Focus”?
- *o*<sub>2</sub> What is the birth date of each person who recorded “Focus Plays Focus”?
- *o*<sub>3</sub> Which person among them was born on 24 December 1946?

두 시스템은 *o*<sub>1</sub>에 대해 같은 근거를 가져옵니다. 이 앨범은 네덜란드 록 밴드 Focus가 Thijs van Leer,
Jan Akkerman, Martin Dresden, Hans Cleuver로 이루어진 원년 멤버로 녹음했다는 내용입니다.

| 단계 | STRIDE | STRIDE+FG |
|---|---|---|
| *o*<sub>1</sub>의 결과 | Focus (the band) | Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub>의 검색 질의 | birth date of Focus | birth date of Focus, Thijs van Leer, Jan Akkerman, Martin Dresden, Hans Cleuver |
| *o*<sub>2</sub>의 결과 | 해결 못 함 | 24 December 1946 |
| 최종 답 | None ✗ | Jan Akkerman ✓ |

STRIDE+FG는 *o*<sub>2</sub>가 사람 한 명 한 명을 묻는다는 것을 볼 수 있어서, 밴드 멤버까지 남겨 둡니다.

</details>

## 🧩 코드

이 저장소에는 Qwen3-8B를 쓰는 STRIDE+FG 구현이 들어 있습니다. SelfAsk+FG, DualRAG+FG, GPT-4o-mini 실험은
포함되어 있지 않습니다.

```text
flg/
├── pipeline.py     STRIDE: 플래너, 감독자, 추출기, 추론기와 단계별 안내
├── guidance.py     남은 연산 G_i와 각 단계에 덧붙이는 문구
├── parsing.py      계획, 감독자 행동, 답을 데이터로 파싱
├── prompts/        플래너, 감독자, 추출기, 추론기 프롬프트
├── retrieval.py    Contriever 인코더, FAISS 인덱스, 질문별 후보 문서 검색
├── backends.py     vLLM 배치 생성과 이어서 실행할 수 있는 호출 캐시
├── data.py         IRCoT 데이터에서 만드는 테스트 분할, 문서 코퍼스, 후보 문서 풀
├── metrics.py      EM, F1, 정밀도, 재현율
└── io.py           JSON과 해시 도우미
assets/             그림
third_party/        STRIDE 라이선스와 고지
```

- **안내 단계:** `RunConfig(guidance=...)`에는 `none`, `retrieval`, `extraction`, `reasoning`,
  `extraction+reasoning`(+FG 설정), `all`을 넣을 수 있습니다.
- **공유 계획:** 계획은 한 번만 만들고 STRIDE와 모든 안내 설정이 함께 쓰므로, 비교에서 안내의 효과만 따로 볼 수 있습니다.
- **백본:** vLLM으로 돌리는 Qwen3-8B, thinking 비활성화, temperature 1.0, top-p 0.95, top-k 20, 호출당 최대
  512개 새 토큰.
- **검색:** masked mean pooling을 쓰는 Contriever와 FAISS 내적 검색. 후보 문서(질문마다 주어진 IRCoT 문단을
  32개 질문 단위로 모은 것)에서 상위 3개(HotpotQA는 5개)를 가져오고, 질문당 최대 5번 반복합니다.
- **데이터:** 2WikiMultiHopQA, HotpotQA, MuSiQue의
  [IRCoT 전처리 데이터](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view). 테스트 분할마다
  IRCoT 테스트 질문 500개와 학습 분할에서 뽑은 500개가 들어갑니다.

## 📝 인용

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

## 🙏 감사의 글

플래너, 감독자, 추출기, 추론기 프롬프트는 [STRIDE](https://github.com/MINE-USTC/STRIDE)(Apache-2.0)를 바탕으로
고쳐 썼습니다. 자세한 내용은 [third_party/](third_party)에 있습니다. 테스트 분할은 2WikiMultiHopQA, HotpotQA,
MuSiQue의 IRCoT 전처리 데이터로 만듭니다.

## 📄 라이선스

코드는 [Apache License 2.0](LICENSE)으로 공개합니다. 논문은 CC BY 4.0 라이선스를 따릅니다. 데이터셋과 모델
가중치는 각자의 라이선스를 따르며 이 저장소에서 배포하지 않습니다.

## ✨ 크레딧

이 저장소의 2026년 12월 정리 작업은 README까지 포함해 Claude가 Claude Duet에서 작업했으며,
[Claude Duet promotional credit (December offer)](https://support.claude.com/en/articles/18709048-claude-duet-promotional-credit-december-offer)를 사용했습니다.
