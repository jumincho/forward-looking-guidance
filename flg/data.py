"""Deterministic IRCoT/STRIDE-style 500 + 500 split and global passage corpus."""
from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

from .io import digest, file_digest, write_json, write_jsonl

DATASETS = ("2wikimultihopqa", "hotpotqa", "musique")
IRCoT_ARCHIVE = "https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view"


def group_candidates(rows: list[dict], group_size: int) -> list[dict]:
    """Share candidate documents within deterministic groups of questions."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not rows:
        raise ValueError("Candidate pools are empty")
    by_id = {}
    for row in rows:
        if set(row) != {"id", "document_ids"}:
            raise ValueError("Each candidate pool must contain id and document_ids")
        qid, documents = row["id"], row["document_ids"]
        if not isinstance(qid, str) or not qid or qid in by_id:
            raise ValueError("Question IDs must be nonempty unique strings")
        if (not isinstance(documents, list) or not documents
                or any(not isinstance(d, str) or not d for d in documents)
                or len(documents) != len(set(documents))):
            raise ValueError("Document IDs must be nonempty unique strings")
        by_id[qid] = documents
    ids = sorted(by_id, key=lambda qid: hashlib.sha256(qid.encode()).hexdigest())
    grouped = {}
    for offset in range(0, len(ids), group_size):
        members = ids[offset:offset + group_size]
        documents = sorted({d for qid in members for d in by_id[qid]})
        for qid in members:
            grouped[qid] = documents
    return [{"id": row["id"], "document_ids": list(grouped[row["id"]])} for row in rows]


def prepare(archive: str | Path, output: str | Path, *, seed: int = 42,
            exclude_train_n: int = 10000, extra_n: int = 500,
            candidate_group_size: int = 32) -> dict:
    output = Path(output)
    report = {"source": IRCoT_ARCHIVE, "archive_sha256": file_digest(archive), "seed": seed,
              "exclude_train_n": exclude_train_n, "extra_n": extra_n,
              "candidate_group_size": candidate_group_size, "datasets": {}}
    with zipfile.ZipFile(archive) as z:
        for dataset in DATASETS:
            prefix = "processed_data/" + dataset + "/"
            def read(name):
                with z.open(prefix + name + ".jsonl") as f:
                    for line in f:
                        if line.strip():
                            yield json.loads(line)
            base = list(read("test_subsampled"))
            dev = list(read("dev_subsampled"))
            train_ids = [x["question_id"] for x in read("train")]
            excluded_ids = set(random.Random(seed).sample(train_ids, min(exclude_train_n, len(train_ids))))
            blocked = excluded_ids | {x["question_id"] for x in base + dev}
            pool = [qid for qid in train_ids if qid not in blocked]
            if len(base) != 500 or len(pool) < extra_n:
                raise ValueError(f"Unexpected upstream split size for {dataset}")
            selected = random.Random(seed).sample(pool, extra_n)
            chosen = set(selected)
            extras = {x["question_id"]: x for x in read("train") if x["question_id"] in chosen}
            test = base + [extras[qid] for qid in selected]
            if len({x["question_id"] for x in test + dev}) != len(test) + len(dev):
                raise ValueError("Overlapping or duplicate split IDs")
            out = output / dataset
            corpus = {}
            for split, rows in [("test", test), ("dev", dev)]:
                questions, labels, candidate_pools = [], [], []
                for row in rows:
                    qid = row["question_id"]
                    questions.append({"id": qid, "question": row["question_text"]})
                    answers = [str(span) for obj in row["answers_objects"] for span in obj.get("spans", [])]
                    if not answers:
                        raise ValueError(f"No answer span for {qid}")
                    hops = int(m.group(1)) if (m := re.match(r"(\d)hop", qid)) else None
                    labels.append({"id": qid, "answer": answers[0], "aliases": answers[1:], "hops": hops,
                                   "source_split": "ircot_test" if row in base else ("ircot_dev" if split == "dev" else "train_extra")})
                    # Global corpus across all questions. Never index gold answers or annotations.
                    candidate_ids = []
                    for ctx in row.get("pinned_contexts", []) + row["contexts"]:
                        title = ctx["title"]
                        text = ctx["paragraph_text"].replace("\n", " ")
                        key = digest([title, text])
                        corpus.setdefault(key, {"id": key, "title": title, "text": text})
                        candidate_ids.append(key)
                    candidate_pools.append({"id": qid, "document_ids": list(dict.fromkeys(candidate_ids))})
                write_jsonl(out / f"{split}.questions.jsonl", questions)
                write_jsonl(out / f"{split}.labels.jsonl", labels)
                write_jsonl(out / f"{split}.candidate_pools.jsonl",
                            group_candidates(candidate_pools, candidate_group_size))
            write_jsonl(out / "corpus.jsonl", corpus.values())
            info = {"test_n": len(test), "dev_n": len(dev), "corpus_n": len(corpus),
                    "base_ids": [x["question_id"] for x in base], "extra_ids": selected,
                    "dev_ids": [x["question_id"] for x in dev],
                    "train_exclusion_ids_sha256": digest(sorted(excluded_ids)),
                    "test_hops": dict(Counter(re.match(r"\dhop", x["question_id"])[0]
                                              for x in test if re.match(r"\dhop", x["question_id"]))) }
            info["candidate_group_size"] = candidate_group_size
            info["candidate_group_order"] = "sha256_id"
            info["files"] = {p.name: file_digest(p) for p in sorted(out.glob("*.jsonl"))}
            report["datasets"][dataset] = info
            write_json(out / "manifest.json", info)
    write_json(output / "manifest.json", report)
    return report
