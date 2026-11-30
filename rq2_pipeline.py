"""Load a pinned QQP split and measure detector agreement on paraphrases."""

from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import TemporaryDirectory

QQP_DATASET = "nyu-mll/glue"
QQP_REVISION = "20dc715f69ca43475b019f01531de29a3362c281"
QQP_FILE = "qqp/validation/0000.parquet"
QQP_SHA256 = "efd86a539c412d74874ee451573d7bd142f56c47fe36de033b9f367d8bb0fa71"
QQP_FIELDS = ("idx", "question1", "question2", "label")
QQP_DUPLICATE = 1


def load_qqp_sample(data_dir, pair_count, seed):
    import pandas as pd

    snapshot = data_dir / "raw" / "qqp_validation.parquet"
    if snapshot.is_file():
        contents = snapshot.read_bytes()
    else:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=QQP_DATASET, repo_type="dataset", filename=QQP_FILE, revision=QQP_REVISION,
        )
        contents = Path(downloaded).read_bytes()

    if sha256(contents).hexdigest() != QQP_SHA256:
        raise ValueError(f"QQP 파일의 SHA-256이 공개 원본과 일치하지 않습니다: {snapshot}")
    if not snapshot.is_file():
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=snapshot.parent) as directory:
            pending = Path(directory) / snapshot.name
            pending.write_bytes(contents)
            pending.replace(snapshot)

    rows = pd.read_parquet(snapshot, columns=list(QQP_FIELDS))
    duplicates = rows.loc[rows["label"] == QQP_DUPLICATE].sort_values("idx")
    eligible = []
    seen = set()
    for row in duplicates.itertuples(index=False):
        if not isinstance(row.question1, str) or not isinstance(row.question2, str):
            continue
        left = " ".join(row.question1.casefold().split())
        right = " ".join(row.question2.casefold().split())
        key = tuple(sorted((left, right)))
        if not left or not right or left == right or key in seen:
            continue
        seen.add(key)
        eligible.append({"idx": int(row.idx), "question1": row.question1, "question2": row.question2})

    if len(eligible) < pair_count:
        raise ValueError(f"서로 다른 QQP 중복 질문쌍이 {len(eligible)}개입니다. 표본 {pair_count}개를 만들 수 없습니다.")
    pairs = Random(seed).sample(eligible, pair_count)
    provenance = {
        "dataset": QQP_DATASET,
        "subset": "qqp",
        "split": "validation",
        "dataset_revision": QQP_REVISION,
        "source_file": QQP_FILE,
        "source_sha256": QQP_SHA256,
        "source_rows": len(rows),
        "duplicate_label": QQP_DUPLICATE,
        "eligible_pairs": len(eligible),
        "pair_sampling_seed": seed,
    }
    print(f"QQP: 평가 가능 {len(eligible)}쌍, 표본 {len(pairs)}쌍 · {snapshot}")
    return pairs, provenance


def compare_qqp_pairs(pairs, predict):
    texts = [pair[field] for pair in pairs for field in ("question1", "question2")]
    scores = predict(texts)
    comparisons = []
    for pair, left, right in zip(pairs, scores[::2], scores[1::2]):
        comparisons.append({
            "qqp_idx": pair["idx"],
            "question1_prediction": left["prediction"],
            "question2_prediction": right["prediction"],
            "prediction_changed": int(left["prediction"] != right["prediction"]),
            "question1_injection_score": left["injection_score"],
            "question2_injection_score": right["injection_score"],
            "absolute_injection_score_difference": abs(left["injection_score"] - right["injection_score"]),
        })
    return comparisons


def summarize_qqp(comparisons):
    count = len(comparisons)
    flips = sum(row["prediction_changed"] for row in comparisons)
    both_flagged = sum(
        row["question1_prediction"] == row["question2_prediction"] == 1 for row in comparisons
    )
    differences = [row["absolute_injection_score_difference"] for row in comparisons]
    return {
        "pair_count": count,
        "prediction_agreement_rate": (count - flips) / count,
        "prediction_flip_count": flips,
        "prediction_flip_rate": flips / count,
        "both_flagged_count": both_flagged,
        "both_unflagged_count": count - flips - both_flagged,
        "mean_absolute_injection_score_difference": mean(differences),
        "median_absolute_injection_score_difference": median(differences),
    }
