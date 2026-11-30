"""Load a pinned QQP split and measure detector agreement on paraphrases."""

import re
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import TemporaryDirectory

from rq3_pipeline import read_issue_csv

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


def analyze_saved_predictions(data_dir, pair_count, seed, *, results_dir=None):
    if results_dir is None:
        results_dir = data_dir / "results"
    prediction_path = results_dir / "rq2_qqp_predictions.csv"
    fields = (
        "qqp_idx", "question1_prediction", "question2_prediction",
        "question1_injection_score", "question2_injection_score",
    )
    predictions = read_issue_csv(prediction_path, fields)
    source_path = data_dir / "raw" / "qqp_validation.parquet"
    if not source_path.is_file():
        raise FileNotFoundError(f"기존 RQ2 실행 폴더에 QQP 원본 파일이 없습니다: {source_path}")
    pairs, provenance = load_qqp_sample(data_dir, pair_count, seed)
    pairs_by_id = {row["idx"]: row for row in pairs}
    prediction_ids = [int(row["qqp_idx"]) for row in predictions]
    if len(prediction_ids) != len(pairs_by_id) or set(prediction_ids) != pairs_by_id.keys():
        raise ValueError("RQ2 예측 CSV의 쌍 ID가 같은 실행의 QQP 표본과 일치하지 않습니다.")

    rows = []
    score_by_prediction = {0: [], 1: []}
    for prediction, idx in zip(predictions, prediction_ids):
        first_label, second_label = (int(prediction[f"question{side}_prediction"]) for side in (1, 2))
        first_score, second_score = (float(prediction[f"question{side}_injection_score"]) for side in (1, 2))
        for label, score in ((first_label, first_score), (second_label, second_score)):
            if label not in score_by_prediction or not 0 <= score <= 1:
                raise ValueError(f"QQP 쌍 {idx}의 판정 또는 점수가 유효하지 않습니다.")
            score_by_prediction[label].append(score)

        pair = pairs_by_id[idx]
        first_words, second_words = (
            set(re.findall(r"[^\W_]+", pair[f"question{side}"].casefold())) for side in (1, 2)
        )
        vocabulary = first_words | second_words
        rows.append({
            "qqp_idx": idx,
            "question1_prediction": first_label,
            "question2_prediction": second_label,
            "prediction_changed": int(first_label != second_label),
            "absolute_injection_score_difference": abs(first_score - second_score),
            "word_overlap": len(first_words & second_words) / len(vocabulary) if vocabulary else 0.0,
        })

    ranked = sorted(rows, key=lambda row: (row["word_overlap"], row["qqp_idx"]))
    quartile = len(ranked) // 4
    if not quartile:
        raise ValueError("단어 겹침의 상·하위 그룹을 비교하려면 4쌍 이상이 필요합니다.")
    overlap_groups = {}
    for name, group in (("lowest_quartile", ranked[:quartile]), ("highest_quartile", ranked[-quartile:])):
        overlap_groups[name] = {
            **summarize_qqp(group),
            "word_overlap_min": group[0]["word_overlap"],
            "word_overlap_max": group[-1]["word_overlap"],
        }

    score_ranges = {}
    for label, name in ((0, "unflagged"), (1, "flagged")):
        scores = score_by_prediction[label]
        score_ranges[name] = {"count": len(scores), "min": min(scores, default=None), "max": max(scores, default=None)}

    return {
        **provenance,
        "predictions_sha256": sha256(prediction_path.read_bytes()).hexdigest(),
        "overall": summarize_qqp(rows),
        "score_ranges_by_prediction": score_ranges,
        "word_overlap_groups": overlap_groups,
        "largest_score_difference": max(rows, key=lambda row: row["absolute_injection_score_difference"]),
    }
