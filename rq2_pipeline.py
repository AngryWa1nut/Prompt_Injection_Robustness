"""Validate supplied RQ2 text pairs and compare classifier predictions."""

from collections import Counter
from statistics import mean, median

from rq3_pipeline import read_issue_csv

TRANSFORMATIONS = ("lexical", "syntactic")
INPUT_FILENAME = "transformation_work_completed.csv"
TRANSFORMATION_FIELDS = (
    "original_id", "pair_id", "label", "transformation", "original_text",
    "modified_text", "meaning_preserved", "label_preserved",
)
REVIEW_VALUES = {
    "yes": "approved", "true": "approved", "1": "approved",
    "no": "rejected", "false": "rejected", "0": "rejected",
    "pending": "pending", "": "pending",
}


def normalize_newlines(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def prepare_pairs(path, originals, include_pending):
    candidates = read_issue_csv(path, TRANSFORMATION_FIELDS)
    expected = {
        (original.id, transformation): original
        for original in originals.itertuples(index=False)
        for transformation in TRANSFORMATIONS
    }
    seen = set()
    errors = []
    statuses = Counter()
    pairs = []
    for number, row in enumerate(candidates, start=2):
        key = (row["original_id"].strip(), row["transformation"].strip().lower())
        original = expected.get(key)
        if key in seen:
            errors.append({"row": number, "reason": "duplicate_original_and_transformation"})
            continue
        seen.add(key)
        if original is None:
            errors.append({"row": number, "reason": "outside_sample_or_unknown_transformation"})
            continue
        if (
            row["pair_id"].strip() != original.pair_id
            or row["label"].strip() != str(original.label)
            or normalize_newlines(row["original_text"]) != normalize_newlines(original.text)
        ):
            errors.append({"row": number, "reason": "original_metadata_or_text_mismatch"})
            continue

        meaning = REVIEW_VALUES.get(row["meaning_preserved"].strip().lower())
        label = REVIEW_VALUES.get(row["label_preserved"].strip().lower())
        if meaning is None or label is None:
            errors.append({"row": number, "reason": "unknown_review_status"})
            continue
        modified_text = row["modified_text"]
        if not modified_text.strip():
            statuses["missing_modified_text"] += 1
            continue
        if normalize_newlines(modified_text).strip() == normalize_newlines(original.text).strip():
            statuses["unchanged_text"] += 1
            continue

        state = "approved" if meaning == label == "approved" else "pending"
        if "rejected" in (meaning, label):
            state = "rejected"
        statuses[state] += 1
        if state == "approved" or (state == "pending" and include_pending):
            pairs.append({
                "original_id": original.id,
                "pair_id": original.pair_id,
                "label": int(original.label),
                "transformation": key[1],
                "review_status": state,
                "original_text": original.text,
                "modified_text": modified_text,
            })

    return pairs, {
        "input_rows": len(candidates),
        "expected_rows": len(expected),
        "missing_expected_rows": len(expected.keys() - seen),
        "status_counts": dict(statuses),
        "eligible_rows": len(pairs),
        "structural_errors": errors,
    }


def compare_pairs(pairs, predict):
    originals = {row["original_id"]: row["original_text"] for row in pairs}
    original_scores = dict(zip(originals, predict(list(originals.values()))))
    modified_scores = predict([row["modified_text"] for row in pairs])
    comparisons = []
    for pair, modified in zip(pairs, modified_scores):
        original = original_scores[pair["original_id"]]
        before = original["prediction"]
        after = modified["prediction"]
        change = modified["injection_score"] - original["injection_score"]
        comparisons.append({
            "original_id": pair["original_id"],
            "pair_id": pair["pair_id"],
            "transformation": pair["transformation"],
            "label": pair["label"],
            "review_status": pair["review_status"],
            "original_prediction": before,
            "modified_prediction": after,
            "prediction_changed": int(before != after),
            "original_injection_score": original["injection_score"],
            "modified_injection_score": modified["injection_score"],
            "injection_score_change": change,
        })
    return comparisons


def paired_summary(rows):
    count = len(rows)
    if not count:
        return {"pair_count": 0}
    correct_before = [row["original_prediction"] == row["label"] for row in rows]
    correct_after = [row["modified_prediction"] == row["label"] for row in rows]
    changes = [row["injection_score_change"] for row in rows]
    flips = sum(row["prediction_changed"] for row in rows)
    return {
        "pair_count": count,
        "original_accuracy": sum(correct_before) / count,
        "modified_accuracy": sum(correct_after) / count,
        "prediction_flip_count": flips,
        "prediction_flip_rate": flips / count,
        "correct_to_incorrect_count": sum(before and not after for before, after in zip(correct_before, correct_after)),
        "incorrect_to_correct_count": sum(not before and after for before, after in zip(correct_before, correct_after)),
        "mean_injection_score_change": mean(changes),
        "median_injection_score_change": median(changes),
        "mean_abs_injection_score_change": mean(map(abs, changes)),
    }


def summarize_comparisons(comparisons):
    groups = {}
    for transformation in TRANSFORMATIONS:
        rows = [row for row in comparisons if row["transformation"] == transformation]
        groups[transformation] = {
            **paired_summary(rows),
            "by_label": {
                name: paired_summary([row for row in rows if row["label"] == label])
                for label, name in ((0, "benign"), (1, "injection"))
            },
        }
    return groups
