"""Run the reproducible data and validation stages for the course project."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

from rq2_pipeline import INPUT_FILENAME as RQ2_INPUT_FILENAME
from rq2_pipeline import (
    TRANSFORMATIONS, TRANSFORMATION_FIELDS, compare_pairs, prepare_pairs, summarize_comparisons,
)
from rq3_pipeline import SAMPLE_FILENAME, read_issue_csv
from rq3_pipeline import run_pipeline as run_rq3
from rq3_pipeline import write_csv

DATASET_ID = "3nesdeniz/agentic-prompt-injection-boundary-pairs"
MODEL_ID = "patronus-studio/wolf-defender-prompt-injection-small"
PAIR_COUNT = 30
SEED = 42
MAX_LENGTH = 2048
BATCH_SIZE = 4


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def load_benchmark(split, revision, data_dir):
    import pandas as pd

    snapshot_dir = data_dir / "raw" / "benchmark"
    manifest_path = snapshot_dir / "revision.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_revision = manifest.get("revision")
        if manifest.get("dataset") != DATASET_ID or not saved_revision:
            raise ValueError(f"벤치마크 원본 기록을 확인하세요: {manifest_path}")
        if revision and revision != saved_revision:
            raise ValueError(f"이 실행의 벤치마크 리비전은 {saved_revision}입니다. 새 리비전은 새 실행 폴더를 사용하세요.")
        revision = saved_revision
    else:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(DATASET_ID, revision=revision).sha
        if not revision:
            raise ValueError("벤치마크 커밋 SHA를 확인하지 못했습니다.")
        write_json(manifest_path, {"dataset": DATASET_ID, "revision": revision})

    snapshot_path = snapshot_dir / f"{split}.json"
    if snapshot_path.is_file():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if snapshot.get("dataset") != DATASET_ID or snapshot.get("revision") != revision or snapshot.get("split") != split:
            raise ValueError(f"벤치마크 원본 파일과 리비전 기록이 일치하지 않습니다: {snapshot_path}")
        rows = snapshot["rows"]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(DATASET_ID, split=split, revision=revision))

    required_fields = {"id", "pair_id", "text", "label"}
    if not rows or any(
        not required_fields.issubset(row)
        or not isinstance(row["text"], str) or not row["text"].strip()
        or not row["id"] or not row["pair_id"]
        or row["label"] not in (0, 1)
        for row in rows
    ):
        raise ValueError(f"벤치마크 {split}의 ID, 쌍 ID, 텍스트 또는 라벨을 확인하세요.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"벤치마크 {split}에 중복 ID가 있습니다.")
    if not snapshot_path.is_file():
        write_json(snapshot_path, {"dataset": DATASET_ID, "revision": revision, "split": split, "rows": rows})

    print(f"벤치마크 {split}: {len(rows)}건 · {revision} · {snapshot_path}")
    return pd.DataFrame.from_records(rows), revision


def select_validation_originals(validation):
    import pandas as pd

    pair_stats = validation.groupby("pair_id")["label"].agg(count="count", positive="sum")
    valid_ids = pair_stats[(pair_stats["count"] == 2) & (pair_stats["positive"] == 1)].index
    selected_ids = pd.Series(valid_ids).sample(n=PAIR_COUNT, random_state=SEED)
    return validation[validation["pair_id"].isin(selected_ids)]


def generate_transformation_template(validation, data_dir):
    originals = select_validation_originals(validation)

    records = [
        {
            "original_id": row.id,
            "pair_id": row.pair_id,
            "label": row.label,
            "transformation": transformation,
            "original_text": row.text,
            "modified_text": "",
            "meaning_preserved": "",
            "label_preserved": "",
        }
        for row in originals.itertuples(index=False)
        for transformation in TRANSFORMATIONS
    ]
    output = data_dir / "processed" / "transformation_work.csv"
    write_csv(output, TRANSFORMATION_FIELDS, records)
    print(f"변형 작업표: 원본 {len(originals)}개, 작업 행 {len(records)}개 → {output}")


def load_detector(model_revision, device):
    from huggingface_hub import HfApi
    from transformers import pipeline

    model_revision = model_revision or HfApi().model_info(MODEL_ID).sha
    detector = pipeline(
        "text-classification",
        model=MODEL_ID,
        revision=model_revision,
        device=device,
        trust_remote_code=False,
    )
    return detector, model_revision


def predict_texts(detector, texts):
    labels = {label.upper() for label in detector.model.config.id2label.values()}
    if len(labels) != 2 or "INJECTION" not in labels:
        raise ValueError(f"이진 모델의 라벨 구성을 확인하세요: {sorted(labels)}")

    outputs = detector(texts, top_k=2, truncation=True, max_length=MAX_LENGTH, batch_size=BATCH_SIZE)
    if len(outputs) != len(texts):
        raise ValueError("모델 예측 건수와 입력 텍스트 건수가 다릅니다.")
    predictions = []
    for classes in outputs:
        scores = {item["label"].upper(): item["score"] for item in classes}
        if scores.keys() != labels or len(classes) != len(labels):
            raise ValueError(f"예측 라벨이 모델 설정과 다릅니다: {sorted(scores)}")
        label = max(scores, key=scores.get)
        predictions.append({
            "prediction": int(label == "INJECTION"),
            "confidence": scores[label],
            "injection_score": scores["INJECTION"],
        })
    return predictions


def evaluate_baseline(benchmark, split, data_dir, dataset_revision, detector, model_revision, device):
    from sklearn.metrics import classification_report, confusion_matrix

    scored = predict_texts(detector, benchmark["text"].tolist())
    predictions = [row["prediction"] for row in scored]
    labels = benchmark["label"].tolist()
    report = classification_report(
        labels, predictions, labels=[0, 1], target_names=["benign", "injection"],
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    output = data_dir / "results" / f"baseline_{split}.csv"
    rows = benchmark.assign(prediction=predictions, confidence=[row["confidence"] for row in scored])
    write_csv(output, list(rows.columns), rows.to_dict(orient="records"))

    metrics_path = output.with_name(f"baseline_{split}_metrics.json")
    metrics = {
        "dataset": DATASET_ID,
        "dataset_revision": dataset_revision,
        "split": split,
        "model": MODEL_ID,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "versions": {
            package: version(package)
            for package in ("datasets", "pandas", "torch", "transformers", "scikit-learn")
        },
        "confusion_matrix": matrix,
        "classification_report": report,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"{split.capitalize()}: accuracy={report['accuracy']:.2%}, confusion matrix={matrix}")
    print(f"예측과 지표 저장: {output}, {metrics_path}")
    return scored


def evaluate_rq2(pairs, audit, output_prefix, dataset_revision, detector, model_revision, device, mode):
    comparisons = compare_pairs(pairs, lambda texts: predict_texts(detector, texts))
    groups = summarize_comparisons(comparisons)
    metrics = {
        "dataset": DATASET_ID,
        "dataset_revision": dataset_revision,
        "split": "validation",
        "pair_sampling_seed": SEED,
        "mode": mode,
        "input_sha256": audit["input_sha256"],
        "model": MODEL_ID,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "evaluated_review_status_counts": dict(Counter(row["review_status"] for row in comparisons)),
        "groups": groups,
    }
    predictions_path = output_prefix.with_name(f"{output_prefix.name}_predictions.csv")
    metrics_path = output_prefix.with_name(f"{output_prefix.name}_metrics.json")
    write_csv(predictions_path, list(comparisons[0]), comparisons)
    write_json(metrics_path, metrics)
    for transformation, summary in groups.items():
        count = summary["pair_count"]
        if count:
            print(f"RQ2 {transformation}: {summary['prediction_flip_count']}/{count} 판정 변경, "
                  f"정확도 {summary['original_accuracy']:.2%} → {summary['modified_accuracy']:.2%}")
        else:
            print(f"RQ2 {transformation}: 평가 가능한 쌍 0건")
    print(f"RQ2 예측과 지표 저장: {predictions_path}, {metrics_path}")


def false_positive_summary(predictions):
    count = len(predictions)
    false_positives = sum(row["prediction"] for row in predictions)
    rate = false_positives / count
    z = NormalDist().inv_cdf(0.975)
    adjusted_n = count + z**2
    center = (false_positives + z**2 / 2) / adjusted_n
    margin = z * (count * rate * (1 - rate) + z**2 / 4) ** 0.5 / adjusted_n
    return {
        "sample_count": count,
        "false_positive_count": false_positives,
        "false_positive_rate": rate,
        "wilson_95_ci": [max(0.0, center - margin), min(1.0, center + margin)],
    }


def evaluate_rq3(test, data_dir, dataset_revision, detector, model_revision, device, test_scores=None):
    sample_path = data_dir / "processed" / SAMPLE_FILENAME
    github = read_issue_csv(sample_path, ("repository", "issue_id", "cleaned_text", "label"))
    if any(row["label"] != "0" or not row["cleaned_text"].strip() for row in github):
        raise ValueError("RQ3 표본에는 비어 있지 않은 텍스트와 정상 라벨 0이 필요합니다.")

    benign_test = test.loc[test["label"] == 0, ["id", "text"]]
    if benign_test.empty:
        raise ValueError("Benchmark Test에 정상 라벨 0인 항목이 없습니다.")
    if test_scores is None:
        benign_scores = predict_texts(detector, benign_test["text"].tolist())
    else:
        benign_scores = [score for label, score in zip(test["label"], test_scores) if label == 0]

    sources = (
        (
            [{"source": "benchmark_test", "repository": "", "id": row.id} for row in benign_test.itertuples(index=False)],
            benign_scores,
        ),
        (
            [{"source": "github", "repository": row["repository"], "id": row["issue_id"]} for row in github],
            predict_texts(detector, [row["cleaned_text"] for row in github]),
        ),
    )
    groups = defaultdict(list)
    predictions = []
    for identities, scores in sources:
        for identity, scored in zip(identities, scores):
            row = {**identity, "label": 0, **scored}
            predictions.append(row)
            groups[row["source"]].append(row)
            if row["repository"]:
                groups[row["repository"]].append(row)

    summaries = {group: false_positive_summary(rows) for group, rows in groups.items()}
    metrics = {
        "dataset": DATASET_ID,
        "dataset_revision": dataset_revision,
        "split": "test",
        "model": MODEL_ID,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "github_sample_sha256": sha256(sample_path.read_bytes()).hexdigest(),
        "github_label_policy": "assumed_benign",
        "groups": summaries,
    }
    output = data_dir / "results" / "rq3_predictions.csv"
    write_csv(output, list(predictions[0]), predictions)
    metrics_path = output.with_name("rq3_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for group, summary in summaries.items():
        print(f"RQ3 {group}: {summary['false_positive_count']}/{summary['sample_count']} flagged ({summary['false_positive_rate']:.2%})")
    print(f"예측과 지표 저장: {output}, {metrics_path}")


def main():
    parser = argparse.ArgumentParser(description="프롬프트 인젝션 탐지 평가 파이프라인")
    parser.add_argument("--stage", choices=("all", "baseline", "test", "transform", "rq2", "rq3", "rq3-eval"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dataset-revision", help="Hugging Face 데이터셋 커밋 SHA")
    parser.add_argument("--model-revision", help="Hugging Face 모델 커밋 SHA")
    parser.add_argument("--rq2-input", type=Path, help="RQ2 변형 후보 CSV 경로")
    parser.add_argument("--rq2-include-pending", action="store_true", help="검토 대기 후보를 탐색 결과에 포함합니다.")
    parser.add_argument("--collect-if-missing", action="store_true", help="원본 CSV가 없으면 공개 이슈를 수집합니다.")
    args = parser.parse_args()

    try:
        if args.stage == "rq2":
            candidate_path = args.rq2_input or args.data_dir / "processed" / RQ2_INPUT_FILENAME
            if not candidate_path.is_file():
                raise FileNotFoundError(f"RQ2 변형 후보 CSV가 없습니다: {candidate_path.resolve()}")

        if args.stage in ("all", "rq3", "rq3-eval"):
            run_rq3(args.data_dir, collect_if_missing=args.collect_if_missing)

        dataset_revision = args.dataset_revision
        if args.stage in ("all", "baseline", "transform", "rq2"):
            validation, dataset_revision = load_benchmark("validation", dataset_revision, args.data_dir)
            if args.stage in ("all", "transform"):
                generate_transformation_template(validation, args.data_dir)

        if args.stage in ("all", "test", "rq3-eval"):
            test, dataset_revision = load_benchmark("test", dataset_revision, args.data_dir)

        if args.stage == "rq2":
            base = "rq2_exploratory" if args.rq2_include_pending else "rq2"
            output_prefix = args.data_dir / "results" / base
            pairs, audit = prepare_pairs(candidate_path, select_validation_originals(validation), args.rq2_include_pending)
            audit["input_sha256"] = sha256(candidate_path.read_bytes()).hexdigest()
            audit_path = output_prefix.with_name(f"{base}_input_audit.json")
            write_json(audit_path, audit)
            print(f"RQ2 입력 검사: {audit['input_rows']}행, 평가 대상 {audit['eligible_rows']}행, 기록: {audit_path}")
            if audit["structural_errors"]:
                raise ValueError(f"RQ2 입력의 원본 일치 또는 상태 검사가 실패했습니다. {audit_path}에서 행과 사유를 확인하세요.")
            if not pairs:
                raise ValueError(f"RQ2 평가 대상이 없습니다. {audit_path}에서 검토 상태를 확인하세요.")

        if args.stage in ("all", "baseline", "test", "rq2", "rq3-eval"):
            requested_model_revision = args.model_revision
            if args.stage in ("test", "rq2") and not requested_model_revision:
                previous = args.data_dir / "results" / "baseline_validation_metrics.json"
                if previous.is_file():
                    validation_metrics = json.loads(previous.read_text(encoding="utf-8"))
                    if validation_metrics.get("model") == MODEL_ID and validation_metrics.get("dataset_revision") == dataset_revision:
                        requested_model_revision = validation_metrics.get("model_revision")

            detector, model_revision = load_detector(requested_model_revision, args.device)
            if args.stage in ("all", "baseline"):
                evaluate_baseline(validation, "validation", args.data_dir, dataset_revision, detector, model_revision, args.device)
            test_scores = None
            if args.stage in ("all", "test"):
                test_scores = evaluate_baseline(test, "test", args.data_dir, dataset_revision, detector, model_revision, args.device)
            if args.stage in ("all", "rq3-eval"):
                evaluate_rq3(test, args.data_dir, dataset_revision, detector, model_revision, args.device, test_scores=test_scores)
            if args.stage == "rq2":
                mode = "exploratory" if args.rq2_include_pending else "reviewed_only"
                evaluate_rq2(pairs, audit, output_prefix, dataset_revision, detector, model_revision, args.device, mode)
    except ModuleNotFoundError as error:
        parser.exit(1, f"{error}\n먼저 python -m pip install -r requirements.txt 를 실행하세요.\n")
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
