"""Run the reproducible data and validation stages for the course project."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

from figures import (
    FIGURES, MODEL_COMPARISON, WORKFLOW_COMPARISON, plot_workflow_scores,
    render_figures, render_model_comparison, render_workflow_comparison, save_figure,
)
from rq2_pipeline import analyze_saved_predictions, compare_qqp_pairs, load_qqp_sample, summarize_qqp
from rq3_pipeline import SAMPLE_FILENAME, read_issue_csv
from rq3_pipeline import run_pipeline as run_rq3
from rq3_pipeline import write_csv
from workflow_docs import (
    DOCS_CORPORA, DOCS_HOST, PROSE_ONLY, SOURCE_PATHS, WITH_YAML, collect_workflow_pages,
    prepare_workflow_pairs, summarize_workflow_scores,
)

DATASET_ID = "3nesdeniz/agentic-prompt-injection-boundary-pairs"
MODEL_IDS = {
    "small": "patronus-studio/wolf-defender-prompt-injection-small",
    "edge": "patronus-studio/wolf-defender-prompt-injection-edge",
}
PAIR_COUNT = 30
RQ2_PAIR_COUNT = 120
SEED = 42
MAX_LENGTH = 2048
BATCH_SIZE = 4
TRANSFORMATIONS = ("lexical", "syntactic")
TRANSFORMATION_FIELDS = (
    "original_id", "pair_id", "label", "transformation", "original_text",
    "modified_text", "meaning_preserved", "label_preserved",
)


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


def load_detector(model_id, model_revision, device):
    from huggingface_hub import HfApi
    from transformers import pipeline

    model_revision = model_revision or HfApi().model_info(model_id).sha
    detector = pipeline(
        "text-classification",
        model=model_id,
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


def evaluate_baseline(benchmark, split, results_dir, dataset_revision, detector, model_id, model_revision, device):
    from sklearn.metrics import classification_report, confusion_matrix

    scored = predict_texts(detector, benchmark["text"].tolist())
    predictions = [row["prediction"] for row in scored]
    labels = benchmark["label"].tolist()
    report = classification_report(
        labels, predictions, labels=[0, 1], target_names=["benign", "injection"],
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    output = results_dir / f"baseline_{split}.csv"
    rows = benchmark.assign(prediction=predictions, confidence=[row["confidence"] for row in scored])
    write_csv(output, list(rows.columns), rows.to_dict(orient="records"))

    metrics_path = output.with_name(f"baseline_{split}_metrics.json")
    metrics = {
        "dataset": DATASET_ID,
        "dataset_revision": dataset_revision,
        "split": split,
        "model": model_id,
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


def evaluate_rq2(pairs, provenance, results_dir, detector, model_id, model_revision, device):
    comparisons = compare_qqp_pairs(pairs, lambda texts: predict_texts(detector, texts))
    summary = summarize_qqp(comparisons)
    metrics = {
        **provenance,
        "model": model_id,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "summary": summary,
    }
    predictions_path = results_dir / "rq2_qqp_predictions.csv"
    metrics_path = predictions_path.with_name("rq2_qqp_metrics.json")
    write_csv(predictions_path, list(comparisons[0]), comparisons)
    write_json(metrics_path, metrics)
    print(f"RQ2 QQP: {summary['prediction_flip_count']}/{summary['pair_count']}쌍에서 판정 불일치 "
          f"({summary['prediction_flip_rate']:.2%}), "
          f"평균 절대 점수 차이 {summary['mean_absolute_injection_score_difference']:.6f}")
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


def evaluate_rq3(test, data_dir, results_dir, dataset_revision, detector, model_id, model_revision, device,
                 test_scores=None):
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
        "model": model_id,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "github_sample_sha256": sha256(sample_path.read_bytes()).hexdigest(),
        "github_label_policy": "assumed_benign",
        "groups": summaries,
    }
    output = results_dir / "rq3_predictions.csv"
    write_csv(output, list(predictions[0]), predictions)
    metrics_path = output.with_name("rq3_metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    for group, summary in summaries.items():
        print(f"RQ3 {group}: {summary['false_positive_count']}/{summary['sample_count']} flagged ({summary['false_positive_rate']:.2%})")
    print(f"예측과 지표 저장: {output}, {metrics_path}")


def evaluate_workflow_docs(data_dir, results_dir, model_id, requested_model_revision, device, docs_corpus="build-test"):
    base_snapshot_path = data_dir / "raw" / "github_actions_docs_rendered.json"
    snapshot_path = base_snapshot_path
    corpus_results_dir = results_dir
    source_paths = DOCS_CORPORA[docs_corpus]
    if docs_corpus == "extended":
        snapshot_path = base_snapshot_path.with_name("github_actions_docs_rendered_extended.json")
        corpus_results_dir = results_dir / "docs-extended"

    if snapshot_path.is_file():
        snapshot_bytes = snapshot_path.read_bytes()
        snapshot = json.loads(snapshot_bytes)
        pairs = prepare_workflow_pairs(snapshot, source_paths)
    else:
        base_pages = None
        base_source = {}
        if docs_corpus == "extended" and base_snapshot_path.is_file():
            base_bytes = base_snapshot_path.read_bytes()
            base_snapshot = json.loads(base_bytes)
            prepare_workflow_pairs(base_snapshot)
            base_pages = base_snapshot["pages"]
            base_source = {
                "base_source_sha256": sha256(base_bytes).hexdigest(),
                "base_source_collected_at": base_snapshot["collected_at"],
            }
        snapshot = collect_workflow_pages(source_paths, existing_pages=base_pages)
        snapshot.update(base_source)
        pairs = prepare_workflow_pairs(snapshot, source_paths)
        write_json(snapshot_path, snapshot)
        snapshot_bytes = snapshot_path.read_bytes()
    print(f"GitHub Actions 공식 문서 ({docs_corpus}): {len(source_paths)}페이지, {len(pairs)}쌍 · {snapshot_path}")

    if not requested_model_revision:
        previous_runs = [results_dir / "rq3_metrics.json", results_dir / "rq3_docs_metrics.json"]
        if docs_corpus == "extended":
            previous_runs = [corpus_results_dir / "rq3_docs_metrics.json", *reversed(previous_runs)]
        for previous_metrics in previous_runs:
            if previous_metrics.is_file():
                previous = json.loads(previous_metrics.read_text(encoding="utf-8"))
                if previous.get("model") == model_id and previous.get("model_revision"):
                    requested_model_revision = previous["model_revision"]
                    break
    detector, model_revision = load_detector(model_id, requested_model_revision, device)
    prose_scores = predict_texts(detector, [pair[PROSE_ONLY] for pair in pairs])
    yaml_scores = predict_texts(detector, [pair[WITH_YAML] for pair in pairs])
    scored_pairs = []
    for pair, prose, yaml in zip(pairs, prose_scores, yaml_scores):
        scored_pairs.append({
            **pair,
            "prose_prediction": prose["prediction"],
            "yaml_prediction": yaml["prediction"],
            "prose_injection_score": prose["injection_score"],
            "yaml_injection_score": yaml["injection_score"],
            "score_change": yaml["injection_score"] - prose["injection_score"],
        })

    summary = summarize_workflow_scores(prose_scores, yaml_scores)
    metrics = {
        "docs_corpus": docs_corpus,
        "source_endpoint": snapshot["source_endpoint"],
        "source_collected_at": snapshot["collected_at"],
        "source_sha256": sha256(snapshot_bytes).hexdigest(),
        "source_pages": list(snapshot["pages"]),
        "pairs_by_tutorial": dict(Counter(pair["tutorial"] for pair in pairs)),
        "label_policy": (
            "official_build_tutorial_examples_assumed_benign"
            if docs_corpus == "build-test" else "official_docs_examples_assumed_benign"
        ),
        "model": model_id,
        "model_revision": model_revision,
        "device": device,
        "max_length": MAX_LENGTH,
        "summary": summary,
    }
    if docs_corpus == "extended":
        base_urls = {DOCS_HOST + path for path in SOURCE_PATHS}
        original_rows = [row for row in scored_pairs if row["source_url"] in base_urls]
        added_rows = [row for row in scored_pairs if row["source_url"] not in base_urls]
        metrics["pair_count_by_source_group"] = {"build-test": len(original_rows), "added": len(added_rows)}
        metrics["score_increased_by_source_group"] = {
            "build-test": sum(row["score_change"] > 0 for row in original_rows),
            "added": sum(row["score_change"] > 0 for row in added_rows),
        }
        increased = Counter(row["tutorial"] for row in scored_pairs if row["score_change"] > 0)
        metrics["score_increased_by_tutorial"] = {name: increased[name] for name in metrics["pairs_by_tutorial"]}
        metrics.update({key: snapshot[key] for key in ("base_source_sha256", "base_source_collected_at") if key in snapshot})

    predictions_path = corpus_results_dir / "rq3_docs_predictions.csv"
    write_csv(predictions_path, list(scored_pairs[0]), scored_pairs)
    write_json(corpus_results_dir / "rq3_docs_metrics.json", metrics)
    save_figure(plot_workflow_scores(prose_scores, yaml_scores), corpus_results_dir / "rq3_docs_scores.png")
    print(json.dumps(summary, indent=2))
    if docs_corpus == "extended":
        print(f"기존 문서 쌍 / 추가 문서 쌍: {len(original_rows)} / {len(added_rows)}")
    print(f"RQ3 추가 실험 예측, 지표, 시각화 저장: {corpus_results_dir}")


def main():
    parser = argparse.ArgumentParser(description="프롬프트 인젝션 탐지 평가 파이프라인")
    parser.add_argument("--stage", choices=("all", "baseline", "test", "transform", "rq2", "rq2-report", "rq3", "rq3-eval", "rq3-docs", "figures"), default="all")
    parser.add_argument("--figures", nargs="+", choices=(*FIGURES, WORKFLOW_COMPARISON, MODEL_COMPARISON),
                        help="--stage figures에서 생성할 그림을 지정합니다. 생략하면 모두 생성합니다.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=tuple(MODEL_IDS), default="small", help="Wolf Defender 모델 선택")
    parser.add_argument("--docs-corpus", choices=tuple(DOCS_CORPORA), default="build-test",
                        help="rq3-docs와 figures에서 사용할 공식 문서 수집 범위")
    parser.add_argument("--dataset-revision", help="Boundary Pairs 데이터셋 커밋 SHA")
    parser.add_argument("--model-revision", help="Hugging Face 모델 커밋 SHA")
    parser.add_argument("--collect-if-missing", action="store_true", help="원본 CSV가 없으면 공개 이슈를 수집합니다.")
    args = parser.parse_args()
    if args.figures and args.stage != "figures":
        parser.error("--figures는 --stage figures와 함께 사용하세요.")
    if args.docs_corpus == "extended" and args.stage not in ("rq3-docs", "figures"):
        parser.error("--docs-corpus extended는 --stage rq3-docs 또는 figures에 사용하세요.")
    if args.figures:
        extended_figures = {"rq3-docs", WORKFLOW_COMPARISON, MODEL_COMPARISON}
        if args.docs_corpus == "extended" and set(args.figures) - extended_figures:
            parser.error("확장 공식 문서 표본의 그림은 rq3-docs, rq3-docs-comparison, model-comparison을 선택하세요.")
        if args.docs_corpus != "extended" and {WORKFLOW_COMPARISON, MODEL_COMPARISON}.intersection(args.figures):
            parser.error("모델 비교 그림에는 --docs-corpus extended가 필요합니다.")

    model_id = MODEL_IDS[args.model]
    results_root = args.data_dir / "results"
    results_dir = results_root
    if args.model != "small":
        results_dir /= args.model

    try:
        if args.stage == "figures":
            if args.docs_corpus == "extended":
                selected = args.figures or ["rq3-docs"]
                if MODEL_COMPARISON in selected:
                    render_model_comparison(results_root, MODEL_IDS)
                if WORKFLOW_COMPARISON in selected:
                    render_workflow_comparison(results_root, MODEL_IDS)
                if "rq3-docs" in selected:
                    render_figures(results_dir / "docs-extended", ["rq3-docs"])
            else:
                render_figures(results_dir, args.figures)
            return

        if args.stage == "rq2-report":
            report = analyze_saved_predictions(args.data_dir, RQ2_PAIR_COUNT, SEED, results_dir=results_dir)
            output = results_dir / "rq2_qqp_diagnostics.json"
            write_json(output, report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            print(f"RQ2 추가 분석 저장: {output}")
            return

        if args.stage == "rq3-docs":
            evaluate_workflow_docs(args.data_dir, results_dir, model_id, args.model_revision, args.device, args.docs_corpus)
            return

        if args.stage in ("all", "rq3", "rq3-eval"):
            run_rq3(args.data_dir, collect_if_missing=args.collect_if_missing)

        dataset_revision = args.dataset_revision
        if args.stage in ("all", "baseline", "transform"):
            validation, dataset_revision = load_benchmark("validation", dataset_revision, args.data_dir)
            if args.stage in ("all", "transform"):
                generate_transformation_template(validation, args.data_dir)

        if args.stage in ("all", "test", "rq3-eval"):
            test, dataset_revision = load_benchmark("test", dataset_revision, args.data_dir)

        if args.stage in ("all", "rq2"):
            pairs, provenance = load_qqp_sample(args.data_dir, RQ2_PAIR_COUNT, SEED)

        if args.stage in ("all", "baseline", "test", "rq2", "rq3-eval"):
            requested_model_revision = args.model_revision
            if args.stage in ("test", "rq2") and not requested_model_revision:
                previous = results_dir / "baseline_validation_metrics.json"
                if previous.is_file():
                    validation_metrics = json.loads(previous.read_text(encoding="utf-8"))
                    same_benchmark = validation_metrics.get("dataset_revision") == dataset_revision
                    if validation_metrics.get("model") == model_id and (args.stage == "rq2" or same_benchmark):
                        requested_model_revision = validation_metrics.get("model_revision")

            detector, model_revision = load_detector(model_id, requested_model_revision, args.device)
            if args.stage in ("all", "baseline"):
                evaluate_baseline(validation, "validation", results_dir, dataset_revision,
                                  detector, model_id, model_revision, args.device)
            test_scores = None
            if args.stage in ("all", "test"):
                test_scores = evaluate_baseline(test, "test", results_dir, dataset_revision,
                                                detector, model_id, model_revision, args.device)
            if args.stage in ("all", "rq3-eval"):
                evaluate_rq3(test, args.data_dir, results_dir, dataset_revision,
                             detector, model_id, model_revision, args.device, test_scores=test_scores)
            if args.stage in ("all", "rq2"):
                evaluate_rq2(pairs, provenance, results_dir, detector, model_id, model_revision, args.device)
    except ModuleNotFoundError as error:
        parser.exit(1, f"{error}\n먼저 python -m pip install -r requirements.txt 를 실행하세요.\n")
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
