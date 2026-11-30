"""Render presentation figures from saved evaluation outputs."""

import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from rq3_pipeline import read_issue_csv
from workflow_docs import DOCS_HOST, PROSE_ONLY, SOURCE_PATHS, WITH_YAML

INK = "#142924"
MUTED = "#435953"
GREEN = "#006B50"
GRID = "#D8E3DD"
AMBER = "#AC4C13"
WORKFLOW_COMPARISON = "rq3-docs-comparison"


def make_figure(title, subtitle, *, left=0.14, right=0.94, bottom=0.22):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8.2, 4.9), facecolor="white")
    FigureCanvasAgg(figure)
    figure.subplots_adjust(left=left, right=right, bottom=bottom, top=0.80)
    figure.text(0.07, 0.94, title, color=INK, fontsize=18, weight="bold", va="top")
    figure.text(0.07, 0.86, subtitle, color=MUTED, fontsize=11, va="top")
    axes = figure.subplots()
    axes.tick_params(colors=MUTED, length=0, labelsize=11, pad=7)
    axes.tick_params(which="minor", length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_axisbelow(True)
    return figure, axes


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        figure.savefig(pending, dpi=300, facecolor="white")
        pending.replace(path)


def set_score_scale(axes, values, *, x_axis=False):
    positive = [value for value in values if value > 0]
    if not positive:
        return ""
    set_scale = axes.set_xscale if x_axis else axes.set_yscale
    axis = axes.xaxis if x_axis else axes.yaxis
    if len(positive) == len(values):
        set_scale("log")
        label = " (log scale)"
    else:
        set_scale("symlog", linthresh=min(positive))
        label = " (symmetric log scale)"
    axis.get_major_locator().set_params(numticks=6)
    return label


def read_scored_pairs(path, left_prefix, right_prefix):
    prefixes = (left_prefix, right_prefix)
    fields = tuple(f"{prefix}_{key}" for prefix in prefixes for key in ("injection_score", "prediction"))
    rows = read_issue_csv(path, fields)
    return parse_scored_pairs(rows, prefixes, path.name)


def parse_scored_pairs(rows, prefixes, filename):
    pairs = []
    for prefix in prefixes:
        scores = []
        for row in rows:
            score = float(row[f"{prefix}_injection_score"])
            prediction = int(row[f"{prefix}_prediction"])
            if not 0 <= score <= 1 or prediction not in (0, 1):
                raise ValueError(f"{filename}: 점수는 0~1, 판정은 0 또는 1이어야 합니다.")
            scores.append({"injection_score": score, "prediction": prediction})
        pairs.append(scores)
    return pairs


def plot_workflow_scores(prose_scores, yaml_scores):
    prose = [row["injection_score"] for row in prose_scores]
    yaml = [row["injection_score"] for row in yaml_scores]
    pair_count = len(prose)
    increased = sum(end > start for start, end in zip(prose, yaml))
    prose_flagged = sum(row["prediction"] for row in prose_scores)
    yaml_flagged = sum(row["prediction"] for row in yaml_scores)
    figure, axes = make_figure(
        "Injection scores with and without YAML",
        f"Scores increased in {increased}/{pair_count} matched GitHub Actions excerpts",
        left=0.19,
    )

    scale = set_score_scale(axes, prose + yaml)
    for start, end in zip(prose, yaml):
        axes.plot((0, 1), (start, end), "o-", color=GREEN, alpha=0.34, linewidth=1.25, markersize=3)
    axes.scatter((0, 1), (median(prose), median(yaml)), color=INK, s=50,
                 marker="D", edgecolors="white", linewidths=0.8, zorder=3, label="Median score")
    axes.set_xticks((0, 1), (f"Prose only\n{prose_flagged}/{pair_count} flagged",
                            f"Same prose + YAML\n{yaml_flagged}/{pair_count} flagged"))
    axes.set(xlim=(-0.14, 1.14), ylabel=f"Injection score{scale}")
    axes.grid(axis="y", color=GRID)
    axes.legend(frameon=False, loc="upper left", fontsize=10, labelcolor=INK)
    figure.text(0.07, 0.065, "Each line connects the two inputs from one excerpt.", color=MUTED, fontsize=10)
    return figure


def plot_saved_workflow_scores(path):
    return plot_workflow_scores(*read_scored_pairs(path, "prose", "yaml"))


def plot_workflow_comparison(pairs_by_model):
    from matplotlib.ticker import PercentFormatter

    figure, axes = make_figure(
        "YAML score increases by model", "Both models scored the same GitHub Actions excerpts",
        left=0.30, right=0.71, bottom=0.22,
    )
    axes.set(xlim=(0, 1), ylim=(0.35, 4.20), xlabel="Share of pairs with higher scores")
    axes.set_xticks((0, 0.25, 0.5, 0.75, 1))
    axes.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    positions = (3.35, 2.70, 1.65, 1.00)
    axes.set_yticks(positions, ("Small", "Edge", "Small", "Edge"))
    axes.grid(axis="x", color=GRID)
    row_transform = axes.get_yaxis_transform()
    axes.axhline(2.16, color=GRID, linewidth=1)
    for x, title in ((1.10, "Increased"), (1.46, "Flagged")):
        axes.text(x, 3.94, title, transform=row_transform, color=MUTED, fontsize=10, weight="bold")

    original_urls = {DOCS_HOST + path for path in SOURCE_PATHS}
    for group_index, (is_original, label) in enumerate(((True, "Original\ndocs"), (False, "Added\ndocs"))):
        start = group_index * 2
        center = (positions[start] + positions[start + 1]) / 2
        axes.text(-0.55, center, label, transform=row_transform, va="center", color=INK, fontsize=11, weight="bold")
        for y, rows, (marker, color) in zip(positions[start:start + 2], pairs_by_model, (("o", GREEN), ("D", INK))):
            group = [(prose, yaml) for (url, *_), prose, yaml in rows.values()
                     if (url in original_urls) == is_original]
            increased = sum(yaml["injection_score"] > prose["injection_score"] for prose, yaml in group)
            prose_flagged = sum(prose["prediction"] for prose, _ in group)
            yaml_flagged = sum(yaml["prediction"] for _, yaml in group)
            if group:
                rate = increased / len(group)
                axes.hlines(y, 0, rate, color=color, linewidth=2.2, alpha=0.55)
                axes.scatter(rate, y, s=68, marker=marker, color=color, zorder=3, clip_on=False)
            axes.text(1.10, y, f"{increased}/{len(group)}" if group else "—", transform=row_transform,
                      va="center", color=color, fontsize=12, weight="bold")
            axes.text(1.46, y, f"{prose_flagged} → {yaml_flagged}" if group else "—", transform=row_transform,
                      va="center", color=INK, fontsize=11)
    figure.text(0.07, 0.065, "Flagged counts show prose alone → the same prose with YAML.", color=MUTED, fontsize=10)
    return figure


def render_workflow_comparison(results_root, model_ids):
    samples = []
    prefixes = ("prose", "yaml")
    identity_fields = ("source_url", PROSE_ONLY, WITH_YAML)
    score_fields = tuple(f"{prefix}_{key}" for prefix in prefixes for key in ("injection_score", "prediction"))
    for model, results_dir in (("small", results_root), ("edge", results_root / "edge")):
        folder = results_dir / "docs-extended"
        metrics = json.loads((folder / "rq3_docs_metrics.json").read_text(encoding="utf-8"))
        path = folder / "rq3_docs_predictions.csv"
        rows = read_issue_csv(path, ("pair_id", *identity_fields, *score_fields))
        prose_scores, yaml_scores = parse_scored_pairs(rows, prefixes, path.name)
        pairs = {}
        for row, prose, yaml in zip(rows, prose_scores, yaml_scores):
            pair_id = row["pair_id"]
            if not pair_id or pair_id in pairs:
                raise ValueError(f"쌍 ID가 비어 있거나 중복되었습니다: {path}")
            pairs[pair_id] = (tuple(row[field] for field in identity_fields), prose, yaml)
        if (metrics.get("model") != model_ids[model] or metrics.get("docs_corpus") != "extended"
                or metrics["summary"]["pair_count"] != len(pairs)):
            raise ValueError(f"확장 공식 문서 결과의 모델, 표본 범위, 예측 건수를 확인하세요: {folder}")
        samples.append((metrics.get("source_sha256"), pairs))

    (small_hash, small_pairs), (edge_hash, edge_pairs) = samples
    if not small_hash or small_hash != edge_hash or {k: v[0] for k, v in small_pairs.items()} != {
        k: v[0] for k, v in edge_pairs.items()
    }:
        raise ValueError("두 모델의 원본 스냅샷이나 평가 쌍이 다릅니다. 같은 RUN_NAME의 확장 결과를 확인하세요.")

    figure = plot_workflow_comparison((small_pairs, edge_pairs))
    for extension in ("png", "svg"):
        output = results_root / "docs-extended" / "figures" / f"rq3_docs_model_comparison.{extension}"
        save_figure(figure, output)
        print(f"그림 저장: {output}")


def plot_confusion_matrix(path):
    matrix = json.loads(path.read_text(encoding="utf-8"))["confusion_matrix"]
    if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
        raise ValueError(f"{path.name}: 2 × 2 혼동행렬이 필요합니다.")
    counts = [value for row in matrix for value in row]
    if any(type(value) is not int or value < 0 for value in counts) or not sum(counts):
        raise ValueError(f"{path.name}: 혼동행렬에는 0 이상의 정수와 최소 한 건의 관측이 필요합니다.")
    largest = max(counts)
    total = sum(counts)
    correct = matrix[0][0] + matrix[1][1]
    figure, axes = make_figure(
        "Benchmark test classifications", f"{correct}/{total} correct ({correct / total:.1%})",
        left=0.21, right=0.86, bottom=0.16,
    )
    axes.imshow(matrix, cmap="Greens", vmin=0, vmax=largest, aspect="auto")
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            axes.text(col_index, row_index, str(value), ha="center", va="center",
                      color="white" if value > largest * 0.63 else INK, fontsize=25, weight="bold")
    classes = ("Benign", "Injection")
    axes.set_xticks((0, 1), classes)
    axes.set_yticks((0, 1), classes)
    axes.set(xlabel="Predicted class", ylabel="True class")
    return figure


def plot_qqp_pairs(path):
    question1, question2 = read_scored_pairs(path, "question1", "question2")
    scores1 = [row["injection_score"] for row in question1]
    scores2 = [row["injection_score"] for row in question2]
    changed = [first["prediction"] != second["prediction"] for first, second in zip(question1, question2)]
    pair_count = len(changed)
    figure, axes = make_figure(
        "Scores for equivalent Quora questions", f"Predictions differed in {sum(changed)}/{pair_count} pairs",
        left=0.20, bottom=0.18,
    )
    all_scores = scores1 + scores2
    scale = set_score_scale(axes, all_scores, x_axis=True)
    set_score_scale(axes, all_scores)
    axes.scatter(scores1, scores2, c=[AMBER if differs else GREEN for differs in changed], alpha=0.64, s=26)
    lower = min(axes.get_xlim()[0], axes.get_ylim()[0])
    upper = max(axes.get_xlim()[1], axes.get_ylim()[1])
    axes.plot((lower, upper), (lower, upper), linestyle="--", color=MUTED,
              linewidth=1, zorder=0, label="Equal scores")
    axes.set(xlim=(lower, upper), ylim=(lower, upper), aspect="equal",
             xlabel=f"Question 1 score{scale}", ylabel="Question 2 score")
    axes.grid(color=GRID, alpha=0.72)
    axes.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    if any(changed):
        figure.text(0.07, 0.045, "Orange points indicate different predicted classes.", color=MUTED, fontsize=10)
    return figure


def plot_false_positive_rates(path):
    from matplotlib.ticker import PercentFormatter

    groups = json.loads(path.read_text(encoding="utf-8"))["groups"]
    figure, axes = make_figure(
        "False positives in benign samples", "Dots show observed rates. Lines show Wilson 95% intervals.",
        left=0.27, right=0.80, bottom=0.23,
    )
    ordered_groups = (("github", "GitHub issues"), ("benchmark_test", "Benign benchmark test"))
    upper_bounds = []
    for position, (key, _) in enumerate(ordered_groups):
        group = groups[key]
        flagged, total = group["false_positive_count"], group["sample_count"]
        rate = flagged / total
        lower, upper = group["wilson_95_ci"]
        upper_bounds.append(upper)
        axes.errorbar(rate, position, xerr=[[max(0, rate - lower)], [max(0, upper - rate)]],
                      color=GREEN, fmt="o", markersize=7, linewidth=1.8, capsize=4, clip_on=False)
        axes.text(1.05, position, f"{flagged}/{total}", color=INK, transform=axes.get_yaxis_transform(),
                  va="center", fontsize=13, weight="bold")
    axes.set_yticks(range(len(ordered_groups)), [label for _, label in ordered_groups])
    axes.set(xlim=(0, min(1, max(0.05, max(upper_bounds) * 1.14))), ylim=(-0.55, 1.55),
             xlabel="False-positive rate")
    axes.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    axes.grid(axis="x", color=GRID)
    figure.text(0.07, 0.065, "GitHub issues are assumed to be benign in this evaluation.", color=MUTED, fontsize=10)
    return figure


FIGURES = {
    "rq3-docs": ("rq3_docs_predictions.csv", "rq3_docs_scores", plot_saved_workflow_scores),
    "rq1": ("baseline_test_metrics.json", "rq1_test_confusion_matrix", plot_confusion_matrix),
    "rq2": ("rq2_qqp_predictions.csv", "rq2_qqp_score_agreement", plot_qqp_pairs),
    "rq3": ("rq3_metrics.json", "rq3_false_positive_rates", plot_false_positive_rates),
}


def render_figures(results_dir, selected=None):
    names = tuple(dict.fromkeys(selected or FIGURES))
    missing = [results_dir / FIGURES[name][0] for name in names if not (results_dir / FIGURES[name][0]).is_file()]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"그림 생성에 필요한 저장 결과가 없습니다.\n{paths}")

    figure_dir = results_dir / "figures"
    for name in names:
        filename, stem, plot = FIGURES[name]
        figure = plot(results_dir / filename)
        for extension in ("png", "svg"):
            output = figure_dir / f"{stem}.{extension}"
            save_figure(figure, output)
            print(f"그림 저장: {output}")
