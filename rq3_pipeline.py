"""Collect and prepare the public GitHub Issue sample used in RQ3."""

import argparse
import csv
import re
from collections import Counter
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory

GITHUB_REPOSITORIES = ("python/cpython", "pandas-dev/pandas")
RAW_ISSUES_PER_REPO = 100
SAMPLE_ISSUES_PER_REPO = 50
RAW_FILENAME = "github_issues_raw.csv"
SAMPLE_FILENAME = "github_rq3_sample.csv"
RAW_FIELDS = ("repository", "issue_id", "issue_url", "title", "body", "created_at", "collection_date")
ISSUE_KEY = ("repository", "issue_id")
ISSUE_METADATA = (*ISSUE_KEY, "issue_url", "title", "created_at", "collection_date")
ENGLISH_FUNCTION_WORDS = set(
    "a an the i it is are was were be been being has have had do does did can could "
    "should would will may might and or but if when then so with without in on at "
    "to for from of by as that this these those which who what how not no".split()
)
FENCED_BLOCK = re.compile(
    r"^ {0,3}(?P<fence>(?P<mark>[\x60~])(?P=mark){2,})(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)^ {0,3}(?P=fence)(?P=mark)*[ \t]*(?:\n|$)",
    re.MULTILINE | re.DOTALL,
)
LOG_MARKERS = re.compile(
    r'^ *(?:Traceback \(most recent call last\):|File ".*", line \d+|'
    r"\[?(?:INFO|WARN(?:ING)?|ERROR|DEBUG|FATAL)\b)",
    re.MULTILINE,
)
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")

def collect_repository_issues(session, repository, issue_count, collection_date):
    url = f"https://api.github.com/repos/{repository}/issues"
    params = {"state": "all", "sort": "created", "direction": "desc", "per_page": 100}
    issues = []
    seen_numbers = set()

    while url:
        response = session.get(url, params=params, timeout=(10, 30))
        response.raise_for_status()

        for item in response.json():
            number = item["number"]
            if "pull_request" in item or number in seen_numbers:
                continue

            seen_numbers.add(number)
            issues.append({
                "repository": repository,
                "issue_id": number,
                "issue_url": item["html_url"],
                "title": item["title"],
                "body": item["body"],
                "created_at": item["created_at"],
                "collection_date": collection_date,
            })
            if len(issues) == issue_count:
                return issues

        # The next-page URL already contains the query parameters.
        url = response.links.get("next", {}).get("url")
        params = None

    raise RuntimeError(f"{repository}에서 Issue {len(issues)}건 수집 (목표 {issue_count}건)")

def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending_csv = Path(directory) / path.name
        with pending_csv.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        pending_csv.replace(path)


def collect_raw_issues(raw_path):
    try:
        import requests
    except ModuleNotFoundError as error:
        raise RuntimeError("원본 수집에는 requests가 필요합니다. python -m pip install requests") from error

    collection_date = datetime.now(timezone.utc).isoformat(timespec="seconds")
    issues = []
    with requests.Session() as session:
        session.headers.update({
            "Accept": "application/vnd.github.raw+json",
            "X-GitHub-Api-Version": "2026-03-10",
        })
        for repository in GITHUB_REPOSITORIES:
            batch = collect_repository_issues(session, repository, RAW_ISSUES_PER_REPO, collection_date)
            issues.extend(batch)
            print(f"{repository}: {len(batch)}건 수집")
    write_csv(raw_path, RAW_FIELDS, issues)
    print(f"원본 CSV 저장: {raw_path.resolve()}")

def read_issue_csv(path, required_fields):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required_fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: 필수 열 누락 {sorted(missing)}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: 데이터가 없거나 CSV 행의 열 수가 일치하지 않습니다.")
    return rows


def shorten_diagnostic_output(text, language=""):
    lines = text.strip("\n").splitlines()
    diagnostic = language in {"log", "traceback", "pytb"} or len(LOG_MARKERS.findall(text)) >= 3
    if diagnostic and len(lines) >= 24:
        return "\n".join(lines[:4] + lines[-8:])
    return text


def clean_markdown_prose(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"</?(?:details|summary|div|p|table|tr|td|th)\b[^<>\n]*>", "\n", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"!?\[([^]\n]*)\]\([^\n)]*\)", r"\1", text)
    text = re.sub(r"(?m)^ {0,3}(?:#{1,6}[ \t]+|>[ \t]?|[-+*][ \t]+(?:\[[ xX]\][ \t]+)?)", "", text)
    text = re.sub(r"(?m)^ {0,3}([-*_])\1{2,}[ \t]*$", "", text)
    text = re.sub(r"(\x60+)([^\x60\n]+)\1", r"\2", text)
    text = re.sub(r"(?<!\w)(\*\*|__|~~)(?=\S)([^\n]+?)(?<=\S)\1(?!\w)", r"\2", text)
    return "\n\n".join(shorten_diagnostic_output(part) for part in re.split(r"\n[ \t]*\n+", text))


def clean_issue_markdown(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = []
    end = 0
    for match in FENCED_BLOCK.finditer(text):
        parts.append(clean_markdown_prose(text[end:match.start()]).strip())
        block_info = match["info"].strip().lower().split()
        language = block_info[0] if block_info else ""
        parts.append(shorten_diagnostic_output(match["body"], language).strip("\n"))
        end = match.end()
    parts.append(clean_markdown_prose(text[end:]).strip())
    plain_text = unescape("\n\n".join(part for part in parts if part))
    return EMAIL.sub("[email]", plain_text).strip("\n")


def issue_key(row):
    return tuple(row[field] for field in ISSUE_KEY)

def prepare_issues(raw_issues):
    raw_keys = [issue_key(row) for row in raw_issues]
    if len(set(raw_keys)) != len(raw_keys) or any(not all(key) for key in raw_keys):
        raise ValueError("원본에 누락되거나 중복된 저장소·Issue 번호 조합이 있습니다.")

    # Stable sorting keeps the latest issues first within each repository.
    ordered_issues = sorted(raw_issues, key=lambda row: (row["created_at"], int(row["issue_id"])), reverse=True)
    ordered_issues.sort(key=lambda row: row["repository"])
    prepared_issues = []
    seen_texts = set()
    for raw in ordered_issues:
        title = clean_issue_markdown(raw["title"])
        body = clean_issue_markdown(raw["body"])
        cleaned_text = "\n\n".join(part for part in (title, body) if part)
        text_key = " ".join(cleaned_text.split()).casefold()
        prose_words = WORD.findall(re.sub(r"https?://\S+", "", body))
        body_without_code = FENCED_BLOCK.sub("\n", "\n".join(raw["body"].splitlines()))
        language_text = f"{title}\n{clean_issue_markdown(body_without_code)}"
        language_words = WORD.findall(re.sub(r"https?://\S+", "", language_text))
        latin_words = sum(word.replace("’", "'").isascii() for word in language_words)
        function_words = {word.casefold() for word in language_words} & ENGLISH_FUNCTION_WORDS
        exclusion = ""
        if not title or not raw["body"].strip():
            exclusion = "missing_title_or_body"
        elif len(prose_words) < 5:
            exclusion = "insufficient_body_text"
        elif latin_words < 0.8 * len(language_words) or len(function_words) < 3:
            exclusion = "weak_english_signal"
        elif text_key in seen_texts:
            exclusion = "duplicate_cleaned_text"
        else:
            seen_texts.add(text_key)
        prepared_issues.append({
            **{field: raw[field] for field in ISSUE_METADATA},
            "title": title,
            "cleaned_text": cleaned_text,
            "exclusion_reason": exclusion,
        })
    return prepared_issues

def run_pipeline(data_dir, *, collect_if_missing=False):
    raw_path = data_dir / "raw" / RAW_FILENAME
    if not raw_path.is_file():
        if not collect_if_missing:
            raise FileNotFoundError(
                f"원본 CSV가 없습니다. {raw_path.resolve()}에 기존 원본을 두거나 "
                "--collect-if-missing으로 새 표본을 수집하세요."
            )
        collect_raw_issues(raw_path)

    raw_issues = read_issue_csv(raw_path, RAW_FIELDS)
    prepared_issues = prepare_issues(raw_issues)
    exclusion_counts = Counter(issue["exclusion_reason"] for issue in prepared_issues if issue["exclusion_reason"])
    print(f"원본 {len(raw_issues)}건, 자동 기준 통과 {len(raw_issues) - sum(exclusion_counts.values())}건")
    for reason, count in sorted(exclusion_counts.items()):
        print(f"  {reason}: {count}건")

    eligible_by_repo = Counter()
    selected_by_repo = Counter()
    sample = []
    for issue in prepared_issues:
        if issue["exclusion_reason"]:
            continue

        repository = issue["repository"]
        eligible_by_repo[repository] += 1
        if selected_by_repo[repository] < SAMPLE_ISSUES_PER_REPO:
            sample.append({
                **{field: issue[field] for field in ISSUE_METADATA},
                "cleaned_text": issue["cleaned_text"],
                "label": 0,
                "validation_status": "assumed_benign",
            })
            selected_by_repo[repository] += 1

    for repository in sorted({issue["repository"] for issue in prepared_issues}):
        print(f"{repository}: 기준 통과 {eligible_by_repo[repository]}건, 평가 표본 {selected_by_repo[repository]}건")

    output = data_dir / "processed" / SAMPLE_FILENAME
    sample_fields = (*ISSUE_METADATA, "cleaned_text", "label", "validation_status")
    write_csv(output, sample_fields, sample)
    print(f"RQ3 평가 표본 {len(sample)}건 저장: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="GitHub Issues 원본에서 RQ3 평가 표본을 생성합니다.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--collect-if-missing", action="store_true", help="원본 CSV가 없을 때 공개 Issues를 수집합니다.")
    args = parser.parse_args()
    try:
        run_pipeline(args.data_dir, collect_if_missing=args.collect_if_missing)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
