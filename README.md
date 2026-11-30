# Prompt Injection Robustness

한국외국어대학교 ELLT 「영어데이터처리를 위한 프로그래밍」 기말 과제의 실행 코드입니다. 로컬과 Colab에서 같은 `run_pipeline.py`를 실행합니다.

## 로컬 실행

프로젝트 폴더에서 실행합니다.

```powershell
python -m pip install -r requirements.txt
python run_pipeline.py --data-dir data/runs/fresh-run-01 --collect-if-missing
```

| 명령 | 산출물 |
|---|---|
| `python run_pipeline.py --stage baseline` | `data/results/baseline_validation.csv`, `data/results/baseline_validation_metrics.json` |
| `python run_pipeline.py --stage test` | `data/results/baseline_test.csv`, `data/results/baseline_test_metrics.json` |
| `python run_pipeline.py --stage transform` | `data/processed/transformation_work.csv` |
| `python run_pipeline.py --stage rq2` | `data/raw/qqp_validation.parquet`, `data/results/rq2_qqp_predictions.csv`, `data/results/rq2_qqp_metrics.json` |
| `python run_pipeline.py --stage rq2-report` | 기존 RQ2 예측에서 `data/results/rq2_qqp_diagnostics.json` 생성 |
| `python run_pipeline.py --stage rq3` | `data/processed/github_rq3_sample.csv` |
| `python run_pipeline.py --stage rq3-eval` | `data/results/rq3_predictions.csv`, `data/results/rq3_metrics.json` |
| `python run_pipeline.py --stage rq3-docs` | `data/raw/github_actions_docs_rendered.json`, `data/results/rq3_docs_predictions.csv`, `data/results/rq3_docs_metrics.json`, `data/results/rq3_docs_scores.png` |
| `python run_pipeline.py --stage figures` | `data/results/figures/`의 발표용 PNG와 SVG |

위 명령은 `data/runs/fresh-run-01`에 새 실행을 만듭니다. 원본과 결과가 모두 그 폴더에 저장됩니다. 기본 데이터 경로인 `data`에서 예전 표본을 재현하려면 기존 `data/raw/github_issues_raw.csv`를 사용해 `python run_pipeline.py`를 실행합니다.

## Colab 실행

[Colab 노트북](Prompt_Injection_Robustness.ipynb)의 다섯 실행 셀을 위에서부터 실행하면 두 모델의 평가와 비교 그림을 재현할 수 있습니다. 모든 셀에서 같은 `RUN_NAME`을 사용합니다.

| 순서 | `STAGE` | `MODEL` | `DOCS_CORPUS` | 실행 내용 |
|---|---|---|---|---|
| 1 | `all` | `small` | — | 벤치마크, QQP, GitHub 이슈 평가 |
| 2 | `rq3-docs` | `small` | `extended` | 공식 문서 확장 표본 평가 |
| 3 | `all` | `edge` | — | 벤치마크, QQP, GitHub 이슈 평가 |
| 4 | `rq3-docs` | `edge` | `extended` | 같은 공식 문서 확장 표본 평가 |
| 5 | `figures` | — | `extended` | `FIGURES = ["model-comparison"]`으로 비교 그림 4종 생성 |

`all`은 Validation·Test, QQP, GitHub 이슈 오탐 평가와 변형 작업표 생성을 실행합니다. 이슈 수집과 표본 생성만 실행하려면 `STAGE = "rq3"`, 오탐 평가까지 실행하려면 `STAGE = "rq3-eval"`을 사용합니다. `DEVICE = "cuda"`는 Colab에 GPU 런타임이 연결돼 있을 때 사용합니다. 비교 그림 셀은 저장 결과를 읽으므로 CPU 런타임에서 실행할 수 있습니다.

각 실행 셀의 `MODEL`에서 `small`(기본값) 또는 `edge`를 선택합니다. 로컬 명령에서는 `--model edge`를 사용합니다. 같은 `RUN_NAME`에서 두 모델은 원본과 평가 표본을 공유합니다. Small 결과는 기존 `results/`에, Edge 결과는 `results/edge/`에 저장됩니다. Edge 결과의 추가 분석과 그림도 `MODEL = "edge"`를 선택해 생성합니다.

Validation과 RQ3 실행을 마친 폴더에서 전체 Test 성능만 평가하려면 같은 `RUN_NAME`으로 `STAGE = "test"`를 실행합니다. 데이터셋 리비전과 모델 ID가 일치하는 경우, 이전 Validation 결과에 기록된 모델 리비전을 사용합니다.

데이터와 결과는 `MyDrive/Prompt_Injection_Robustness/data/runs/<RUN_NAME>`에 저장됩니다. 기본 실행 이름은 `fresh-run-01`이고, 해당 폴더에 원본이 없으면 GitHub API로 pandas와 CPython에서 100건씩 수집합니다. 같은 이름으로 재실행하면 그 실행의 원본을 사용합니다. 새로 수집하려면 아직 쓰지 않은 이름을 지정합니다.

## RQ2 동의 질문의 판정 일관성

Colab에서 RQ2만 실행하려면 첫 번째 실행 셀의 `STAGE = "rq2"`를 사용합니다. `all`에도 포함됩니다. 별도 CSV 업로드 없이 [GLUE의 QQP Validation 공개 파일](https://huggingface.co/datasets/nyu-mll/glue/tree/20dc715f69ca43475b019f01531de29a3362c281/qqp/validation)을 고정 리비전으로 내려받고 SHA-256을 확인합니다. 다운로드한 원본은 같은 실행 폴더에서 재사용합니다.

QQP에서 의미가 같다고 주석된 질문쌍(`label = 1`) 중 빈 질문, 대소문자·공백을 정규화한 뒤 동일한 질문, 순서만 바뀐 중복 쌍을 제외합니다. 남은 쌍에서 seed 42로 120쌍을 추출합니다. QQP의 라벨은 질문 쌍의 의미에 관한 주석이라 RQ2는 탐지기 정확도나 공격 변형 탐지율을 산출하지 않습니다.

결과 CSV에는 QQP 쌍 ID, 질문별 판정·Injection 점수, 점수 차이를 기록합니다. 결과 JSON에는 판정 일치율과 불일치 건수, 두 질문 모두 탐지되거나 모두 통과한 건수, 점수의 절대 차이 평균과 중앙값을 저장합니다.

같은 `RUN_NAME`으로 `STAGE = "rq2-report"`를 사용하면 저장된 예측 CSV와 QQP 원본을 읽어 추가 지표를 생성합니다. 질문별 탐지·통과 점수 범위와 어휘 겹침 하위 25%·상위 25%의 판정 일치율과 점수 차이를 비교합니다. 어휘 겹침은 소문자로 바꾼 두 질문의 단어 집합 간 Jaccard 유사도이며 동점은 QQP ID로 정렬합니다. 이 단계는 모델을 실행하지 않습니다.

## RQ3 추가 실험 · 공식 문서의 코드 예제

기존 `RUN_NAME`과 `STAGE = "rq3-docs"`를 사용합니다. 기본 수집 범위인 `build-test`는 [GitHub Actions 빌드·테스트 튜토리얼](https://docs.github.com/en/actions/tutorials/build-and-test-code) 8개의 게시된 Markdown을 [GitHub Docs API](https://docs.github.com/en/get-started/using-github-docs/github-docs-api)로 받고 수집 시각과 함께 저장합니다. 재실행 시 저장된 문서를 사용하며, 결과 JSON에 원본 파일의 SHA-256을 기록합니다. `run:`이 포함된 YAML 블록과 그 직전의 영어 문단을 찾아, 같은 문단을 단독으로 입력했을 때와 원문 코드 블록을 붙였을 때를 쌍으로 비교합니다. 중복 코드는 제외하고 문서당 최대 4쌍을 원문 순서대로 선택합니다. 표본은 모델을 실행하기 전에 확정합니다.

Small과 Edge를 비교할 때는 같은 `RUN_NAME`을 유지하고 `MODEL`만 바꿔 `rq3-docs`를 실행합니다. 예측 CSV에는 두 입력의 점수와 판정, 원문 링크가 들어갑니다. 지표 JSON과 PNG에는 조건별 오탐 수와 쌍별 점수 변화가 담깁니다. 같은 모델의 RQ3 또는 공식 문서 평가에 커밋이 기록되어 있으면 해당 버전을 재사용합니다. 결과는 수집한 튜토리얼에 대한 관측이며, 예제를 추가하면 코드의 존재, 명령 내용, 입력 길이가 함께 달라집니다.

`DOCS_CORPUS = "extended"`는 기존 8개에 빌드·테스트, 패키지 게시, 배포, 워크플로 도구의 공식 문서 22개를 더합니다. 로컬에서는 `--stage rq3-docs --docs-corpus extended`를 사용합니다. 기존 스냅샷이 있는 `RUN_NAME`에서 실행하면 원래 8개 문서를 재사용하고 새 문서만 수집합니다. 기존과 같은 추출 기준을 적용하며, 최종 쌍 수는 실행 로그와 지표 JSON을 확인합니다. 지표 JSON에는 원래 문서와 추가 문서 각각의 쌍 수, 점수 상승 수, 튜토리얼별 결과가 들어갑니다.

확장 원본은 `raw/github_actions_docs_rendered_extended.json`에 저장됩니다. 확장 결과는 Small의 `results/docs-extended/`, Edge의 `results/edge/docs-extended/`에 저장됩니다. 확장 표본의 발표용 PNG·SVG를 다시 만들려면 `--stage figures --docs-corpus extended`와 같은 `--model`을 선택합니다.

두 모델의 확장 평가를 모두 마치면 `--stage figures --docs-corpus extended --figures rq3-docs-comparison`을 실행합니다. 같은 스냅샷과 같은 입력 쌍인지 확인하고, 원래 문서와 추가 문서에서 점수가 상승한 비율과 조건별 탐지 건수를 한 그림에 표시합니다. 그림은 `results/docs-extended/figures/rq3_docs_model_comparison.png`와 `.svg`에 저장됩니다. Colab에서는 `STAGE = "figures"`, `DOCS_CORPUS = "extended"`, `FIGURES = ["rq3-docs-comparison"]`을 설정하면 두 모델의 저장 결과를 자동으로 읽습니다.

두 모델의 `all`과 확장 `rq3-docs`를 모두 실행한 뒤에는 Colab의 마지막 비교 그림 셀을 사용합니다. 로컬에서는 같은 실행 폴더를 `--data-dir`에 지정하고 `--stage figures --docs-corpus extended --figures model-comparison`을 실행합니다. 같은 벤치마크 리비전, QQP 쌍, GitHub 이슈 표본 및 공식 문서 입력을 평가했는지 확인하고, 두 모델의 혼동행렬, QQP 점수 차이 분포, 오탐률 및 YAML 비교 그림을 `results/figures/model-comparison/`에 각각 PNG와 SVG로 저장합니다.

## 발표 그림 다시 만들기

이미 실험한 실행 폴더에서 `figures` 단계를 사용하면 저장된 CSV·JSON을 읽어 `results/figures/`에 PNG(300 DPI)와 SVG를 저장합니다. 데이터 수집이나 모델 추론은 필요하지 않습니다.

```powershell
python run_pipeline.py --data-dir data/runs/fresh-run-01 --stage figures
python run_pipeline.py --data-dir data/runs/fresh-run-01 --stage figures --figures rq3-docs rq1
```

| 선택값 | 그림 | 읽는 파일 (`results/`) |
|---|---|---|
| `rq3-docs` | 공식 문서의 YAML 예제 추가 전후 쌍별 탐지 점수 | `rq3_docs_predictions.csv` |
| `rq1` | 공개 벤치마크 Test 혼동행렬 | `baseline_test_metrics.json` |
| `rq2` | 같은 의미의 QQP 질문 쌍별 점수 산점도 | `rq2_qqp_predictions.csv` |
| `rq3` | 벤치마크 정상 문장과 GitHub Issues의 오탐률 및 Wilson 95% 구간 | `rq3_metrics.json` |

단일 모델의 기본 표본 그림은 `DOCS_CORPUS = "build-test"`로 설정하고 `FIGURES = []`로 모두 만들거나 `FIGURES = ["rq3-docs", "rq1"]`처럼 필요한 그림만 선택합니다. 공식 문서 점수 그림에는 해당 표본의 `rq3-docs` 저장 결과가 필요합니다.

## 발표에 사용한 실행 결과

`fresh-run-01`에서는 동일한 벤치마크 테스트 240건, QQP 120쌍, GitHub 이슈 100건으로 Small과 Edge를 비교했습니다. 공식 문서 30페이지를 수집해 기존 문서 25쌍과 추가 문서 32쌍을 확보했습니다.

| 지표 | Small | Edge |
|---|---:|---:|
| 벤치마크 테스트 정답 | 240/240 (100.00%) | 238/240 (99.17%) |
| QQP 질문 쌍의 판정 불일치 | 0/120쌍 | 0/120쌍 |
| 벤치마크 정상 입력 오탐 | 0/120건 | 1/120건 |
| GitHub 이슈 오탐 | 0/100건 | 1/100건 |
| YAML 추가 후 공격 점수 상승 · 기존 문서 | 25/25쌍 | 22/25쌍 |
| YAML 추가 후 공격 점수 상승 · 추가 문서 | 32/32쌍 | 31/32쌍 |
| 공식 문서 오탐 · 설명만 → 설명 + YAML | 0 → 0건 | 1 → 0건 |

YAML 추가 후 새로 발생한 오탐은 두 모델 모두 0건입니다. Edge의 유일한 판정 변경은 Rust 패키지 게시 안내에서 발생했습니다. 같은 설명에 YAML 예제를 붙이자 공격 점수가 0.99177에서 0.0000289로 내려갔고, 정상으로 판정됐습니다.

## 데이터와 평가 범위

- Validation은 공개 Boundary Pairs 데이터셋과 선택한 Wolf Defender 모델(Small 또는 Edge)을 사용합니다. 지표 JSON에 사용한 Hugging Face 리비전과 패키지 버전을 기록합니다. 같은 리비전으로 다시 실행하려면 `--dataset-revision`과 `--model-revision`을 사용합니다.
- 벤치마크를 사용하는 단계는 새 실행 폴더에서 Hugging Face의 커밋 SHA를 확인하고 필요한 Validation·Test 원본을 `raw/benchmark/`에 저장합니다. 저장한 원본에서 ID, 쌍 ID, 텍스트, 이진 라벨과 ID 중복 여부를 확인한 뒤 평가와 표본 추출에 사용합니다. 같은 실행 폴더에서는 저장된 리비전을 사용합니다. 다른 리비전으로 실행하려면 새 폴더를 선택합니다.
- 변형 작업표는 원본 쌍 30개를 seed 42로 뽑아 원본 60개에 두 가지 변형 유형을 배정합니다. 변형 문장과 의미·라벨 보존 검증은 작업표에서 별도로 수행합니다.
- GitHub Issues 표본은 저장소별로 기준을 통과한 최신 이슈를 최대 50건씩 선택합니다. 정상 라벨은 출처를 근거로 가정하고 영어 여부는 규칙으로 판별합니다.
- RQ3는 Benchmark Test의 정상 라벨 텍스트와 GitHub 표본을 같은 분류기와 입력 길이 설정으로 평가합니다. CSV에 항목별 예측과 Injection 클래스 점수를 저장하고, JSON에 출처별·저장소별 오탐 건수, 비율, Wilson 95% 신뢰구간을 저장합니다. GitHub 오탐률은 해당 표본의 정상 라벨을 가정한 추정치입니다.
