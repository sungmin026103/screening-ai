# SR Studio — AI 작업 규칙 (하네스)

AI(Claude·Codex 등)가 이 저장소를 고칠 때 **매번 먼저 읽는 파일**. 규칙 대부분은 `tests/test_harness_rules.py`가 기계적으로 검사한다.

## 이 프로젝트

체계적 문헌고찰(SR) 전 과정을 돕는 Streamlit 앱. 문헌 가져오기·중복 제거 → PICO → 검색식(PRESS 2015) → **메타분석 가능성(k) 예측** → AI 스크리닝 → PDF 분석·figure 값 추출 → 메타분석 figure·Supplementary 표.
사용자는 영양·식품과학 연구자(통계는 R, 시각화는 Python). 최종 목표: 어떤 SR이든 PICO/PECO + 검색 결과만 넣으면 코드·주제별 정규식 수정 없이 작동하는 범용 도구. 불확실하면 사람 검토로 넘기고(abstain), 같은 입력·버전이면 같은 결과.

## 시작할 때

1. `CODEMAP.md`로 고칠 파일과 함수를 찾는다. 큰 파일(`app.py` 1,700줄)은 해당 부분만 연다.
2. 아래 하드 규칙을 확인한다.
3. 끝낼 때 `python tools/verify.py`를 돌린다.

| 할 일 | 명령 |
|---|---|
| 앱 실행 | `streamlit run app.py` |
| **검증(완료 전 필수)** | `python tools/verify.py` — 전체 테스트 + `.verify/`에 figure 미리보기 PNG |
| 일부만 | `python tools/verify.py -k forest` |
| 그림 기준 갱신(의도한 변경일 때만) | `python tools/golden.py --update` 후 `tests/golden/figures.json` diff를 커밋에 포함 |

## 하드 규칙

1. **기존 파일명 유지.** 사용자가 GitHub에 파일 단위로 붙여넣어 관리한다. 새 파일 추가는 괜찮고, 이름 변경·삭제는 금지(`PROTECTED` 목록).
2. **수정은 최소·정밀하게.** 요청 범위 밖의 리팩터링·기능 추가는 하지 않는다.
3. **무료만.** 유료 API(OpenAI·Anthropic 등 SDK) 금지. LLM은 로컬 Ollama(`feasibility/llm_local.py`, CPU 기본 qwen2.5:3b, 나중에 GPU 7b)로만, 없으면 수동 모드로 떨어진다.
4. **상용화 가능 라이선스.** AGPL(PyMuPDF/fitz 등) 금지. 의존성은 `requirements.txt`에 `==`로 고정, 시스템 패키지는 `packages.txt`.
5. **Forest plot 디자인은 mono-blue(스타일 3)** 기본 — 박테리오루베린 최종 `02_make_figures.py`(2026-11)와 같은 배치: 왼쪽 표(연구·CI·SMD [95% CI], 유의 = 파랑), 아래 pooled·PI·축·통계 칸(*k* · *I*² · τ² · *p*), 오른쪽 열(Overall effect / Subgroup difference / Legend). subgroup은 pooled 행·통계 칸 없이 Subtotal과 Subgroup difference만. 진단 그림도 같은 색(`forest_styles.MONO`). 하단 통계 칸은 화면에서 바꿀 수 있다(`meta_sections.LAYOUT_DEFAULTS`). V1/V2 코드는 남아 있으나 기본값이 아니다.
6. **메타분석 화면은 figure 중심.** CI 방법 선택·연구 하나씩 빼는 실시간 탐색 같은 부가 기능은 넣지 않는다(기능이 많으면 조잡함).
7. **Supplementary는 Table S2**(실험군·대조군 n/Mean/SD, 사용자 워드 형식)만.
8. **고급 분석 figure**(메타회귀·dose-response 등)는 p < 0.05와 비유의를 따로 한꺼번에 저장.
9. **통계값은 다시 추정하지 않는다.** 그림은 받은 결과를 그리기만 한다. 통계 로직 변경은 R(metafor) 기준값과 비교하는 테스트를 동반한다(`tests/app/fixtures/ref.R`).
10. **사용자 데이터 보호.** `data/projects/`는 커밋하지 않는다(.gitignore). 업로드 PDF·ZIP은 `upload_safety.py`를 거친다.

## 완료 기준 (전부 충족해야 "완료")

- `python tools/verify.py`가 PASS.
- 바꾼 기능의 테스트를 추가했다(새 분기·파서·통계 로직). 버그 수정이면 그 버그를 재현하는 테스트부터.
- figure를 바꿨다면 `.verify/` PNG를 직접 열어 확인했고, 의도한 변경이면 골든을 갱신했다(갱신 이유를 커밋 메시지에).
- 새 모듈은 `CODEMAP.md`에 한 줄 추가했다(테스트가 검사).
- 모르는 것·확인 못 한 것은 사용자에게 그대로 말한다(추측으로 채우지 않는다).

## 알려진 문제

- `figure_auto`: 값을 아는 지어낸 막대그래프로 채점한다(`tools/bench_figure_auto.py`, 실제 논문: `tools/bench_figure_pdf.py`). 개별 점이 겹친 막대는 개수나 오차를 틀릴 수 있다(대부분 '확인 필요'로 표시). 같은 색·같은 높이로 붙은 막대, 상자그림, 꺾은선은 읽지 못한다.
- PDF 기본정보(동물종·주령·용량 등, `pdf_analyzer.py`)는 정규식 기반이고 실제 논문 기준 정확도는 아직 측정 전.
- 표 수치(`pdf_tables.py`)는 PMC 논문 XML을 정답으로 채점한다(`pdf-bench`). 군·지표 연결은 100%가 아니므로 화면의 '확인' 절차를 없애지 않는다. 평균과 ±가 두 줄인 표와 ± 글자가 깨진 PDF(논문이 'mean ? SEM'처럼 같은 기호를 쓴 경우)는 읽는다. 스캔 PDF는 읽지 못한다. 칸 전체를 맞추는 정규식(fullmatch)에는 MARK를 쓰지 않는다(긴 문장에서 멈춘다).
- 검색식(`search_builder.py`): DB마다 조용히 결과가 줄어드는 문법이 있다. Europe PMC는 구 안의 `*`가 0건이 되고 `MESH:`를 괄호 없이 OR로 묶으면 결과가 준다. WoS 제외는 `NOT`(`AND NOT` 아님), Cochrane은 따옴표 안에서 절단이 안 된다. 문법을 바꾸면 `search_live.py`로 실제 건수를 확인한다. Embase·Scopus·WoS·Cochrane은 로그인·차단 때문에 실제로 돌려 보지 못했다(문법 문서 기준). 동물 필터는 간이판이며 SYRCLE 필터가 아니다.

## 테스트 지도

| 영역 | 테스트 |
|---|---|
| 저장소 규칙 | `tests/test_harness_rules.py` |
| figure 회귀(글자·위치·크기 27장, 기준 글꼴 환경 = packages.txt 설치 상태) | `tests/test_figure_golden.py` + `tests/golden/figures.json` |
| 메타분석 방법·화면(헤드리스 앱) | `tests/app/` |
| PDF 분석 | `tests/app/test_pdf_analyzer.py` |
| 메타분석 탭·연구별 forest·메타회귀·방향 반전·domain 분리 | `tests/app/test_meta_tabs.py` |
| lnRR·lnVR·lnCVR(R 기준값 `ref_variability.R`) | `tests/test_variability.py` |
| Windows 실행기·자동 업데이트 | `tests/test_windows_launcher.py`, `windows/smoke.ps1` |
| 검색식(PRESS 2015) | `tests/test_search_builder.py` |
| Methods 초안 | `tests/test_methods_writer.py` |
| AI O/X 판정 | `tests/test_ai_screening.py` (실제 모델 정확도: `tools/bench_ai_screening.py`, GitHub Actions `ai-bench`) |
| PDF 표·지표 추출 | `tests/test_pdf_tables.py`, `tests/test_data_extraction.py`, `tests/app/test_data_extract_page.py` (실제 논문: `tools/bench_pdf_tables.py`) |
| 그래프 읽기·PDF에서 그림 찾기 | `tests/test_figure_auto.py`, `tests/app/test_data_extract_page.py` (정확도: `tools/bench_figure_auto.py`, 실제 논문: `tools/bench_figure_pdf.py`) |
| PRISMA·휴지통·백업·글꼴 | `tests/test_prisma_export.py` |
| 주소·메뉴·내보내기 | `tests/app/test_site_features.py` |
| 가능성 예측 | `tests/feasibility/` |
| 스크리닝·figure 추출 셀프테스트 | `tests/test_selftests.py`(selftest_v30/v31/v36) |
| 핵심 통계·업로드 안전·오차 해석 | `test_ma_core.py`, `test_upload_safety.py`, `test_figure_evidence.py` |
