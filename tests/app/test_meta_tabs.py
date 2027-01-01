"""메타분석 분석별 탭: Forest(effect/study) · Subgroup · 메타회귀 · 민감도 · 출판 비뚤림 · Table S2."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import meta_sections as M
import ma_methods as MM
import projects
APP = str(Path(__file__).resolve().parents[2] / "app.py")
FIX = Path(__file__).parent / "fixtures"


def _wb() -> bytes:
    rng = np.random.default_rng(3)
    rows = []
    for i in range(14):                                   # 14편: 연속형 메타회귀(≥10편) 조건 충족
        day, grp = int(rng.integers(14, 120)), ("Astaxanthin" if i % 2 else "Fucoxanthin")
        for _ in range(2):
            rows.append(dict(Study=f"Au{i} ({2005 + i})", Mean_treat=10 - (0.4 + 0.01 * day) * 2 + rng.normal(0, .5),
                             SD_treat=2, N_treat=8, Mean_control=10, SD_control=2, N_control=8,
                             Intervention=grp, Intervention_day=day))
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="데이터추출(Muscle mass)", index=False)
        pd.read_csv(FIX / "single.csv").drop(columns=["dose"]).to_excel(xw, sheet_name="데이터추출(Serum TC)", index=False)
    return buf.getvalue()


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["active_project"] = projects.create_project("meta")["slug"]
    at.session_state["nav"] = "meta"
    xl = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    at.session_state["_ka_files"] = {"meta_upload_v37": ([("extract.xlsx", xl, _wb())], 0, True)}
    return at.run()


def test_all_analysis_tabs_render(app):
    assert not app.exception, app.exception
    labels = [t.label for t in app.tabs]
    for want in ("🌲 Forest plot", "🧩 Subgroup", "📈 메타회귀 · 용량-반응", "🎯 민감도 분석", "🔻 출판 비뚤림", "📋 Table S2"):
        assert want in labels
    for gone in ("누적", "Outcome 요약"):                     # 사용자가 빼기로 한 탭
        assert not any(gone in x for x in labels)

    def count(node, name):
        kids = getattr(node, "children", None)
        kids = kids.values() if isinstance(kids, dict) else []
        return int(type(node).__name__ == name) + sum(count(k, name) for k in kids)
    assert count(app._tree, "Image") >= 5                   # 탭마다 그림을 그렸다
    app.segmented_control(key="forest_kind").set_value("연구별 (study-level)").run()
    assert not app.exception


def test_study_level_forest_uses_main_model():
    res = MM.analyze(pd.read_csv(FIX / "multi.csv"), "Hepatic TG", MM.Spec("SMD", "ML3_CR2"))
    fig = M.make_figure("forest_study", res)
    texts = [t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text"))]
    assert f"SMD = {res['summary'].g:.2f}".replace("-", "−") in texts          # 오른쪽 열 = 주 모형 값
    assert sum(t in res["study_df"]["study"].tolist() for t in texts) == len(res["study_df"])   # 행 = 연구


def test_metareg_requires_ten_studies_and_zip_splits_by_significance():
    import zipfile
    import advanced
    xl = pd.read_excel(io.BytesIO(_wb()), sheet_name=None)
    res = MM.analyze(xl["데이터추출(Muscle mass)"], "Muscle mass", MM.Spec("SMD", "ML3_CR2"))
    small = MM.analyze(pd.read_csv(FIX / "multi.csv").assign(Intervention_day=lambda x: range(len(x))),
                       "Hepatic TG", MM.Spec("SMD", "ML3_CR2"))
    st_small = {r["Analysis"]: r["Status"] for r, _ in advanced.run_regressions(small)}
    assert st_small["Meta-regression (Duration (days))"] == "SKIPPED"       # 9편 < 10
    rows = {r["Analysis"]: r for r, _ in advanced.run_regressions(res)}
    assert rows["Meta-regression (Duration (days))"]["p (분류 기준)"] < .05
    names = zipfile.ZipFile(io.BytesIO(advanced.build_regression_zip([res], formats=("png",), dpi=60))).namelist()
    assert any(n.startswith("significant/Meta_regression_Duration_days") for n in names)
    assert "regression_results.xlsx" in names


def test_flip_direction_negates_every_measure():
    import meta_page as MP
    d = pd.read_csv(FIX / "single.csv")
    for measure in ("SMD", "MD", "ROM"):
        try:
            a = MM.analyze(d, "X", MM.Spec(measure, "RE_HKSJ"))
        except Exception:
            continue
        b = MM.analyze(MP.flip_direction(d), "X", MM.Spec(measure, "RE_HKSJ"))
        assert np.allclose(b["g"], -np.asarray(a["g"])) and np.allclose(b["vi"], a["vi"])
        assert b["summary"].g == pytest.approx(-a["summary"].g)


def test_workbook_sheet_split_by_outcome_domain():
    import extraction
    base = pd.read_csv(FIX / "single.csv").drop(columns=["dose"])
    extra = base[:3].assign(Outcome_domain="muscle mass ", Mean_treat=lambda x: x.Mean_treat + 1)
    two = pd.concat([base.assign(Outcome_domain="Muscle mass"), extra,
                     base.assign(Outcome_domain="Fiber CSA"),
                     pd.DataFrame([{"Study": "note", "Outcome_domain": "BMD → 양(Quantity)\nBV/TV"}])],
                    ignore_index=True)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        two.to_excel(xw, sheet_name="데이터추출(muscle)", index=False)
    outs, qc = extraction.read_extraction_workbook(io.BytesIO(buf.getvalue()))
    assert sorted(outs) == ["Fiber CSA", "Muscle mass"]                      # 대소문자·공백 통일, 메모 행 무시
    assert len(outs["Muscle mass"]) == len(base) + 3 and outs["Fiber CSA"]["Outcome"].eq("Fiber CSA").all()


def test_recommend_smd_for_mixed_measures_or_arbitrary_units():
    """같은 단위 열이라도 지표가 여러 개이거나 임의 단위(AU)면 MD가 아니라 SMD를 추천한다."""
    import pandas as pd
    import ma_methods as MM
    base = dict(Mean_treat=[2.0, 3.0, 2.5], SD_treat=[.5, .6, .4], N_treat=[8, 8, 8],
                Mean_control=[1.5, 2.2, 2.0], SD_control=[.5, .5, .5], N_control=[8, 8, 8],
                Study=["A", "B", "C"])
    same = pd.DataFrame({**base, "Unit": ["%"] * 3, "Measure": ["BV/TV"] * 3})
    assert MM.recommend(MM.diagnose(same))["spec"].label.startswith("MD")
    mixed = pd.DataFrame({**base, "Unit": ["%"] * 3, "Measure": ["BMD", "BV/TV", "tBMD"]})
    assert MM.recommend(MM.diagnose(mixed))["spec"].label.startswith("SMD")
    au = pd.DataFrame({**base, "Unit": ["AU"] * 3, "Measure": ["PGC-1α"] * 3})
    r = MM.recommend(MM.diagnose(au))
    assert r["spec"].label.startswith("SMD") and "임의 단위" in r["reasons"][0]


def test_methods_tab_renders_full_draft(app):
    """Methods 탭: 기존 논문 구성(PRISMA → … → Software) 전체가 나오고, 결과의 k·모형이 그대로 들어간다."""
    assert not app.exception, app.exception
    tab = [t for t in app.tabs if "Methods" in t.label][0]
    text = " ".join(c.value for c in tab.code)
    for want in ("PRISMA 2020", "SYRCLE", "Hedges' g", "prediction interval", "Leave-one-out", "trim-and-fill",
                 "k = 28 (14 studies) for Muscle mass"):
        assert want in text, want
    assert "[registration number]" in text                  # 모르는 값은 빈칸


def test_variability_section(app):
    """③ 평균·변동성: 켜기 전에는 계산하지 않고, 켜면 네 탭과 수치표가 나온다."""
    app.run()
    assert not app.exception and "var_measure" not in app.session_state
    app.toggle(key="var_on").set_value(True).run()
    assert not app.exception
    assert any({"lnRR", "lnVR", "lnCVR"} <= set(d.value["Measure"]) for d in app.dataframe if "Measure" in d.value)
