"""표 → 메타분석 행: 모르면 비우고, SEM만 √n으로 바꾸고, 빠진 행은 내보내지 않는다."""
import math

import pytest

import data_extraction as D
import extraction
import pdf_tables as T


def cell(m, d):
    return T.Cell(f"{m} ± {d}", m, d, str(m), str(d), (0, 0, 1, 1))


def table(caption="Table 1. Values are mean ± SEM (n = 6).", notes="", headers=("Control", "HU", "HU + AX"), flags=(), stub="", texts=None):
    return T.Table(3, "1", caption, notes, list(headers),
                   [T.Row("Muscle", "Soleus weight (mg)", {0: cell(60, 2), 1: cell(45, 3), 2: cell(54, 2)}, texts or {}),
                    T.Row("Muscle", "EDL weight (mg)", {0: cell(20, 1), 1: cell(15, 1)}, {})], (0, 0, 9, 9), list(flags), stub)


def one(t, pairs=((2, 1),), body_n="", body_stat="", kind="", terms=("soleus weight",)):
    rows = D.build(t, "Soleus", list(terms), list(pairs), body_n, body_stat, kind)
    assert len(rows) == 1
    return rows[0]


def test_sem_becomes_sd_with_visible_formula():
    r = one(table())
    assert r["a"]["mean"] == 54 and r["a"]["n"] == 6 and r["a"]["sd"] == pytest.approx(2 * math.sqrt(6)) and r["unit"] == "mg"
    assert "√6" in D.source_text(r) and "p.3 Table 1" in D.source_text(r) and not r["issues"]


@pytest.mark.parametrize("caption,n,why", [
    ("Values are mean ± SD (n = 6-8).", None, "하나로 정해지지"), ("Values are mean ± SD, n = 6 or 8.", None, "하나로 정해지지"),
    ("Values are mean ± SD.", None, "찾지 못했습니다"), ("Values are mean ± SD, 8 rats per group.", 8, "")])
def test_n_is_blank_unless_single(caption, n, why):
    r = one(table(caption))
    assert r["a"]["n"] == n and (why in " ".join(r["issues"]) if why else not r["issues"])


def test_n_from_header_beats_caption_and_body_is_flagged():
    r = one(table("Values are mean ± SD (n = 6).", headers=("Control (n = 9)", "HU (n = 7)", "HU + AX (n = 8)")))
    assert (r["a"]["n"], r["b"]["n"]) == (8, 7)
    r = one(table("Values are mean ± SD."), body_n="Rats were divided into groups (n = 10 per group).")
    assert r["a"]["n"] == 10 and any("본문" in x for x in r["issues"])


@pytest.mark.parametrize("text,want", [("mean ± SEM", "SEM"), ("means ± S.E.M.", "SEM"), ("mean ± SE", "SEM"), ("mean (SD)", "SD"),
                                       ("mean ± standard deviation", "SD"), ("Male SD rats. mean ± SEM", "SEM"), ("Male SD rats", ""),
                                       ("mean ± SD or SEM", "")])
def test_dispersion(text, want):
    assert D.dispersion([("표 설명", text)])[0] == want


def test_unknown_dispersion_leaves_sd_blank():
    r = one(table("Weights (n = 6)."))
    assert r["a"]["sd"] is None and D.ready(D.record(r, {"study": "Kim (2020)"}))
    assert one(table("Weights (n = 6)."), kind="SD")["a"]["sd"] == 2


@pytest.mark.parametrize("groups,iv,want", [
    (["Control", "HU", "HU + AX"], "AX astaxanthin", [(2, 1)]), (["HU", "HU+AX 50 mg/kg", "HU+AX 100 mg/kg"], "AX", [(1, 0), (2, 0)]),
    (["Control", "Curcumin"], "curcumin", [(1, 0)]), (["Control", "HFD", "Curcumin"], "curcumin", []), (["A", "B"], "", [])])
def test_pairs_are_only_suggested_when_unique(groups, iv, want):
    assert D.suggest_pairs(groups, iv) == want


def test_groups_in_rows():
    t = T.Table(1, "2", "mean ± SD (n = 5)", "", ["Body weight (g)", "Soleus weight (mg)"],
                [T.Row("", "HU", {0: cell(200, 9), 1: cell(45, 3)}), T.Row("", "HU+AX", {0: cell(210, 9), 1: cell(54, 2)})], (0, 0, 9, 9))
    r = one(t, pairs=[(1, 0)])
    assert (r["a"]["mean"], r["b"]["mean"]) == (54, 45)


def test_label_needs_every_word():
    assert D.matches("Relative soleus muscle weight (mg/g)", ["soleus weight"]) and not D.matches("Body weight", ["soleus weight"])
    assert not D.matches("LDL-cholesterol", ["HDL cholesterol"])


def test_sanity_flags():
    assert any("SEM이 아닌지" in x for x in one(table("mean ± SD (n = 6)", headers=("a", "b", "c")), kind="SD")["issues"]) is False
    t = table("mean ± SD (n = 6)")
    t.rows[0].cells[2] = cell(5400, 2)
    assert any("50배" in x for x in one(t)["issues"]) and any("아주 작습니다" in x for x in one(t)["issues"])


@pytest.mark.parametrize("t,w", [("8 weeks old", 8), ("Two-month-old (약 8주)", 8.67), ("6–8 weeks old", None), ("8-week-old; 12-week-old", None), ("adult", None)])
def test_age(t, w):
    assert D.age_weeks(t) == w


def test_workbook_roundtrip_and_refuses_gaps(tmp_path):
    study = {"study": "Kim (2020)", "species": "SD rats", "sex": "Male", "age_wk": 8.0, "intervention": "Astaxanthin", "dose": "50 mg/kg",
             "days": 14.0, "route": "Oral gavage"}
    r = one(table())
    rec = {**D.record(r, study), "Note_source": D.source_text(r)}
    f = tmp_path / "x.xlsx"
    f.write_bytes(D.workbook([rec, {**rec, "Outcome": "EDL/Body [mg]"}]))
    out, _ = extraction.read_extraction_workbook(f)
    assert len(out) == 2
    d = out["Soleus"].iloc[0]
    assert (d.Mean_treat, d.N_control, d.Species_age_wk) == (54, 6, 8) and d.SD_treat == pytest.approx(2 * math.sqrt(6), rel=1e-5)
    with pytest.raises(ValueError):
        D.workbook([{**rec, "SD_treat": None}])
