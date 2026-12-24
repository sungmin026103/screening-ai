"""Methods 초안: 앱이 아는 값만 채우고, 모르는 값은 [빈칸]으로 남긴다."""
import io

import methods_writer as MW


def _summary(**kw):
    s = {"outcomes": [{"name": "TG", "k": 12, "studies": 8, "measure": "SMD", "model": "ML3_CR2"},
                      {"name": "TC", "k": 9, "studies": 9, "measure": "SMD", "model": "ML3_CR2"}],
         "measures": {"SMD"}, "models": {"ML3_CR2"}, "flipped": [], "units": {}, "max_studies": 9,
         "any_multi": True}
    s.update(kw)
    return s


def _text(out):
    return " ".join(p for _, p in out["sections"])


def test_unknowns_stay_blank_and_nothing_is_invented():
    out = MW.build_methods(MW.MethodsInputs(registry=""), {}, {}, {}, _summary())
    t = _text(out)
    assert "[registry, e.g. PROSPERO]" in t and "[registration number]" in t and "[search date" in t
    assert "CRD" not in t and "INPLASY2" not in t            # 등록 번호를 지어내지 않는다
    assert out["blanks"] >= 6


def test_known_values_fill_sections():
    pico = {"population": "Rodents with diet-induced dyslipidemia", "intervention": "Lactobacillus rhamnosus",
            "comparator": "High-fat diet control", "outcome": "TG, TC, LDL-C and HDL-C",
            "exclusion_criteria": "Multi-strain probiotics\nIn vitro studies"}
    inp = MW.MethodsInputs(registry="PROSPERO", registration_no="CRD420251153531", search_end="17 July 2025",
                           digitizer="WebPlotDigitizer", srstudio_version="V37")
    out = MW.build_methods(inp, pico, {"before": 1000, "after": 800, "removed": 200}, {}, _summary())
    t = _text(out)
    assert "CRD420251153531" in t and "17 July 2025" in t
    assert "200 duplicates were removed from 1,000 records, leaving 800" in t
    assert "(1) multi-strain probiotics; (2) in vitro studies" in t
    assert "k = 12 (8 studies) for TG" in t and "k = 9 (9 studies) for TC" in t
    assert "cluster-robust (CR2)" in t and "three-level" in t
    assert "[PubMed search string]" in t                     # 검색식은 아직 모름


def test_korean_text_becomes_translate_blank():
    out = MW.build_methods(MW.MethodsInputs(), {"population": "고지방식 마우스"}, {}, {},
                           _summary(outcomes=[{"name": MW._en("미토콘드리아", "outcome name"), "k": 5, "studies": 3,
                                               "measure": "SMD", "model": "ML3_T"}], models={"ML3_T"}))
    t = _text(out)
    assert "[population — translate: 고지방식 마우스]" in t
    assert "[outcome name — translate: 미토콘드리아]" in t


def test_measures_models_and_flip_follow_results():
    s = _summary(outcomes=[{"name": "BMD", "k": 6, "studies": 6, "measure": "MD", "model": "RE_HKSJ"},
                           {"name": "Grip", "k": 5, "studies": 5, "measure": "ROM", "model": "RE_HKSJ"}],
                 measures={"MD", "ROM"}, models={"RE_HKSJ"}, flipped=["Grip"], units={"BMD": "g/cm²"},
                 any_multi=False)
    t = _text(MW.build_methods(MW.MethodsInputs(multiarm="one_arm"), {}, {}, {}, s))
    assert "Hedges' g" not in t and "lnRR" in t and "g/cm²" in t
    assert "Hartung–Knapp–Sidik–Jonkman" in t and "three-level" not in t.split("Sensitivity")[0]
    assert "(Grip), the sign of the effect size was reversed" in t
    assert "only the highest dose was included" in t


def test_references_match_citations_and_docx_opens():
    from docx import Document
    out = MW.build_methods(MW.MethodsInputs(software="r", r_version="4.5.1"), {}, {},
                           {"concepts": [{"name": "Probiotics", "headings": "Probiotics", "terms": "lactobacill*"}],
                            "queries": {"PubMed": '"Probiotics"[Mesh] OR lactobacill*[tiab]'}}, _summary())
    t = _text(out)
    assert "R software (version 4.5.1" in t and "PRESS" in t and '"Probiotics"[Mesh]' in t
    for key in ("page2021", "hooijmans2014", "pustejovsky2018", "egger1997", "viechtbauer2010", "mcgowan2016"):
        assert MW.CITE[key] in t and MW.REFS[key] in out["references"]
    assert "Sterne et al., 2019" not in t                    # 동물실험만이면 RoB 2를 인용하지 않는다
    doc = Document(io.BytesIO(MW.to_docx(out)))
    assert doc.paragraphs[0].text == "Materials and methods"
    assert MW.to_text(out).startswith("Materials and methods")
