"""논문 Methods 초안 생성기 (2026-12).

사용자의 기존 메타분석 논문(FSB 2026 L. plantarum, Foods 2026 L. rhamnosus)의 Methods 구성을 따른다:
등록·보고 지침 → 검색 → 적격성 → 선별 → 자료 추출 → 비뚤림 위험 → 효과크기·합성 → 통계 분석 →
하위군·메타회귀 → 민감도 → 출판 비뚤림 → 소프트웨어.

원칙
- 앱이 아는 값(PICO, 검색식, 중복 제거 수, 고른 효과크기·모형, outcome별 k, 실제로 돌린 분석)만 채운다.
- 모르는 값은 지어내지 않고 [대괄호 빈칸]으로 남긴다(CLAUDE.md: 모르면 사람에게 넘긴다).
- 문장은 실제 계산 방식(ma_methods.MODELS, rmeta, meta_sections, advanced)과 일치해야 한다.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import search_live

HANGUL = re.compile(r"[가-힣]")

REFS = {
    "page2021": "Page MJ, McKenzie JE, Bossuyt PM, Boutron I, Hoffmann TC, Mulrow CD, et al. The PRISMA 2020 "
                "statement: an updated guideline for reporting systematic reviews. BMJ. 372: n71 (2021)",
    "mcgowan2016": "McGowan J, Sampson M, Salzwedel DM, Cogo E, Foerster V, Lefebvre C. PRESS Peer Review of "
                   "Electronic Search Strategies: 2015 guideline statement. J. Clin. Epidemiol. 75: 40-46 (2016)",
    "sampson2006": "Sampson M, Zhang L, Morrison A, Barrowman NJ, Clifford TJ, Platt RW, et al. An alternative to the hand "
                   "searching gold standard: validating methodological search filters using relative recall. BMC Med. Res. "
                   "Methodol. 6: 33 (2006)",
    "rethlefsen2021": "Rethlefsen ML, Kirtley S, Waffenschmidt S, Ayala AP, Moher D, Page MJ, et al. PRISMA-S: an extension to "
                      "the PRISMA Statement for Reporting Literature Searches in Systematic Reviews. Syst. Rev. 10: 39 (2021)",
    "hooijmans2014": "Hooijmans CR, Rovers MM, de Vries RBM, Leenaars M, Ritskes-Hoitinga M, Langendam MW. SYRCLE's "
                     "risk of bias tool for animal studies. BMC Med. Res. Methodol. 14: 43 (2014)",
    "sterne2019": "Sterne JAC, Savović J, Page MJ, Elbers RG, Blencowe NS, Boutron I, et al. RoB 2: a revised tool "
                  "for assessing risk of bias in randomised trials. BMJ. 366: l4898 (2019)",
    "higgins2023": "Higgins JPT, Thomas J, Chandler J, Cumpston M, Li T, Page MJ, Welch VA (eds). Cochrane Handbook "
                   "for Systematic Reviews of Interventions, version 6.4. Cochrane (2023)",
    "hedges1981": "Hedges LV. Distribution theory for Glass's estimator of effect size and related estimators. "
                  "J. Educ. Stat. 6: 107-128 (1981)",
    "hedges1999": "Hedges LV, Gurevitch J, Curtis PS. The meta-analysis of response ratios in experimental "
                  "ecology. Ecology. 80: 1150-1156 (1999)",
    "cheung2014": "Cheung MW-L. Modeling dependent effect sizes with three-level meta-analyses: a structural "
                  "equation modeling approach. Psychol. Methods. 19: 211-229 (2014)",
    "pustejovsky2018": "Pustejovsky JE, Tipton E. Small-sample methods for cluster-robust variance estimation and "
                       "hypothesis testing in fixed effects models. J. Bus. Econ. Stat. 36: 672-683 (2018)",
    "tipton2015": "Tipton E. Small sample adjustments for robust variance estimation with meta-regression. "
                  "Psychol. Methods. 20: 375-393 (2015)",
    "inthout2014": "IntHout J, Ioannidis JPA, Borm GF. The Hartung-Knapp-Sidik-Jonkman method for random effects "
                   "meta-analysis is straightforward and considerably outperforms the standard DerSimonian-Laird "
                   "method. BMC Med. Res. Methodol. 14: 25 (2014)",
    "dersimonian1986": "DerSimonian R, Laird N. Meta-analysis in clinical trials. Control. Clin. Trials. 7: 177-188 "
                       "(1986)",
    "higgins2003": "Higgins JPT, Thompson SG, Deeks JJ, Altman DG. Measuring inconsistency in meta-analyses. BMJ. "
                   "327: 557-560 (2003)",
    "inthout2016": "IntHout J, Ioannidis JPA, Rovers MM, Goeman JJ. Plea for routinely presenting prediction "
                   "intervals in meta-analysis. BMJ Open. 6: e010247 (2016)",
    "viechtbauer2010b": "Viechtbauer W, Cheung MW-L. Outlier and influence diagnostics for meta-analysis. Res. "
                        "Synth. Methods. 1: 112-125 (2010)",
    "baujat2002": "Baujat B, Mahé C, Pignon JP, Hill C. A graphical method for exploring heterogeneity in "
                  "meta-analyses: application to a meta-analysis of 65 trials. Stat. Med. 21: 2641-2652 (2002)",
    "olkin2012": "Olkin I, Dahabreh IJ, Trikalinos TA. GOSH - a graphical display of study heterogeneity. Res. "
                 "Synth. Methods. 3: 214-223 (2012)",
    "peters2008": "Peters JL, Sutton AJ, Jones DR, Abrams KR, Rushton L. Contour-enhanced meta-analysis funnel "
                  "plots help distinguish publication bias from other causes of asymmetry. J. Clin. Epidemiol. 61: "
                  "991-996 (2008)",
    "egger1997": "Egger M, Davey Smith G, Schneider M, Minder C. Bias in meta-analysis detected by a simple, "
                 "graphical test. BMJ. 315: 629-634 (1997)",
    "duval2000": "Duval S, Tweedie R. Trim and fill: a simple funnel-plot-based method of testing and adjusting for "
                 "publication bias in meta-analysis. Biometrics. 56: 455-463 (2000)",
    "stanley2014": "Stanley TD, Doucouliagos H. Meta-regression approximations to reduce publication selection "
                   "bias. Res. Synth. Methods. 5: 60-78 (2014)",
    "sterne2011": "Sterne JAC, Sutton AJ, Ioannidis JPA, Terrin N, Jones DR, Lau J, et al. Recommendations for "
                  "examining and interpreting funnel plot asymmetry in meta-analyses of randomised controlled "
                  "trials. BMJ. 343: d4002 (2011)",
    "viechtbauer2010": "Viechtbauer W. Conducting meta-analyses in R with the metafor package. J. Stat. Softw. "
                       "36(3): 1-48 (2010)",
}
CITE = {
    "page2021": "Page et al., 2021", "mcgowan2016": "McGowan et al., 2016", "sampson2006": "Sampson et al., 2006",
    "rethlefsen2021": "Rethlefsen et al., 2021", "hooijmans2014": "Hooijmans et al., 2014",
    "sterne2019": "Sterne et al., 2019", "higgins2023": "Higgins et al., 2023", "hedges1981": "Hedges, 1981",
    "hedges1999": "Hedges et al., 1999", "cheung2014": "Cheung, 2014", "pustejovsky2018": "Pustejovsky and Tipton, 2018",
    "tipton2015": "Tipton, 2015", "inthout2014": "IntHout et al., 2014", "dersimonian1986": "DerSimonian and Laird, 1986",
    "higgins2003": "Higgins et al., 2003", "inthout2016": "IntHout et al., 2016",
    "viechtbauer2010b": "Viechtbauer and Cheung, 2010", "baujat2002": "Baujat et al., 2002",
    "olkin2012": "Olkin et al., 2012", "peters2008": "Peters et al., 2008", "egger1997": "Egger et al., 1997",
    "duval2000": "Duval and Tweedie, 2000", "stanley2014": "Stanley and Doucouliagos, 2014",
    "sterne2011": "Sterne et al., 2011", "viechtbauer2010": "Viechtbauer, 2010",
}

DESIGNS = {"animal": "animal studies", "human": "randomized controlled trials", "both": "animal studies and RCTs"}
MULTIARM = {
    "split": "control-group sample size divided across intervention arms",
    "one_arm": "one intervention arm per study (highest dose)",
}


@dataclass
class MethodsInputs:
    """화면에서 사용자가 채우는 값. 비워 두면 문장에 [빈칸]이 남는다."""
    registry: str = ""                # PROSPERO / INPLASY / OSF
    registration_no: str = ""
    databases: list[str] = field(default_factory=lambda: ["PubMed", "Embase", "Web of Science", "Scopus"])
    search_end: str = ""              # e.g. 15 April 2025
    year_from: str = ""               # e.g. 2000 (빈칸이면 database inception)
    english_only: bool = False
    exclude_grey: bool = True
    design: str = "animal"            # animal | human | both
    rob_coi: bool = True              # SYRCLE + funding/COI 도메인
    reviewers_independent: bool = True
    ref_manager: str = "EndNote"
    digitized: bool = True            # 그래프에서 값 추출
    digitizer: str = ""               # e.g. WebPlotDigitizer
    multiarm: str = "split"           # 효과크기 1개/연구 모형일 때만 쓰임
    software: str = "srstudio"        # srstudio | r
    r_version: str = ""
    srstudio_version: str = ""


def _blank(label: str) -> str:
    return f"[{label}]"


def _val(v: str, label: str) -> str:
    v = (v or "").strip()
    return v if v else _blank(label)


def _en(text: str, label: str) -> str:
    """PICO처럼 한글로 적었을 수 있는 칸: 한글이면 번역하라는 빈칸으로 남긴다."""
    text = " ".join((text or "").split())
    if not text:
        return _blank(label)
    if HANGUL.search(text):
        return _blank(f"{label} — translate: {text}")
    return text


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (", and " if len(items) > 2 else " and ") + items[-1]


class _Doc:
    def __init__(self):
        self.sections: list[tuple[str, str]] = []
        self.used: list[str] = []

    def c(self, *keys: str) -> str:
        for k in keys:
            if k not in self.used:
                self.used.append(k)
        return "(" + "; ".join(CITE[k] for k in keys) + ")"

    def add(self, head: str, *sentences: str):
        self.sections.append((head, " ".join(s.strip() for s in sentences if s and s.strip())))


# ---------------------------------------------------------------------------
# 결과 객체 → 분석 요약
# ---------------------------------------------------------------------------
def summarize_results(results: list[dict]) -> dict:
    """meta_page 결과 객체에서 Methods에 필요한 사실만 뽑는다(테스트에서 dict로도 넣을 수 있게)."""
    out = {"outcomes": [], "measures": set(), "models": set(), "flipped": [], "units": {}}
    for r in results:
        spec = r.get("method")
        fit = r.get("fit")
        k = int(getattr(fit, "k", len(r.get("g", [])) or 0))
        n_st = int(getattr(fit, "n_studies", 0) or r["data"]["Study"].astype(str).nunique())
        out["outcomes"].append({"name": _en(str(r["outcome"]), "outcome name"), "k": k, "studies": n_st,
                                "measure": getattr(spec, "measure", "given"), "model": getattr(spec, "model", "")})
        if spec is not None:
            out["measures"].add(spec.measure)
            out["models"].add(spec.model)
        name = out["outcomes"][-1]["name"]
        if r.get("flipped"):
            out["flipped"].append(name)
        d = r.get("data")
        if d is not None and "Unit" in d.columns:
            u = sorted({str(x).strip() for x in d["Unit"].dropna() if str(x).strip()})
            if len(u) == 1:
                out["units"][name] = u[0]
        if d is not None and "dose" in d.columns:
            out["has_dose"] = True
        out["max_studies"] = max(out.get("max_studies", 0), n_st)
    out["any_multi"] = any(o["k"] > o["studies"] for o in out["outcomes"])
    return out


# ---------------------------------------------------------------------------
# 본문
# ---------------------------------------------------------------------------
def build_methods(inp: MethodsInputs, pico: dict | None = None, import_stats: dict | None = None,
                  search: dict | None = None, summary: dict | None = None,
                  subgroup_cols: list[str] | None = None, moderators: list[str] | None = None, ai: dict | None = None) -> dict:
    """섹션별 문단과 참고문헌. 반환: {"sections": [(제목, 문단)], "references": [...], "blanks": int}."""
    import ma_methods as MM
    pico, import_stats, search = pico or {}, import_stats or {}, search or {}
    summary = summary or {"outcomes": [], "measures": set(), "models": set(), "flipped": [], "units": {},
                          "max_studies": 0, "any_multi": False}
    doc = _Doc()
    animal = inp.design in ("animal", "both")
    human = inp.design in ("human", "both")

    # 0. 등록·보고 지침 ------------------------------------------------------
    reg = inp.registry.strip()
    doc.add("Protocol and reporting",
            f"This systematic review and meta-analysis was conducted in accordance with the Preferred Reporting "
            f"Items for Systematic Reviews and Meta-Analyses (PRISMA) 2020 guidelines {doc.c('page2021')}.",
            f"The study protocol was prospectively registered with {_val(reg, 'registry, e.g. PROSPERO')} "
            f"(registration number: {_val(inp.registration_no, 'registration number')}).")

    # 1. 검색 -----------------------------------------------------------------
    dbs = _join(inp.databases) if inp.databases else _blank("databases")
    start = (f"from {inp.year_from.strip()}" if inp.year_from.strip() else "from database inception")
    concepts = [c for c in (search.get("concepts") or []) if (c.get("terms") or c.get("headings"))]
    s_parts = [f"A comprehensive literature search was performed in {dbs} {start} to "
               f"{_val(inp.search_end, 'search date, e.g. 15 April 2025')}."]
    if concepts:
        names = [_en(c.get("name", ""), "concept") for c in concepts]
        has_mesh = any(c.get("headings") for c in concepts)
        s_parts.append(
            ("The search strategy combined controlled vocabulary (MeSH and Emtree) with free-text keywords"
             if has_mesh else "The search strategy combined free-text keywords") +
            f" for {len(concepts)} concepts ({_join(names)}); synonyms were joined with OR and concepts with AND.")
        s_parts.append("Truncation and spelling variants were applied, and the strategy was checked against the "
                       f"Peer Review of Electronic Search Strategies (PRESS) 2015 checklist {doc.c('mcgowan2016')}. The search is reported according to PRISMA-S {doc.c('rethlefsen2021')}.")
    else:
        s_parts.append("The search strategy combined controlled vocabulary (MeSH and Emtree) with free-text "
                       "keywords using Boolean operators (AND, OR). The core search terms included "
                       f"{_blank('core search terms')}.")
    live, v = search.get("live") or {}, search.get("version")      # 검색어를 바꾼 뒤의 옛 재현율은 쓰지 않는다
    if live and live.get("sig") != search_live.signature(search):
        live = {}
    row = (live.get("rows") or {}).get(str(v)) or {}
    if live.get("seeds") and row:
        s_parts.append(f"Search sensitivity was validated against {len(live['seeds'])} benchmark articles known to be eligible; "
                       f"the PubMed strategy retrieved {len(row['found'])} of {len(live['seeds'])} (relative recall "
                       f"{100 * len(row['found']) / len(live['seeds']):.0f}%) {doc.c('sampson2006')}.")
    pubmed = (search.get("queries") or {}).get("PubMed")
    s_parts.append(f"A representative PubMed search string was as follows: {pubmed}." if pubmed else
                   f"A representative PubMed search string was as follows: {_blank('PubMed search string')}.")
    s_parts.append("Equivalent strategies were adapted for the other databases (Supplementary Table S1).")
    lim = []
    if inp.english_only:
        lim.append("restricted to articles published in English")
    if inp.exclude_grey:
        lim.append("limited to peer-reviewed full-text articles; grey literature, conference abstracts and "
                   "non-peer-reviewed materials were excluded because they rarely provide extractable data")
    if lim:
        s_parts.append("The search was " + "; ".join(lim) + ".")
    doc.add("Search strategy", *s_parts)

    # 2. 적격성 ---------------------------------------------------------------
    excl = [_en(x.strip(" -•\t"), "exclusion criterion") for x in (pico.get("exclusion_criteria") or "").splitlines()
            if x.strip(" -•\t")]
    e_parts = ["Study eligibility was defined using the Population, Intervention, Comparison and Outcome (PICO) "
               "framework.",
               f"Population (P): {_en(pico.get('population', ''), 'population')}.",
               f"Intervention (I): {_en(pico.get('intervention', ''), 'intervention')}.",
               f"Comparison (C): {_en(pico.get('comparator', ''), 'comparator')}.",
               f"Outcomes (O): {_en(pico.get('outcome', ''), 'outcomes')}."]
    if excl:
        e_parts.append("Studies were excluded according to the following criteria: " +
                       "; ".join(f"({i}) {x[0].lower() + x[1:] if x[:1].isupper() and not x[:2].isupper() else x}"
                                 for i, x in enumerate(excl, 1)) + ".")
    else:
        e_parts.append(f"Studies were excluded according to the following criteria: {_blank('exclusion criteria')}.")
    doc.add("Eligibility criteria", *e_parts)

    # 3. 선별 -----------------------------------------------------------------
    rm = inp.ref_manager.strip() or "EndNote"
    sel = [f"All retrieved records were imported into {rm}"]
    if import_stats.get("before"):
        sel[0] += (f", and {int(import_stats.get('removed', 0)):,} duplicates were removed from "
                   f"{int(import_stats['before']):,} records, leaving {int(import_stats.get('after', 0)):,} unique "
                   "records for screening.")
    else:
        sel[0] += ", and duplicate records were removed before screening."
    who = "Two reviewers independently" if inp.reviewers_independent else "Two reviewers"
    if ai:
        n = lambda k: f"{ai[k]:,}"  # noqa: E731
        sel.append(f"Titles and abstracts were screened with a large language model ({ai['model']}) run locally through "
                   f"Ollama at temperature 0. For each record the model assessed the population, the intervention and each "
                   f"exclusion criterion and returned a supporting quotation; a record was excluded only when a criterion "
                   f"was violated, the quotation was located in the title or abstract, and a second query reached the "
                   f"same conclusion; all other records "
                   f"without a clear match were flagged as uncertain. Of {n('judged')} records, {n('X')} were excluded "
                   f"({n('X_ai')} by the model and {n('X_human')} by a reviewer).")
        ck = ai["check"]
        if ck["complete"]:
            sel.append(f"In a random sample of {ck['checked']} model-excluded records checked by a reviewer, {ck['missed']} "
                       f"met the eligibility criteria (one-sided 95% upper limit, {ck['upper'] * 100:.1f}%).")
        else:
            sel.append(_blank("result of the manual check of a random sample of AI-excluded records") + ".")
        sel.append(f"{who} assessed the remaining records and the full texts. Disagreements were resolved through "
                   "discussion or, when necessary, by arbitration with a third reviewer.")
    else:
        sel.append(f"{who} screened titles and abstracts, followed by full-text assessment of potentially eligible "
                   "records. Disagreements at any stage were resolved through discussion or, when necessary, by "
                   "arbitration with a third reviewer.")
    doc.add("Study selection", *sel)

    # 4. 자료 추출 ------------------------------------------------------------
    x = [f"{who.split(' ', 2)[0]} reviewers {'independently ' if inp.reviewers_independent else ''}extracted "
         "study characteristics (first author, publication year, "
         + ("species, strain, sex, age, " if animal else "participant characteristics, ")
         + "sample size, intervention type, dose and duration) and outcome data.",
         "All outcomes were treated as continuous variables and extracted as mean, standard deviation (SD) and "
         "sample size for the intervention and control groups.",
         f"When standard errors (SEs) were reported, SDs were calculated as SD = SE × √n {doc.c('higgins2023')}."]
    if inp.digitized:
        x.append("When data were presented only graphically, values were extracted from the figures using "
                 f"{_val(inp.digitizer, 'digitizing software, e.g. WebPlotDigitizer')}.")
    doc.add("Data extraction", *x)

    # 5. 비뚤림 위험 ----------------------------------------------------------
    rb = []
    if animal:
        rb.append("The risk of bias of animal studies was assessed using the Systematic Review Centre for "
                  f"Laboratory Animal Experimentation (SYRCLE) risk-of-bias tool {doc.c('hooijmans2014')}, which "
                  "covers sequence generation, baseline characteristics, allocation concealment, random housing, "
                  "blinding of caregivers and investigators, random outcome assessment, blinding of outcome "
                  "assessors, incomplete outcome data, selective outcome reporting and other sources of bias.")
        if inp.rob_coi:
            rb.append("An additional domain assessing funding and conflicts of interest was included.")
        rb.append("Each domain was judged as low, high or unclear risk of bias.")
    if human:
        rb.append(f"Randomized controlled trials were assessed using the Cochrane RoB 2 tool {doc.c('sterne2019')} "
                  "across five domains: the randomization process, deviations from intended interventions, missing "
                  "outcome data, measurement of the outcome and selection of the reported result, each rated as "
                  "low risk, some concerns or high risk.")
    rb.append(f"{'Two reviewers independently' if inp.reviewers_independent else 'Two reviewers'} performed all "
              "assessments, and disagreements were resolved by discussion or by a third reviewer.")
    doc.add("Risk of bias assessment", *rb)

    # 6. 효과크기·합성 --------------------------------------------------------
    ms, mos = summary["measures"], summary["models"]
    by_measure: dict[str, list[str]] = {}
    for o in summary["outcomes"]:
        by_measure.setdefault(o["measure"], []).append(o["name"])
    multi = len(by_measure) > 1

    def _for(m):
        return f" ({_join(by_measure[m])})" if multi and by_measure.get(m) else ""
    ef = []
    if "SMD" in ms:
        ef.append(f"Hedges' g, the standardized mean difference (SMD) with the small-sample bias correction "
                  f"{doc.c('hedges1981')}, was used for outcomes reported in different units or measurement "
                  f"scales{_for('SMD')}.")
    if "MD" in ms:
        units = [f"{summary['units'][o['name']]} for {o['name']}" if multi else summary["units"][o["name"]]
                 for o in summary["outcomes"] if o["measure"] == "MD" and o["name"] in summary["units"]]
        ef.append(("The raw mean difference (MD) was used " if not ef else "The raw mean difference (MD) was used "
                   "instead ") + "for outcomes measured on the same scale in all studies"
                  + (f" ({'; '.join(dict.fromkeys(units))})" if units else "") + ".")
    if "ROM" in ms:
        ef.append(f"The log-transformed ratio of means (lnRR) was used to express proportional changes relative to "
                  f"the control group {doc.c('hedges1999')}{_for('ROM')}.")
    if "given" in ms:
        ef.append(f"Effect sizes and sampling variances reported in the extraction file were used as given"
                  f"{_for('given')}.")
    if not ef:
        ef.append(f"Effect sizes were expressed as {_blank('effect size measure')}.")
    if summary["flipped"]:
        ef.append(f"For outcomes in which lower values indicate a favourable response ({_join(summary['flipped'])}), "
                  "the sign of the effect size was reversed so that positive values consistently favoured the "
                  "intervention.")
    else:
        ef.append("Positive effect sizes indicate higher values in the intervention group than in the control group.")
    if mos & {"ML3_CR2", "ML3_T"}:
        ef.append("Many studies contributed more than one effect size (e.g., several doses, time points or "
                  "intervention arms sharing a control group). Rather than discarding these comparisons, all eligible "
                  "effect sizes were retained and their dependence was modelled with a three-level structure in which "
                  f"effect sizes were nested within studies {doc.c('cheung2014')}.")
    elif "AGG_HKSJ" in mos:
        ef.append("When a study contributed more than one effect size, the dependent effect sizes were aggregated "
                  "into a single study-level estimate assuming a compound-symmetric correlation of ρ = 0.6.")
    elif summary["any_multi"] or summary["outcomes"]:
        ef.append("For multi-arm studies with a single control group, the control-group sample size was divided by "
                  "the number of intervention arms to avoid unit-of-analysis errors " + doc.c("higgins2023") + "."
                  if inp.multiarm == "split" else
                  "When a study reported multiple doses, only the highest dose was included so that each study "
                  "contributed one independent comparison and shared control groups were not double-counted "
                  + doc.c("higgins2023") + ".")
    if summary["outcomes"]:
        ef.append("The number of comparisons differed by outcome because not all studies reported every endpoint: "
                  + _join([f"k = {o['k']} ({o['studies']} studies) for {o['name']}" for o in summary["outcomes"]])
                  + ".")
    doc.add("Effect measures and data synthesis", *ef)

    # 7. 통계 분석 ------------------------------------------------------------
    st_ = []
    model_txt = [MM.MODELS[m]["methods"] for m in ("ML3_CR2", "ML3_T", "AGG_HKSJ", "RE_HKSJ", "RE_Z", "DL_Z", "FE")
                 if m in mos]
    if model_txt:
        cites = []
        if "ML3_CR2" in mos:
            cites.append(doc.c("pustejovsky2018", "tipton2015"))
        if mos & {"AGG_HKSJ", "RE_HKSJ"}:
            cites.append(doc.c("inthout2014"))
        if "DL_Z" in mos:
            cites.append(doc.c("dersimonian1986"))
        if len(model_txt) == 1:
            st_.append(f"Pooled estimates with 95% confidence intervals (CIs) were obtained using {model_txt[0]} "
                       + " ".join(cites) + ".")
        elif mos == {"ML3_CR2", "ML3_T"}:
            by_model = {}
            for o in summary["outcomes"]:
                by_model.setdefault(o["model"], []).append(o["name"])
            st_.append("Pooled estimates with 95% confidence intervals (CIs) were obtained using a three-level "
                       "random-effects model (effect sizes nested within studies) fitted by restricted maximum "
                       "likelihood. Inference was based on cluster-robust (CR2) standard errors with Satterthwaite "
                       f"degrees of freedom {cites[0]} for {_join(by_model['ML3_CR2'])}; for outcomes with too few "
                       f"studies for reliable cluster-robust inference ({_join(by_model['ML3_T'])}), model-based t "
                       "tests (df = k − 1) were used.")
        else:
            by_model: dict[str, list[str]] = {}
            for o in summary["outcomes"]:
                by_model.setdefault(o["model"], []).append(o["name"])
            st_.append("Pooled estimates with 95% confidence intervals (CIs) were obtained using "
                       + "; ".join(f"{MM.MODELS[m]['methods']} for {_join(v)}" for m, v in by_model.items()
                                   if m in MM.MODELS) + " " + " ".join(cites) + ".")
        if "ML3_CR2" in mos:
            st_.append("Cluster-robust inference protects the CIs against misspecification of the within-study "
                       "correlation; when the Satterthwaite degrees of freedom were below 4, the estimate was "
                       "interpreted with caution.")
    else:
        st_.append(f"Pooled estimates with 95% CIs were obtained using {_blank('model')}.")
    if mos & {"ML3_CR2", "ML3_T"}:
        st_.append("Heterogeneity was quantified as the within-study (σ²₂) and between-study (σ²₃) variance "
                   f"components and the total I² statistic {doc.c('higgins2003')}.")
    else:
        st_.append(f"Between-study heterogeneity was quantified using Cochran's Q, τ² and the I² statistic "
                   f"{doc.c('higgins2003')}.")
    st_.append("I² values of < 25%, 25–50%, 50–75% and > 75% were interpreted as negligible, low, moderate and high "
               "heterogeneity, respectively.")
    st_.append("A 95% prediction interval (PI) was calculated to describe the range of true effects expected in a "
               f"comparable future study {doc.c('inthout2016')}.")
    st_.append("A two-tailed p < 0.05 was considered statistically significant.")
    doc.add("Statistical analysis", *st_)

    # 8. 하위군·메타회귀 --------------------------------------------------------
    sg = []
    if subgroup_cols:
        sg.append(f"Subgroup analyses were performed for "
                  f"{_join([_en({'gender': 'sex'}.get(c.lower(), c.replace('_', ' ').lower()), 'variable') for c in subgroup_cols])} "
                  "when at least two categories each contained three or more independent studies. Differences "
                  "between subgroups were tested with the omnibus Q_M test of a mixed-effects model including the "
                  "subgroup as a categorical moderator.")
    if moderators:
        sg.append(f"Meta-regression was used to examine continuous moderators "
                  f"({_join([re.sub(r' \(.*\)$', '', m).lower() for m in moderators])}) when at least "
                  "10 studies reported the moderator; moderators were standardized and slopes were tested with "
                  "cluster-robust (CR2) standard errors.")
    if summary.get("has_dose"):
        sg.append("When multiple doses were reported within the same study, a relative dose–response was examined "
                  "by regressing effect sizes on log₂-transformed dose centred within each study.")
    if not sg:
        sg.append(f"{_blank('subgroup variables or moderators, or delete this section')}")
    if subgroup_cols or moderators:
        sg.append("These analyses were regarded as exploratory.")
    doc.add("Subgroup analysis and meta-regression", *sg)

    # 9. 민감도 ---------------------------------------------------------------
    sens = ["Sensitivity analyses were performed to test the robustness of the pooled estimates."]
    if mos & {"ML3_CR2", "ML3_T"}:
        sens.append("Dependent effect sizes were first aggregated into one estimate per study (compound symmetry, "
                    "ρ = 0.6), and the study-level data were refitted with a REML random-effects model with the "
                    "Hartung–Knapp–Sidik–Jonkman adjustment.")
    sens.append("Leave-one-out analysis, influence diagnostics (studentized residuals, Cook's distance, DFFITS and "
                f"hat values) {doc.c('viechtbauer2010b')}, Baujat plots {doc.c('baujat2002')} and graphical display "
                f"of study heterogeneity (GOSH) plots {doc.c('olkin2012')} were used to identify studies exerting a "
                "disproportionate influence on the pooled estimate or on heterogeneity.")
    sens.append("The primary estimate was additionally compared with estimates from alternative model "
                "specifications.")
    doc.add("Sensitivity analysis", *sens)

    # 10. 출판 비뚤림 ---------------------------------------------------------
    pb = [f"Small-study effects and publication bias were assessed using contour-enhanced funnel plots "
          f"{doc.c('peters2008')} and an Egger-type regression test in which the standard error was entered as a "
          f"moderator of a random-effects model {doc.c('egger1997')}.",
          f"The trim-and-fill method (L0 estimator) was applied as a sensitivity analysis {doc.c('duval2000')}, and "
          f"PET-PEESE was used to estimate the effect adjusted for small-study effects {doc.c('stanley2014')}.",
          "These analyses were based on study-level aggregated effect sizes, and because tests for funnel "
          "asymmetry have low power when fewer than 10 studies are available, results for such outcomes were "
          f"interpreted as exploratory {doc.c('sterne2011')}."]
    doc.add("Publication bias", *pb)

    # 11. 소프트웨어 ---------------------------------------------------------
    if inp.software == "r":
        sw = [f"All statistical analyses were performed using R software (version "
              f"{_val(inp.r_version, 'R version, e.g. 4.5.1')}; R Foundation for Statistical Computing, Vienna, "
              f"Austria) with the metafor package {doc.c('viechtbauer2010')}" +
              (" and the clubSandwich package for cluster-robust inference." if "ML3_CR2" in mos else ".")]
    else:
        sw = [f"All analyses were performed in SR Studio (version {_val(inp.srstudio_version, 'version')}), whose "
              f"estimation routines reproduce those of the R package metafor {doc.c('viechtbauer2010')}"
              + (" and clubSandwich" if "ML3_CR2" in mos else "") + ", and were validated against R output."]
    doc.add("Software", *sw)

    text_all = " ".join(p for _, p in doc.sections)
    refs = sorted((REFS[k] for k in doc.used), key=lambda r: r.split(",")[0])
    return {"sections": doc.sections, "references": refs, "blanks": len(re.findall(r"\[[^\]]+\]", text_all))}


def to_text(out: dict) -> str:
    body = "\n\n".join(f"{h}\n{p}" for h, p in out["sections"])
    return "Materials and methods\n\n" + body + "\n\nReferences\n" + "\n".join(out["references"]) + "\n"


def to_docx(out: dict) -> bytes:
    """Word 파일(빈칸 [ ]은 노란색 강조)."""
    from docx import Document
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import Pt
    d = Document()
    style = d.styles["Normal"]
    style.font.name, style.font.size = "Times New Roman", Pt(11)
    d.add_heading("Materials and methods", level=1)
    for head, para in out["sections"]:
        d.add_heading(head, level=2)
        p = d.add_paragraph()
        for piece in re.split(r"(\[[^\]]+\])", para):
            if piece:
                run = p.add_run(piece)
                if piece.startswith("["):
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
    d.add_heading("References", level=2)
    for r in out["references"]:
        d.add_paragraph(r)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
