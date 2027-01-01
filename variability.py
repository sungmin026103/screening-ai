"""평균과 변동성 함께 보기: lnRR(평균비) · lnVR(SD비) · lnCVR(변동계수비).

- 효과크기: lnRR은 Lajeunesse 2015의 2차 보정, lnVR·lnCVR은 Nakagawa 2015.
  (metafor 5의 escalc "CVR"은 평균 쪽 편향 보정을 더 넣어 lnCVR이 조금 다르다)
- 모형: 3수준 REML + CHE 공분산(Pustejovsky & Tipton 2022). 같은 연구 안의 효과는 상관 ρ,
  같은 대조군을 쓰는 쌍은 가정 대신 대조군 쪽 분산을 그대로 공분산으로 넣는다.
- 그림의 CI·p는 모형 기반 t, 표에는 CR2(Satterthwaite) p도 적는다.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

import forest_styles as F
import meta_sections as M
import rmeta

MEASURES = {"lnRR": ("mean", "Mean"), "lnVR": ("SD", "SD"), "lnCVR": ("CV", "CV")}
RAW = ["Mean_treat", "SD_treat", "N_treat", "Mean_control", "SD_control", "N_control"]
MIN_STUDIES, RHO = 3, 0.5
NAVY, BLUE, PALE, GREY = F.MONO["ink"], F.MONO["sig"], F.MONO["ns"], F.MONO["grey"]


def effects(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """원자료 → 세 지표의 yi·vi와 대조군 몫(pc). 평균·SD가 0 이하이거나 n < 2인 행은 뺀다. 돌려주는 것: (표, 뺀 행 수)."""
    d = data.copy()
    for c in RAW:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ok = d[RAW].notna().all(axis=1) & (d[["Mean_treat", "SD_treat", "Mean_control", "SD_control"]] > 0).all(axis=1) \
        & (d[["N_treat", "N_control"]] >= 2).all(axis=1)
    dropped, d = int((~ok).sum()), d[ok].copy()
    d["Study"] = d["Study"].astype(str)
    d = M._sort_effects(d)
    mt, st, nt, mc, sc, nc = (d[c].to_numpy(float) for c in RAW)
    a, b = st ** 2 / (nt * mt ** 2), sc ** 2 / (nc * mc ** 2)
    ht, hc = 1 / (2 * (nt - 1)), 1 / (2 * (nc - 1))
    vr = np.log(st / sc) + ht - hc
    for m, y, pt, pc in (("lnRR", np.log(mt / mc) + (a - b) / 2, a + a ** 2 / 2, b + b ** 2 / 2),
                         ("lnVR", vr, ht, hc), ("lnCVR", vr - np.log(mt / mc), a + ht, b + hc)):
        d[f"yi_{m}"], d[f"vi_{m}"], d[f"pc_{m}"] = y, pt + pc, pc
    d["ctrl_id"] = pd.factorize(pd.Series(list(zip(d["Study"], mc, sc, nc))))[0]
    # Geary(Lajeunesse 2015 보정식) ≥ 3: 두 군 모두 만족해야 lnRR·lnCVR의 정규 근사가 타당
    geary = lambda m, s, n: m / s * 4 * n ** 1.5 / (1 + 4 * n)  # noqa: E731
    d["geary_ok"] = (geary(mt, st, nt) >= 3) & (geary(mc, sc, nc) >= 3)
    return d, dropped


def che_v(d: pd.DataFrame, measure: str, rho: float = RHO) -> np.ndarray:
    v, pc = d[f"vi_{measure}"].to_numpy(float), d[f"pc_{measure}"].to_numpy(float)
    study, ctrl = d["Study"].to_numpy(), d["ctrl_id"].to_numpy()
    V = np.where(ctrl[:, None] == ctrl[None, :], pc[:, None], rho * np.sqrt(np.outer(v, v)))
    V = np.where(study[:, None] == study[None, :], V, 0.0)
    np.fill_diagonal(V, v)
    return V


def result(data: pd.DataFrame, outcome: str, measure: str, rho: float = RHO) -> dict | None:
    """한 outcome·한 지표의 결과 객체(meta_sections의 그림 함수가 그대로 받는다). 독립 연구 < 3이면 None."""
    d, dropped = effects(data)
    if d["Study"].nunique() < MIN_STUDIES:
        return None
    y, V = d[f"yi_{measure}"].to_numpy(float), che_v(d, measure, rho)
    if np.linalg.eigvalsh(V)[0] < 1e-10:
        raise ValueError("표집 공분산 행렬이 양정치가 아닙니다. 같은 행이 두 번 들어갔는지 확인하세요")
    fit = rmeta.fit_three_level(y, V, d["Study"])
    rows = []
    for s, ix in d.reset_index(drop=True).groupby("Study", sort=False).indices.items():         # 연구별 행(표시용): 같은 V로 GLS 합산
        w = np.linalg.inv(V[np.ix_(ix, ix)]).sum(0)
        rows.append({"study": s, "yi": w @ y[ix] / w.sum(), "vi": 1 / w.sum(), "k": len(ix)})
    res = M._finish_result(outcome, d, y, np.diag(V), fit, M._summary_from_fit(fit, "model"), pd.DataFrame(rows))
    return {**res, "effect_label": measure, "measure": measure, "dropped_rows": dropped}


def analyze(datasets: list[tuple[str, pd.DataFrame]], rho: float = RHO) -> tuple[dict, list[str]]:
    """{outcome: {지표: 결과}}(연구가 많은 순)과 계산하지 못한 이유."""
    out, notes = {}, []
    for name, data in datasets:
        if not set(RAW) <= set(data.columns):
            notes.append(f"{name}: 평균·SD·n 원자료가 없어 계산할 수 없습니다.")
            continue
        try:
            rs = {m: result(data, name, m, rho) for m in MEASURES}
        except Exception as exc:  # noqa: BLE001 - outcome 하나가 전체를 막지 않게
            notes.append(f"{name}: {exc}")
            continue
        if rs["lnRR"] is None:
            notes.append(f"{name}: 쓸 수 있는 독립 연구가 {MIN_STUDIES}편 미만이라 합치지 않았습니다.")
            continue
        if rs["lnRR"]["dropped_rows"]:
            notes.append(f"{name}: 평균이나 SD가 0 이하이거나 값이 빠진 {rs['lnRR']['dropped_rows']}행을 뺐습니다.")
        bad = int((~rs["lnRR"]["data"]["geary_ok"]).sum())
        if bad:
            notes.append(f"{name}: {bad}행은 평균에 비해 SD가 커서 lnRR·lnCVR이 부정확할 수 있습니다(Geary < 3).")
        out[name] = rs
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["lnRR"]["fit"].n_studies)), notes


def pct(x: float) -> float:
    return 100 * (np.exp(x) - 1)


def table(res: dict) -> pd.DataFrame:
    rows = []
    for o, rs in res.items():
        for m, r in rs.items():
            f = r["fit"]
            rows.append({"Outcome": o, "Measure": m, "Studies": f.n_studies, "Effect sizes": f.k, "Estimate": f.mu, "CI low": f.ci_lb,
                         "CI high": f.ci_ub, "p": f.pval, "p (CR2)": f.cr2_p, "CR2 df": f.cr2_df, "PI low": f.pi_lb, "PI high": f.pi_ub,
                         "I2 (%)": f.i2, "tau2_L3": f.tau2_L3, "tau2_L2": f.tau2_L2, "Change vs control (%)": pct(f.mu)})
    return pd.DataFrame(rows)


def _pretty(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(NAVY)
    ax.tick_params(colors=NAVY, labelsize=9)


def forest(r: dict, st: dict | None = None, by_study: bool = True):
    """지표 하나의 forest(기본 mono-blue 형식)."""
    what = MEASURES[r["measure"]][1]
    st = {**(st or M.default_settings(r["outcome"])), "favours": (f"Lower {what}", f"Higher {what}"), "fav_hi": None, "x_limits": None}
    st["title"] = f"{st['title']}: {what} ({r['measure']})"
    st.pop("_kind", None)
    f = r["fit"]
    st["side_note"] = f"{pct(f.mu):+.0f}% [{pct(f.ci_lb):+.0f}%, {pct(f.ci_ub):+.0f}%] in {MEASURES[r["measure"]][0]} vs control".replace("-", "−")
    return (M.forest_study_fig if by_study else M.forest_fig)(r, st)


def integrated_fig(res: dict):
    """outcome(행) × lnRR·lnVR·lnCVR(칸) 통합 forest."""
    names = list(res)
    y = np.arange(len(names))[::-1]
    fig, axes = F.subplots(1, 3, figsize=(11, 0.34 * len(names) + 1.5), sharey=True)
    for ax, m in zip(axes, MEASURES):
        ax.axvline(0, color=GREY, lw=.8, ls="--", zorder=0)
        for yy, o in zip(y, names):
            f = res[o][m]["fit"]
            c = BLUE if f.pval < .05 else PALE
            ax.plot([f.ci_lb, f.ci_ub], [yy, yy], color=c, lw=1.7, zorder=2)
            ax.plot(f.mu, yy, "o", ms=5.5, mec=c, mfc=c if f.pval < .05 else "white", zorder=3)
        ax.set_title(f"{m} ({MEASURES[m][0]})", fontsize=11, color=NAVY, fontweight="bold")
        ax.set_xlabel("Pooled estimate (95% CI)", fontsize=9.5, color=NAVY)
        _pretty(ax)
    axes[0].set_yticks(y, [f"{F.short_title(o)}  (k = {res[o]['lnRR']['fit'].n_studies})" for o in names])
    axes[0].set_ylim(-.7, len(names) - .3)
    fig.tight_layout(rect=(0, .25 / fig.get_figheight(), 1, 1))
    fig.text(.01, .06 / fig.get_figheight(), "Filled: p < 0.05; open: p ≥ 0.05. k = studies. Three-level REML with CHE covariance.",
             fontsize=8, color=GREY)
    return fig


def joint_fig(res: dict):
    """가로 lnRR(평균 변화) · 세로 lnVR(SD 변화). 점선 위 = SD가 평균에 비례해 변함(lnCVR = 0)."""
    fig, ax = F.subplots(figsize=(8.6, 6.2))
    small = pd.concat([rs["lnRR"]["data"][["yi_lnRR", "yi_lnVR"]] for rs in res.values()])
    ax.scatter(small["yi_lnRR"], small["yi_lnVR"], s=11, color=PALE, alpha=.6, lw=0, zorder=1)
    fits = {o: (rs["lnRR"]["fit"], rs["lnVR"]["fit"]) for o, rs in res.items()}
    lim = 1.06 * max(float(np.abs(small.to_numpy()).max()), *(abs(v) for a, b in fits.values() for v in (a.mu, b.mu)))
    ax.axhline(0, color=GREY, lw=.8, zorder=0)
    ax.axvline(0, color=GREY, lw=.8, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], color=GREY, ls="--", lw=.9, zorder=0)
    for i, (o, (a, b)) in enumerate(fits.items(), 1):
        c = BLUE if a.n_studies >= 5 else F.MONO["grey"]
        ax.plot([a.ci_lb, a.ci_ub], [b.mu, b.mu], color=c, lw=1, zorder=2, clip_on=True)
        ax.plot([a.mu, a.mu], [b.ci_lb, b.ci_ub], color=c, lw=1, zorder=2, clip_on=True)
        ax.plot(a.mu, b.mu, "o", ms=11, color=c, zorder=3 + i / 100)
        ax.text(a.mu, b.mu, str(i), ha="center", va="center_baseline", color="white", fontsize=7.5, fontweight="bold", zorder=4 + i / 100)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("lnRR (change in mean)", color=NAVY)
    ax.set_ylabel("lnVR (change in SD)", color=NAVY)
    _pretty(ax)
    key = "\n".join(f"{i}  {F.short_title(o)} (k = {a.n_studies})" for i, (o, (a, _b)) in enumerate(fits.items(), 1))
    ax.text(1.04, 1, "Pooled estimate, 95% CI", transform=ax.transAxes, va="top", fontsize=9, color=NAVY, fontweight="bold")
    ax.text(1.04, .95, key, transform=ax.transAxes, va="top", fontsize=8.5, color=NAVY, linespacing=1.45)
    ax.text(1.04, 0, "Blue: k ≥ 5 studies; grey: k = 3–4\nSmall dots: individual effect sizes\nDashed line: SD proportional to mean\n(lnCVR = 0)",
            transform=ax.transAxes, va="bottom", fontsize=8, color=GREY, linespacing=1.45)
    fig.tight_layout()
    return fig


def build_zip(res: dict, settings: dict | None = None, formats=("png", "pdf"), dpi: int = 600, progress=None) -> bytes:
    buf, settings = io.BytesIO(), settings or {}
    jobs = [("integrated_lnRR_lnVR_lnCVR", lambda: integrated_fig(res)), ("joint_mean_variability", lambda: joint_fig(res))]
    for o, rs in res.items():
        for m, r in rs.items():
            jobs.append((f"{m}/forest_{m}_{M._slug(o)}", lambda r=r, o=o: forest(r, settings.get(o))))
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (name, draw) in enumerate(jobs, 1):
            fig = draw()
            for f in formats:
                zf.writestr(f"{name}.{f}", F.save_figure(fig, f, dpi))
            if progress:
                progress(i / len(jobs), name)
        xb = io.BytesIO()
        with pd.ExcelWriter(xb, engine="openpyxl") as xw:
            table(res).to_excel(xw, sheet_name="Pooled", index=False)
            pd.concat([rs["lnRR"]["data"].assign(Outcome=o) for o, rs in res.items()]).drop(columns="ctrl_id").to_excel(
                xw, sheet_name="Effect sizes", index=False)
        zf.writestr("variability_numbers.xlsx", xb.getvalue())
    return buf.getvalue()
