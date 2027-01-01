"""그래프 자동 읽기(figure_auto) 정확도: 값을 아는 막대그래프를 여러 모양으로 그려 되읽는다.

python tools/bench_figure_auto.py [--n 300] [--seed 1] [--show]
세는 것: 막대 개수가 맞은 그림, 평균 오차(축 범위 대비), 오차 막대 길이 오차, '확실'이라고 했는데 틀린 것.
실제 논문 그림이 아니라 지어낸 그림이다. 실제 그림에서는 더 나쁠 수 있다.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

import figure_auto as FA  # noqa: E402

FACES = {"white": ["white"], "black": ["black"], "gray": ["#444444", "#999999", "#dddddd"], "color": ["#4C72B0", "#DD8452", "#55A868", "#C44E52"],
         "mixed": ["white", "#bbbbbb", "black"]}


def draw(rng) -> tuple[bytes, dict]:
    k = int(rng.integers(2, 7))
    top = float(rng.choice([.01, .06, .2, .6, 1.5, 2.5, 6, 15, 25, 80, 300, 1200]))
    means = rng.uniform(0.2, 0.75, k) * top
    errs = np.maximum(rng.uniform(0.03, 0.18, k) * means, 0.006 * top)
    look = str(rng.choice(list(FACES)))
    spec = {"look": look, "both": bool(rng.random() < .35), "hatch": bool(rng.random() < .15), "stars": bool(rng.random() < .4),
            "dots": bool(rng.random() < .2), "bracket": bool(rng.random() < .25), "box": bool(rng.random() < .25), "touch": bool(rng.random() < .25),
            "grid": bool(rng.random() < .1), "dpi": int(rng.choice([75, 110, 150, 220, 300])),
            "font": str(rng.choice(["DejaVu Sans", "Liberation Sans", "Liberation Serif"])), "bold": bool(rng.random() < .5),
            "axis": str(rng.choice(["black", "black", "black", "#868686", "#bfbfbf"])), "offset": bool(rng.random() < .15), "jpg": bool(rng.random() < .35),
            "lw": float(rng.choice([0.8, 1.2, 1.8])), "cap": float(rng.choice([2.5, 4, 6]))}
    fig, ax = plt.subplots(figsize=(rng.uniform(2.6, 4.2), rng.uniform(2.4, 3.2)))
    w = 1.0 if spec["touch"] else rng.uniform(.45, .8)
    col = [FACES[look][i % len(FACES[look])] for i in range(k)]
    edge = "black" if look in ("white", "mixed", "gray") or rng.random() < .5 else "none"
    lower = errs if spec["both"] else np.zeros(k)
    bars = ax.bar(range(k), means, w, color=col, edgecolor=edge, linewidth=spec["lw"], yerr=[lower, errs], capsize=spec["cap"],
                  error_kw={"elinewidth": spec["lw"], "capthick": spec["lw"]}, zorder=2)
    if spec["hatch"]:
        bars[-1].set_hatch("///")
    if spec["dots"]:
        for i in range(k):
            ax.plot(i + rng.uniform(-.2, .2, 6) * w, means[i] + rng.normal(0, 1, 6) * errs[i], "o", ms=2.5, color="black", zorder=3)
    if spec["stars"]:
        for i in range(k):
            if rng.random() < .5:
                ax.text(i, means[i] + errs[i] + .015 * top, str(rng.choice(["*", "**", "#", "a", "b"])), ha="center", fontsize=9)
    if spec["bracket"]:
        y = (means + errs).max() + .1 * top
        ax.plot([0, 0, 1, 1], [y - .02 * top, y, y, y - .02 * top], color="black", lw=1)
        ax.text(.5, y, "*", ha="center")
    ax.set_ylim(0, top)
    ax.set_xticks(range(k), [f"G{i}" for i in range(k)], fontsize=8)
    ax.set_ylabel("Value (unit)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    if spec["grid"]:
        ax.grid(axis="y", color="#dddddd", lw=.6, zorder=0)
        ax.set_axisbelow(True)
    if not spec["box"]:
        ax.spines[["top", "right"]].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color(spec["axis"])
    ax.tick_params(color=spec["axis"])
    if spec["offset"] and not spec["box"]:
        ax.spines["left"].set_position(("outward", 4))
    for t in ax.get_yticklabels():
        t.set(fontfamily=spec["font"], fontweight="bold" if spec["bold"] else "normal")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=spec["dpi"])
    plt.close(fig)
    data = buf.getvalue()
    if spec["jpg"]:
        b2 = io.BytesIO()
        Image.open(io.BytesIO(data)).convert("RGB").save(b2, "JPEG", quality=80)
        data = b2.getvalue()
    return data, {**spec, "means": means, "errs": errs, "top": top}


def score(n: int, seed: int, keep: Path | None = None) -> dict:
    rng = np.random.default_rng(seed)
    r = dict(figs=0, count_ok=0, no_axis=0, bars=0, mean_bad=0, mean_bad_sure=0, err_none=0, err_bad=0, sure=0, sure_bad=0, rel=[])
    why: dict = {}
    for i in range(n):
        data, s = draw(rng)
        r["figs"] += 1
        res = FA.analyze(data)
        fail = []
        if not res.ok:
            r["no_axis"] += 1
            fail.append("axis/none")
        elif len(res.items) != len(s["means"]):
            fail.append(f"count {len(res.items)}/{len(s['means'])}")
        else:
            r["count_ok"] += 1
            for it, m, e in zip(res.items, s["means"], s["errs"]):
                r["bars"] += 1
                bad = abs(it.mean - m) > .01 * s["top"]
                r["mean_bad"] += bad
                r["mean_bad_sure"] += bad and it.sure
                if bad:
                    fail.append("mean")
                if it.error is None:
                    r["err_none"] += 1
                    fail.append("err none")
                    continue
                wrong = abs(it.error - e) > max(.01 * s["top"], .1 * e)
                r["err_bad"] += wrong
                r["rel"].append(abs(it.error - e) / e)
                if it.sure:
                    r["sure"] += 1
                    r["sure_bad"] += wrong or bad
                if wrong:
                    fail.append("err SURE" if it.sure else "err")
        for f in set(fail):
            why.setdefault(f, []).append((i, {k: v for k, v in s.items() if k not in ("means", "errs", "top") and v not in (False,)}))
        if keep and fail:
            keep.mkdir(exist_ok=True)
            (keep / f"{i:03d}_{'_'.join(sorted(set(fail))).replace('/', '-').replace(' ', '')}.png").write_bytes(res.overlay or data)
    r["rel"] = float(np.median(r["rel"])) if r["rel"] else None
    return {**r, "why": why}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=300)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--keep")
    a.add_argument("--show", action="store_true")
    o = a.parse_args()
    out = score(o.n, o.seed, Path(o.keep) if o.keep else None)
    why = out.pop("why")
    print(out)
    for k, v in sorted(why.items()):
        print(f"{k}: {len(v)}")
        if o.show:
            for x in v[:6]:
                print("   ", x)
