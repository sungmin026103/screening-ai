"""실제 공개 논문 PDF의 막대그래프를 읽어 본다(인터넷 필요): python tools/bench_figure_pdf.py dev|test 편수 나온폴더

논문은 그래프의 정답 숫자를 주지 않는다. 읽은 선을 원본 위에 그린 그림을 모아 사람이 맞는지 본다.
"""
import base64
import collections
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageDraw  # noqa: E402

import bench_pdf_tables as B  # noqa: E402
import figure_auto as FA  # noqa: E402
import figure_pdf as FP  # noqa: E402

COLS, ROWS, CW, CH = 5, 4, 380, 330


def sheets(tiles, name_: str, out: Path) -> None:
    for s in range(0, len(tiles), COLS * ROWS):
        sheet = Image.new("RGB", (COLS * CW, ROWS * CH), "white")
        d = ImageDraw.Draw(sheet)
        for i, (name, png) in enumerate(tiles[s:s + COLS * ROWS]):
            im = Image.open(io.BytesIO(png)).convert("RGB")
            im.thumbnail((CW - 8, CH - 20))
            x, y = i % COLS * CW, i // COLS * CH
            sheet.paste(im, (x, y + 14))
            d.text((x, y), name, fill="red")
        path = out / f"{name_}_{s // (COLS * ROWS)}.jpg"
        sheet.save(path, quality=60)
        print(f"@@{path.name} " + base64.b64encode(path.read_bytes()).decode())      # 로그만 볼 수 있는 곳에서도 꺼내 보게


def main(which: str, n: int, out: Path) -> None:
    out.mkdir(exist_ok=True)
    listing = B.CACHE / f"ids_{which}.json"
    pool = json.loads(listing.read_text()) if listing.exists() else B.ids(B.OFFSET[which] + 3 * n)[B.OFFSET[which]:]
    with ThreadPoolExecutor(6) as ex:
        got = [(p, r[1]) for p, r in zip(pool, ex.map(B.paper, pool)) if isinstance(r, tuple)][:n]
    c, tiles, clipped = collections.Counter(), [], []
    for pmc, pdf in got:
        c["논문"] += 1
        try:
            figs = FP.find_figures(pdf)
        except Exception as e:  # noqa: BLE001
            print(pmc, type(e).__name__, e)
            continue
        c["그림"] += len(figs)
        for f in figs:
            whole = FP.image(pdf, f)
            boxes, cut, before = FA.find_panels(whole), False, c["bar·축 됨"]
            for k, png in enumerate(FA.crop_bytes(whole, b) for b in boxes):
                c["그래프 칸"] += 1
                try:
                    r = FA.analyze(png)
                except Exception as e:  # noqa: BLE001
                    c["오류"] += 1
                    print("!!", pmc, f.name, k + 1, type(e).__name__, e)
                    continue
                cut |= any("잘렸을" in m for m in r.messages)
                c["위가 잘린 칸"] += any("잘렸을" in m for m in r.messages)
                kind = "없음" if not r.items else r.items[0].kind
                c[f"{kind}·축 {'됨' if r.ok else '안 됨'}"] += 1
                if kind == "bar" and r.ok and len(r.items) >= 2:
                    c["막대"] += len(r.items)
                    c["막대 확실"] += sum(i.sure for i in r.items)
                    tiles.append((f"{pmc} F{f.name}.{k + 1} sure {sum(i.sure for i in r.items)}/{len(r.items)}", r.overlay))
            print(pmc, f"F{f.name}", "칸", len(boxes), "읽은 막대그래프", c["bar·축 됨"] - before)
            if cut:
                clipped.append((f"{pmc} F{f.name} p{f.page} {[round(v) for v in f.bbox]}", FA.panels_overlay(whole, boxes)))
    print(dict(c))
    sheets(clipped[:COLS * ROWS], f"{which}_cut", out)
    step = max(1, len(tiles) // (2 * COLS * ROWS))                  # 전체에서 고르게 두 장
    tiles = tiles[::step][:2 * COLS * ROWS]
    sheets(tiles, which, out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
