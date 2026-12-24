"""실제 공개 논문으로 표 읽기 정확도를 잰다(인터넷 필요): python tools/bench_pdf_tables.py dev|test [편수]

PMC 공개 논문은 같은 표가 PDF와 XML로 다 있다. XML 표를 정답으로 놓고 PDF에서 읽은 칸을 채점한다.
dev = 고칠 때 보는 논문, test = 확인용(결과를 보고 고쳤다면 OFFSET을 옮겨 새 논문으로 바꾼다).
"""
import io
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pdf_tables as T  # noqa: E402

QUERY = ('OPEN_ACCESS:y AND HAS_PDF:y AND (TITLE:rats OR TITLE:mice) AND (TITLE:supplementation OR TITLE:extract OR TITLE:diet) '
         'AND "mean ± SD" AND "Table 2" AND FIRST_PDATE:[2012-01-01 TO 2025-12-31]')
OFFSET = {"dev": 0, "test": 100}


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "SR-Studio table benchmark (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ids(n):
    out, cur = [], "*"
    while len(out) < n:
        d = json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": QUERY, "format": "json", "pageSize": 100, "cursorMark": cur, "sort": "P_PDATE_D desc"})))
        rows = d["resultList"]["result"]
        out += [r["pmcid"] for r in rows if r.get("pmcid")]
        if not rows or d.get("nextCursorMark") in (None, cur):
            break
        cur = d["nextCursorMark"]
    return out


def paper(pmc):
    """(xml, pdf) 또는 오류 문자열."""
    err = []
    try:
        xml = get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML")
    except Exception as e:
        return f"xml {e}"
    if b"<table-wrap" not in xml:
        return "표 없음"
    try:
        rec = get(f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmc}").decode()
        m = re.search(r'format="pdf"[^>]*href="([^"]+)"', rec) or re.search(r'format="tgz"[^>]*href="([^"]+)"', rec)
        if m:
            blob = get(m.group(1).replace("ftp://", "https://"), 120)
            if blob[:4] == b"%PDF":
                return xml, blob
            with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
                pdfs = [x for x in tf.getmembers() if x.name.lower().endswith(".pdf")]
                if pdfs:
                    return xml, tf.extractfile(max(pdfs, key=lambda x: x.size)).read()
        err.append("oa: pdf 없음")
    except Exception as e:
        err.append(f"oa {e}")
    for url in (f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.pdf", f"https://europepmc.org/articles/{pmc}?pdf=render"):
        try:
            blob = get(url)
            if blob[:4] == b"%PDF":
                return xml, blob
            err.append("pdf 아님")
        except Exception as e:
            err.append(str(e))
    return " / ".join(err)


def text(e):
    """위첨자·아래첨자의 각주 표시는 빼고."""
    out = [e.text or ""]
    for c in e:
        if c.tag not in ("sup", "xref", "fn"):
            out.append(text(c))
        out.append(c.tail or "")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def truth(xml):
    """[(행 이름, 열 이름, 평균, 오차)]"""
    out = []
    for tab in ET.fromstring(xml).iter("table"):
        grid, heads = [], 0
        for part in ("thead", "tbody"):
            for sec in tab.iter(part):
                for tr in sec.iter("tr"):
                    r = len(grid)
                    grid.append({})
                    heads += part == "thead"
                    c = 0
                    for td in tr:
                        if td.tag not in ("td", "th"):
                            continue
                        while c in grid[r]:
                            c += 1
                        cs, rs = int(td.get("colspan") or 1), int(td.get("rowspan") or 1)
                        for i in range(rs):
                            while len(grid) <= r + i:
                                grid.append({})
                            for j in range(cs):
                                grid[r + i][c + j] = text(td)
                        c += cs
        for r in grid[heads:]:
            for c, v in r.items():
                for m in T.VALUE.finditer(v):
                    head = " ".join(dict.fromkeys(grid[h].get(c, "") for h in range(heads)))
                    out.append((r.get(0, ""), head, *(norm(m.group(i)) for i in (1, 2))))
    return out


def norm(s):
    return f"{T.to_float(s):g}"


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def like(a, b):
    a, b = toks(a), toks(b)
    return not b or not a and not b or len(a & b) / max(len(b), 1) >= 0.6


def main(which, n):
    pool = ids(OFFSET[which] + n + 60)[OFFSET[which]:]
    tot = dict(논문=0, 정답칸=0, 읽은칸=0, 숫자맞음=0, 행열까지맞음=0, 놓침=0)
    skipped, clean = {}, 0
    for pmc in pool:
        if tot["논문"] >= n:
            break
        p = paper(pmc)
        if isinstance(p, str):
            skipped[p[:60]] = skipped.get(p[:60], 0) + 1
            continue
        want = truth(p[0])
        if len(want) < 4:
            skipped["± 표 없음"] = skipped.get("± 표 없음", 0) + 1
            continue
        t0 = time.time()
        try:
            tabs, warns = T.find_tables(p[1])
        except Exception as e:
            print(f"!! {pmc} {type(e).__name__}: {e}")
            tabs, warns = [], ["오류"]
        got = [(t, r, i, c) for t in tabs for r in t.rows for i, c in r.cells.items()]
        nums = {}
        for lab, head, m, d in want:
            nums.setdefault((m, d), []).append((lab, head))
        good = full = 0
        bad = []
        for t, r, i, c in got:
            k = (norm(c.mean_text), norm(c.disp_text))
            hs = r.headers or t.headers
            if k not in nums:
                bad.append(("숫자", c.raw, r.label, hs[i]))
                continue
            good += 1
            if any(like(f"{r.section} {r.label} {' '.join(r.texts.values())}", lab) and like(hs[i], head) for lab, head in nums[k]):
                full += 1
            else:
                bad.append(("행/열", c.raw, f"{r.section} › {r.label}", hs[i], "정답", nums[k][0]))
        seen = {(norm(c.mean_text), norm(c.disp_text)) for *_, c in got}
        miss = sum(len(v) for k, v in nums.items() if k not in seen)
        tot["논문"] += 1
        clean += not bad
        for k, v in zip(("정답칸", "읽은칸", "숫자맞음", "행열까지맞음", "놓침"), (len(want), len(got), good, full, miss)):
            tot[k] += v
        flags = sum(bool(t.flags) for t in tabs)
        print(f"{pmc} 정답 {len(want)} 읽음 {len(got)} 숫자 {good} 행열 {full} 놓침 {miss} 표시된표 {flags}/{len(tabs)} {time.time() - t0:.0f}s {warns[:1]}")
        for b in bad[:4]:
            print("     ", b)
        if not got:
            print("      표 없음:", [(t.page, t.name, t.flags) for t in tabs][:4])
    print("건너뜀", skipped)
    g = max(tot["읽은칸"], 1)
    print(f"::notice::{which}: {tot} | 숫자 정확도 {tot['숫자맞음'] / g:.2%} · 행/열까지 {tot['행열까지맞음'] / g:.2%} · "
          f"찾은 비율 {1 - tot['놓침'] / max(tot['정답칸'], 1):.1%} · 틀린 칸 없는 논문 {clean}/{tot['논문']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev", int(sys.argv[2]) if len(sys.argv) > 2 else 40)
