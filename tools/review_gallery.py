#!/usr/bin/env python3
"""A page to look at one clip per motion name and mark the motions to exclude.

    review_gallery.py pick STEMS [--support CSV] > stems_gallery.txt
    review_gallery.py html VIDEO_DIR STEMS [--support CSV]

A stem list of BONES-SEED holds many takes of one motion (the key without its take number, actor and mirror mark),
and what carries the body is a property of the motion, so one clip per motion is enough to judge it.

``pick`` writes one stem per motion of STEMS: with --support (the table of support_check.py) the clip with the
largest fraction of its frames with the zero-moment point outside the feet, the take most likely to show a support;
else the first original clip. Render them with render_clip.py into VIDEO_DIR.

``html`` writes VIDEO_DIR/index.html for the clips rendered there: per motion its sheet of frames (a click opens the
video), the clips of the motion in STEMS and its support numbers (the median over its clips of that fraction and of
the longest run outside), sorted by the fraction. Two buttons per motion mark it
"exclude" or "floor"; the marks stay in the browser, and the page saves them as exclude_motions.txt and
floor_motions.txt, the lists select_stems.py reads from its rules directory. The page needs no network.
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from select_stems import motion

PAGE = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>T800 Pro 动作筛选</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#16181c;color:#dde}
header{position:sticky;top:0;background:#22262d;padding:8px 12px;display:flex;gap:10px;flex-wrap:wrap;
  align-items:center;z-index:2;border-bottom:1px solid #444}
header input,header select,header button{font-size:14px;padding:4px 8px}
#list{display:grid;grid-template-columns:repeat(var(--cols,2),minmax(0,1fr));gap:10px;padding:10px 12px}
.card{padding:8px;background:#22262d;border-radius:6px;border-left:6px solid #22262d}
.card.x{border-left-color:#e5484d}.card.f{border-left-color:#f5a524}
.card h3{margin:0 0 6px;font-size:15px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.card h3 span{font-weight:normal;color:#9ab;font-size:13px}
.card img{width:100%;max-width:1920px;display:block;cursor:pointer;background:#000;min-height:120px}
button.x.on{background:#e5484d;color:#fff}button.f.on{background:#f5a524;color:#000}
#more{margin:16px;padding:8px 20px;font-size:15px}
</style></head><body>
<header>
<b>T800 Pro 动作筛选</b>
<input id="q" placeholder="按名字搜索" size="22">
<select id="sort"><option value="frac">按超出帧比例</option><option value="run">按最长持续时间</option>
<option value="name">按名字</option>
<option value="n">按片段数</option></select>
<select id="cols"><option value="1">每行 1 个</option><option value="2" selected>每行 2 个</option>
<option value="3">每行 3 个</option></select>
<label><input type="checkbox" id="only"> 只看已标记</label>
<span id="count"></span>
<button id="sx">保存排除清单</button><button id="sf">保存地面清单</button>
</header>
<div id="list"></div><button id="more">显示更多</button>
<script>
const DATA = __DATA__;
const KEY = "roto_review_marks";
let marks = {};
try { marks = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { marks = {}; }
function keep() { try { localStorage.setItem(KEY, JSON.stringify(marks)); } catch (e) {} }
let shown = 0, rows = [];
const list = document.getElementById("list");
function card(d) {
  const el = document.createElement("div");
  el.className = "card " + (marks[d.m] || "");
  const file = encodeURIComponent(d.stem);
  const run = d.frac == null ? "" :
    `重心落在脚外：${(100 * d.frac).toFixed(0)}% 的帧，最长 ${d.run_med.toFixed(2)} 秒（各段中位数）`;
  el.innerHTML = `<h3>${d.m} <span>${d.n} 段　${run}　${d.stem}</span>
    <button class="x">排除</button><button class="f">地面集</button></h3>
    <img loading="lazy" src="${file}.jpg" title="点击播放视频">`;
  el.querySelector("img").onclick = () => window.open(file + ".mp4");
  for (const k of ["x", "f"]) {
    const b = el.querySelector("button." + k);
    if (marks[d.m] === k) b.classList.add("on");
    b.onclick = () => {
      if (marks[d.m] === k) delete marks[d.m]; else marks[d.m] = k;
      keep();
      el.className = "card " + (marks[d.m] || "");
      el.querySelectorAll("button").forEach(x => x.classList.toggle("on", x.className.split(" ")[0] === marks[d.m]));
      counts();
    };
  }
  return el;
}
function counts() {
  const v = Object.values(marks);
  const nx = v.filter(x => x === "x").length, nf = v.filter(x => x === "f").length;
  document.getElementById("count").textContent =
    `${rows.length} / ${DATA.length} 种动作　已标记：排除 ${nx}，地面 ${nf}`;
}
function more() {
  for (const d of rows.slice(shown, shown + 100)) list.appendChild(card(d));
  shown = Math.min(rows.length, shown + 100);
  document.getElementById("more").style.display = shown < rows.length ? "" : "none";
}
function refresh() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const only = document.getElementById("only").checked, sort = document.getElementById("sort").value;
  rows = DATA.filter(d => (!q || d.m.toLowerCase().includes(q)) && (!only || marks[d.m]));
  if (sort === "name") rows.sort((a, b) => a.m.localeCompare(b.m));
  else if (sort === "n") rows.sort((a, b) => b.n - a.n);
  else if (sort === "run") rows.sort((a, b) => (b.run_med ?? -1) - (a.run_med ?? -1) || a.m.localeCompare(b.m));
  else rows.sort((a, b) => (b.frac ?? -1) - (a.frac ?? -1) || a.m.localeCompare(b.m));
  list.innerHTML = ""; shown = 0; more(); counts();
}
function save(kind, name) {
  const text = Object.keys(marks).filter(m => marks[m] === kind).sort().join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type: "text/plain"}));
  a.download = name; a.click();
}
document.getElementById("more").onclick = more;
document.getElementById("q").oninput = refresh;
document.getElementById("sort").onchange = refresh;
document.getElementById("only").onchange = refresh;
document.getElementById("cols").onchange = e => list.style.setProperty("--cols", e.target.value);
document.getElementById("sx").onclick = () => save("x", "exclude_motions.txt");
document.getElementById("sf").onclick = () => save("f", "floor_motions.txt");
refresh();
</script></body></html>
"""


def read_stems(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def read_support(path: Path | None) -> dict[str, tuple[float, float]]:
    """{stem: (fraction of frames outside, longest run outside in s)} of the table of support_check.py."""
    if path is None:
        return {}
    with path.open(newline="") as f:
        return {r["stem"]: (float(r["frac_out"]), float(r["run_s"])) for r in csv.DictReader(f)}


def name_of(stem: str) -> str:
    return motion(stem.split("__", 1)[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pick = sub.add_parser("pick")
    pick.add_argument("stems", type=Path)
    pick.add_argument("--support", type=Path)
    html = sub.add_parser("html")
    html.add_argument("video_dir", type=Path)
    html.add_argument("stems", type=Path)
    html.add_argument("--support", type=Path)
    args = ap.parse_args()
    stems, sup = read_stems(args.stems), read_support(args.support)
    by = defaultdict(list)
    for s in stems:
        by[name_of(s)].append(s)
    if args.cmd == "pick":
        for _, clips in sorted(by.items()):
            originals = [s for s in clips if not s.endswith("_M")] or clips
            print(max(originals, key=lambda s: sup.get(s, (0.0, 0.0))) if sup else originals[0])
        return
    data = []
    for jpg in sorted(args.video_dir.glob("*.jpg")):
        m = name_of(jpg.stem)
        rows = [sup[s] for s in by.get(m, []) if s in sup]
        data.append({"m": m, "stem": jpg.stem, "n": len(by.get(m, [])),
                     "frac": st.median(r[0] for r in rows) if rows else None,
                     "run_med": st.median(r[1] for r in rows) if rows else None})
    page = args.video_dir / "index.html"
    page.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"{page}: {len(data)} motions of {len(by)} in the list")


if __name__ == "__main__":
    main()
