# -*- coding: utf-8 -*-
"""把网页同步版 docx 转成带导航的单文件 HTML。"""
import re
from pathlib import Path
from html import escape

import mammoth
from bs4 import BeautifulSoup, NavigableString

ROOT = Path("/Users/yangmuxuan/项目/数据分析/13_数据分析比赛/01_项目汇报")
DOCX = ROOT / "项目汇报_面谈修订版_20261206_网页同步版.docx"
OUT = ROOT / "项目汇报_面谈修订版_20261206.html"

with open(DOCX, "rb") as f:
    result = mammoth.convert_to_html(f)
html = result.value
soup = BeautifulSoup(html, "html.parser")

# ---------- 清理旧目录 ----------
toc_p = None
for p in soup.find_all("p"):
    if p.get_text(strip=True) == "目录":
        toc_p = p
        break
if toc_p is not None:
    node = toc_p
    while True:
        nxt = node.find_next_sibling()
        if nxt is None:
            break
        text = nxt.get_text(" ", strip=True)
        if re.match(r"^0[1-9]\s+", text):
            break
        nxt.extract()
    toc_p.extract()

# ---------- 提取封面 ----------
cover = []
for p in list(soup.find_all(["p", "h1", "h2", "h3"])):
    text = p.get_text(" ", strip=True)
    if text == "摘要":
        break
    if p.name == "p":
        if text:
            cover.append(text)
        p.extract()
cover = (cover + ["", "", "", ""])[:4]
title = cover[0] or "高速公路拥堵预测与警力调度"
subtitle = cover[1] or "项目报告"
data_range = cover[2] or "数据范围：高速公路断面数据（2018-11 ~ 2020-05）"
report_date = cover[3] or "报告日期：2026 年 12 月 6 日"

# ---------- 表格单元格去掉多余 p ----------
for cell in soup.find_all(["td", "th"]):
    for p in cell.find_all("p"):
        p.unwrap()

used_ids = set()
chapter_no = 0


def unique_id(base):
    base = re.sub(r"[^a-zA-Z0-9\-]", "", base) or "sec"
    if base not in used_ids:
        used_ids.add(base)
        return base
    i = 2
    while f"{base}-{i}" in used_ids:
        i += 1
    used_ids.add(f"{base}-{i}")
    return f"{base}-{i}"


def heading_info(text, tag=None):
    global chapter_no
    text = text.strip()
    if text == "摘要":
        return dict(level=2, id="abstract", num="", title="摘要", kicker="OVERVIEW")
    m = re.match(r"^(0[1-9])\s+(.{2,40})$", text)
    if m:
        num, title_ = m.groups()
        chapter_no = int(num)
        return dict(level=2, id=unique_id(f"sec-{int(num)}"), num=num, title=title_, kicker=f"CHAPTER {num}")
    if tag == 1:
        # Word 的章标题用自动编号，mammoth 转出来不带“01”前缀，这里按顺序补号
        chapter_no += 1
        num = f"{chapter_no:02d}"
        return dict(level=2, id=unique_id(f"sec-{chapter_no}"), num=num, title=text, kicker=f"CHAPTER {num}")
    m = re.match(r"^([1-9]\d?)\.(\d{1,2})\.(\d{1,2})\s+(.{1,80})$", text)
    if m:
        a, b, c, title_ = m.groups()
        num = f"{a}.{b}.{c}"
        return dict(level=4, id=unique_id(f"sec-{a}-{b}-{c}"), num=num, title=title_, kicker="")
    m = re.match(r"^([1-9]\d?)\.(\d{1,2})\s+(.{1,80})$", text)
    if m:
        a, b, title_ = m.groups()
        num = f"{a}.{b}"
        return dict(level=3, id=unique_id(f"sec-{a}-{b}"), num=num, title=title_, kicker="")
    m = re.match(r"^([A-H])\.\s+(.{1,80})$", text)
    if m:
        letter, title_ = m.groups()
        return dict(level=3, id=unique_id(f"sec-appendix-{letter.lower()}"), num=f"{letter}.", title=title_, kicker="APPENDIX")
    return None


def cap_html(text):
    m = re.match(r"^(图|表)\s*([0-9A-Za-z]+)\s*(.*)$", text)
    if m:
        kind, num, rest = m.groups()
        return f'<span class="cap-label">{kind} {num}</span> {rest}'
    return text


def cap_label(text):
    m = re.match(r"^(图|表)\s*([0-9A-Za-z]+)", text)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return text[:12]


def cap_rest(text):
    m = re.match(r"^(图|表)\s*[0-9A-Za-z]+\s*(.*)$", text)
    return m.group(2) if m else text


def para_html(el, text):
    classes = []
    if text.startswith("实验结论："):
        classes.append("callout key")
    elif text.startswith(("注意：", "边界：", "口径说明：")):
        classes.append("callout note")
    elif text.startswith("一句话"):
        classes.append("callout summary")
    elif text.startswith("最终交付包括"):
        classes.append("callout summary")
    cls = f' class="{" ".join(classes)}"' if classes else ""
    return f"<p{cls}>{el.decode_contents()}</p>"


toc = []
assets = []
out = []
current_chapter = None
current_heading = None
pending_table_caption = None
guide_inserted = False


def emit_heading(h):
    global current_chapter, guide_inserted
    if h["level"] == 2:
        if current_chapter:
            out.append("</section>")
        if h["id"] == "sec-1" and not guide_inserted:
            out.append(
                '<div class="reading-guide">'
                '<div class="guide-head"><h3>先看这四件事</h3><p>如果只读 10 分钟，按这四个问题跳读。</p></div>'
                '<div class="guide-grid">'
                '<a class="guide-card" href="#sec-3-6-2"><span>01</span><b>0.99 为什么不是预测？</b><small>困难子组与持续性基线</small></a>'
                '<a class="guide-card" href="#sec-3-3"><span>02</span><b>0.826 怎么到 0.93？</b><small>三条建议与补信息实验</small></a>'
                '<a class="guide-card" href="#sec-3-5-3"><span>03</span><b>模型怎么选？</b><small>长 horizon、跨城市与 RF/HGB 对比</small></a>'
                '<a class="guide-card" href="#sec-3-6"><span>04</span><b>概率怎么变成派警？</b><small>预测页与调度台</small></a>'
                "</div></div>"
            )
            guide_inserted = True
        current_chapter = h["id"]
        cls = "chapter abstract" if h["id"] == "abstract" else "chapter"
        num_attr = f' data-num="{h["num"]}"' if h["num"] else ""
        out.append(f'<section class="{cls}" id="{h["id"]}-section"{num_attr}>')
        out.append(f'<div class="chapter-kicker">{h["kicker"]}</div>')
        out.append(f'<h2 id="{h["id"]}">{h["title"]}</h2>')
    elif h["level"] == 3:
        out.append(f'<h3 id="{h["id"]}"><span class="h3-num">{h["num"]}</span> {h["title"]}</h3>')
    else:
        out.append(f'<h4 id="{h["id"]}"><span class="h4-num">{h["num"]}</span> {h["title"]}</h4>')
    toc.append(h)

elements = list(soup.contents)
i = 0
while i < len(elements):
    el = elements[i]
    if isinstance(el, NavigableString):
        if el.strip():
            out.append(str(el))
        i += 1
        continue

    if el.name == "p":
        text = el.get_text(" ", strip=True)
        imgs = el.find_all("img")
        if imgs:
            caption = ""
            if i + 1 < len(elements) and getattr(elements[i + 1], "name", None) == "p":
                nxt_text = elements[i + 1].get_text(" ", strip=True)
                if nxt_text.startswith("图 "):
                    caption = nxt_text
                    i += 1
            label = cap_label(caption) if caption else "图"
            fig_id = unique_id("fig-" + re.sub(r"[^0-9A-Za-z]", "", label).lower())
            img = imgs[0]
            img["decoding"] = "async"
            img["alt"] = caption or "报告图表"
            out.append(
                f'<figure class="figure" id="{fig_id}">'
                f'<div class="figure-img">{img}<span class="zoom-hint">点击放大</span></div>'
                f'<figcaption>{cap_html(caption) if caption else ""}</figcaption>'
                f"</figure>"
            )
            assets.append(dict(kind="fig", id=fig_id, label=label, text=cap_rest(caption)))
            i += 1
            continue

        if re.match(r"^表\s*[0-9]", text):
            pending_table_caption = text
            i += 1
            continue

        h = heading_info(text)
        if h:
            emit_heading(h)
            i += 1
            continue

        out.append(para_html(el, text))
        i += 1
        continue

    if el.name in ("h1", "h2", "h3", "h4"):
        text = el.get_text(" ", strip=True)
        h = heading_info(text, int(el.name[1]))
        if h:
            emit_heading(h)
            i += 1
            continue
        out.append(para_html(el, text))
        i += 1
        continue

    if el.name == "table":
        box_lines = [ln.rstrip() for ln in el.get_text("\n", strip=False).split("\n")]
        box_lines = [ln for ln in box_lines if ln.strip()]
        if box_lines and box_lines[0].strip().startswith(("伪代码", "流程图")):
            pending_table_caption = None
            head = box_lines[0].strip()
            tag = "伪代码" if head.startswith("伪代码") else "流程图"
            rest = head[len(tag):].lstrip(" ·")
            body = "\n".join(box_lines[1:])
            out.append(
                f'<div class="code-box"><div class="code-head"><span class="code-tag">{tag}</span> {escape(rest)}</div>'
                f'<pre>{escape(body)}</pre></div>'
            )
            i += 1
            continue
        caption = pending_table_caption or "数据表"
        pending_table_caption = None
        label = cap_label(caption)
        tbl_id = unique_id("tbl-" + re.sub(r"[^0-9A-Za-z]", "", label).lower())
        out.append(
            f'<div class="table-card" id="{tbl_id}">'
            f'<div class="table-caption">{cap_html(caption)}</div>'
            f'<div class="table-wrap" tabindex="0">{el}</div>'
            f"</div>"
        )
        assets.append(dict(kind="tbl", id=tbl_id, label=label, text=cap_rest(caption)))
        i += 1
        continue

    if el.name in ("ul", "ol"):
        cls = el.get("class", [])
        if "nice-list" not in cls:
            cls.append("nice-list")
        if current_chapter == "abstract":
            cls.append("key-points")
        el["class"] = cls
        out.append(str(el))
        i += 1
        continue

    out.append(str(el))
    i += 1

if current_chapter:
    out.append("</section>")

content_html = "\n".join(out)

# ---------- TOC ----------
toc_html = ['<ul class="toc-list">']
for h in toc:
    level = h["level"]
    cls = f"toc-item level-{level}"
    if level == 2:
        cls += " chapter-item"
    num = h["num"] or ""
    toc_html.append(
        f'<li class="{cls}"><a href="#{h["id"]}" data-target="{h["id"]}" data-label="{num} {h["title"]}">'
        f'<span class="toc-num">{num}</span><span class="toc-text">{h["title"]}</span></a></li>'
    )
toc_html.append("</ul>")
toc_html = "".join(toc_html)

fig_count = sum(1 for a in assets if a["kind"] == "fig")
tbl_count = sum(1 for a in assets if a["kind"] == "tbl")
asset_html = [f'<details class="asset-index"><summary>图表索引 <span>{fig_count} 图 · {tbl_count} 表</span></summary><div class="asset-list">']
for a in assets:
    asset_html.append(
        f'<a href="#{a["id"]}" data-label="{a["label"]} {a["text"][:60]}"><b>{a["label"]}</b> {a["text"][:60]}</a>'
    )
asset_html.append("</div></details>")
asset_html = "".join(asset_html)

# ---------- 阅读时间 ----------
plain = soup.get_text(" ", strip=True)
read_minutes = min(60, max(10, round(len(plain) / 600)))

CSS = r"""
:root{
  --ink:#1f2937; --muted:#64748b; --line:#e5e7eb; --bg:#f6f8fb; --card:#ffffff;
  --brand:#2F5D8A; --brand-2:#24496f; --teal:#2E8B6E; --accent:#E08A2E; --red:#B03A2E;
  --shadow:0 10px 30px rgba(15,23,42,.06); --radius:18px;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0; background:var(--bg); color:var(--ink);
  font-family:"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",system-ui,sans-serif;
  font-size:16px; line-height:1.8; -webkit-font-smoothing:antialiased;
}
a{color:var(--brand); text-decoration:none}
a:hover{text-decoration:underline}
::selection{background:#cfe8dd; color:#0f172a}
#progress{position:fixed; top:0; left:0; right:0; height:3px; z-index:60; background:transparent}
#progressBar{height:100%; width:0; background:linear-gradient(90deg,var(--brand),var(--teal),var(--accent)); transition:width .08s linear}
.topbar{
  position:fixed; top:0; left:290px; right:0; height:56px; z-index:45;
  display:flex; align-items:center; justify-content:space-between; gap:16px;
  padding:0 28px; background:rgba(246,248,251,.92); backdrop-filter:blur(14px);
  border-bottom:1px solid var(--line);
}
.topbar-brand{font-size:13px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
.topbar-actions{display:flex; gap:8px; align-items:center; flex-shrink:0}
.icon-btn{
  border:1px solid #dbe2ea; background:#fff; color:#334155; border-radius:999px;
  padding:7px 14px; font-size:12px; cursor:pointer; transition:.18s;
}
.icon-btn:hover{border-color:var(--brand); color:var(--brand); transform:translateY(-1px)}
.menu-btn{display:none}
.layout{min-height:100vh}
.sidebar{
  position:fixed; top:0; left:0; bottom:0; width:290px; z-index:50;
  padding:24px 18px 28px; overflow-y:auto; scroll-behavior:smooth;
  background:linear-gradient(180deg,#0d1829 0%,#111f33 100%); color:#cbd5e1;
  scrollbar-width:thin; scrollbar-color:#2b3d59 transparent;
}
.sidebar::-webkit-scrollbar{width:6px}
.sidebar::-webkit-scrollbar-thumb{background:#2b3d59; border-radius:8px}
.sidebar-backdrop{position:fixed; inset:0; z-index:45; display:none; background:rgba(4,10,20,.48); backdrop-filter:blur(2px)}
.sidebar-backdrop.show{display:block}
.side-brand{font-size:16px; line-height:1.5; font-weight:800; color:#fff; margin-bottom:18px}
.side-brand span{display:block; margin-top:6px; font-size:11.5px; font-weight:400; color:#8fa3bd; letter-spacing:.04em}
.side-close{display:none; position:absolute; top:14px; right:14px; width:32px; height:32px; border-radius:50%; border:1px solid #33475f; background:#16243a; color:#dbe7f5; font-size:18px; line-height:1; cursor:pointer; align-items:center; justify-content:center}
.search-box{position:relative; margin-bottom:10px}
.search-box input{
  width:100%; padding:10px 12px; border-radius:10px; border:1px solid #26364f;
  background:#16243a; color:#fff; font-size:13px; outline:none;
}
.search-box input::placeholder{color:#7186a0}
.search-box input:focus{border-color:#4f7fb5; box-shadow:0 0 0 3px rgba(79,127,181,.18)}
.search-results{
  position:absolute; left:0; right:0; top:44px; z-index:20; display:none;
  max-height:320px; overflow:auto; background:#16243a; border:1px solid #2b3d59;
  border-radius:10px; box-shadow:0 18px 40px rgba(0,0,0,.35); padding:6px;
}
.search-results a{display:block; padding:8px 10px; border-radius:7px; color:#cbd5e1; font-size:12.5px; line-height:1.4}
.search-results a:hover{background:#1f3a5f; color:#fff; text-decoration:none}
.search-results .empty{color:#7186a0; font-size:12px; padding:8px 10px}
.toc-list{list-style:none; margin:14px 0 0; padding:0}
.toc-item{margin:2px 0}
.toc-item a{
  display:flex; gap:8px; align-items:baseline; padding:7px 10px; border-radius:8px;
  color:#aebdd1; text-decoration:none; font-size:13px; line-height:1.45;
  border-left:2px solid transparent; transition:.15s;
}
.toc-item.level-3 a{padding-left:26px; font-size:12.5px}
.toc-item.level-4 a{padding-left:40px; font-size:12px; color:#93a7bf}
.toc-item a:hover{background:#1b2b45; color:#fff; text-decoration:none}
.toc-item a.active{background:#1f3a5f; color:#fff; border-left-color:#62d2a2}
.toc-num{min-width:30px; color:#6f86a3; font-variant-numeric:tabular-nums; font-size:11.5px}
.toc-item a.active .toc-num{color:#8fe3c0}
.toc-text{flex:1}
.asset-index{margin-top:18px; padding-top:14px; border-top:1px solid #26364f}
.asset-index summary{cursor:pointer; color:#cbd5e1; font-size:13px; font-weight:700; outline:none}
.asset-index summary span{color:#7186a0; font-weight:400; font-size:11px; margin-left:6px}
.asset-list{max-height:280px; overflow:auto; margin-top:8px}
.asset-list a{display:block; padding:6px 8px; border-radius:6px; color:#9fb2c8; font-size:11.8px; line-height:1.5}
.asset-list a:hover{background:#1b2b45; color:#fff; text-decoration:none}
.asset-list b{color:#cfe0f2; font-weight:600}
.side-foot{margin-top:20px; padding-top:14px; border-top:1px solid #26364f; color:#6f86a3; font-size:11px; line-height:1.7}
main{margin-left:290px; padding:84px 28px 60px}
.content{max-width:1040px; margin:0 auto}
.hero{
  position:relative; overflow:hidden; border-radius:26px; padding:56px 52px 48px;
  background:linear-gradient(135deg,#16283f 0%,#24496f 48%,#2E8B6E 100%);
  color:#fff; box-shadow:0 24px 60px rgba(22,40,63,.28); margin-bottom:30px;
}
.hero::after{
  content:""; position:absolute; right:-120px; top:-120px; width:420px; height:420px; border-radius:50%;
  background:radial-gradient(circle,rgba(255,255,255,.16),rgba(255,255,255,0) 65%);
}
.hero::before{
  content:""; position:absolute; left:-80px; bottom:-160px; width:380px; height:380px; border-radius:50%;
  background:radial-gradient(circle,rgba(143,211,184,.18),rgba(143,211,184,0) 65%);
}
.hero-kicker{font-size:12px; letter-spacing:.16em; text-transform:uppercase; color:#9fd8c2; font-weight:700; margin-bottom:14px}
.hero h1{position:relative; margin:0; font-size:46px; line-height:1.18; letter-spacing:-1.2px; font-weight:800}
.hero h1 span{color:#bfe3d4}
.hero-sub{position:relative; margin:18px 0 0; font-size:18px; line-height:1.7; color:rgba(255,255,255,.86); max-width:760px}
.hero-meta{position:relative; display:flex; flex-wrap:wrap; gap:18px; margin-top:18px; font-size:12.5px; color:rgba(255,255,255,.66)}
.hero-stats{position:relative; display:grid; grid-template-columns:repeat(6,1fr); gap:12px; margin-top:30px}
.stat{background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.16); border-radius:14px; padding:13px 14px; backdrop-filter:blur(6px)}
.stat b{display:block; font-size:22px; line-height:1.2; color:#fff; font-variant-numeric:tabular-nums}
.stat span{display:block; margin-top:4px; font-size:11px; color:rgba(255,255,255,.62)}
.hero-actions{position:relative; display:flex; flex-wrap:wrap; gap:12px; margin-top:28px}
.btn{display:inline-flex; align-items:center; justify-content:center; gap:8px; padding:12px 20px; border-radius:999px; border:0; cursor:pointer; font-size:13.5px; font-weight:700; text-decoration:none; transition:.18s}
.btn.primary{background:#fff; color:#16283f}
.btn.primary:hover{transform:translateY(-1px); box-shadow:0 10px 24px rgba(0,0,0,.18); text-decoration:none}
.btn.ghost{background:rgba(255,255,255,.08); color:#fff; border:1px solid rgba(255,255,255,.34)}
.btn.ghost:hover{background:rgba(255,255,255,.15); text-decoration:none}
.conclusions{position:relative; display:grid; grid-template-columns:repeat(2,1fr); gap:14px; margin-top:28px}
.conclusion{background:rgba(255,255,255,.08); border-left:3px solid #8fd3b8; border-radius:12px; padding:14px 16px; font-size:12.8px; line-height:1.65; color:rgba(255,255,255,.88)}
.conclusion b{display:block; color:#fff; font-size:13.5px; margin-bottom:4px}
.reading-guide{background:#fff; border-radius:var(--radius); padding:26px 28px; box-shadow:var(--shadow); margin-bottom:30px}
.guide-head{display:flex; align-items:baseline; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-bottom:16px}
.guide-head h3{margin:0; font-size:20px; color:#16283f}
.guide-head p{margin:0; color:var(--muted); font-size:13px}
.guide-grid{display:grid; grid-template-columns:repeat(4,1fr); gap:12px}
.guide-card{display:block; padding:16px; border:1px solid var(--line); border-radius:14px; background:#fbfcfe; color:var(--ink); transition:.18s}
.guide-card:hover{border-color:#b9d6ea; background:#f2f8fd; transform:translateY(-2px); text-decoration:none; box-shadow:0 10px 24px rgba(47,93,138,.1)}
.guide-card span{display:inline-block; font-size:11px; font-weight:800; color:var(--teal); letter-spacing:.08em; margin-bottom:8px}
.guide-card b{display:block; font-size:14.5px; line-height:1.4; color:#16283f; margin-bottom:6px}
.guide-card small{display:block; font-size:12px; color:var(--muted); line-height:1.5}
.chapter{position:relative; background:var(--card); border-radius:var(--radius); box-shadow:var(--shadow); padding:38px 44px; margin-bottom:30px; overflow:hidden; scroll-margin-top:80px}
.chapter::before{
  content:attr(data-num); position:absolute; right:28px; top:6px; font-size:112px; line-height:1;
  font-weight:900; color:rgba(47,93,138,.055); pointer-events:none;
}
.chapter.abstract::before{content:""}
.chapter-kicker{font-size:11px; font-weight:800; letter-spacing:.16em; color:var(--teal); margin-bottom:6px}
.chapter h2{position:relative; margin:0 0 18px; font-size:30px; line-height:1.25; color:#16283f; letter-spacing:-.6px; scroll-margin-top:80px}
.chapter h2::after{content:""; display:block; width:54px; height:3px; border-radius:2px; background:linear-gradient(90deg,var(--brand),var(--teal)); margin-top:12px}
.chapter h3{position:relative; margin:34px 0 10px; font-size:20px; line-height:1.4; color:var(--brand-2); scroll-margin-top:80px}
.chapter h3::before{content:""; position:absolute; left:-18px; top:9px; width:5px; height:18px; border-radius:3px; background:var(--teal)}
.h3-num{color:var(--teal); font-size:13px; font-weight:800; letter-spacing:.04em; margin-right:2px}
.chapter h4{position:relative; margin:26px 0 8px; font-size:16.5px; line-height:1.5; color:#334155; scroll-margin-top:80px}
.h4-num{color:var(--accent); font-size:12px; font-weight:800; margin-right:2px}
.chapter p{margin:12px 0; line-height:1.9; color:#334155; text-align:justify}
.chapter p strong{color:#0f172a}
.chapter ul,.chapter ol{margin:12px 0 16px; padding-left:1.5em; color:#334155}
.chapter li{margin:6px 0; line-height:1.8}
.chapter ul.nice-list li::marker{color:var(--teal)}
.chapter ol.nice-list li::marker{color:var(--brand); font-weight:700}
.chapter.abstract .key-points{list-style:none; padding-left:0; display:grid; gap:10px; margin-top:16px}
.chapter.abstract .key-points li{background:#f4f9f7; border:1px solid #dcefe6; border-radius:12px; padding:13px 16px 13px 42px; position:relative; color:#27433a; font-size:14.5px}
.chapter.abstract .key-points li::before{content:"!"; position:absolute; left:16px; top:15px; width:18px; height:18px; border-radius:50%; background:var(--teal); color:#fff; font-size:12px; font-weight:800; line-height:18px; text-align:center}
.callout{border-radius:12px; padding:16px 18px; margin:18px 0; border-left:4px solid var(--brand); background:#f2f7fc; color:#24364a}
.callout.key{border-left-color:var(--teal); background:#eff9f4; color:#1f4437}
.callout.note{border-left-color:var(--accent); background:#fff8ec; color:#5b4322}
.callout.summary{border-left-color:var(--brand); background:#eef4fa; color:#1f3550}
.callout strong{color:#0f172a}
.figure{margin:26px 0 30px; border:1px solid var(--line); border-radius:16px; background:#fff; overflow:hidden; box-shadow:0 6px 18px rgba(15,23,42,.05); scroll-margin-top:80px}
.figure-img{position:relative; background:#fff; padding:10px 10px 4px; text-align:center}
.figure img{max-width:100%; max-height:660px; width:auto; height:auto; display:block; margin:0 auto; border-radius:8px; cursor:zoom-in; transition:transform .2s ease}
.figure:hover img{transform:scale(1.006)}
.zoom-hint{position:absolute; right:18px; bottom:12px; background:rgba(15,23,42,.72); color:#fff; font-size:11px; padding:4px 9px; border-radius:999px; opacity:0; transition:.18s}
.figure:hover .zoom-hint{opacity:1}
.figure figcaption{padding:12px 18px 15px; font-size:12.5px; line-height:1.7; color:#5b6b7f; text-align:center; border-top:1px solid #f0f3f7}
.cap-label{display:inline-block; background:#eef4fa; color:var(--brand); font-size:11px; font-weight:800; padding:2px 7px; border-radius:6px; margin-right:6px; letter-spacing:.02em}
.table-card{margin:26px 0 30px; border:1px solid var(--line); border-radius:16px; background:#fff; overflow:hidden; box-shadow:0 6px 18px rgba(15,23,42,.05); scroll-margin-top:80px}
.table-caption{padding:14px 18px; font-size:12.5px; line-height:1.65; color:#5b6b7f; border-bottom:1px solid #f0f3f7; background:#fbfcfe}
.table-wrap{overflow-x:auto; padding:0 0 4px}
.table-wrap table{width:100%; border-collapse:collapse; font-size:12.5px; line-height:1.55; min-width:520px}
.table-wrap th{position:sticky; top:0; z-index:2; background:#eef4fa; color:#1f3550; font-weight:700; text-align:left; padding:9px 11px; border-bottom:1px solid #dbe6f0; white-space:nowrap}
.table-wrap td{padding:8px 11px; border-bottom:1px solid #eef2f6; color:#334155; vertical-align:top}
.table-wrap tr:nth-child(even) td{background:#fbfcfe}
.table-wrap tr:hover td{background:#f4f9fd}
.table-wrap table p{margin:0}
.code-box{margin:26px 0 30px; border:1px solid #cbd5e1; border-radius:16px; background:#f8fafc; overflow:hidden; box-shadow:0 6px 18px rgba(15,23,42,.05)}
.code-head{display:flex; align-items:center; gap:8px; padding:11px 18px; background:#eef2f7; border-bottom:1px solid #dbe3ec; color:#475569; font-size:13px; font-weight:700; letter-spacing:.01em}
.code-tag{display:inline-block; padding:2px 8px; border-radius:999px; background:#1f3550; color:#fff; font-size:11px; font-weight:800}
.code-box pre{margin:0; padding:16px 18px 18px; overflow-x:auto; font-family:"SFMono-Regular",Consolas,"Liberation Mono",Menlo,"PingFang SC",monospace; font-size:13px; line-height:1.7; color:#1e293b; white-space:pre; tab-size:2}
.floating-nav{position:fixed; right:22px; bottom:22px; display:flex; gap:8px; z-index:40}
.nav-btn{width:42px; height:42px; border-radius:50%; border:1px solid #dbe2ea; background:#fff; color:#334155; cursor:pointer; box-shadow:0 8px 20px rgba(15,23,42,.12); font-size:16px; transition:.18s}
.nav-btn:hover{border-color:var(--brand); color:var(--brand); transform:translateY(-2px)}
#toTop{display:none}
.lightbox{position:fixed; inset:0; z-index:80; display:none; align-items:center; justify-content:center; padding:24px; background:rgba(4,10,20,.9); cursor:zoom-out}
.lightbox.open{display:flex}
.lightbox img{max-width:95vw; max-height:92vh; border-radius:10px; box-shadow:0 30px 80px rgba(0,0,0,.5); background:#fff}
.lightbox-close{position:absolute; top:18px; right:22px; width:38px; height:38px; border-radius:50%; border:1px solid rgba(255,255,255,.3); background:rgba(255,255,255,.12); color:#fff; font-size:18px; cursor:pointer}
.report-footer{max-width:1040px; margin:10px auto 0; padding:26px 8px 10px; color:#7b8a9c; font-size:12px; line-height:1.8; border-top:1px solid var(--line)}
.report-footer b{color:#475569}
@media (max-width:1280px){
  .hero-stats{grid-template-columns:repeat(3,1fr)}
  .guide-grid{grid-template-columns:repeat(2,1fr)}
}
@media (max-width:1100px){
  .sidebar{width:250px}
  .topbar{left:250px}
  main{margin-left:250px; padding-left:20px; padding-right:20px}
  .chapter{padding:32px 30px}
}
@media (max-width:860px){
  .sidebar{transform:translateX(-100%); transition:transform .25s ease; width:280px}
  .sidebar.open{transform:translateX(0)}
  .side-close{display:flex}
  .side-brand{padding-right:38px}
  .topbar{left:0; padding:0 16px}
  .menu-btn{display:inline-flex}
  main{margin-left:0; padding:76px 14px 48px}
  .hero{padding:36px 24px 32px; border-radius:20px}
  .hero h1{font-size:32px}
  .hero-sub{font-size:15.5px}
  .hero-stats{grid-template-columns:repeat(2,1fr)}
  .conclusions{grid-template-columns:1fr}
  .guide-grid{grid-template-columns:1fr}
  .chapter{padding:26px 20px; border-radius:16px}
  .chapter h2{font-size:24px}
  .chapter h3{font-size:18px}
  .chapter::before{font-size:76px; right:12px}
  .figure img{max-height:520px}
  .topbar-brand{display:none}
}
@media print{
  @page{size:A4; margin:16mm 14mm}
  body{background:#fff; font-size:11pt}
  #progress,.topbar,.sidebar,.floating-nav,.lightbox,.zoom-hint{display:none !important}
  main{margin:0; padding:0}
  .content{max-width:none}
  .hero{box-shadow:none; border-radius:0; padding:14mm 12mm; page-break-after:always; background:#16283f !important; -webkit-print-color-adjust:exact; print-color-adjust:exact}
  .hero h1{font-size:30pt}
  .hero-sub{font-size:12pt; margin-top:4mm}
  .hero-stats{grid-template-columns:repeat(3,1fr); gap:3mm; margin-top:6mm}
  .stat{padding:3mm}
  .stat b{font-size:16pt}
  .hero-actions,.conclusions{display:none !important}
  .reading-guide,.chapter{box-shadow:none; border:0; border-radius:0; padding:0; margin:0 0 10mm}
  .chapter{page-break-before:always}
  .chapter.abstract{page-break-before:always}
  .chapter h2{font-size:20pt}
  .chapter h3{font-size:14pt}
  .chapter p,.chapter li{font-size:10.5pt; line-height:1.7}
  .figure,.table-card,.code-box{page-break-inside:avoid; box-shadow:none}
  .figure img{max-height:150mm}
  .table-wrap table{font-size:8.5pt; min-width:0}
  .report-footer{page-break-before:always}
}
"""

JS = r"""
(function(){
  const $ = (s, el=document) => el.querySelector(s);
  const $$ = (s, el=document) => [...el.querySelectorAll(s)];
  const progressBar = $("#progressBar");
  const topbarSection = $("#currentSection");
  const tocLinks = $$(".toc-list a");
  const headings = $$("main h2[id], main h3[id], main h4[id]");
  const sidebar = $("#sidebar");
  const backdrop = $("#sidebarBackdrop");
  const search = $("#tocSearch");
  const results = $("#searchResults");
  const lightbox = $("#lightbox");
  const lightboxImg = $("#lightboxImg");
  const toTop = $("#toTop");
  let currentIdx = 0;

  function y(el){ return el.getBoundingClientRect().top + window.scrollY; }
  function scrollToEl(el){
    if(!el) return;
    window.scrollTo({top: Math.max(0, y(el) - 78), behavior:"smooth"});
  }
  function closeMenu(){
    sidebar.classList.remove("open");
    if(backdrop) backdrop.classList.remove("show");
    document.body.style.overflow = "";
  }
  function openMenu(){
    sidebar.classList.add("open");
    sidebar.scrollTop = 0;
    if(backdrop) backdrop.classList.add("show");
    document.body.style.overflow = "hidden";
  }
  let lastActiveId = "";
  function keepTocVisible(link){
    if(!link || window.innerWidth <= 860) return;
    const s = sidebar.getBoundingClientRect();
    const l = link.getBoundingClientRect();
    const pad = 80;
    if(l.top < s.top + pad || l.bottom > s.bottom - pad){
      const target = sidebar.scrollTop + (l.top - s.top) - sidebar.clientHeight / 2 + link.offsetHeight / 2;
      sidebar.scrollTo({top: Math.max(0, target), behavior:"smooth"});
    }
  }
  function setActive(id){
    tocLinks.forEach(a => a.classList.toggle("active", a.dataset.target === id));
    if(id !== lastActiveId){
      lastActiveId = id;
      keepTocVisible(tocLinks.find(a => a.dataset.target === id));
    }
  }
  function onScroll(){
    const pos = window.scrollY + 110;
    let idx = 0;
    for(let i=0; i<headings.length; i++){
      if(y(headings[i]) <= pos) idx = i; else break;
    }
    currentIdx = idx;
    const h = headings[idx];
    if(h){
      setActive(h.id);
      if(topbarSection){
        const chapter = h.closest(".chapter");
        const kicker = chapter ? chapter.querySelector(".chapter-kicker") : null;
        topbarSection.textContent = (kicker ? kicker.textContent + " · " : "") + h.textContent.replace(/\s+/g," ").trim();
      }
      const prev = headings[idx-1], next = headings[idx+1];
      const prevBtn = $("#prevBtn"), nextBtn = $("#nextBtn");
      if(prevBtn){ prevBtn.title = prev ? "上一节：" + prev.textContent.trim() : "已经是第一节"; }
      if(nextBtn){ nextBtn.title = next ? "下一节：" + next.textContent.trim() : "已经是最后一节"; }
    }
    const max = document.documentElement.scrollHeight - window.innerHeight;
    if(progressBar) progressBar.style.width = (max > 0 ? (window.scrollY / max) * 100 : 0) + "%";
    if(toTop) toTop.style.display = window.scrollY > 620 ? "inline-flex" : "none";
  }
  let ticking = false;
  window.addEventListener("scroll", () => {
    if(!ticking){ requestAnimationFrame(() => { onScroll(); ticking = false; }); ticking = true; }
  }, {passive:true});
  window.addEventListener("resize", onScroll);

  // 目录点击
  tocLinks.forEach(a => a.addEventListener("click", e => {
    e.preventDefault();
    const target = document.getElementById(a.dataset.target);
    scrollToEl(target);
    history.replaceState(null, "", "#" + a.dataset.target);
    if(window.innerWidth <= 860) closeMenu();
  }));

  // 搜索
  const searchItems = $$(".toc-list a, .asset-list a");
  function doSearch(q){
    q = q.trim().toLowerCase();
    if(!q){ results.style.display = "none"; results.innerHTML = ""; return; }
    const matches = searchItems.filter(a => (a.dataset.label || a.textContent).toLowerCase().includes(q)).slice(0, 14);
    results.innerHTML = matches.length
      ? matches.map(a => `<a href="${a.getAttribute("href")}">${(a.dataset.label || a.textContent).replace(/\s+/g," ").trim()}</a>`).join("")
      : '<div class="empty">没有找到匹配的章节或图表</div>';
    results.style.display = "block";
  }
  if(search){
    search.addEventListener("input", () => doSearch(search.value));
    search.addEventListener("keydown", e => {
      if(e.key === "Escape"){ search.value = ""; doSearch(""); search.blur(); }
      if(e.key === "Enter"){
        const first = results.querySelector("a");
        if(first){ first.click(); }
      }
    });
    results.addEventListener("click", e => {
      const a = e.target.closest("a");
      if(!a) return;
      e.preventDefault();
      const target = document.getElementById(a.getAttribute("href").slice(1));
      scrollToEl(target);
      results.style.display = "none";
      search.value = "";
      if(window.innerWidth <= 860) closeMenu();
    });
  }
  document.addEventListener("keydown", e => {
    if(e.key === "/" && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)){
      e.preventDefault(); search && search.focus();
    }
    if(e.key === "Escape"){
      lightbox.classList.remove("open");
      results.style.display = "none";
    }
  });

  // 移动端菜单
  const menuBtn = $("#menuBtn");
  if(menuBtn){
    menuBtn.addEventListener("click", () => {
      sidebar.classList.contains("open") ? closeMenu() : openMenu();
    });
  }
  if(backdrop){ backdrop.addEventListener("click", closeMenu); }
  const sideClose = $("#sideClose");
  if(sideClose){ sideClose.addEventListener("click", closeMenu); }
  window.addEventListener("resize", () => { if(window.innerWidth > 860) closeMenu(); });

  // 图片放大
  document.addEventListener("click", e => {
    const img = e.target.closest(".figure img");
    if(img){ lightboxImg.src = img.src; lightbox.classList.add("open"); }
  });
  if(lightbox){ lightbox.addEventListener("click", () => lightbox.classList.remove("open")); }

  // 上一节 / 下一节 / 顶部
  const prevBtn = $("#prevBtn"), nextBtn = $("#nextBtn");
  if(prevBtn){ prevBtn.addEventListener("click", () => scrollToEl(headings[Math.max(0, currentIdx-1)])); }
  if(nextBtn){ nextBtn.addEventListener("click", () => scrollToEl(headings[Math.min(headings.length-1, currentIdx+1)])); }
  if(toTop){ toTop.addEventListener("click", () => window.scrollTo({top:0, behavior:"smooth"})); }

  // 打印
  $$("#printBtn, #heroPrint").forEach(b => b && b.addEventListener("click", () => window.print()));

  onScroll();
})();
"""

html_out = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%232F5D8A'/%3E%3Cpath d='M16 42h32M20 34l8-12 7 8 9-14' stroke='white' stroke-width='5' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<title>{title} · 项目报告</title>
<meta name="description" content="高速公路拥堵预测与警力调度项目报告：数据、模型、实验、系统与边界。">
<style>{CSS}</style>
</head>
<body>
<div id="progress"><div id="progressBar"></div></div>
<header class="topbar">
  <div style="display:flex;align-items:center;gap:12px;min-width:0">
    <button class="icon-btn menu-btn" id="menuBtn" aria-label="打开目录">目录</button>
    <div class="topbar-brand" id="currentSection">高速公路拥堵预测与警力调度</div>
  </div>
  <div class="topbar-actions">
    <button class="icon-btn" id="printBtn">打印 / 保存 PDF</button>
  </div>
</header>
<div class="layout">
  <aside class="sidebar" id="sidebar">
    <div class="side-brand">高速公路拥堵预测与警力调度<span>望岳 · 项目报告 · 2026-12-06</span></div>
    <button class="side-close" id="sideClose" aria-label="关闭目录">×</button>
    <div class="search-box">
      <input id="tocSearch" type="search" placeholder="搜索章节、图表…（按 / 聚焦）" autocomplete="off">
      <div class="search-results" id="searchResults"></div>
    </div>
    <nav aria-label="目录">{toc_html}</nav>
    {asset_html}
    <div class="side-foot">约 {read_minutes} 分钟 · 点击图片可放大<br>打印时自动隐藏侧栏。</div>
  </aside>
  <div class="sidebar-backdrop" id="sidebarBackdrop"></div>
  <main>
    <div class="content">
      <section class="hero">
        <div class="hero-kicker">望岳奖学金 · 项目报告</div>
        <h1>高速公路拥堵预测<br><span>与警力调度</span></h1>
        <p class="hero-sub">从 0.826 到 0.93：以对照实验为主线，说明数据边界、算法选型与适用条件。</p>
        <div class="hero-meta">
          <span>{data_range}</span>
          <span>{report_date}</span>
          <span>阅读约 {read_minutes} 分钟</span>
        </div>
        <div class="hero-stats">
          <div class="stat"><b>652,384</b><span>波特兰检测记录</span></div>
          <div class="stat"><b>86</b><span>高速断面</span></div>
          <div class="stat"><b>7</b><span>数据集 / 任务</span></div>
          <div class="stat"><b>0.93</b><span>未来 1h AUC</span></div>
          <div class="stat"><b>4 / 7</b><span>AUC 第一</span></div>
          <div class="stat"><b>0.93</b><span>跨城市 1h AUC</span></div>
        </div>
        <div class="hero-actions">
          <a class="btn primary" href="#abstract">开始阅读</a>
          <button class="btn ghost" id="heroPrint">打印 / 保存 PDF</button>
        </div>
        <div class="conclusions">
          <div class="conclusion"><b>0.99 不是预测</b>用当前速度判断当前拥堵，是标签同义反复；预测要看未来时段。</div>
          <div class="conclusion"><b>补信息 > 换模型</b>4 个输入怎么调都停在 0.83；补断面画像才到 0.93。</div>
          <div class="conclusion"><b>RF 综合最稳，HGB 上限高</b>7 个任务 RF 4 次第一；HGB 在大样本稳定域领先，但跨期会掉队。</div>
          <div class="conclusion"><b>概率要变成动作</b>查询页解释条件→概率，调度台把概率变成派警与改派。</div>
        </div>
      </section>
      {content_html}
      <footer class="report-footer">
        <p><b>数据来源</b>：波特兰高速检测数据（2018-11 ~ 2020-05，652,384 条）、潍坊真实路况（85 天，209,548 条）、METR-LA 外部验证（40 线圈，2012-03 ~ 2012-06）。</p>
        <p><b>说明</b>：报告中的图表与数值均由 02_代码/ 下的脚本生成，指标文件见 02_代码/models/；演示系统中的断面状态与警组位置由模型生成，不是真实检测值。</p>
      </footer>
    </div>
  </main>
</div>
<div class="floating-nav">
  <button class="nav-btn" id="prevBtn" title="上一节">↑</button>
  <button class="nav-btn" id="nextBtn" title="下一节">↓</button>
  <button class="nav-btn" id="toTop" title="回到顶部">⌂</button>
</div>
<div class="lightbox" id="lightbox" aria-hidden="true">
  <button class="lightbox-close" aria-label="关闭">×</button>
  <img id="lightboxImg" alt="放大图表">
</div>
<script>{JS}</script>
</body>
</html>
"""

OUT.write_text(html_out, encoding="utf-8")
print("saved", OUT)
print("size MB", round(OUT.stat().st_size / 1024 / 1024, 2))
print("sections", len(re.findall(r'<section class="chapter', html_out)))
print("figures", len(re.findall(r'<figure class="figure"', html_out)))
print("tables", len(re.findall(r'<div class="table-card"', html_out)))
print("toc items", len(toc), "assets", len(assets))
