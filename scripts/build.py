#!/usr/bin/env python3
"""Zero-dependency static site builder for daily-paper-read GitHub Pages."""

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PAPERS = ROOT / "data" / "papers"
DATA_NEWS = ROOT / "data" / "news"
OUT_PAPERS = ROOT / "p"
OUT_NEWS = ROOT / "n"
SEEN_FILE = ROOT / "data" / "seen.json"

THEME_SCRIPT = """<script>
(function () {
  var saved = localStorage.getItem('dpr-theme');
  if (saved === 'light' || saved === 'dark') {
    document.documentElement.setAttribute('data-theme', saved);
  }
})();
function toggleTheme() {
  var cur = document.documentElement.getAttribute('data-theme');
  var isDark = cur ? cur === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  var next = isDark ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('dpr-theme', next);
}
</script>"""

FILTER_SCRIPT = """<script>
function setFilter(kind, btn) {
  document.querySelectorAll('.filter-btn').forEach(function (b) { b.classList.remove('active'); });
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(function (c) {
    c.style.display = (kind === 'all' || c.getAttribute('data-kind') === kind) ? '' : 'none';
  });
  document.querySelectorAll('.day-group').forEach(function (g) {
    var visible = Array.from(g.querySelectorAll('.card')).some(function (c) { return c.style.display !== 'none'; });
    g.style.display = visible ? '' : 'none';
  });
}
</script>"""


def inline_md(text: str) -> str:
    """Escape HTML and render minimal inline Markdown."""
    code_spans: list[str] = []

    def stash_code(m: re.Match[str]) -> str:
        code_spans.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash_code, text)
    text = html.escape(text, quote=False)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        lambda m: f'<a href="{html.escape(m.group(2), quote=True)}" target="_blank" rel="noopener">{m.group(1)}</a>',
        text,
    )
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    for i, span in enumerate(code_spans):
        text = text.replace(f"\x00CODE{i}\x00", span)
    return text


def render_md(md: str) -> str:
    """Minimal reliable Markdown renderer (headings, lists, quotes, tables, code)."""
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code / ASCII diagram
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            code = html.escape("\n".join(buf))
            if lang == "diagram":
                out.append(f'<div class="diagram"><pre>{code}</pre></div>')
            else:
                out.append(f"<pre><code>{code}</code></pre>")
            continue

        # Headings
        if stripped.startswith("### "):
            out.append(f"<h3>{inline_md(stripped[4:].strip())}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{inline_md(stripped[3:].strip())}</h2>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h2>{inline_md(stripped[2:].strip())}</h2>")
            i += 1
            continue

        # Table
        if "|" in stripped and i + 1 < n and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            table_lines: list[str] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                table_lines.append(lines[i].strip())
                i += 1

            def split_row(r: str) -> list[str]:
                r = r.strip().strip("|")
                return [c.strip() for c in r.split("|")]

            headers = split_row(table_lines[0])
            rows = [split_row(r) for r in table_lines[2:]]
            thead = "".join(f"<th>{inline_md(h)}</th>" for h in headers)
            tbody_rows = []
            for r in rows:
                tds = "".join(f"<td>{inline_md(c)}</td>" for c in r)
                tbody_rows.append(f"<tr>{tds}</tr>")
            out.append(
                f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead>'
                f'<tbody>{"".join(tbody_rows)}</tbody></table></div>'
            )
            continue

        # Blockquote
        if stripped.startswith("> "):
            qbuf: list[str] = []
            while i < n and lines[i].strip().startswith("> "):
                qbuf.append(lines[i].strip()[2:])
                i += 1
            out.append(f"<blockquote><p>{inline_md(' '.join(qbuf))}</p></blockquote>")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                item_text = re.sub(r"^[-*]\s+", "", lines[i].strip())
                i += 1
                while i < n and lines[i].strip() and not re.match(r"^([-*]|\d+\.|##|```|>)\s*", lines[i].strip()):
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline_md(item_text)}</li>")
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_text = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                i += 1
                while i < n and lines[i].strip() and not re.match(r"^([-*]|\d+\.|##|```|>)\s*", lines[i].strip()):
                    item_text += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline_md(item_text)}</li>")
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # Paragraph
        pbuf: list[str] = [stripped]
        i += 1
        while i < n and lines[i].strip() and not re.match(r"^(#{1,3}\s+|[-*]\s+|\d+\.\s+|```|>\s+)", lines[i].strip()):
            if "|" in lines[i].strip() and i + 1 < n and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
                break
            pbuf.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_md(' '.join(pbuf))}</p>")

    return "\n".join(out)


def page_shell(title: str, rel_root: str, body: str, wrap_cls: str = "wrap", extra_script: str = "") -> str:
    css_href = f"{rel_root}assets/style.css"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="{css_href}">
  {THEME_SCRIPT}
</head>
<body>
  <div class="{wrap_cls}">
    {body}
  </div>
  {extra_script}
</body>
</html>
"""


def type_badge(kind: str) -> str:
    k = kind.strip().lower()
    if "fundamental" in k:
        return f'<span class="badge badge-fundamental">{html.escape(kind)}</span>'
    if "incremental" in k:
        return f'<span class="badge badge-incremental">{html.escape(kind)}</span>'
    return f'<span class="badge">{html.escape(kind)}</span>'


def load_papers() -> list[dict]:
    papers: list[dict] = []
    if not DATA_PAPERS.exists():
        return papers
    for jf in sorted(DATA_PAPERS.rglob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        md_path = jf.with_suffix(".md")
        meta["body_md"] = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
        papers.append(meta)
    papers.sort(key=lambda p: (p["date"], p.get("order", 99), p["slug"]), reverse=False)
    return papers


def load_news() -> list[dict]:
    items: list[dict] = []
    if not DATA_NEWS.exists():
        return items
    for jf in sorted(DATA_NEWS.glob("*.json")):
        items.append(json.loads(jf.read_text(encoding="utf-8")))
    items.sort(key=lambda x: x["date"], reverse=True)
    return items


def build() -> None:
    papers = load_papers()
    news_days = load_news()

    # Build individual paper pages
    for idx, p in enumerate(papers):
        out_dir = OUT_PAPERS / p["date"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{p['slug']}.html"

        badges = [f'<span class="badge">{html.escape(p["venue"])}</span>']
        if p.get("bucket"):
            badges.append(f'<span class="badge">{html.escape(p["bucket"])}</span>')
        if p.get("nature"):
            badges.append(type_badge(p["nature"]))
        for t in p.get("tags", []):
            badges.append(f'<span class="badge">{html.escape(t)}</span>')

        links = []
        if p.get("pdf_url"):
            links.append(f'<a href="{html.escape(p["pdf_url"], quote=True)}" target="_blank" rel="noopener">PDF</a>')
        if p.get("source_url") and p.get("source_url") != p.get("pdf_url"):
            links.append(f'<a href="{html.escape(p["source_url"], quote=True)}" target="_blank" rel="noopener">Source</a>')
        if p.get("local_pdf"):
            links.append(f'<span class="article-local">{html.escape(p["local_pdf"])}</span>')

        prev_link = ""
        next_link = ""
        same_day = [x for x in papers if x["date"] == p["date"]]
        pos = next(i for i, x in enumerate(same_day) if x["slug"] == p["slug"])
        if pos > 0:
            prv = same_day[pos - 1]
            prev_link = f'<a href="{prv["slug"]}.html">← {html.escape(prv["short_title"])}</a>'
        if pos + 1 < len(same_day):
            nxt = same_day[pos + 1]
            next_link = f'<a href="{nxt["slug"]}.html">{html.escape(nxt["short_title"])} →</a>'

        read_note = f' · {html.escape(p["read_scope"])}' if p.get("read_scope") else ""
        body = f"""
<header class="topbar">
  <a class="site-title" href="../../index.html">daily-paper-read</a>
  <nav class="nav-right">
    <span>{html.escape(p["date"])}</span>
    <button class="theme-btn" onclick="toggleTheme()" aria-label="Theme">◐</button>
  </nav>
</header>
<article>
  <div class="article-header">
    <div class="card-meta">{"".join(badges)}</div>
    <h1 class="article-title">{html.escape(p["title"])}</h1>
    <p class="article-sub">{html.escape(p["authors"])}{read_note}</p>
    <div class="article-links">{"".join(links)}</div>
  </div>
  <div class="tldr-box"><strong>一句话：</strong>{inline_md(p["one_liner"])}</div>
  <div class="article-body">
    {render_md(p["body_md"])}
  </div>
  <footer class="article-footer">
    <div>{prev_link}</div>
    <div>{next_link}</div>
  </footer>
</article>
"""
        out_path.write_text(
            page_shell(f"{p['short_title']} — daily-paper-read", "../../", body, "wrap wrap-article"),
            encoding="utf-8",
        )

    # Build news pages
    OUT_NEWS.mkdir(parents=True, exist_ok=True)
    for nd in news_days:
        blocks = []
        for item in nd.get("items", []):
            tag_html = "".join(f'<span class="badge">{html.escape(t)}</span>' for t in item.get("tags", []))
            src_html = (
                f'<a href="{html.escape(item["url"], quote=True)}" target="_blank" rel="noopener">{html.escape(item.get("source", "link"))}</a>'
                if item.get("url")
                else ""
            )
            blocks.append(f"""
<section class="news-item">
  <div class="news-meta">{tag_html}<span>{html.escape(item.get("published", nd["date"]))}</span>{src_html}</div>
  <h3>{html.escape(item["title"])}</h3>
  <p>{inline_md(item["summary"])}</p>
  {f'<p><strong>要点 / 判断：</strong>{inline_md(item["takeaway"])}</p>' if item.get("takeaway") else ''}
</section>
""")
        body = f"""
<header class="topbar">
  <a class="site-title" href="../index.html">daily-paper-read</a>
  <nav class="nav-right">
    <span>{html.escape(nd["date"])}</span>
    <button class="theme-btn" onclick="toggleTheme()" aria-label="Theme">◐</button>
  </nav>
</header>
<article>
  <div class="article-header">
    <div class="card-meta"><span class="badge badge-news">News</span><span class="badge">{len(nd.get("items", []))} items</span></div>
    <h1 class="article-title">{html.escape(nd.get("title", nd["date"] + " 领域动态"))}</h1>
  </div>
  <div class="article-body">
    {"".join(blocks)}
  </div>
</article>
"""
        (OUT_NEWS / f"{nd['date']}.html").write_text(
            page_shell(f"News {nd['date']} — daily-paper-read", "../", body, "wrap wrap-article"),
            encoding="utf-8",
        )

    # Group by date descending for index.html
    by_date_papers: dict[str, list[dict]] = defaultdict(list)
    for p in papers:
        by_date_papers[p["date"]].append(p)
    by_date_news: dict[str, dict] = {nd["date"]: nd for nd in news_days}
    all_dates = sorted(set(by_date_papers.keys()) | set(by_date_news.keys()), reverse=True)

    sections: list[str] = []
    for d in all_dates:
        cards: list[str] = []
        day_papers = sorted(by_date_papers.get(d, []), key=lambda x: (x.get("order", 99), x["slug"]))
        for p in day_papers:
            badges = [f'<span class="badge">{html.escape(p["venue"])}</span>']
            if p.get("bucket"):
                badges.append(f'<span class="badge">{html.escape(p["bucket"])}</span>')
            if p.get("nature"):
                badges.append(type_badge(p["nature"]))
            cards.append(f"""
<a class="card" data-kind="paper" href="p/{html.escape(d)}/{html.escape(p['slug'])}.html">
  <div class="card-meta">{"".join(badges)}</div>
  <div class="card-title">{html.escape(p["title"])}</div>
  <p class="card-summary">{html.escape(p["one_liner"])}</p>
</a>
""")
        if d in by_date_news and by_date_news[d].get("items"):
            nd = by_date_news[d]
            count = len(nd["items"])
            cards.append(f"""
<a class="card card-news" data-kind="news" href="n/{html.escape(d)}.html">
  <div class="card-meta"><span class="badge badge-news">News</span><span class="badge">{count} items</span></div>
  <div class="card-title">{html.escape(nd.get("title", d + " 领域动态"))}</div>
  <p class="card-summary">{html.escape(nd.get("headline", ""))}</p>
</a>
""")
        sections.append(f"""
<section class="day-group">
  <h2 class="day-label">{html.escape(d)}</h2>
  <div class="card-list">{"".join(cards)}</div>
</section>
""")

    index_body = f"""
<header class="topbar">
  <a class="site-title" href="index.html">daily-paper-read</a>
  <nav class="nav-right">
    <button class="filter-btn active" onclick="setFilter('all', this)">All</button>
    <button class="filter-btn" onclick="setFilter('paper', this)">Papers</button>
    <button class="filter-btn" onclick="setFilter('news', this)">News</button>
    <button class="theme-btn" onclick="toggleTheme()" aria-label="Theme">◐</button>
  </nav>
</header>
<main>
  {"".join(sections) if sections else '<p class="empty-state">No entries yet.</p>'}
</main>
"""
    (ROOT / "index.html").write_text(
        page_shell("daily-paper-read", "", index_body, "wrap", FILTER_SCRIPT),
        encoding="utf-8",
    )

    # Update seen.json
    seen = [
        {
            "date": p["date"],
            "slug": p["slug"],
            "title": p["title"],
            "venue": p["venue"],
            "id": p.get("paper_id", ""),
        }
        for p in papers
    ]
    SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    SEEN_FILE.write_text(json.dumps(seen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(papers)} papers and {len(news_days)} news digests across {len(all_dates)} days.")


if __name__ == "__main__":
    build()
