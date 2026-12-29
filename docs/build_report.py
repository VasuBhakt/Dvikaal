#!/usr/bin/env python
"""Render docs/report.md with base64-embedded figures into a compact 3-5 page report.html / report.pdf."""
from __future__ import annotations

import argparse
import base64
import html
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "report.md"
HTML_PATH = ROOT / "docs" / "report.html"
PDF_PATH = ROOT / "report.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _inline(text: str) -> str:
    # Escape HTML first, then convert inline markdown tokens carefully.
    placeholders: list[str] = []

    def hold(raw_html: str) -> str:
        idx = len(placeholders)
        placeholders.append(raw_html)
        return f"\x00H{idx}\x00"

    # Images ![alt](path)
    def img_sub(m: re.Match) -> str:
        alt, rel = m.group(1), m.group(2)
        p = (MD_PATH.parent / rel).resolve()
        if not p.exists():
            p = (ROOT / rel).resolve()
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return hold(
            f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}">'
            f"<figcaption>{html.escape(alt)}</figcaption></figure>"
        )

    text = re.sub(r"<br\s*/?>", lambda _m: hold("<br>"), text)
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", img_sub, text)
    # Inline code `...`
    text = re.sub(r"`([^`]+)`", lambda m: hold(f"<code>{html.escape(m.group(1))}</code>"), text)
    # Links [label](url)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: hold(f'<a href="{html.escape(m.group(2))}">{html.escape(m.group(1))}</a>'),
        text,
    )

    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)

    for idx, val in enumerate(placeholders):
        escaped = escaped.replace(f"\x00H{idx}\x00", val)
    return escaped


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        if s == "---":
            out.append("<hr>")
            i += 1
            continue
        if s.startswith("#"):
            lvl = len(s) - len(s.lstrip("#"))
            raw_h = s[lvl:].strip()
            body = _inline(raw_h)
            cls = ""
            if lvl == 2 and any(raw_h.startswith(p) for p in ("2.", "3.", "4.")):
                cls = ' class="page-break"'
            elif lvl == 3 and raw_h.startswith("Observed Failure"):
                cls = ' class="page-break"'
            out.append(f"<h{lvl}{cls}>{body}</h{lvl}>")
            i += 1
            continue
        # Table
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*[-:]+", lines[i + 1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            aligns = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ths = "".join(
                f'<th style="text-align:{"right" if a.endswith(":") else "left"}">{_inline(h)}</th>'
                for h, a in zip(headers, aligns)
            )
            trs = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{"right" if a.endswith(":") else "left"}">{_inline(c)}</td>'
                    for c, a in zip(r, aligns)
                )
                trs.append(f"<tr>{tds}</tr>")
            out.append(f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>")
            continue
        # Unordered list
        if re.match(r"^[-*]\s+", s):
            items = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                item_txt = re.sub(r"^[-*]\s+", "", lines[i].strip())
                items.append(f"<li>{_inline(item_txt)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue
        # Ordered list
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li>{_inline(item_txt)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue
        # Paragraph
        para = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur or cur == "---" or cur.startswith("#") or cur.startswith("|") or re.match(r"^([-*]|\d+\.)\s+", cur):
                break
            para.append(cur)
            i += 1
        joined = "  \n".join(para)
        chunk = _inline(joined).replace("  \n", "<br>\n").replace("<br><br>\n", "<br>\n")
        if chunk.startswith("<figure>"):
            out.append(chunk)
        else:
            out.append(f"<p>{chunk}</p>")
    return "\n".join(out)


CSS = """
@page { size: letter; margin: 0.52in 0.6in; }
body {
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 9.5pt;
  line-height: 1.46;
  color: #1e293b;
  max-width: 7.3in;
  margin: 0 auto;
}
h1 { font-size: 14.5pt; margin: 0 0 3pt 0; color: #0f172a; }
h2 { font-size: 11.8pt; margin: 16pt 0 7pt 0; color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 3pt; page-break-after: avoid; }
h2.page-break { page-break-before: always; margin-top: 0; }
h3 { font-size: 10.2pt; margin: 11pt 0 5pt 0; color: #1e293b; page-break-after: avoid; }
h3.page-break { page-break-before: always; margin-top: 0; }
p { margin: 0 0 7pt 0; }
ul, ol { margin: 0 0 7.5pt 0; padding-left: 16pt; }
li { margin-bottom: 3.5pt; page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 10pt 0; }
code { font-family: Consolas, monospace; font-size: 8.4pt; background: #f1f5f9; padding: 0.5pt 3pt; border-radius: 2pt; }
a { color: #1d4ed8; text-decoration: none; }
table { width: 100%; border-collapse: collapse; margin: 7pt 0 10pt 0; font-size: 8.6pt; page-break-inside: avoid; }
th, td { border: 1px solid #cbd5e1; padding: 3.5pt 6pt; }
th { background: #f8fafc; font-weight: 700; color: #0f172a; }
figure { margin: 8pt 0 10pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 1.92in; height: auto; border: 1px solid #e2e8f0; border-radius: 4pt; }
figcaption { font-size: 8pt; color: #64748b; margin-top: 3pt; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    body = md_to_html(MD_PATH.read_text(encoding="utf-8"))
    doc = f"<!doctype html><html><head><meta charset='utf-8'><title>Dvikaal Report</title><style>{CSS}</style></head><body>{body}</body></html>"
    HTML_PATH.write_text(doc, encoding="utf-8")
    print(f"Wrote {HTML_PATH}")

    if not args.no_pdf and EDGE.exists():
        try:
            subprocess.run(
                [
                    str(EDGE),
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF_PATH}",
                    HTML_PATH.as_uri(),
                ],
                check=True,
                timeout=15,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Wrote {PDF_PATH}")
        except Exception as exc:
            print(f"Edge print skipped ({exc}); open {HTML_PATH} in Edge/Chrome and Print -> Save as PDF -> {PDF_PATH}")


if __name__ == "__main__":
    main()
