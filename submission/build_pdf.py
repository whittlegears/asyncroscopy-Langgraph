"""Print SUMMARY.md to SUMMARY_draft.pdf with headless Chrome. Handles only what SUMMARY.md uses.

Run from anywhere: python3 submission/build_pdf.py
"""

import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 9mm 13mm; }
body { font: 9.4pt/1.32 Helvetica, Arial, sans-serif; color: #191919; }
h1 { font-size: 16pt; margin: 0 0 2pt; }
h2 { font-size: 11pt; margin: 9pt 0 3pt; }
p, li { margin: 0 0 4pt; }
ul { margin: 0 0 4pt; padding-left: 15pt; }
img { display: block; margin: 4pt auto 6pt; }
table { border-collapse: collapse; margin: 3pt 0 6pt; font-size: 8.8pt; }
th, td { border-bottom: 0.5pt solid #ccc; padding: 2pt 7pt 2pt 0; text-align: left; }
th { border-bottom: 0.8pt solid #666; }
code { font: 8.6pt Menlo, monospace; }
"""


def inline(text: str) -> str:
    if text.startswith("<img"):
        return text
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)


def convert(markdown: str) -> str:
    out, lines, i = [], markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if not set("".join(cells)) <= set("-: "):
                    rows.append(cells)
                i += 1
            head, *body = rows
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>")
            out += ["<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body]
            out.append("</table>")
        elif line.startswith("- "):
            out.append("<ul>")
            while i < len(lines) and lines[i].startswith("- "):
                out.append(f"<li>{inline(lines[i][2:])}</li>")
                i += 1
            out.append("</ul>")
        else:
            out.append(f"<p>{inline(line)}</p>")
            i += 1
    return "\n".join(out)


def main() -> None:
    page = HERE / "SUMMARY.html"
    page.write_text(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
        f"<body>{convert((HERE / 'SUMMARY.md').read_text())}</body></html>",
        encoding="utf-8",
    )
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={HERE / 'SUMMARY_draft.pdf'}",
            page.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    page.unlink()
    print("wrote", HERE / "SUMMARY_draft.pdf")


if __name__ == "__main__":
    main()
