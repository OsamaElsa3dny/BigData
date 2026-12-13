#!/usr/bin/env python3
"""
Build the final PDF report from docs/final_report.md.

  python scripts/build_report.py            -> docs/BDA_Final_Report.html + docs/BDA_Final_Report.pdf

Team names are read from docs/team_members.md (one name per line, '#' lines ignored).
The PDF is printed with a headless Chromium browser (Edge or Chrome), so no extra
Python PDF library is needed. Pass --browser PATH to choose the browser.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "final_report.md"
TEAM = ROOT / "docs" / "team_members.md"
OUT_HTML = ROOT / "docs" / "BDA_Final_Report.html"
OUT_PDF = ROOT / "docs" / "BDA_Final_Report.pdf"

BROWSERS = [  # Chrome first: Edge's headless print can silently produce nothing on some Windows set-ups
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm;
        @bottom-center { content: counter(page); } }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10pt; line-height: 1.4;
       color: #191919; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 8px; color: #13304f; }
h2 { font-size: 13.5pt; color: #13304f; border-bottom: 2px solid #257de0; padding-bottom: 2px;
     margin: 16px 0 6px; break-after: avoid; }
h2:not(:first-of-type) { }
h3 { font-size: 10.8pt; color: #1d4f86; margin: 10px 0 4px; break-after: avoid; }
p { margin: 4px 0 6px; text-align: justify; }
ul, ol { margin: 3px 0 6px; padding-left: 20px; }
li { margin: 1px 0; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 8px; font-size: 8.6pt; break-inside: avoid; }
th { background: #eaf2fc; color: #13304f; text-align: left; }
th, td { border: 1px solid #d5dbe3; padding: 3px 6px; vertical-align: top; }
td:not(:first-child) { }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.4pt; background: #f3f5f8; padding: 0 2px; }
pre { background: #f3f5f8; border: 1px solid #e1e5ea; padding: 6px 8px; font-size: 8pt; line-height: 1.3;
      break-inside: avoid; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
.fig1, .fig2 { display: flex; gap: 8px; margin: 6px 0 2px; break-inside: avoid; align-items: flex-start; }
.fig1 img { width: 100%; }
.fig1.narrow img { width: 70%; margin: 0 auto; }
.fig1 { justify-content: center; }
.fig2 img { width: 50%; min-width: 0; }
.cap { font-size: 8.4pt; color: #555; text-align: center; margin: 2px 0 10px; font-style: italic; }
.title-page { height: 255mm; display: flex; flex-direction: column; justify-content: center;
              break-after: page; }
.title-page .course { font-size: 12pt; color: #257de0; font-weight: 600; letter-spacing: .5px; margin-bottom: 10px; }
.title-page .subtitle { font-size: 11pt; color: #555; margin: 4px 0 24px; text-align: left; }
.title-page .team { border-left: 4px solid #257de0; padding: 4px 14px; margin: 6px 0 14px; font-size: 10.5pt; }
.title-page .team p { text-align: left; margin: 2px 0; }
.title-page .date { color: #555; font-size: 10pt; text-align: left; }
.abstract { margin-top: 26px; background: #f5f8fc; border: 1px solid #dbe5f1; padding: 10px 14px; font-size: 9.6pt; }
"""


def team_block() -> str:
    if TEAM.exists():
        names = [l.strip() for l in TEAM.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
        if names:
            return "<br>\n".join(names)
    return "<em>(add team member names in docs/team_members.md and rebuild)</em>"


def find_browser(explicit: str | None) -> str:
    for cand in ([explicit] if explicit else []) + BROWSERS:
        if cand and (Path(cand).exists() or shutil.which(cand)):
            return cand if Path(cand).exists() else shutil.which(cand)
    raise SystemExit("No Chromium-based browser found; pass --browser PATH")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser")
    a = ap.parse_args()
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "md_in_html"])
    body = body.replace("TEAM_MEMBERS_PLACEHOLDER", team_block())
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>BDA Final Project Report — NYC Yellow Taxi January 2025</title><style>{CSS}</style></head>
<body>{body}</body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    browser = find_browser(a.browser)
    OUT_PDF.unlink(missing_ok=True)
    # a private profile stops the call from being handed to an already-open browser window
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", "--allow-file-access-from-files",
                        f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
                       check=True, capture_output=True, timeout=180)
    if not OUT_PDF.exists():
        raise SystemExit("browser did not produce a PDF")
    try:
        from pypdf import PdfReader
        print(f"pages: {len(PdfReader(str(OUT_PDF)).pages)}")
    except ImportError:
        pass
    print("wrote", OUT_HTML, "and", OUT_PDF)


if __name__ == "__main__":
    main()
