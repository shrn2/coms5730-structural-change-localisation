"""Render report/FINAL_REPORT.md to a self-contained HTML file (figures embedded) for printing to PDF."""
from pathlib import Path
import base64, re
import markdown

SRC, OUT = Path('report/FINAL_REPORT.md'), Path('report/FINAL_REPORT.html')
CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:900px;margin:2em auto;padding:0 1.2em;line-height:1.5;color:#111}
h1{font-size:1.7em;margin-bottom:.2em} h2{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:1.6em}
table{border-collapse:collapse;margin:.8em 0;font-size:.86em} th,td{border:1px solid #bbb;padding:.25em .5em;text-align:left}
th{background:#f2f2f2} img{max-width:100%;display:block;margin:.6em auto} code{font-size:.9em}
figcaption,.caption{font-size:.88em;color:#333;text-align:center;margin-bottom:1em}
@media print{body{max-width:none;margin:0} h2{page-break-after:avoid} img,table{page-break-inside:avoid}}
"""


def embed(html: str, base: Path) -> str:
    def repl(m):
        p = (base / m.group(1)).resolve()
        if not p.exists():
            return m.group(0)
        data = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'
    return re.sub(r'src="([^"]+\.png)"', repl, html)


MATHJAX = ('<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}};</script>'
           '<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>')


def protect_math(text):
    """Keep LaTeX untouched by the Markdown converter; MathJax renders it in the browser."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f'@@MATH{len(store) - 1}@@'
    text = re.sub(r'\$\$.+?\$\$', keep, text, flags=re.S)
    text = re.sub(r'(?<!\$)\$[^$\n]+?\$', keep, text)
    return text, store


def main():
    text, store = protect_math(SRC.read_text())
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists'])
    for i, m in enumerate(store):
        body = body.replace(f'@@MATH{i}@@', m)
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Final report</title>'
            f'<style>{CSS}</style>{MATHJAX}</head><body>{body}</body></html>')
    OUT.write_text(embed(html, SRC.parent))
    print('Saved', OUT)


if __name__ == '__main__':
    main()
