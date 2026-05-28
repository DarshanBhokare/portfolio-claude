"""Generate a portfolio site from a resume PDF.

Usage:
    python generate.py resume.pdf              # parse a PDF and build the site
    python generate.py --sample                # build the site from sample_data.json
    python generate.py resume.pdf --json out.json   # also dump the parsed JSON
    python generate.py --data my_data.json     # build from a hand-edited JSON file

Output lands in ./output/index.html — a single self-contained file you can
drop onto any static host (Cloudflare Pages, Netlify, GitHub Pages, Vercel).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).parent


def render(data: dict, out_dir: Path) -> Path:
    env = Environment(
        loader=FileSystemLoader(str(ROOT)),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    tmpl = env.get_template("template.html")
    html = tmpl.render(**data)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "index.html"
    out_file.write_text(html, encoding="utf-8")
    return out_file


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Build a portfolio site from a resume PDF.")
    ap.add_argument("pdf", nargs="?", help="Path to the resume PDF.")
    ap.add_argument("--sample", action="store_true", help="Use bundled sample_data.json instead of a PDF.")
    ap.add_argument("--data", help="Use a hand-edited JSON file as the data source.")
    ap.add_argument("--json", dest="json_out", help="Also write the parsed data to this JSON path.")
    ap.add_argument("--out", default="docs", help="Output directory (default: ./docs, which GitHub Pages can serve from `main`/docs).")
    args = ap.parse_args(argv)

    if args.sample:
        data = json.loads((ROOT / "sample_data.json").read_text())
        source = "sample_data.json"
    elif args.data:
        data = json.loads(Path(args.data).read_text())
        source = args.data
    elif args.pdf:
        # Import lazily so --sample / --data work without pdfplumber installed.
        from parser import parse_resume

        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"error: file not found: {pdf_path}", file=sys.stderr)
            return 1
        data = parse_resume(pdf_path)
        source = str(pdf_path)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(data, indent=2))
            print(f"  wrote parsed data → {args.json_out}")
    else:
        ap.print_help()
        return 1

    out_dir = Path(args.out)
    out_file = render(data, out_dir)
    print(f"  source: {source}")
    print(f"  output: {out_file}")
    print(f"  open it: open {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
