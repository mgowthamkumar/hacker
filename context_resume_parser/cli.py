"""Lightweight CLI bridge allowing Node server.js fallback to run layout-aware PDF/DOCX/OCR extraction."""

import argparse
import json
import sys

from resume_profile_utils import parse_and_embed_resume


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse resume bytes/text from stdin into context-aware JSON.")
    parser.add_argument("--filename", default="resume.pdf", help="Original uploaded filename.")
    parser.add_argument("--text-only", action="store_true", help="Treat stdin as UTF-8 text instead of raw binary bytes.")
    args = parser.parse_args()

    raw_bytes = sys.stdin.buffer.read()
    if args.text_only:
        payload = parse_and_embed_resume(raw_bytes.decode("utf-8", errors="ignore"), filename=args.filename)
    else:
        payload = parse_and_embed_resume("", filename=args.filename, file_bytes=raw_bytes)

    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
