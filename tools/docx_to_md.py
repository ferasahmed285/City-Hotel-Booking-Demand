"""Extract text from a .docx into readable Markdown, standard library only.

A .docx is a zip of XML. This reads word/document.xml and emits paragraph text
and tables (as Markdown tables), dropping formatting. It is a one-off utility
for archiving a Word source as text; it is not a full converter.

Usage:
    python tools/docx_to_md.py "<input.docx>" "<output.md>"
"""

from __future__ import annotations

import html
from pathlib import Path
import re
import sys
import zipfile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _text_of(elem) -> str:
    """Concatenate all w:t text within an element, in document order."""

    parts = []
    for node in elem.iter(f"{W}t"):
        parts.append(node.text or "")
    return "".join(parts).strip()


def docx_to_markdown(docx_path: Path) -> str:
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(docx_path) as z:
        xml = z.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find(f"{W}body")
    if body is None:
        return ""

    lines: list[str] = []
    for child in body:
        tag = child.tag
        if tag == f"{W}p":
            text = _text_of(child)
            if text:
                lines.append(text)
                lines.append("")
        elif tag == f"{W}tbl":
            rows = child.findall(f"{W}tr")
            table_lines = []
            for r_i, row in enumerate(rows):
                cells = [_text_of(c) for c in row.findall(f"{W}tc")]
                table_lines.append("| " + " | ".join(cells) + " |")
                if r_i == 0:
                    table_lines.append("| " + " | ".join("---" for _ in cells) + " |")
            lines.extend(table_lines)
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(argv[1]), Path(argv[2])
    if not src.exists():
        print(f"error: not found: {src}", file=sys.stderr)
        return 1
    md = docx_to_markdown(src)
    dst.write_text(md, encoding="utf-8")
    print(f"Wrote {dst} ({len(md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
