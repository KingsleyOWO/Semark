"""Write what two other readers read of a picture into its stored draft, once, with a record.

A draft is rewritten in ``enrichments.jsonl``, where every output of the run is built from, so one
rebuild puts a correction into each of them. The draft as first written stays in the record: a
second application starts from it and arrives at the same correction and the same report.
"""
import html
import json
import os
import re
from pathlib import Path

from app.models.document_ir import BlockType
from app.pipeline.picture_votes import reconcile

REPORT = "picture_corrections.json"
DRAFT = "drafted_output"  # the draft as the enrich stage wrote it, beside the corrected ``output``
METHOD = "wording the second reading and PaddleOCR both read against the draft"


def document_wording(blocks):
    """What the document itself writes, one paragraph or table cell a line; pictures are left out."""
    lines = []
    for block in blocks:
        if block.type == BlockType.IMAGE:
            continue
        if block.type == BlockType.TABLE:
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", block.payload.get("table_body", ""), flags=re.S)
            lines += [html.unescape(re.sub(r"<[^>]+>", " ", cell)).strip() for cell in cells]
        else:
            lines += block.get_text().splitlines()
    return "\n".join(line for line in lines if line.strip())


def _write(path, text):
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, path)


def correct_drafts(outputs: Path, readings: dict, ocr_lines: dict, document_text: str = "") -> dict:
    """Correct the stored drafts of the pictures both others read; returns the report.

    ``readings`` holds the second reading's text and ``ocr_lines`` PaddleOCR's lines, by block.
    ``changed`` in the report names the pictures whose stored draft this call rewrote, so the
    caller knows whether the outputs have to be built again; the file keeps the rest.
    """
    path = outputs / "enrichments.jsonl"
    stored = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    lines, pictures, changed, read = [], {}, [], 0
    for line in stored:
        record = json.loads(line) if line.strip() else None
        block_id = (record or {}).get("block_id")
        reading, ocr = str(readings.get(block_id) or ""), ocr_lines.get(block_id) or []
        if not record or not isinstance(record.get("output"), dict) or not reading.strip() or not ocr:
            lines.append(line)
            continue
        read += 1
        draft = record.get(DRAFT) or record["output"]
        result = reconcile(draft, reading, ocr, document_text=document_text)
        if result["corrections"] or result["added"] or result["kept"]:
            pictures[block_id] = {key: result[key] for key in ("corrections", "added", "kept")}
        if result["output"] == record["output"]:
            lines.append(line)
            continue
        record[DRAFT] = draft
        record["output"] = result["output"]
        changed.append(block_id)
        lines.append(json.dumps(record, ensure_ascii=False))
    if changed:
        _write(path, "".join(line + "\n" for line in lines))
    report = {"schema_version": 1, "method": METHOD, "summary": {
        "pictures_read": read,
        "pictures_changed": sum(bool(p["corrections"] or p["added"]) for p in pictures.values()),
        "corrections": sum(len(p["corrections"]) for p in pictures.values()),
        "lines_added": sum(len(p["added"]) for p in pictures.values()),
        "differences_kept": sum(len(p["kept"]) for p in pictures.values()),
    }, "pictures": pictures}
    if stored:
        _write(outputs / REPORT, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return {**report, "changed": changed}
