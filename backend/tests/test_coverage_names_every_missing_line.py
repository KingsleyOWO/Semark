"""One lost line is a loss however long the block around it is.

A block passed when 98% of its 4-character pieces were delivered. In a block of
1,738 characters that tolerance is worth 34 characters: a whole table row or a
one-line condition could go missing and the delivery was reported complete.
"""

import json

import pytest

from app.config import PipelineConfig
from app.models.document_ir import Block, BlockType, DocumentIR, EngineInfo, PageInfo, SourceInfo
from app.pipeline.content_coverage import TextCoverage
from app.pipeline.final_delivery import finalize_delivery, preserve_document_content

LINES = [f"第{name}組負責彙整各縣市回報之執行情形並於期限前送交主辦單位核定" for name in "甲乙丙丁戊己庚辛壬癸"] * 6
LINES = [f"{line}，備查編號{chr(0x4E00 + 37 * i)}{chr(0x4E00 + 91 * i)}" for i, line in enumerate(LINES)]


def test_a_long_block_missing_one_short_line_is_not_covered():
    source = "\n".join([*LINES[:30], "逾期不予受理", *LINES[30:]])
    assert len(source) > 1700
    assert not TextCoverage(["\n".join(LINES)]).covers(source)
    assert TextCoverage([source]).covers(source)


def test_a_phrase_dropped_from_a_long_paragraph_is_not_covered():
    paragraph = "，".join(LINES)
    source = paragraph.replace("於期限前送交", "於期限前未經同意不得送交", 1)
    assert not TextCoverage([paragraph]).covers(source)


def test_lines_delivered_in_another_layout_are_covered():
    source = "\n".join(LINES)
    assert TextCoverage(["\n\n".join(f"- **{line}**" for line in LINES)]).covers(source)


def test_a_line_split_between_two_chunks_is_covered():
    line = "，".join(LINES[:6])
    for cut in (40, 77, len(line) - 9):
        assert TextCoverage([line[:cut], line[cut:]]).covers(line)


def test_a_dropped_tail_is_noticed():
    line = "，".join(LINES)
    assert not TextCoverage([line]).covers(line + "，並副知本會")


def _run(tmp_path, block_text, main):
    ir = DocumentIR(
        doc_id="doc", run_id="run", page_kind="physical",
        source=SourceInfo(path="report.pdf", ext="pdf", sha256="source", size_bytes=1),
        engine=EngineInfo(backend="pipeline", method="auto"), pages=[PageInfo(page_idx=0)],
        blocks=[Block(block_id="b0", type=BlockType.TEXT, page_idx=0, payload={"text": block_text})])
    outputs = tmp_path / "outputs"
    (outputs / "documents").mkdir(parents=True)
    (outputs / "documents/main.md").write_text(main)
    (outputs / "documents_index.json").write_text(json.dumps(
        [{"document_id": "main", "kind": "main", "file": str(outputs / "documents/main.md")}]))
    (outputs / "chunks.jsonl").write_text(json.dumps(
        {"chunk_id": "c0", "block_ids": ["b0"], "page_indices": [0], "content": block_text}))
    return ir, outputs


def test_only_the_missing_line_is_added_to_the_document(tmp_path):
    ir, outputs = _run(tmp_path, "\n".join([*LINES[:30], "逾期不予受理", *LINES[30:]]), "\n".join(LINES))
    assert preserve_document_content(ir, tmp_path, PipelineConfig()) == 1
    main = (outputs / "documents/main.md").read_text()
    assert main.count("逾期不予受理") == 1
    assert main.count(LINES[0]) == 1


def test_the_ledger_names_the_missing_lines(tmp_path):
    ir, outputs = _run(tmp_path, "\n".join([*LINES, "逾期不予受理"]), "\n".join(LINES))
    finalize_delivery(ir, tmp_path, PipelineConfig())
    [entry] = json.loads((outputs / "coverage.json").read_text())["blocks"]
    assert entry["documents"] is False
    assert entry["missing_lines"] == ["逾期不予受理"]


@pytest.mark.parametrize("text", ["", "   ", "-----"])
def test_nothing_to_deliver_is_covered(text):
    assert TextCoverage(["內容"]).covers(text)


TABLE = ("<table><tr><td>項目</td><td>輔導前</td><td>輔導後</td></tr>"
         "<tr><td>自有品牌營收</td><td>736 仟元</td><td>1,248 仟元</td></tr></table>")


def test_a_label_the_renderer_adds_is_not_lost_source_text():
    """A table's own document is titled by its caption; the check renders the table
    without one and got 「表格名稱：表格」, a line the source never had."""
    from app.pipeline.package_utils import semantic_table_to_text
    for language in ("zh-TW", "en"):
        delivered = semantic_table_to_text(TABLE, "表 3 營收預估", language)
        assert TextCoverage([delivered]).missing_lines(semantic_table_to_text(TABLE, None, language)) == []


def test_lines_already_supplemented_do_not_repeat_a_block(tmp_path):
    ir, outputs = _run(tmp_path, "\n".join([*LINES[:30], "逾期不予受理"]), "\n".join(LINES))
    ir.blocks.append(Block(block_id="b1", type=BlockType.TEXT, page_idx=0,
                           payload={"text": "\n".join([*LINES[30:], "逾期不予受理"])}))
    preserve_document_content(ir, tmp_path, PipelineConfig())
    main = (outputs / "documents/main.md").read_text()
    assert main.count("逾期不予受理") == 1
    assert main.count(LINES[40]) == 1
