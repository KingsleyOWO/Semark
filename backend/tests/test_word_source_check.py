"""The delivery is checked against the Word file itself, not against what the parser made of it.

Every other check starts from the parsed blocks, so a text the parser never read (a chart, a
footnote, a text box) was missing without a word about it. This one reads the file's XML on
its own, with none of the parser's code.
"""
import json

import pytest
from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import parse_xml

from app.config import PipelineConfig
from app.models.document_ir import Block, BlockType, DocumentIR, EngineInfo, PageInfo, SourceInfo
from app.pipeline.final_delivery import finalize_delivery
from app.pipeline.word_source_check import check_word_source

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
      'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"')


def _save(document, tmp_path):
    path = tmp_path / "original.docx"
    document.save(path)
    return path


def _note_part(document, kind, body, relation):
    part = Part(PackURI(f"/word/{kind}s.xml"), "application/xml",
                f"<w:{kind}s {NS}>{body}</w:{kind}s>".encode(), document.part.package)
    document.part.relate_to(part, relation)


def _missing(result):
    return [(item["kind"], item["text"]) for item in result["missing"]]


def test_each_kind_of_text_is_looked_for(tmp_path):
    document = Document()
    document.add_paragraph("晴川拼圖年度成果")
    document.add_table(1, 1).cell(0, 0).text = "通路拓展至三家"
    paragraph = document.add_paragraph("市場規模成長")
    paragraph._p.append(parse_xml(f'<w:r {NS}><w:footnoteReference w:id="2"/></w:r>'))
    _note_part(document, "footnote", '<w:footnote w:id="2"><w:p><w:r><w:t>晴諾米研究</w:t></w:r></w:p></w:footnote>'
               '<w:footnote w:id="3"><w:p><w:r><w:t>沒有引用的註腳</w:t></w:r></w:p></w:footnote>', RT.FOOTNOTES)
    document.add_paragraph()._p.append(parse_xml(
        f"<w:r {NS}><mc:AlternateContent><mc:Choice Requires='wps'><wps:txbx><w:txbxContent><w:p><w:r><w:t>合約編號甲</w:t></w:r></w:p>"
        "</w:txbxContent></wps:txbx></mc:Choice><mc:Fallback><w:txbxContent><w:p><w:r><w:t>合約編號甲</w:t></w:r></w:p>"
        "</w:txbxContent></mc:Fallback></mc:AlternateContent></w:r>"))
    result = check_word_source(_save(document, tmp_path), [])
    assert result["checked"] is True
    assert _missing(result) == [("body", "晴川拼圖年度成果"), ("table", "通路拓展至三家"), ("body", "市場規模成長"),
                                ("text_box", "合約編號甲"), ("footnote", "晴諾米研究")]
    delivered = ["晴川拼圖年度成果\n\n市場規模成長\n\n註1：晴諾米研究\n\n**合約編號甲**", "第 1 欄：通路拓展至三家"]
    assert check_word_source(tmp_path / "original.docx", delivered) == {
        "checked": True, "texts": 5, "missing": [], "left_out": {}}


def test_charts_and_diagrams_are_looked_for(tmp_path):
    from test_word_charts_and_diagrams import OFFICE, _chart, _series
    document = Document()
    part = Part(PackURI("/word/charts/chart1.xml"), "application/xml",
                _chart(_series("營收", ["北區"], ["325620000"], "#,##0"), "歷年營收"), document.part.package)
    document.part.relate_to(part, OFFICE + "chart")
    path = _save(document, tmp_path)
    assert _missing(check_word_source(path, ["歷年營收 營收"])) == [("chart", "北區"), ("chart", "325620000")]
    assert check_word_source(path, ["歷年營收｜營收｜北區｜325,620,000"])["missing"] == []


def test_text_left_out_on_purpose_is_counted_not_reported(tmp_path):
    document = Document()
    document.add_paragraph("內文")
    document.sections[0].header.paragraphs[0].text = "頁首公司名稱"
    _note_part(document, "comment", '<w:comment w:id="1"><w:p><w:r><w:t>請改寫這段</w:t></w:r></w:p></w:comment>', RT.COMMENTS)
    result = check_word_source(_save(document, tmp_path), ["內文"])
    assert result["missing"] == []
    assert result["left_out"] == {"header": 1, "comment": 1}


def test_deleted_text_and_field_codes_are_no_text(tmp_path):
    document = Document()
    document.add_paragraph("總額 300,000 元")._p.append(parse_xml(
        f'<w:del {NS} w:id="1" w:author="a"><w:r><w:delText>600,000</w:delText></w:r></w:del>'))
    document.add_paragraph()._p.append(parse_xml(f"<w:r {NS}><w:instrText>TOC \\o 1-3</w:instrText></w:r>"))
    assert check_word_source(_save(document, tmp_path), ["總額 300,000 元"])["missing"] == []


def test_a_changed_character_is_reported_and_taiwan_spelling_is_not(tmp_path):
    document = Document()
    document.add_paragraph("智慧加注系統布建實績")
    document.add_paragraph("爲客户設計手册")
    path = _save(document, tmp_path)
    assert check_word_source(path, ["智慧加注系統布建實績", "為客戶設計手冊"])["missing"] == []
    assert _missing(check_word_source(path, ["智慧加註系統布建實績", "為客戶設計手冊"])) == [("body", "智慧加注系統布建實績")]


def test_a_file_that_cannot_be_read_is_said_to_be_unchecked(tmp_path):
    path = tmp_path / "original.docx"
    path.write_bytes(b"not a zip")
    assert check_word_source(path, [])["checked"] is False
    assert check_word_source(tmp_path / "gone.docx", [])["checked"] is False


@pytest.mark.parametrize("delivered,ok", [("晴川拼圖年度成果", True), ("晴川拼圖", False)])
def test_the_delivery_reports_what_the_file_has_and_it_lacks(tmp_path, delivered, ok):
    document = Document()
    document.add_paragraph("晴川拼圖")
    if not ok:
        document.add_paragraph("解析器沒讀到的段落")
    run = tmp_path / "run"
    (run / "outputs/documents").mkdir(parents=True)
    (run / "outputs/documents/main.md").write_text(delivered)
    (run / "outputs/documents_index.json").write_text(json.dumps([{"document_id": "main", "kind": "main", "file": "main.md"}]))
    (run / "outputs/chunks.jsonl").write_text(json.dumps(
        {"chunk_id": "c0", "block_ids": ["b0"], "page_indices": [0], "content": delivered}))
    ir = DocumentIR(doc_id="doc", run_id="run", page_kind="logical",
                    source=SourceInfo(path="report.docx", ext="docx", sha256="s", size_bytes=1),
                    engine=EngineInfo(backend="native", method="auto"), pages=[PageInfo(page_idx=0)],
                    blocks=[Block(block_id="b0", type=BlockType.TEXT, page_idx=0, payload={"text": "晴川拼圖"})])
    finalize_delivery(ir, run, PipelineConfig(), source_path=_save(document, tmp_path))
    gate = json.loads((run / "outputs/quality_gate.json").read_text())
    issues = [i for i in gate["issues"] if i["code"] == "final_source_text_missing"]
    coverage = json.loads((run / "outputs/coverage.json").read_text())
    if ok:
        assert issues == [] and coverage["word_source"]["missing"] == []
    else:
        assert issues[0]["evidence"]["texts"] == ["解析器沒讀到的段落"]
        assert gate["stats"]["final_coverage"]["missing_source_texts"] == 1
        assert coverage["word_source"]["missing"][0]["text"] == "解析器沒讀到的段落"
