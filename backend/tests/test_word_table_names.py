"""A Word table is named by a line that names it, not by any nearby line holding the character 表.

In a 61-page report (2026-12-23) two tables were delivered as 「表格名稱：填表日期：…」 (the form's date
line: 填表 holds the character) and three as 「表格名稱：由下表可知，…」 (the sentence that discusses
the table). The name heads the table's own document and each of its chunks, so a wrong one misleads
every search that reaches the table. A table nothing names keeps its numbered placeholder.
"""
import json

import pytest
from docx import Document

from app.adapters.word import parse_word_document


def _names(tmp_path, *paragraphs_before):
    """The names of one table per given list of paragraphs written above it."""
    document = Document()
    for paragraphs in paragraphs_before:
        for line in paragraphs:
            document.add_paragraph(line)
        table = document.add_table(rows=2, cols=2)
        for cell, value in zip(table._cells, ["門市", "備貨量", "站前店", "200 盒"]):
            cell.text = value
    path = tmp_path / "a.docx"
    document.save(path)
    result = parse_word_document(path, tmp_path / "out")
    assert result.success, result.error
    return [item["table_caption"] for item in json.loads(result.content_list_path.read_text()) if item["type"] == "table"]


@pytest.mark.parametrize("line", [
    "填表日期：115年3月8日",
    "填表人：林店長",
    "表單編號：A-012",
    "製表單位：營運部",
])
def test_a_field_of_a_form_is_not_a_tables_name(tmp_path, line):
    assert _names(tmp_path, [line]) == ["Word 表格 1"]


@pytest.mark.parametrize("line", [
    "本表列出各門市三月份的備貨量，單位為盒。",
    "由下表可知，站前店的茶包備貨量最高。",
    "各門市的備貨量整理如下表：",
    "備貨量詳見表 2",
    "如上表所示各門市備貨量差異不大",
])
def test_a_sentence_that_points_at_a_table_is_not_its_name(tmp_path, line):
    assert _names(tmp_path, [line]) == ["Word 表格 1"]


@pytest.mark.parametrize("line", [
    "表 1 門市備貨一覽表",
    "表2：各門市備貨量",
    "一、經費分攤簡表",
    "門市備貨一覽表(115年3月)",
    "附件二：門市清單",
    "門市備貨一覽表：單位為盒",
    "Table 2. Stock by shop",
    "Table 3: Stock, by shop",
])
def test_a_line_that_names_a_table_still_does(tmp_path, line):
    assert _names(tmp_path, [line]) == [line]


def test_a_name_further_up_is_found_past_a_form_field(tmp_path):
    assert _names(tmp_path, ["表 1 門市備貨一覽表", "填表日期：115年3月8日"]) == ["表 1 門市備貨一覽表"]


def test_each_unnamed_table_keeps_its_own_number(tmp_path):
    assert _names(tmp_path, ["填表日期：115年3月8日"], ["由下表可知，站前店的備貨量最高。"]) == ["Word 表格 1", "Word 表格 2"]


def test_a_line_that_does_not_speak_of_a_table_is_not_its_name(tmp_path):
    assert _names(tmp_path, ["各門市負責人與備貨量"]) == ["Word 表格 1"]


def test_a_paragraph_is_too_long_to_be_a_name(tmp_path):
    assert _names(tmp_path, ["表 1 " + "門市備貨與負責人" * 13]) == ["Word 表格 1"]
