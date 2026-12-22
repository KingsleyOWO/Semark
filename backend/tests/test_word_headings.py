"""Headings come from what the Word file says of itself: outline levels and its own contents page.

Only paragraphs in a style named Heading N were headings. 41 reports write chapters as plain
paragraphs, so most delivered a body without one heading although each lists its chapters.
"""
import json

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from app.adapters.word import parse_word_document


def _outline(target, level):
    node = OxmlElement("w:outlineLvl")
    node.set(qn("w:val"), str(level))
    target.get_or_add_pPr().append(node)


def _levels(document, tmp_path):
    path = tmp_path / "a.docx"
    document.save(path)
    result = parse_word_document(path, tmp_path / "out")
    assert result.success, result.error
    return [(i["text"], i["text_level"]) for i in json.loads(result.content_list_path.read_text())]


def _write(document, *lines):
    for line in lines:
        document.add_paragraph(line)


def test_an_outline_level_makes_a_heading(tmp_path):
    document = Document()
    _outline(document.add_paragraph("研究方法")._p, 1)
    _write(document, "本節說明研究方法。")
    assert _levels(document, tmp_path) == [("研究方法", 2), ("本節說明研究方法。", 0)]


def test_a_style_passes_its_level_to_the_styles_built_on_it(tmp_path):
    document = Document()
    base = document.styles.add_style("設定標題二", WD_STYLE_TYPE.PARAGRAPH)
    _outline(base.element, 2)
    built = document.styles.add_style("章節藍字", WD_STYLE_TYPE.PARAGRAPH)
    built.base_style = base
    on_heading = document.styles.add_style("自訂", WD_STYLE_TYPE.PARAGRAPH)
    on_heading.base_style = document.styles["Heading 1"]
    for style in ("設定標題二", "章節藍字", "自訂"):
        document.add_paragraph(f"{style}的標題", style=style)
    assert [level for _, level in _levels(document, tmp_path)] == [3, 3, 1]


def test_a_paragraph_marked_as_body_text_is_not_a_heading(tmp_path):
    document = Document()
    base = document.styles.add_style("設定標題二", WD_STYLE_TYPE.PARAGRAPH)
    _outline(base.element, 2)
    _outline(document.add_paragraph("一般內文", style="設定標題二")._p, 9)
    assert _levels(document, tmp_path) == [("一般內文", 0)]


def test_a_whole_paragraph_with_an_outline_level_stays_text(tmp_path):
    document = Document()
    text = "第一層是基本的保障，使用者通常會直接提出。" * 8
    _outline(document.add_paragraph(text)._p, 4)
    _outline(document.add_paragraph("本案已完成。")._p, 2)
    assert [level for _, level in _levels(document, tmp_path)] == [0, 0]


CONTENTS = ["目錄", "壹、申請緣起………………………03", "一、企業介紹…………………………03", "二、市場現況 ....................... 5",
            "貳、輔導作法………………………06", "一、量化效益說明…………………09"]


def test_the_contents_page_names_the_headings(tmp_path):
    document = Document()
    _write(document, *CONTENTS, "壹、申請緣起", "一、企業介紹", "本公司成立於一九九〇年。", "二、市場現況",
           "貳、輔導作法", "一、量化效益說明", "一、量化效益說明如下表所列")
    levels = _levels(document, tmp_path)
    assert [level for _, level in levels[:6]] == [0] * 6
    assert levels[6:] == [("壹、申請緣起", 1), ("一、企業介紹", 2), ("本公司成立於一九九〇年。", 0), ("二、市場現況", 2),
                          ("貳、輔導作法", 1), ("一、量化效益說明", 2), ("一、量化效益說明如下表所列", 0)]


def test_a_heading_reworded_since_is_found_by_its_number_and_place(tmp_path):
    document = Document()
    _write(document, "壹、申請緣起與業者發展現況…………………03", "一、企業介紹…………………03", "二、總預算表……………05",
           "貳、輔導作法……………06",
           "壹、申請緣起與業者需求", "一、企業介紹", "二、本公司產品包括食品與飲料", "二、總結算表", "貳、輔導作法")
    levels = dict(_levels(document, tmp_path)[4:])
    assert levels == {"壹、申請緣起與業者需求": 1, "一、企業介紹": 2, "二、本公司產品包括食品與飲料": 0,
                      "二、總結算表": 2, "貳、輔導作法": 1}


def test_a_reworded_heading_out_of_place_is_left_alone(tmp_path):
    document = Document()
    _write(document, "一、企業介紹……………03", "二、總預算表……………05", "三、結語……………06",
           "一、企業介紹", "三、結語", "二、總結算表")
    assert dict(_levels(document, tmp_path)[3:])["二、總結算表"] == 0


def test_contents_made_by_word_give_their_own_levels(tmp_path):
    document = Document()
    for level, text in ((1, "緒論\t1"), (2, "研究動機\t2"), (1, "結論\t9")):
        name = f"toc {level}"
        if name not in [s.name for s in document.styles]:
            document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        document.add_paragraph(text, style=name)
    _write(document, "緒論", "研究動機", "結論")
    assert _levels(document, tmp_path)[3:] == [("緒論", 1), ("研究動機", 2), ("結論", 1)]


def test_an_outline_level_wins_over_the_contents_page(tmp_path):
    document = Document()
    _write(document, "一、企業介紹……………03", "二、結語……………05")
    _outline(document.add_paragraph("一、企業介紹")._p, 2)
    _write(document, "二、結語")
    assert _levels(document, tmp_path)[2:] == [("一、企業介紹", 3), ("二、結語", 1)]


def test_a_price_list_with_dots_is_not_a_contents_page(tmp_path):
    document = Document()
    _write(document, "咖啡……………80", "咖啡", "紅茶")
    assert [level for _, level in _levels(document, tmp_path)] == [0, 0, 0]


def test_a_list_of_figures_makes_no_headings(tmp_path):
    document = Document()
    _write(document, "一、企業介紹……………03", "二、結語……………05", "圖 1 組織架構……………03", "表2 預算……………04",
           "一、企業介紹", "圖 1 組織架構", "表2 預算", "二、結語")
    assert [level for _, level in _levels(document, tmp_path)[4:]] == [1, 0, 0, 1]


def test_a_typed_contents_page_may_use_tabs(tmp_path):
    document = Document()
    _write(document, "壹、申請緣起\t6", "一、企業介紹\t6", "二、市場現況\t8", "壹、申請緣起", "一、企業介紹", "二、市場現況")
    assert [level for _, level in _levels(document, tmp_path)[3:]] == [1, 2, 2]


def test_levels_follow_the_kind_of_number_when_the_first_entry_is_broken(tmp_path):
    document = Document()
    _write(document, "一、企業介紹……………03", "二、市場現況……………05", "貳、輔導作法……………06", "一、量化效益……………07",
           "壹、申請緣起", "一、企業介紹", "二、市場現況", "貳、輔導作法", "一、量化效益")
    assert [level for _, level in _levels(document, tmp_path)[4:]] == [0, 2, 2, 1, 2]


def test_decimal_numbers_nest(tmp_path):
    document = Document()
    _write(document, "1. 緒論……………1", "1.1 動機……………1", "1.1.1 背景……………2", "2. 方法……………3",
           "1. 緒論", "1.1 動機", "1.1.1 背景", "2. 方法")
    assert [level for _, level in _levels(document, tmp_path)[4:]] == [1, 2, 3, 1]


def test_a_dotted_line_far_from_the_contents_page_is_not_part_of_it(tmp_path):
    document = Document()
    _write(document, "一、企業介紹……………03", "二、結語……………05", "一、企業介紹", "第一段。", "第二段。", "第三段。", "第四段。",
           "二、結語", "附註……………12")
    levels = dict(_levels(document, tmp_path)[2:])
    assert (levels["一、企業介紹"], levels["二、結語"]) == (1, 1)
