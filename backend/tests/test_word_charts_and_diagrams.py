"""Charts and SmartArt drawn by Word are read from the numbers and words the file stores.

Neither is a picture in the file, so nothing was exported for them: a revenue chart's nine
values and a 15-box method diagram reached no delivery.
"""
import json

import pytest
from docx import Document
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import parse_xml

from app.adapters.word import parse_word_document

C = 'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
D = 'xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram"'
W = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
     'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
     'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
     'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
     'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
     f'xmlns:v="urn:schemas-microsoft-com:vml" {A}')
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"


def _cache(kind, values, code="General"):
    points = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(values) if v is not None)
    fmt = f"<c:formatCode>{code}</c:formatCode>" if kind == "num" else ""
    return f'<c:{kind}Ref><c:f>x</c:f><c:{kind}Cache>{fmt}<c:ptCount val="{len(values)}"/>{points}</c:{kind}Cache></c:{kind}Ref>'


def _series(name, categories, values, code="General", cat="cat", val="val"):
    kind = "num" if all(str(c).isdigit() for c in categories) else "str"
    return (f'<c:ser><c:tx>{_cache("str", [name])}</c:tx><c:{cat}>{_cache(kind, categories)}</c:{cat}>'
            f'<c:{val}>{_cache("num", values, code)}</c:{val}></c:ser>')


def _title(text):
    return f"<c:title><c:tx><c:rich><a:p><a:r><a:t>{text}</a:t></a:r></a:p></c:rich></c:tx></c:title>"


def _chart(series, title="", plot="barChart", axes=""):
    return (f'<c:chartSpace {C} {A}><c:chart>{_title(title) if title else ""}<c:plotArea>'
            f'<c:{plot}>{series}</c:{plot}>{axes}</c:plotArea></c:chart></c:chartSpace>').encode()


def _add_part(document, name, kind, blob):
    part = Part(PackURI(name), "application/xml", blob, document.part.package)
    return document.part.relate_to(part, OFFICE + kind)


def _chart_xml(rid):
    return (f'<w:drawing><wp:inline><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            f'<c:chart {C} r:id="{rid}"/></a:graphicData></a:graphic></wp:inline></w:drawing>')


def _parse(document, tmp_path):
    path = tmp_path / "a.docx"
    document.save(path)
    result = parse_word_document(path, tmp_path / "out")
    assert result.success, result.error
    return json.loads(result.content_list_path.read_text()), result.stats


def _charted(tmp_path, blob, **kwargs):
    document = Document()
    document.add_paragraph("晴川拼圖營收概況")
    rid = _add_part(document, "/word/charts/chart1.xml", "chart", blob)
    document.add_paragraph()._p.append(parse_xml(f"<w:r {W}>{_chart_xml(rid)}</w:r>"))
    document.add_paragraph("結語")
    return _parse(document, tmp_path)


def _rows(item):
    from app.pipeline.package_utils import parse_html_table_grid
    return parse_html_table_grid(item["table_body"]).rows


def test_a_chart_is_delivered_as_the_table_it_draws_where_it_stands(tmp_path):
    items, stats = _charted(tmp_path, _chart(
        _series("營收", ["2023", "2024"], ["315564000", "325620000"], "#,##0")
        + _series("會員數", ["2023", "2024"], ["80112", "87662"], "#,##0"), "歷年營收"))
    assert [i["type"] for i in items] == ["text", "table", "text"]
    assert items[1]["table_caption"] == "歷年營收"
    assert _rows(items[1]) == [["項目", "營收", "會員數"], ["2023", "315,564,000", "80,112"],
                               ["2024", "325,620,000", "87,662"]]
    assert stats["chart_count"] == 1


@pytest.mark.parametrize("raw,code,shown", [
    ("0.1234", "0%", "12.34%"), ("0.30000000000000004", "General", "0.3"), ("1234.5", "#,##0", "1,234.5"),
    ("45292", "yyyy/m/d", "2024/01/01"), ("-1500", "#,##0", "-1,500"), ("n/a", "General", "n/a")])
def test_a_value_keeps_every_digit_the_file_stores(tmp_path, raw, code, shown):
    items, _ = _charted(tmp_path, _chart(_series("數值", ["甲"], [raw], code)))
    assert _rows(items[1])[1] == ["甲", shown]


def test_a_chart_does_not_renumber_the_tables(tmp_path):
    document = Document()
    rid = _add_part(document, "/word/charts/chart1.xml", "chart", _chart(_series("營收", ["2024"], ["5"])))
    document.add_paragraph()._p.append(parse_xml(f"<w:r {W}>{_chart_xml(rid)}</w:r>"))
    document.add_table(1, 1).cell(0, 0).text = "內容"
    items, _ = _parse(document, tmp_path)
    assert [i["table_caption"] for i in items] == ["Word 圖表 1", "Word 表格 1"]


def test_one_unnamed_series_is_called_a_value(tmp_path):
    items, _ = _charted(tmp_path, _chart(_series("", ["甲"], ["3"]), "會員數"))
    assert _rows(items[1]) == [["項目", "數值"], ["甲", "3"]]


def test_a_missing_point_stays_empty_and_moves_no_other_value(tmp_path):
    items, _ = _charted(tmp_path, _chart(_series("營收", ["一月", "二月", "三月"], ["10", None, "30"])))
    assert _rows(items[1])[1:] == [["一月", "10"], ["二月", ""], ["三月", "30"]]


def test_scatter_points_keep_both_coordinates(tmp_path):
    items, _ = _charted(tmp_path, _chart(
        _series("甲牌", ["3", "5"], ["7", "9"], cat="xVal", val="yVal")
        + _series("乙牌", ["4"], ["1"], cat="xVal", val="yVal"), plot="scatterChart"))
    assert _rows(items[1]) == [["數列", "X", "Y"], ["甲牌", "3", "7"], ["甲牌", "5", "9"], ["乙牌", "4", "1"]]


def test_series_with_different_categories_are_not_forced_into_one_table(tmp_path):
    items, _ = _charted(tmp_path, _chart(_series("甲", ["北", "中"], ["1", "2"]) + _series("乙", ["南"], ["3"])))
    assert _rows(items[1]) == [["數列", "項目", "數值"], ["甲", "北", "1"], ["甲", "中", "2"], ["乙", "南", "3"]]


def test_axis_titles_are_kept(tmp_path):
    items, _ = _charted(tmp_path, _chart(_series("營收", ["2024"], ["5"]), "成長",
                                         axes=f"<c:catAx>{_title('年度')}</c:catAx><c:valAx>{_title('新臺幣千元')}</c:valAx>"))
    assert items[1]["table_footnote"] == ["座標軸：年度、新臺幣千元"]


def test_a_chart_in_a_text_box_is_read_once(tmp_path):
    document = Document()
    rid = _add_part(document, "/word/charts/chart1.xml", "chart", _chart(_series("營收", ["2024"], ["5"]), "成長"))
    box = f"<w:txbxContent><w:p><w:r>{_chart_xml(rid)}</w:r></w:p></w:txbxContent>"
    document.add_paragraph()._p.append(parse_xml(
        f"<w:r {W}><mc:AlternateContent><mc:Choice Requires='wps'><w:drawing><wps:txbx>{box}</wps:txbx></w:drawing></mc:Choice>"
        f"<mc:Fallback><w:pict><v:textbox>{box}</v:textbox></w:pict></mc:Fallback></mc:AlternateContent></w:r>"))
    items, _ = _parse(document, tmp_path)
    assert [i["type"] for i in items] == ["table"]


def test_a_chart_in_a_table_cell_follows_that_table(tmp_path):
    document = Document()
    rid = _add_part(document, "/word/charts/chart1.xml", "chart", _chart(_series("營收", ["2024"], ["5"]), "成長"))
    table = document.add_table(1, 2)
    table.cell(0, 0).text = "圖表"
    table.cell(0, 1).paragraphs[0]._p.append(parse_xml(f"<w:r {W}>{_chart_xml(rid)}</w:r>"))
    items, _ = _parse(document, tmp_path)
    assert [i.get("table_caption") for i in items][1:] == ["成長"]


def test_a_chart_that_cannot_be_read_does_not_cost_the_document(tmp_path):
    items, stats = _charted(tmp_path, b"<c:chartSpace")
    assert [i["type"] for i in items] == ["text", "text"]
    assert stats["unread_drawings"] == ["/word/charts/chart1.xml"]


def _diagram(tmp_path, nodes, links):
    """``nodes`` id -> text, ``links`` (parent, child, order)."""
    points = '<dgm:pt modelId="0" type="doc"/>' + "".join(
        f'<dgm:pt modelId="{i}"><dgm:t><a:p><a:r><a:t>{t}</a:t></a:r></a:p></dgm:t></dgm:pt>' for i, t in nodes.items())
    points += '<dgm:pt modelId="99" type="pres"/><dgm:pt modelId="98" type="parTrans"><dgm:t><a:p/></dgm:t></dgm:pt>'
    lines = "".join(f'<dgm:cxn modelId="{n}" srcId="{a}" destId="{b}" srcOrd="{o}" destOrd="0"/>'
                    for n, (a, b, o) in enumerate(links, 200))
    lines += '<dgm:cxn modelId="300" type="presOf" srcId="1" destId="99" srcOrd="0" destOrd="0"/>'
    blob = f"<dgm:dataModel {D} {A}><dgm:ptLst>{points}</dgm:ptLst><dgm:cxnLst>{lines}</dgm:cxnLst></dgm:dataModel>"
    document = Document()
    document.add_paragraph("研究方法")
    rid = _add_part(document, "/word/diagrams/data1.xml", "diagramData", blob.encode())
    document.add_paragraph()._p.append(parse_xml(
        f'<w:r {W}><w:drawing><wp:inline><a:graphic><a:graphicData uri="x"><dgm:relIds {D} r:dm="{rid}"/>'
        f"</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"))
    items, stats = _parse(document, tmp_path)
    assert stats["diagram_count"] == 1
    return [i["text"] for i in items]


def test_a_diagram_says_which_box_belongs_to_which(tmp_path):
    texts = _diagram(tmp_path, {1: "現況診斷", 2: "門市訪談", 3: "問卷調查", 4: "品牌管理", 5: "釐清定位", 6: "命名"},
                     [("0", 4, 1), ("0", 1, 0), (1, 3, 1), (1, 2, 0), (4, 5, 0), (5, 6, 0)])
    assert texts == ["研究方法", "現況診斷：門市訪談、問卷調查", "品牌管理：釐清定位", "品牌管理／釐清定位：命名"]


def test_a_row_of_boxes_is_read_in_order(tmp_path):
    assert _diagram(tmp_path, {1: "申請", 2: "審查", 3: "核定"}, [("0", 2, 1), ("0", 1, 0), ("0", 3, 2)]) == [
        "研究方法", "申請、審查、核定"]


def test_boxes_whose_words_hold_commas_stay_apart(tmp_path):
    assert _diagram(tmp_path, {1: "目標", 2: "紙、布", 3: "木"}, [("0", 1, 0), (1, 2, 0), (1, 3, 1)]) == [
        "研究方法", "目標：紙、布；木"]
