"""Each picture of a Word file is parsed with the size the file displays it at.

A page drawn from the file clips a picture to a frame of that size, which is how a review finds
where on the page a picture is (2026-12-24: a line printed inside a slide Word kept as a drawing
was reported as nobody's, for want of knowing the slide's place).
"""

import json

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm
from PIL import Image

from app.adapters.word import parse_word_document
from app.models.document_ir import BlockType
from app.pipeline.stages.normalize import NormalizeStage

GROUP = "{http://schemas.microsoft.com/office/word/2010/wordprocessingGroup}wgp"


def _picture(tmp_path, name="slide.png"):
    path = tmp_path / name
    Image.new("RGB", (64, 36), "navy").save(path)
    return path


def _parsed(tmp_path, build):
    document = Document()
    build(document)
    source = tmp_path / "report.docx"
    document.save(source)
    parsed = parse_word_document(source, tmp_path / "parse")
    assert parsed.success
    return json.loads(parsed.content_list_path.read_text())


def _pictures(tmp_path, build):
    return [item["metadata"] for item in _parsed(tmp_path, build) if item["type"] == "image"]


def test_a_picture_is_parsed_with_the_size_it_is_displayed_at(tmp_path):
    slide = _picture(tmp_path)

    def build(document):
        document.add_paragraph("活動成果如下圖。")
        document.add_paragraph().add_run().add_picture(str(slide), width=Cm(16), height=Cm(9))
    [picture] = _pictures(tmp_path, build)

    assert picture["extent"] == [453.5, 255.1]  # points


def test_a_floating_picture_is_parsed_with_its_size_too(tmp_path):
    slide = _picture(tmp_path)

    def build(document):
        inline = document.add_paragraph().add_run().add_picture(str(slide), width=Cm(10), height=Cm(5))._inline
        inline.tag = qn("wp:anchor")
        for tag, frame in (("positionH", "column"), ("positionV", "paragraph")):
            position = OxmlElement("wp:" + tag)
            position.set("relativeFrom", frame)
            offset = OxmlElement("wp:posOffset")
            offset.text = "0"
            position.append(offset)
            inline.insert(0, position)
    [picture] = _pictures(tmp_path, build)

    assert picture["extent"] == [283.5, 141.7]


def test_pictures_in_a_table_cell_and_in_a_first_page_header_are_parsed_with_their_sizes(tmp_path):
    slide = _picture(tmp_path)

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(slide), width=Cm(4), height=Cm(2))
        document.add_paragraph("門市照片")
        cell = document.add_table(rows=1, cols=2).cell(0, 1)
        cell.paragraphs[0].add_run().add_picture(str(slide), width=Cm(6), height=Cm(3))
    header, in_cell = _pictures(tmp_path, build)

    assert header["extent"] == [113.4, 56.7] and header["part"].startswith("/word/header")
    assert in_cell["extent"] == [170.1, 85.0] and in_cell["cell_path"]


def test_a_picture_inside_a_group_has_no_size_of_its_own(tmp_path):
    slide = _picture(tmp_path)

    def build(document):
        # The frame Word sizes is the whole group's: other shapes of the group are drawn in it too.
        inline = document.add_paragraph().add_run().add_picture(str(slide), width=Cm(10), height=Cm(5))._inline
        data = inline.find(qn("a:graphic")).find(qn("a:graphicData"))
        group = data.makeelement(GROUP, {})
        for child in list(data):
            group.append(child)
        data.append(group)
    [picture] = _pictures(tmp_path, build)

    assert "extent" not in picture


def test_the_size_reaches_the_picture_block_the_review_is_given(tmp_path):
    slide = _picture(tmp_path)

    def build(document):
        document.add_paragraph("活動成果如下圖。")
        document.add_paragraph().add_run().add_picture(str(slide), width=Cm(16), height=Cm(9))
    blocks = [NormalizeStage()._parse_block(item, index) for index, item in enumerate(_parsed(tmp_path, build))]

    [picture] = [block for block in blocks if block.type == BlockType.IMAGE]
    assert picture.payload["word_source"]["extent"] == [453.5, 255.1]
