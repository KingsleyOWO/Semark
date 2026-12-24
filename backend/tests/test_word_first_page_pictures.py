"""A picture a section draws once, in the header or footer of its first page, is content of that page.

38 of 41 reports (2026-12-24) keep a picture there, such as the emblem on a cover. The parser read
the document body only: the picture reached no delivery, and the review found one picture more on
the page than had been parsed. A header or footer that runs through a section stays page furniture.
"""

import hashlib
import json

import fitz
from docx import Document
from PIL import Image

from app.adapters.word import parse_word_document
from app.pipeline.stages.normalize import NormalizeStage
from app.pipeline.word_mapping import word_image_matches


def _picture(tmp_path, name="emblem.png", colour="green", size=(48, 40)):
    path = tmp_path / name
    Image.new("RGB", size, colour).save(path)
    return path


def _report(tmp_path, build):
    document = Document()
    build(document)
    source = tmp_path / "report.docx"
    document.save(source)
    parsed = parse_word_document(source, tmp_path / "parse")
    assert parsed.success
    return source, parsed, json.loads(parsed.content_list_path.read_text())


def _kinds(items):
    return [item["text"] if item["type"] == "text" else item["type"] for item in items]


def test_a_picture_in_the_first_page_header_is_parsed_ahead_of_the_page_it_is_drawn_on(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
        document.add_paragraph("一、計畫概述")
    _, parsed, items = _report(tmp_path, build)

    assert _kinds(items) == ["image", "結案報告書", "一、計畫概述"]
    assert parsed.stats["image_count"] == 1
    assert items[0]["img_caption"] == ["頁首圖片"] and items[0]["metadata"]["caption_is_context"]
    exported = parsed.content_list_path.parent / items[0]["img_path"]
    assert Image.open(exported).size == (48, 40)
    assert items[0]["metadata"]["image_sha256"] == hashlib.sha256(exported.read_bytes()).hexdigest()


def test_a_picture_in_the_first_page_footer_is_parsed_too(tmp_path):
    seal = _picture(tmp_path, "seal.png", "red")

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_footer.paragraphs[0].add_run().add_picture(str(seal))
        document.add_paragraph("結案報告書")
    _, _, items = _report(tmp_path, build)

    assert _kinds(items) == ["image", "結案報告書"]
    assert items[0]["img_caption"] == ["頁尾圖片"]


def test_a_picture_in_a_header_that_runs_through_the_section_stays_page_furniture(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.sections[0].header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
    _, parsed, items = _report(tmp_path, build)

    assert _kinds(items) == ["結案報告書"] and parsed.stats["image_count"] == 0


def test_a_first_page_header_its_section_does_not_use_is_not_parsed(tmp_path):
    # Word keeps the header in the file when "different first page" is switched off again.
    emblem = _picture(tmp_path)

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.sections[0].different_first_page_header_footer = False
        document.add_paragraph("結案報告書")
    _, _, items = _report(tmp_path, build)

    assert _kinds(items) == ["結案報告書"]


def test_a_later_sections_first_page_picture_is_parsed_where_that_section_starts(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.add_paragraph("結案報告書")
        section = document.add_section()
        section.different_first_page_header_footer = True
        section.first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("一、計畫概述")
    _, _, items = _report(tmp_path, build)

    assert _kinds(items) == ["結案報告書", "image", "一、計畫概述"]


def test_a_section_drawing_the_first_page_header_of_the_one_before_it_has_the_picture_again(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
        document.add_section()  # with no header of its own, a section takes over the one before it
        document.add_paragraph("一、計畫概述")
    _, parsed, items = _report(tmp_path, build)

    assert _kinds(items) == ["image", "結案報告書", "image", "一、計畫概述"]
    assert items[0]["img_path"] == items[2]["img_path"]


def test_a_section_with_a_first_page_picture_and_no_text_still_has_its_picture(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.add_paragraph("結案報告書")
        section = document.add_section()
        section.different_first_page_header_footer = True
        section.first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
    _, _, items = _report(tmp_path, build)

    assert _kinds(items) == ["結案報告書", "image"]


def test_pictures_of_two_first_page_headers_are_not_taken_for_each_other(tmp_path):
    # Every part of a Word file numbers what it refers to from one: both headers call their picture the same.
    emblem, seal = _picture(tmp_path), _picture(tmp_path, "seal.png", "red", (30, 30))

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
        section = document.add_section()
        section.first_page_header.is_linked_to_previous = False
        section.first_page_header.paragraphs[0].add_run().add_picture(str(seal))
        document.add_paragraph("一、計畫概述")
    _, parsed, items = _report(tmp_path, build)

    pictures = [item for item in items if item["type"] == "image"]
    assert [item["metadata"]["rel_id"] for item in pictures] == ["rId1", "rId1"]
    sizes = [Image.open(parsed.content_list_path.parent / item["img_path"]).size for item in pictures]
    assert sizes == [(48, 40), (30, 30)]
    assert pictures[0]["metadata"]["image_sha256"] != pictures[1]["metadata"]["image_sha256"]


def test_a_picture_in_the_body_keeps_its_own_file_beside_one_in_a_header(tmp_path):
    emblem, chart = _picture(tmp_path), _picture(tmp_path, "chart.png", "blue", (60, 30))

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
        document.add_picture(str(chart))
    _, parsed, items = _report(tmp_path, build)

    assert _kinds(items) == ["image", "結案報告書", "image"]
    assert "part" not in items[2]["metadata"]
    sizes = [Image.open(parsed.content_list_path.parent / items[i]["img_path"]).size for i in (0, 2)]
    assert sizes == [(48, 40), (60, 30)]


def test_a_first_page_header_picture_is_found_on_the_page_that_paints_it(tmp_path):
    emblem = _picture(tmp_path)

    def build(document):
        document.sections[0].different_first_page_header_footer = True
        document.sections[0].first_page_header.paragraphs[0].add_run().add_picture(str(emblem))
        document.add_paragraph("結案報告書")
    source, _, items = _report(tmp_path, build)
    blocks = [NormalizeStage()._parse_block(item, index) for index, item in enumerate(items)]
    rendered = tmp_path / "rendered.pdf"
    with fitz.open() as pdf:
        pdf.new_page().insert_image(fitz.Rect(20, 20, 68, 60), filename=str(emblem))
        pdf.new_page()
        pdf.save(rendered)

    matches = word_image_matches(blocks, source, rendered, evidence_dir=tmp_path)

    assert matches[blocks[0].block_id][0]["page_idx"] == 0
    assert (tmp_path / ("word-image-" + blocks[0].payload["word_source"]["image_sha256"] + ".png")).is_file()
