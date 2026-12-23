"""An over-long chunk is cut where a sentence ends, and never between a figure and its unit.

In a 61-page report (2026-12-23) a part ended in a bare figure, as in 「…市場規模達 2600 」, and the next began in the middle
of the sentence before: the cut took the last space in reach, and that text puts a space on either
side of every number. Nothing was lost (parts overlap by 32 characters), but a part that ends in a
bare figure reads as another number, and its sentence end was 30 characters back.
"""
import re

import pytest

from app.config import PipelineConfig
from app.models.document_ir import Block, BlockType
from app.pipeline.autonomous_delivery import DeliveredBlockEvidence
from app.pipeline.stages.chunk import ChunkStage

SENTENCES = "晴空茶坊所在的茶飲市場規模達 2600 萬元，門市數已超過 300 家。" * 40
NO_SENTENCE_END = "門市 300 家 營收 2600 萬元 會員 25 萬人 " * 60
NO_SPACE = "營收2600萬元會員25萬人門市300家" * 120
ENGLISH = "The shop sold 105 cups of tea on Monday. " * 40


def _parts(text, limit=64):
    stage = ChunkStage(PipelineConfig())
    stage.package_config.chunk_max_tokens = limit
    chunk = stage._create_chunk("whole", "doc", "run", "rag", [
        Block(block_id="a", type=BlockType.TEXT, page_idx=0, payload={"text": text})])
    pieces = [piece.to_dict() for piece in stage._bound_chunks([chunk])]
    assert len(pieces) > 2
    return pieces


def test_a_part_ends_where_a_sentence_ends():
    for piece in _parts(SENTENCES)[:-1]:
        assert piece["content"].endswith("。"), piece["content"][-30:]


def test_an_english_part_ends_where_a_sentence_ends():
    for piece in _parts(ENGLISH)[:-1]:
        assert piece["content"].rstrip().endswith("."), piece["content"][-30:]


@pytest.mark.parametrize("text", [NO_SENTENCE_END, NO_SPACE], ids=["spaced", "unspaced"])
def test_where_no_sentence_ends_a_figure_is_not_parted_from_its_unit(text):
    for piece in _parts(text)[:-1]:
        assert not re.search(r"\d\s*$", piece["content"]), piece["content"][-30:]


@pytest.mark.parametrize("text", [SENTENCES, NO_SENTENCE_END, NO_SPACE, ENGLISH], ids=["sentences", "spaced", "unspaced", "english"])
def test_the_parts_still_hold_every_character_and_prove_their_block(text):
    pieces = _parts(text)

    assert DeliveredBlockEvidence(pieces).covers("a", text)
    assert not DeliveredBlockEvidence(pieces[:-1]).covers("a", text)


def test_a_figure_longer_than_a_part_is_still_cut_somewhere():
    pieces = _parts("7" * 4000)

    assert "".join(p["content"][:1] for p in pieces) and DeliveredBlockEvidence(pieces).covers("a", "7" * 4000)


def test_a_sentence_end_early_in_a_part_does_not_end_it():
    # Cutting there would leave a part with one short sentence and push everything else on.
    first = _parts("晴空茶坊簡介。" + NO_SENTENCE_END)[0]["content"]

    assert len(first) > 60, first


def test_a_decimal_point_is_not_where_a_sentence_ends():
    for piece in _parts("Revenue grew 12.5 percent and margin 3.25 percent while " * 40)[:-1]:
        assert not re.search(r"\d\.\s*$", piece["content"]), piece["content"][-30:]


def test_where_no_sentence_ends_a_word_is_not_cut_in_two():
    for piece in _parts("anniversary celebration discount membership oolong " * 40)[:-1]:
        assert piece["content"].endswith(" "), piece["content"][-30:]
