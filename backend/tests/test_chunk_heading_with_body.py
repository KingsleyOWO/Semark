"""A heading is delivered with the text it heads, also where a long section is cut.

Once Word chapters became headings, 98 of 2,856 chunks of 41 reports held only a title:
the table under it was too long to join it, so the title was cut off on its own.
"""
import pytest

from app.config import PipelineConfig
from app.models.document_ir import Block, BlockType, DocumentIR, EngineInfo, PageInfo, SourceInfo
from app.pipeline.stages.chunk import ChunkStage


def _document(*blocks):
    return DocumentIR(
        doc_id="doc", run_id="run", page_kind="logical",
        source=SourceInfo(path="report.docx", ext="docx", sha256="s", size_bytes=1),
        engine=EngineInfo(backend="native", method="auto"), pages=[PageInfo(page_idx=0)],
        blocks=[Block(block_id=f"b{i}", type=BlockType.TEXT, page_idx=0, payload={"text": text, "text_level": level})
                for i, (text, level) in enumerate(blocks)])


async def _chunks(tmp_path, *blocks):
    (tmp_path / "outputs").mkdir()
    result = await ChunkStage(PipelineConfig()).run("doc", "run", _document(*blocks), tmp_path)
    assert result.success, result.error
    return [c.content for c in result.chunks]


def _body(name, repeat=70):
    return "".join(f"{name}第{i}項成果已依計畫完成並送交核定。" for i in range(repeat))


def _title_only(content):
    return all(line.startswith("#") or line.endswith("（續）") for line in content.splitlines() if line.strip())


@pytest.mark.asyncio
async def test_a_title_stays_with_a_body_too_long_to_join_it(tmp_path):
    contents = await _chunks(tmp_path, ("二、質化效益說明", 2), (_body("甲"), 0), (_body("乙"), 0))
    assert not [c for c in contents if _title_only(c)]
    assert "二、質化效益說明" in contents[0] and "甲第0項" in contents[0]


@pytest.mark.asyncio
async def test_a_title_at_the_cut_goes_with_the_text_after_it(tmp_path):
    contents = await _chunks(tmp_path, ("壹、總論", 1), ("前言。", 0), ("一、量化效益", 2), ("（一）營收", 3), (_body("丙"), 0))
    assert not [c for c in contents if _title_only(c)]
    [first] = [c for c in contents if "丙第0項" in c]
    assert "## 一、量化效益" in first and "### （一）營收" in first
    joined = "\n".join(contents)
    assert joined.count("## 一、量化效益\n") == 1
    assert "前言。" in joined


@pytest.mark.asyncio
@pytest.mark.parametrize("blocks", [
    [(_body("甲"), 0), ("", 0)], [(_body("甲"), 0), ("", 0), (_body("乙"), 0)], [("", 0), (_body("甲"), 0), (_body("乙"), 0)]])
async def test_a_block_without_text_does_not_become_a_chunk_of_its_path_alone(tmp_path, blocks):
    contents = await _chunks(tmp_path, ("二、質化效益說明", 2), *blocks)
    assert not [c for c in contents if _title_only(c)]
