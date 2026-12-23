"""Several pages are audited at once, while the review's time stays the time on the clock."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image
from test_document_review import AuditModel, fixture

from app.config import AgenticConfig, PipelineConfig, VLMApiMode, VLMConfig
from app.models.document_ir import Block, BlockType
from app.pipeline import image_source_review
from app.pipeline.document_review import DocumentReview, PageReview


class SlowAudit(AuditModel):
    """Counts how many requests the server holds at the same moment."""
    def __init__(self, seconds=0.05, **kwargs):
        super().__init__(**kwargs)
        self.seconds, self.running, self.most = seconds, 0, 0

    async def query(self, *args):
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            await asyncio.sleep(self.seconds)
            return await super().query(*args)
        finally:
            self.running -= 1


def cfg(api_mode=VLMApiMode.OPENAI, **values):
    return PipelineConfig(agentic=AgenticConfig(**values), review_vlm=VLMConfig(api_mode=api_mode))


def owner_with_state(tmp_path, model, **limits):
    owner = DocumentReview(cfg(), model, model)
    owner.state_path = tmp_path / "state.json"
    owner.state = {"usage": {"seconds": 0, "model_calls": 0, "tokens": 0}, "calls": [], "pages": {}}
    owner.limits = AgenticConfig(**limits)
    return owner


async def running(model, count):
    async with asyncio.timeout(2):
        while model.running < count:
            await asyncio.sleep(0.005)


AUDIT = {"block_id": "b0", "required_block_ids": ["b0"]}


@pytest.mark.asyncio
async def test_pages_are_audited_several_at_a_time_and_each_exactly_once(tmp_path):
    ir, source = fixture(tmp_path, pages=9)
    model = SlowAudit()
    _, report = await DocumentReview(cfg(review_concurrency=4), model, model).run(ir, tmp_path, source_path=source)
    assert model.most == 4
    assert sorted(p["page_idx"] for _, p, _ in model.calls) == list(range(9))
    assert [p["page_idx"] for p in report["pages"]] == list(range(9))
    assert {p["status"] for p in report["pages"]} == {"verified"}


@pytest.mark.asyncio
async def test_parallel_and_one_at_a_time_reach_the_same_verdicts(tmp_path):
    def finding(payload, value):
        if payload["page_idx"] in {1, 4}:
            value["blocks"][0].update(status="needs_review", observation="The delivered row lacks a printed value.")
        return value

    reports = []
    for name, limit in (("one", 1), ("four", 4)):
        (tmp_path / name).mkdir()
        ir, source = fixture(tmp_path / name, pages=6)
        model = SlowAudit(callback=finding)
        _, report = await DocumentReview(cfg(review_concurrency=limit), model, model).run(
            ir, tmp_path / name, source_path=source)
        reports.append([(p["page_idx"], p["status"], p["reason"], p["review"]) for p in report["pages"]])
    assert reports[0] == reports[1]


@pytest.mark.asyncio
async def test_ollama_answers_one_request_at_a_time_so_pages_wait_their_turn(tmp_path):
    ir, source = fixture(tmp_path, pages=4)
    model = SlowAudit()
    await DocumentReview(cfg(VLMApiMode.OLLAMA, review_concurrency=4), model, model).run(ir, tmp_path, source_path=source)
    assert model.most == 1


@pytest.mark.asyncio
async def test_cancelling_the_run_stops_every_page_in_flight(tmp_path):
    ir, source = fixture(tmp_path, pages=6)
    model = SlowAudit(seconds=3)
    run = asyncio.create_task(DocumentReview(cfg(review_concurrency=3), model, model).run(ir, tmp_path, source_path=source))
    await running(model, 3)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert model.running == 0 and not model.calls


@pytest.mark.asyncio
async def test_progress_reports_never_overlap(tmp_path):
    # The callback writes to one database session, which cannot serve two writers.
    ir, source = fixture(tmp_path, pages=6)
    model, writing, seen = SlowAudit(), [], []

    async def progress(value):
        assert not writing
        writing.append(1)
        await asyncio.sleep(0.01)
        writing.pop()
        seen.append(value)

    await DocumentReview(cfg(review_concurrency=4), model, model).run(ir, tmp_path, source_path=source, progress=progress)
    done = [v["completed"] for v in seen if v["phase"] == "source_review"]
    assert done == sorted(done) and done[-1] == 6


@pytest.mark.asyncio
async def test_overlapping_calls_cost_the_time_on_the_clock_once(tmp_path):
    model = SlowAudit(seconds=0.2)
    owner = owner_with_state(tmp_path, model, max_seconds=100)
    started = time.monotonic()
    await asyncio.gather(*(owner._call("audit_page", AUDIT, None, PageReview) for _ in range(4)))
    elapsed = time.monotonic() - started
    assert 0.19 < owner.state["usage"]["seconds"] <= elapsed + 0.01
    assert owner.state["usage"]["model_calls"] == 4


@pytest.mark.asyncio
async def test_a_running_call_neither_shortens_the_next_nor_is_forgotten_by_a_killed_run(tmp_path):
    model = SlowAudit(seconds=0.1)
    owner = owner_with_state(tmp_path, model, max_seconds=100)
    calls = [asyncio.create_task(owner._call("audit_page", AUDIT, None, PageReview)) for _ in range(3)]
    await running(model, 3)
    # Both would run side by side, so the time left is what the clock says ...
    assert owner._remaining() > 99
    # ... but a process killed now has spent its running calls' whole allowance.
    assert json.loads(owner.state_path.read_text())["usage"]["seconds"] >= 99
    await asyncio.gather(*calls)
    assert owner.state["usage"]["seconds"] < 1


@pytest.mark.asyncio
async def test_a_page_costs_its_own_time_once_with_its_calls_inside(tmp_path):
    ir, source = fixture(tmp_path, pages=6)
    model = SlowAudit(seconds=0.2)
    started = time.monotonic()
    _, report = await DocumentReview(cfg(review_concurrency=3), model, model).run(ir, tmp_path, source_path=source)
    assert 0.39 < report["usage"]["seconds"] <= time.monotonic() - started


@pytest.mark.asyncio
async def test_a_picture_printed_on_two_pages_is_read_once(tmp_path, monkeypatch):
    ir, _ = fixture(tmp_path, pages=2, blocks=[
        Block(block_id=f"b{i}", type=BlockType.IMAGE, page_idx=i, reading_order=i, payload={}) for i in range(2)])
    picture = tmp_path / "logo.png"
    Image.new("RGB", (40, 40), "white").save(picture)
    reads = []

    async def read(owner, payload, images, *, source_ids):
        reads.append(len(images))
        await asyncio.sleep(0.05)
        return SimpleNamespace(items=[image_source_review.WordPictureItem(
            source_id=sid, kind="transcription", text="Acme", complete=True, observation="One printed name.",
            image_type="logo", relationships=[], relationships_complete=True) for sid in source_ids])

    monkeypatch.setattr(image_source_review, "read_word_picture_batch", read)
    owner = owner_with_state(tmp_path, SlowAudit())
    inventory = SimpleNamespace(ir=ir, run_path=tmp_path, word_images={"b0": picture, "b1": picture})
    first, second = await asyncio.gather(*(owner._word_picture_readings([b], inventory) for b in ir.blocks))
    assert reads == [1]
    assert first["b0"].text == second["b1"].text == "Acme"


@pytest.mark.asyncio
async def test_a_call_that_shares_the_server_is_given_longer(tmp_path):
    # Four at once each take about twice as long as alone; 300 s would cut off readings that finish.
    owner = owner_with_state(tmp_path, SlowAudit(seconds=0), max_seconds=10_000)
    owner.config.review_vlm.request_timeout_seconds = 900
    await owner._call("audit_page", AUDIT, None, PageReview)
    owner._parallel = 4
    await owner._call("audit_page", AUDIT, None, PageReview)
    assert [c["timeout_seconds"] for c in owner.state["calls"]] == [300, 600]


def test_the_number_of_pages_at_once_does_not_make_finished_reviews_stale():
    one, four = AgenticConfig(review_concurrency=1), AgenticConfig(review_concurrency=4)
    from app.pipeline.document_review import review_limits_identity
    assert review_limits_identity(one) == review_limits_identity(four)
    assert "review_concurrency" not in review_limits_identity(four)
    assert review_limits_identity(four)["max_seconds"] == four.max_seconds
