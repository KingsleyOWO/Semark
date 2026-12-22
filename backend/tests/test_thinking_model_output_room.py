"""A model that always thinks first spends the output limit on thinking before it answers.

Mistral 5 Nano (2026-12-22): 1,967 of the 2,048 tokens allowed for a picture went before the answer
was complete, so every picture was read twice. Once a server is seen to return thinking, its later
calls get room for it on top of the answer's own limit.
"""
import asyncio
import json
from types import SimpleNamespace as NS

from pydantic import BaseModel

from app.adapters.vlm import THINKING_ROOM_TOKENS, VLMAdapter
from app.config import VLMApiMode, VLMConfig
from app.pipeline.agentic import RegionModel


class Reply(BaseModel):
    ok: bool


def server(replies, api_mode=VLMApiMode.OPENAI):
    """An adapter whose server answers with (thinking, content, finish_reason); records each limit."""
    adapter, limits, left = VLMAdapter(VLMConfig(api_mode=api_mode)), [], list(replies)

    async def create(**kwargs):
        limits.append(kwargs["max_tokens"])
        thinking, content, finish = left.pop(0)
        message = NS(content=content, reasoning_content=thinking, model_extra={})
        return NS(choices=[NS(message=message, finish_reason=finish)], usage=NS(total_tokens=1))

    adapter.client = NS(chat=NS(completions=NS(create=create)))
    return adapter, limits


def ask(adapter, kind="figure_caption"):
    return asyncio.run(adapter._create_with_recovery(
        {"model": "m", "messages": [], "max_tokens": adapter._max_tokens_for_kind(kind)}))


def test_only_the_first_picture_is_read_twice_by_a_model_that_thinks_first():
    adapter, limits = server([("想很久", "", "length"), ("想", "{}", "stop"), ("想", "{}", "stop")])
    ask(adapter)
    ask(adapter)
    assert limits == [2048, 2048 + THINKING_ROOM_TOKENS, 2048 + THINKING_ROOM_TOKENS]


def test_a_model_that_answers_directly_keeps_its_limits():
    adapter, limits = server([(None, "{}", "length"), (None, "{}", "stop"), (None, "{}", "stop")])
    ask(adapter)
    ask(adapter)
    assert limits == [2048, 4096, 2048]


def test_short_decisions_of_the_repair_model_get_the_same_room():
    done = json.dumps({"ok": True})
    adapter, limits = server([("想", done, "stop"), ("想", done, "stop")])
    model = RegionModel(adapter, 8192)
    model_query(model)
    model_query(model)
    assert limits == [768, 768 + THINKING_ROOM_TOKENS]


def model_query(model):
    return asyncio.run(model.query("decide", {}, None, Reply))


def test_ollama_calls_that_switch_thinking_off_keep_their_limits():
    done = json.dumps({"ok": True})
    adapter, limits = server([(None, done, "stop"), (None, done, "stop")], VLMApiMode.OLLAMA)
    model = RegionModel(adapter, 8192)
    model_query(model)
    model_query(model)
    assert limits == [768, 768]


def test_an_ollama_model_that_thinks_even_when_told_not_to_gets_the_room():
    done = json.dumps({"ok": True})
    adapter, limits = server([("想", done, "stop"), ("想", done, "stop")], VLMApiMode.OLLAMA)
    model = RegionModel(adapter, 8192)
    model_query(model)
    model_query(model)
    assert limits == [768, 768 + THINKING_ROOM_TOKENS]


def test_only_the_first_picture_is_read_twice_on_ollama_too():
    adapter, limits = server([("想很久", "", "length"), ("想", "{}", "stop"), ("想", "{}", "stop")], VLMApiMode.OLLAMA)
    ask(adapter)
    ask(adapter)
    assert limits == [2048, 2048 + THINKING_ROOM_TOKENS, 2048 + THINKING_ROOM_TOKENS]


def test_asking_again_after_an_unusable_answer_does_not_add_the_room_twice(tmp_path):
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")
    good = json.dumps({"semantic_caption": "圖", "image_type": "photo", "all_text": [], "facts": [], "keywords": []})
    adapter, limits = server([("想", good, "stop"), ("想", "不是 JSON", "stop"), ("想", good, "stop")])
    for _ in range(2):
        asyncio.run(adapter.enrich_figure(image_path=tmp_path / "a.png"))
    assert limits == [2048, 2048 + THINKING_ROOM_TOKENS, 2048 + THINKING_ROOM_TOKENS]


def test_drafts_on_ollama_are_asked_for_without_thinking(tmp_path):
    """4 pictures with Muse Glimmer 1.5 (2026-12-22): as many wrong words either way, 350 s with thinking, 106 s without."""
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")
    good = json.dumps({"semantic_caption": "圖", "image_type": "photo", "all_text": [], "facts": [], "keywords": []})
    asked = {}
    for mode in (VLMApiMode.OLLAMA, VLMApiMode.OPENAI):
        adapter, _ = server([(None, good, "stop")], mode)
        create = adapter.client.chat.completions.create

        async def record(**kwargs):
            asked[mode] = kwargs.get("extra_body")
            return await create(**kwargs)

        adapter.client.chat.completions.create = record
        asyncio.run(adapter.enrich_figure(image_path=tmp_path / "a.png"))
    assert asked == {VLMApiMode.OLLAMA: {"reasoning_effort": "none"}, VLMApiMode.OPENAI: None}


def test_a_server_that_refuses_the_thinking_switch_still_delivers_the_draft(tmp_path):
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(tmp_path / "a.png")
    good = json.dumps({"semantic_caption": "圖", "image_type": "photo", "all_text": [], "facts": [], "keywords": []})
    adapter, _ = server([(None, good, "stop")], VLMApiMode.OLLAMA)
    create, formats = adapter.client.chat.completions.create, []

    async def refuse(**kwargs):
        formats.append("response_format" in kwargs)
        if "extra_body" in kwargs:
            raise RuntimeError("unknown field: reasoning_effort")
        return await create(**kwargs)

    adapter.client.chat.completions.create = refuse
    result = asyncio.run(adapter.enrich_figure(image_path=tmp_path / "a.png"))
    assert result.success and result.output["semantic_caption"] == "圖"
    assert formats == [True, True]  # only the refused field is dropped
