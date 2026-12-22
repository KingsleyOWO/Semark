"""Chinese addresses a model made out of printed English ones.

The model describes an English certificate in Chinese and turns a romanized road back into a Chinese
one. Of eight such sentences in a 44-report batch three named the wrong road or district, beside
transcriptions that were right (2026-12-22). The printed address is delivered with the lines read
off the picture, so the invented one is taken out. Other translated words stay: in 45 sentences
read by hand nearly all were right, and a Chinese question finds an English picture through them.
"""
import re

from app.pipeline.content_coverage import normalized_text

_CITY = (r"(?:[台臺](?:北|中|南|東)|新北|桃園|高雄|基隆|新竹|嘉義|苗栗|彰化|南投|雲林|屏東|宜蘭|花蓮|"
         r"澎湖|金門|連江)[市縣]")
_PLACE = r"[\u4e00-\u9fff]{1,3}?(?:區(?![隔域塊分間])|鄉|鎮|[路街](?=[一二三四五六七八九十]段|\s*\d))"
_ADDRESS = re.compile(rf"{_CITY}({_PLACE})")
_ROMANIZED = re.compile(r"\b(?:Dist|District|Rd|Road|St|Street|Township|County|City)\b", re.I)
_PARENTHESIS = re.compile(r"（[^（）]*）")
_CLAUSE = re.compile(r"[^，；。]+[，；。]?")


def _made_up(text, read):
    """The text names a Chinese address the picture does not print, and says nothing else it lacks."""
    names = _ADDRESS.findall(text)
    return bool(names) and not any(normalized_text(name) in read for name in names) and all(
        normalized_text(word) in read for word in re.findall(r"[A-Za-z]{2,}|\d+", text))


def _without_address(sentence, read):
    sentence = _PARENTHESIS.sub(lambda m: "" if _made_up(m.group(), read) else m.group(), sentence)
    if not _ADDRESS.search(sentence):
        return sentence
    kept = []
    for clause in _CLAUSE.findall(sentence):
        if not _made_up(clause, read):
            kept.append(clause)
        elif "：" in clause:
            kept.append(clause[:clause.index("：") + 1])
    text = "".join(kept)
    if not re.search(r"\w", re.sub(r"[^，；。]*：$", "", text)):
        return ""
    return text[:-1] + "。" if sentence.endswith("。") and text[-1] in "，；" else text


def drop_made_up_addresses(output):
    """A picture reading without the Chinese addresses its description made up."""
    from app.pipeline.stages.package import render_vlm_text

    read = render_vlm_text(output.get("all_text")) + "\n" + render_vlm_text(output.get("structured_content"))
    if not _ROMANIZED.search(read):
        return output
    read = normalized_text(read)
    result = dict(output)
    if isinstance(caption := output.get("semantic_caption"), str) and _ADDRESS.search(caption):
        result["semantic_caption"] = "".join(
            _without_address(part, read) for part in re.findall(r"[^。\n]*[。\n]|[^。\n]+$", caption))
    if isinstance(facts := output.get("facts"), list):
        cleaned = [_without_address(fact, read) if isinstance(fact, str) else fact for fact in facts]
        result["facts"] = [fact for fact in cleaned if fact]
    return result
