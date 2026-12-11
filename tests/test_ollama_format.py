"""Ollama System One prompt format: byte-exact against Ollama v0.35.0 and the Qwen3.5 chat template.

tests/data/ollama_systemone_golden.json holds prompts produced by a verbatim copy of Ollama's decision/systemone.go
(content, compileField, Compile) run with Go; tests/data/qwen35_chat_template.jinja is the chat template in the GGUF.
"""
import json
import math
from pathlib import Path

import pytest

from openthai_systemone.ollama_format import (
    ALT_SYSTEM_PROMPTS, CODES, SYSTEM_PROMPT, answers_from_logits, compile_request, go_json, render_prompt,
)

DATA = Path(__file__).parent / "data"
GOLDEN = json.loads((DATA / "ollama_systemone_golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", GOLDEN, ids=[c["note"] for c in GOLDEN])
def test_compile_matches_ollama(case):
    go = case["go"]
    if "error" in go:
        with pytest.raises(ValueError):
            compile_request(case["state"], case["questions"], ensure_ascii=case["ensure_ascii"])
        return
    _, contents = compile_request(case["state"], case["questions"], ensure_ascii=case["ensure_ascii"])
    assert contents == go["contents"]


def test_go_json_escapes_like_go():
    assert go_json("<a>& ไทย") == '"\\u003ca\\u003e\\u0026\\u2028ไทย"'


def _jinja(messages):
    jinja2 = pytest.importorskip("jinja2")

    def raise_exception(msg):
        raise ValueError(msg)

    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    tpl = env.from_string((DATA / "qwen35_chat_template.jinja").read_text(encoding="utf-8"))
    return tpl.render(messages=messages, add_generation_prompt=True, enable_thinking=False)


@pytest.mark.parametrize("system", [SYSTEM_PROMPT] + ALT_SYSTEM_PROMPTS)
def test_render_matches_chat_template(system):
    _, contents = compile_request("ลูกค้าโกรธมาก <b>", {"x": {"type": "noul", "instructions": "โกรธไหม"}})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": contents[0]}]
    assert render_prompt(contents[0], system) == _jinja(messages)


def test_answers_like_ollama():
    fields, _ = compile_request("s", {
        "c": {"type": "choice", "instructions": "i", "criteria": {"a": None, "b": None, "c": None}},
        "n": {"type": "noul", "instructions": "i"},
        "s": {"type": "score", "instructions": "i", "criteria": ["lo", "mid", "hi"]},
    })
    assert [ch[0] for ch in fields[0].choices] == CODES[:3]
    out = answers_from_logits(fields, [[2.0, 0.0, 0.0], [0.0, math.log(3)], [0.0, 0.0, 0.0]])
    assert out["c"]["choice"] == "a" and abs(sum(out["c"]["probabilities"].values()) - 1) < 1e-9
    assert abs(out["n"]["noul"] - 0.75) < 1e-9
    assert abs(out["s"]["score"] - 1.0) < 1e-9 and out["s"]["confidence"] == pytest.approx(0.0, abs=1e-9)
