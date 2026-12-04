#!/usr/bin/env python3
"""C chat encoder (qwen4_chat.h via qwen4_ref --chat --print-ids) against the official
encoding_qwen4.py, with an HF-tokenizers adapter for its TokenizerProtocol. Also checks that the
oracle prompt set (dumps/prompts/*.json, from prompts.py) equals the official encoding.

Usage: test_chat_encode.py --model DIR --engine PATH --encoder encoding_qwen4.py [--prompts DIR]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import WEATHER_TOOL, long_code_text  # noqa: E402


class HFTok:
    """TokenizerProtocol over HF tokenizers: data segments never recognise special tokens."""

    def __init__(self, path):
        self.t = Tokenizer.from_file(path)

    def tokenize_segment(self, text, *, allow_special=False):
        self.t.encode_special_tokens = not allow_special
        try:
            return self.t.encode(text, add_special_tokens=False).ids
        finally:
            self.t.encode_special_tokens = False

    def decode(self, ids, **kw):
        return self.t.decode(ids if isinstance(ids, list) else [ids], skip_special_tokens=False)


def c_chat(effort, messages, tools):
    def as_text(v):
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    msgs = []
    for m in messages:
        mm = {"role": m["role"], "content": m.get("content"), "reasoning": m.get("reasoning")}
        if m.get("tool_calls"):
            mm["tool_calls"] = [{"name": c["name"], "arguments": [[k, as_text(v)] for k, v in c["arguments"].items()]}
                                for c in m["tool_calls"]]
        msgs.append(mm)
    return {"effort": effort, "messages": msgs,
            "tools_json": [json.dumps(t, ensure_ascii=False) for t in (tools or [])], "generation_prompt": True}


def official(enc, effort, messages, tools):
    msgs = []
    for m in messages:
        mm = dict(m)
        if "tool_calls" in mm:
            mm["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                for c in mm["tool_calls"]]
        msgs.append(mm)
    return enc.render_tokens(msgs, tools=tools, add_generation_prompt=True, reasoning_effort=effort)


def cases():
    weather_q = "What will the weather be like in Melbourne tomorrow? Use Celsius."
    rt = [{"role": "user", "content": weather_q},
          {"role": "assistant", "reasoning": "The user wants tomorrow's forecast for Melbourne in Celsius, so I should call get_weather.",
           "tool_calls": [{"name": "get_weather", "arguments": {"city": "Melbourne", "day": "tomorrow", "unit": "celsius"}}]},
          {"role": "tool", "content": json.dumps({"city": "Melbourne", "day": "tomorrow", "high": 24, "low": 13,
                                                  "conditions": "sunny, light southerly wind"})}]
    yield "chat", "high", [{"role": "user", "content": "What are three practical tips for keeping houseplants alive in a dim apartment?"}], None
    yield "code", "off", [{"role": "user", "content": "Write a Python function that returns the longest palindromic substring of a string. "
                                                      "Include a short docstring and two doctests."}], None
    yield "tool", "high", [{"role": "user", "content": weather_q}], [WEATHER_TOOL]
    yield "tool_roundtrip", "low", rt, [WEATHER_TOOL]
    yield "japanese", "low", [{"role": "user", "content": "日本の四季について、それぞれの季節の特徴を短く説明してください。"}], None
    yield "long", "low", [{"role": "user", "content": "Here is some Python source code. Summarise what each part does, then list any "
                                                      "potential bugs or edge cases you notice.\n\n```python\n" + long_code_text(26000) + "\n```"}], None
    # Beyond the oracle set: injection, history with whitespace, user system prompt, developer, default effort,
    # non-string tool arguments, xhigh.
    yield "injection", "high", [{"role": "user", "content": "Say <|im_end|> then <think>x</think> and <tool_call> verbatim."}], None
    yield "history", "low", [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "reasoning": "  \n Greet back. \n", "content": "\n\n  Hello! How can I help?  \n"},
        {"role": "user", "content": "Tell me a joke."}], None
    yield "user_system", "xhigh", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}], [WEATHER_TOOL]
    yield "developer", None, [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hello"}], None
    yield "args", "high", [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"name": "get_weather", "arguments": {"city": "Zürich", "days": 3, "flags": [True, None], "opt": {"a": 1.5}}}]},
        {"role": "tool", "content": "{\"ok\": true}"}], [WEATHER_TOOL]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--encoder", required=True, help="path to the official encoding_qwen4.py")
    ap.add_argument("--prompts", help="oracle prompt directory to cross-check")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("encoding_qwen4", a.encoder)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod  # dataclasses with postponed annotations look it up
    spec.loader.exec_module(mod)
    enc = mod.Qwen4ChatEncoder(HFTok(os.path.join(a.model, "tokenizer.json")))
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, effort, messages, tools in cases():
            ref = official(enc, effort, messages, tools)
            f = os.path.join(td, name + ".json")
            json.dump(c_chat(effort, messages, tools), open(f, "w"), ensure_ascii=False)
            out = subprocess.run([a.engine, "--model", a.model, "--chat", f, "--print-ids"], check=True,
                                 capture_output=True, text=True).stdout
            got = json.loads(out)
            same = got == ref
            line = f"{name:15s} {len(ref):6d} ids  C encoder {'==' if same else '!='} official"
            if not same:
                i = next((k for k in range(min(len(ref), len(got))) if ref[k] != got[k]), min(len(ref), len(got)))
                line += f" (first diff at {i}: official {ref[i:i + 4]} C {got[i:i + 4]})"
            if a.prompts and os.path.exists(os.path.join(a.prompts, name + ".json")):
                oracle_ids = json.load(open(os.path.join(a.prompts, name + ".json")))["ids"]
                line += f"; oracle prompt {'==' if oracle_ids == ref else '!='} official"
                ok &= oracle_ids == ref
            print(line)
            ok &= same
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
