#!/usr/bin/env python3
"""Build the oracle prompt set as token ids (never as a rendered string).

Each prompt follows the Qwen4 chat encoding (encoding_qwen4.py / chat_template.jinja):
  <|im_start|>system\nReasoning effort is set to {effort}.[\n\n{tools}]<|im_end|>\n
  <|im_start|>user\n{text}<|im_end|>\n
  <|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n
  <|im_start|>tool\n{text}\n<|im_end|>\n
  generation prompt: <|im_start|>assistant\n<think>   (+ </think> when effort is off)
Text segments are tokenized on their own, so message text can never become a control token.

Usage: prompts.py <tokenizer.json> <out_dir>
"""
import json
import os
import sys
import sysconfig

from tokenizers import Tokenizer

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather forecast for a city on a given day.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Melbourne"},
                "day": {"type": "string", "enum": ["today", "tomorrow"]},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "day"],
        },
    },
}


class Builder:
    """Mirrors encoding_qwen4.py: a list of (text, allow_special) segments, each
    tokenized on its own (segment edges are hard BPE boundaries)."""

    def __init__(self, tok_path):
        self.tok = Tokenizer.from_file(tok_path)
        self.special_ids = {t.id for t in []}
        self.special_ids = {i for i, t in self.tok.get_added_tokens_decoder().items() if t.special}

    def _tok(self, text, special):
        if not text:
            return []
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if not special:
            # Data never holds control tokens (the encoder's anti-injection).
            assert not set(ids) & self.special_ids, text[:80]
        return ids

    def build(self, effort, messages, tools=None):
        segs = []
        sp = lambda t: segs.append((t, True))
        dt = lambda t: segs.append((t, False))
        msgs = [{"role": "system", "content": f"Reasoning effort is set to {effort}."}] + list(messages)
        for i, m in enumerate(msgs):
            r = m["role"]
            if r == "system":
                sp("<|im_start|>system\n")
                dt(m["content"])
                if tools and i == 0:
                    sp("\n\n")
                    sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                       "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
                    for t in tools:
                        dt(json.dumps(t, ensure_ascii=False))
                        sp("\n")
                    sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
                    sp("<tool_call>\n")
                    dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
                    sp("</tool_call>")
                sp("<|im_end|>\n")
            elif r == "user":
                sp("<|im_start|>user\n"); dt(m["content"]); sp("<|im_end|>\n")
            elif r == "tool":
                sp("<|im_start|>tool\n"); dt(m["content"]); sp("\n<|im_end|>\n")
            elif r == "assistant":
                sp("<|im_start|>assistant\n")
                sp("<think>"); dt(m.get("reasoning", "").strip()); sp("</think>")
                dt(m.get("content", "").strip())
                for c in m.get("tool_calls", []):
                    body = "<function=" + c["name"] + ">\n"
                    for k, v in c["arguments"].items():
                        body += "<parameter=" + k + ">\n" + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) + "\n</parameter>\n"
                    body += "</function>\n"
                    sp("<tool_call>\n"); dt(body); sp("</tool_call>")
                sp("<|im_end|>"); sp("\n")
        sp("<|im_start|>assistant\n"); sp("<think>")
        if effort == "off":
            sp("</think>")
        ids = []
        for text, special in segs:
            ids += self._tok(text, special)
        return ids


def long_code_text(n_chars):
    """Python standard library source (PSF licence) as long-context material."""
    lib = sysconfig.get_paths()["stdlib"]
    src = open(os.path.join(lib, "textwrap.py")).read() + "\n\n" + open(os.path.join(lib, "heapq.py")).read()
    return src[:n_chars]


def main():
    tok_path, out_dir = sys.argv[1:3]
    os.makedirs(out_dir, exist_ok=True)
    b = Builder(tok_path)
    P = {}
    P["chat"] = b.build("high", [{"role": "user", "content":
        "What are three practical tips for keeping houseplants alive in a dim apartment?"}])
    P["code"] = b.build("off", [{"role": "user", "content":
        "Write a Python function that returns the longest palindromic substring of a string. "
        "Include a short docstring and two doctests."}])
    P["tool"] = b.build("high", [{"role": "user", "content":
        "What will the weather be like in Melbourne tomorrow? Use Celsius."}], tools=[WEATHER_TOOL])
    P["tool_roundtrip"] = b.build("low", [
        {"role": "user", "content": "What will the weather be like in Melbourne tomorrow? Use Celsius."},
        {"role": "assistant", "reasoning": "The user wants tomorrow's forecast for Melbourne in Celsius, so I should call get_weather.",
         "tool_calls": [{"name": "get_weather", "arguments": {"city": "Melbourne", "day": "tomorrow", "unit": "celsius"}}]},
        {"role": "tool", "content": json.dumps({"city": "Melbourne", "day": "tomorrow", "high": 24, "low": 13, "conditions": "sunny, light southerly wind"})},
    ], tools=[WEATHER_TOOL])
    P["japanese"] = b.build("low", [{"role": "user", "content":
        "日本の四季について、それぞれの季節の特徴を短く説明してください。"}])
    code = long_code_text(26000)
    P["long"] = b.build("low", [{"role": "user", "content":
        "Here is some Python source code. Summarise what each part does, then list any "
        "potential bugs or edge cases you notice.\n\n```python\n" + code + "\n```"}])
    # Raw prefixes of the long prompt for QSA edge tests: lengths 4n .. 4n+3 past 2048.
    for L in (3000, 3001, 3002, 3003):
        P[f"qsa_{L}"] = P["long"][:L]
    for name, ids in P.items():
        json.dump({"name": name, "ids": ids, "n": len(ids)}, open(os.path.join(out_dir, name + ".json"), "w"))
        print(f"{name:16s} {len(ids):6d} tokens")
    # Show the decoded start of one prompt as a check of the encoding.
    print(repr(b.tok.decode(P["tool_roundtrip"], skip_special_tokens=False)[:1400]))


if __name__ == "__main__":
    main()
