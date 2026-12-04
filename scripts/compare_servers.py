#!/usr/bin/env python3
"""Send identical greedy requests to two watershed-next servers and compare the outputs.

Usage: compare_servers.py BASE_URL_A BASE_URL_B   (e.g. a Mac and an iPhone)
"""
import json
import sys
import time
import urllib.request

A, B = sys.argv[1], sys.argv[2]  # base URLs ending in /v1
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city"]}}}
CASES = [
    ("chat", {"messages": [{"role": "user", "content": "Explain in three short paragraphs why the sea is salty."}],
              "reasoning_effort": "low"}),
    ("code", {"messages": [{"role": "user", "content": "Write a Python function that returns the n-th prime, with a docstring."}],
              "chat_template_kwargs": {"enable_thinking": False}}),
    ("tool", {"messages": [{"role": "user", "content": "Is it raining in Melbourne? Use the tool."}],
              "tools": [WEATHER], "reasoning_effort": "low"}),
    ("japanese", {"messages": [{"role": "user", "content": "富士山について二文で説明してください。"}],
                  "chat_template_kwargs": {"enable_thinking": False}}),
]


def ask(base, body):
    body = dict(body, temperature=0, max_tokens=200, seed=1)
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r, time.time() - t0


def text(r):
    m = r["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "") + "\x00" + json.dumps(
        [c["function"] for c in m.get("tool_calls") or []])


same = 0
for name, body in CASES:
    ra, ta = ask(A, body)
    rb, tb = ask(B, body)
    xa, xb = text(ra), text(rb)
    ua, ub = ra["usage"], rb["usage"]
    ok = xa == xb
    same += ok
    print(f"{name:9s} {'identical' if ok else 'DIFFERENT'}  A {ua['completion_tokens']} tok {ta:.1f}s  "
          f"B {ub['completion_tokens']} tok {tb:.1f}s  finish {ra['choices'][0]['finish_reason']}/{rb['choices'][0]['finish_reason']}")
    if not ok:
        i = next((i for i, (p, q) in enumerate(zip(xa, xb)) if p != q), min(len(xa), len(xb)))
        print(f"   first difference at char {i}:\n   A: {xa[max(0, i - 60):i + 60]!r}\n   B: {xb[max(0, i - 60):i + 60]!r}")
print(f"{same}/{len(CASES)} identical")
