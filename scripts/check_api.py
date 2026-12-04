#!/usr/bin/env python3
"""End-to-end checks of a running watershed-next server (stdlib only).

Usage: check_api.py [BASE_URL]   (default http://127.0.0.1:33335/v1)
Tool call and tool-result round trip (prompt cache), streaming, thinking on and off, errors.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:33335/v1"
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}


def post(body, stream=False):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.load(r), time.time() - t0
    events = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[6:]))
    return events, time.time() - t0


fails = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


print("1. tool call (effort low)")
msgs = [{"role": "user", "content": "What's the weather in Paris right now, in celsius?"}]
r, dt = post({"messages": msgs, "tools": [WEATHER], "reasoning_effort": "low", "temperature": 0, "max_tokens": 800})
ch = r["choices"][0]
calls = ch["message"].get("tool_calls") or []
print(f"  {dt:.1f}s usage {r['usage']}")
check(ch["finish_reason"] == "tool_calls", f"finish_reason tool_calls ({ch['finish_reason']})")
check(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather", f"one get_weather call: {calls}")
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
check(args.get("city", "").lower() == "paris", f"city Paris: {args}")
check(bool(ch["message"].get("reasoning_content")), "reasoning returned separately")

print("2. tool result round trip (prompt cache)")
msgs += [{"role": "assistant", "content": ch["message"].get("content"), "tool_calls": calls,
          "reasoning_content": ch["message"].get("reasoning_content")},
         {"role": "tool", "tool_call_id": calls[0]["id"] if calls else "x",
          "content": json.dumps({"city": "Paris", "temp_c": 14, "conditions": "light rain"})}]
r, dt = post({"messages": msgs, "tools": [WEATHER], "reasoning_effort": "low", "temperature": 0, "max_tokens": 800})
ch = r["choices"][0]
u = r["usage"]
cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
print(f"  {dt:.1f}s usage {u}")
print(f"  answer: {ch['message'].get('content')!r}"[:300])
check(ch["finish_reason"] == "stop", f"finish_reason stop ({ch['finish_reason']})")
check("14" in (ch["message"].get("content") or ""), "answer uses the tool result (14)")
check(cached > 0, f"prompt cache reused {cached} of {u['prompt_tokens']} tokens")

print("3. streaming, thinking on")
ev, dt = post({"messages": [{"role": "user", "content": "Name three primary colours, comma-separated."}],
               "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low",
               "temperature": 0, "max_tokens": 400}, stream=True)
rc = "".join(e["choices"][0]["delta"].get("reasoning_content") or "" for e in ev if e.get("choices"))
ct = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e.get("choices"))
fin = [e["choices"][0].get("finish_reason") for e in ev if e.get("choices") and e["choices"][0].get("finish_reason")]
usage = [e["usage"] for e in ev if e.get("usage")]
print(f"  {dt:.1f}s, {len(ev)} chunks; content {ct!r}")
check(len(ev) > 5, "streamed in many chunks")
check(bool(rc) and "</think>" not in rc and "<think>" not in rc, "reasoning streamed, without tags")
check(bool(ct.strip()) and "</think>" not in ct, "answer streamed, without tags")
check(fin == ["stop"], f"one finish_reason stop: {fin}")
check(bool(usage), f"usage chunk: {usage}")

print("4. thinking off")
r, dt = post({"messages": [{"role": "user", "content": "Reply with exactly: OK"}],
              "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 20})
m = r["choices"][0]["message"]
print(f"  {dt:.1f}s content {m.get('content')!r} reasoning {m.get('reasoning_content')!r}")
check((m.get("content") or "").strip().startswith("OK"), "answers OK")
check(not m.get("reasoning_content"), "no reasoning")

print("5. errors")
try:
    post({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
    check(False, "image content rejected")
except urllib.error.HTTPError as e:
    check(e.code == 400, f"image content rejected with 400 ({e.code})")
try:
    post({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False},
          "reasoning_effort": "low"})
    check(False, "conflicting thinking settings rejected")
except urllib.error.HTTPError as e:
    check(e.code == 400, f"conflicting thinking settings rejected with 400 ({e.code})")

print("FAILED: " + "; ".join(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
