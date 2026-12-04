#!/usr/bin/env python3
"""Time to first token and decode speed of a running server, from a streamed request.

Usage: bench_decode.py BASE_URL [TOKENS]   (default 300 tokens, thinking off, greedy)
"""
import json, sys, time, urllib.request
base, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300
body = {"messages": [{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper who discovers a message in a bottle."}],
        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": n, "stream": True,
        "stream_options": {"include_usage": True}}
t0 = time.time(); times = []
r = urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=1800)
for line in r:
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]": continue
    e = json.loads(line[6:])
    if e.get("choices") and (e["choices"][0]["delta"].get("content") or e["choices"][0]["delta"].get("reasoning_content")):
        times.append(time.time() - t0)
    if e.get("usage"): u = e["usage"]
k = len(times)
print(f"ttft {times[0]:.2f}s; {u['completion_tokens']} tokens; decode {(k - 1) / (times[-1] - times[0]):.2f} tok/s over {k} chunks")
q = k // 4
for i in range(4):
    a, b = times[i * q], times[min(k - 1, (i + 1) * q)]
    print(f"  quarter {i + 1}: {(min(k - 1, (i + 1) * q) - i * q) / (b - a):.2f} tok/s")
