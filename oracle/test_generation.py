#!/usr/bin/env python3
"""Generation tests, run against the engine CLI:

  loop      the loop detector on synthetic sequences and on real text (no false positive)
  think_on  effort "low": a think block, then an answer, then <|im_end|>
  think_off effort "off": no think tokens generated, an answer, then <|im_end|>
  tool      a weather question with the get_weather tool: one well-formed call, valid against the schema
  roundtrip the call and a tool result appended: a final answer that uses the result, no new call

Replies are parsed by id with the official parse_assistant_response_ids (never re-encoded).
Usage: test_generation.py --model DIR --engine PATH --encoder encoding_qwen4.py [--only NAME ...] [--max 400]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import WEATHER_TOOL, long_code_text  # noqa: E402
from test_chat_encode import HFTok, c_chat  # noqa: E402

THINK_O, THINK_C, TOOL_O, IM_END = 248068, 248069, 248058, 248046


def load_encoder(path):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod


def generate(a, td, name, effort, messages, tools):
    f = os.path.join(td, name + ".chat.json")
    out = os.path.join(td, name + ".gen.json")
    json.dump(c_chat(effort, messages, tools), open(f, "w"), ensure_ascii=False)
    r = subprocess.run([a.engine, "--model", a.model, "--chat", f, "--generate", str(a.max), "--temp", "0",
                        "--chunk", "8192", "--gen-out", out] + a.engine_args.split(), capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    g = json.load(open(out))
    stats = [l for l in r.stderr.splitlines() if l.startswith("generated")]
    return g, stats[0] if stats else ""


def parse(mod, tok, prompt_ids, gen):
    # The generation prompt ends with <think> (and </think> when effort is off): re-attach it, as
    # parse_assistant_response_ids expects the body including the think prefill.
    pre = []
    if prompt_ids[-1] == THINK_O:
        pre = [THINK_O]
    elif prompt_ids[-2:] == [THINK_O, THINK_C]:
        pre = [THINK_O, THINK_C]
    return mod.parse_assistant_response_ids(pre + gen, tok)


def check(cond, msg, fails):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        fails.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--keep", help="directory to keep the generations in")
    ap.add_argument("--engine-args", default="", help="extra engine arguments, e.g. --gpu")
    a = ap.parse_args()
    mod = load_encoder(a.encoder)
    tok = HFTok(os.path.join(a.model, "tokenizer.json"))
    run = lambda n: not a.only or n in a.only
    fails = []
    td_obj = None if a.keep else tempfile.TemporaryDirectory()
    td = a.keep or td_obj.name
    os.makedirs(td, exist_ok=True)
    weather_q = "What will the weather be like in Melbourne tomorrow? Use Celsius."

    if run("loop"):
        print("loop detector")
        text_ids = tok.t.encode(long_code_text(20000)).ids
        seqs = [list(range(7)) * 10, [5] * 60, [1, 2] * 30, list(range(100, 140)) * 3, list(range(1000)),
                text_ids[:3000], [1, 2, 3] * 15 + [4], list(range(60)) + list(range(20)) * 2]
        want = [7, 1, 2, 40, 0, 0, 0, 0]
        f = os.path.join(td, "loop.json")
        json.dump({"sequences": seqs}, open(f, "w"))
        got = [int(x) for x in subprocess.run([a.engine, "--model", a.model, "--loop-check", f], check=True,
                                               capture_output=True, text=True).stdout.split()]
        check(got == want, f"periods {got} == expected {want} (incl. no false positive on 3,000 tokens of code)", fails)

    if run("think_on"):
        print("thinking on (effort low)")
        msgs = [{"role": "user", "content": "In one sentence, why is the sky blue?"}]
        g, st = generate(a, td, "think_on", "low", msgs, None)
        p = parse(mod, tok, g["prompt_ids"], g["generated"])
        print("  " + st)
        check(g["stop"] == "im_end", f"stops at <|im_end|> (stop: {g['stop']})", fails)
        check(THINK_C in g["generated"], "closes the think block", fails)
        check(bool(p["content"] and p["content"].strip()), f"answer: {(p['content'] or '')[:160]!r}", fails)
        print(f"  reasoning: {(p['reasoning_content'] or '')[:200]!r}")

    if run("think_off"):
        print("thinking off (effort off)")
        msgs = [{"role": "user", "content": "In one sentence, why is the sky blue?"}]
        g, st = generate(a, td, "think_off", "off", msgs, None)
        print("  " + st)
        check(g["prompt_ids"][-2:] == [THINK_O, THINK_C], "prompt ends with an empty think block", fails)
        check(THINK_O not in g["generated"] and THINK_C not in g["generated"], "no think tokens generated", fails)
        p = parse(mod, tok, g["prompt_ids"], g["generated"])
        check(g["stop"] == "im_end", f"stops at <|im_end|> (stop: {g['stop']})", fails)
        check(bool(p["content"] and p["content"].strip()), f"answer: {(p['content'] or '')[:160]!r}", fails)

    call = None
    if run("tool") or run("roundtrip"):
        print("tool call (effort low)")
        msgs = [{"role": "user", "content": weather_q}]
        g, st = generate(a, td, "tool", "low", msgs, [WEATHER_TOOL])
        print("  " + st)
        p = parse(mod, tok, g["prompt_ids"], g["generated"])
        calls = p["tool_calls"]
        check(g["stop"] == "im_end", f"stops at <|im_end|> (stop: {g['stop']})", fails)
        check(TOOL_O in g["generated"], "emits the <tool_call> control token", fails)
        check(len(calls) == 1, f"one tool call parsed: {calls}", fails)
        if calls:
            c = calls[0]
            fn = c.get("function", c)
            name, args = fn.get("name"), fn.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            schema = WEATHER_TOOL["function"]["parameters"]
            check(name == "get_weather", f"function name {name!r}", fails)
            check(all(k in args for k in schema["required"]), f"required arguments present: {args}", fails)
            check(all(k in schema["properties"] for k in args), "no unknown arguments", fails)
            check(all(args[k] in schema["properties"][k]["enum"] for k in args if "enum" in schema["properties"][k]),
                  "enum arguments valid", fails)
            check("melbourne" in str(args.get("city", "")).lower() and args.get("day") == "tomorrow",
                  "arguments match the question", fails)
            call = (name, args, p["reasoning_content"] or "")

    if run("roundtrip"):
        print("tool round trip (effort low)")
        if call is None:
            check(False, "no tool call to continue from", fails)
        else:
            name, args, reasoning = call
            result = {"city": "Melbourne", "day": "tomorrow", "high": 24, "low": 13, "conditions": "sunny, light southerly wind"}
            msgs = [{"role": "user", "content": weather_q},
                    {"role": "assistant", "reasoning": reasoning, "tool_calls": [{"name": name, "arguments": args}]},
                    {"role": "tool", "content": json.dumps(result)}]
            g, st = generate(a, td, "roundtrip", "low", msgs, [WEATHER_TOOL])
            print("  " + st)
            p = parse(mod, tok, g["prompt_ids"], g["generated"])
            check(g["stop"] == "im_end", f"stops at <|im_end|> (stop: {g['stop']})", fails)
            check(not p["tool_calls"], "no further tool call", fails)
            content = p["content"] or ""
            check("24" in content and "13" in content, f"answer uses the result: {content[:200]!r}", fails)

    print("PASS" if not fails else f"FAIL ({len(fails)})")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
