#!/usr/bin/env python3
"""C tokenizer against HF tokenizers on a mixed corpus.

Usage: test_tokenizer.py --tokenizer-json FILE --driver PATH [--show N]
(PATH: Engine/qwen4_tok_test, which loads the same tokenizer.json.)
The corpus covers English, code, numbers, contractions, whitespace and newline runs, CRLF,
accents (composed and combining), CJK, Japanese, Korean, Arabic, Hindi (combining marks),
Thai, emoji, and text with special tokens. Prints the exact-match rate and the first mismatches.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

CORPUS = [
    "Hello, world!",
    "What are three practical tips for keeping houseplants alive in a dim apartment?",
    "Reasoning effort is set to high.",
    "I'm sure they'll say we've done it, didn't they? It's John's. I'D, YOU'LL, WE'RE",
    "def f(x):\n    return x * 2  # double\n\n\n\tif a<=b and c!=d: pass\r\n",
    "Numbers: 12345 3.14159 -42 1,000,000 2026-12-04 0x1F 1e-6",
    "   leading spaces and    internal   runs   ",
    "trailing newline runs\n\n\n\n  \n \n",
    "punctuation!!! ??? ... --- ''' \"\"\" ((())) [[]] {{}} <<>> ;;; :: //",
    "café naïve résumé coöperate Ångström",
    "café naïve",
    "今日はいい天気ですね。東京タワーに行きましょう！",
    "人工智能正在改变世界，我们需要负责任地发展它。",
    "안녕하세요, 만나서 반갑습니다.",
    "مرحبا بالعالم، كيف حالك اليوم؟",
    "नमस्ते दुनिया, आप कैसे हैं? क्षत्रिय",
    "สวัสดีครับ ยินดีที่ได้รู้จัก",
    "Привет, мир! Как дела? Ёлка",
    "Emoji: 😀🎉👍🏽 👨‍👩‍👧‍👦 ❤️ ✅ — “quotes” ‘single’ … •",
    "Math: ∑ x² ≤ ∞, α→β, √2 ≈ 1.414, ½ ¾ ⅓ Ⅻ ①",
    "<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>",
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    '{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}',
    "MixedCASE camelCase snake_case kebab-case SCREAMING_CASE x86_64 GPT4o",
    "URLs: https://huggingface.co/Qwen/Qwen4-35B-A3B?x=1&y=2#frag mpesce@example.invalid",
    "tabs\tand\t\tmore\ttabs\n\tindent",
    "a b c　d​e",  # nbsp, thin space, ideographic space, zero-width space
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer-json", required=True)
    ap.add_argument("--driver", required=True)
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--extra", nargs="*", default=[], help="text files to add to the corpus")
    ap.add_argument("--fuzz", type=int, default=0, help="random strings over a mixed alphabet")
    a = ap.parse_args()
    corpus = list(CORPUS)
    if a.fuzz:
        import random
        rng = random.Random(1234)
        alphabet = (list("aZqE'sStTrRvVmMlLdD0123456789 _-.,;:!?()[]{}<>/\\\"#$%&*+=@^`|~")
                    + ["  ", "\t", "\n", "\r", "\r\n", "\n\n", "\x0b", "\x0c", "\x85", "\u00a0", "\u2028", "\u3000",
                       "\u200b", "\u0301", "\u0308", "\u093e", "\u0e31", "é", "ß", "ſ", "ǅ", "Ω", "ж", "日", "本", "語", "ア",
                       "한", "ع", "क", "्", "²", "½", "Ⅻ", "①", "٣", "७", "😀", "👍🏽", "‍", "️", "—", "…", "“", "€",
                       "'s", "'T", "'re", "'VE", "'ll", "'d", "'m", "<|im_end|>", "<think>", "<tool_call>"])
        for _ in range(a.fuzz):
            corpus.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))))
    for f in a.extra:
        text = open(f, encoding="utf-8").read()
        corpus += [text[i:i + 2000] for i in range(0, len(text), 2000)]
    hf = Tokenizer.from_file(a.tokenizer_json)
    with tempfile.TemporaryDirectory() as td:
        fin, fout = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        with open(fin, "wb") as f:
            for s in corpus:
                b = s.encode("utf-8")
                f.write(struct.pack("<I", len(b)) + b)
        subprocess.run([a.driver, a.tokenizer_json, fin, fout], check=True)
        data = open(fout, "rb").read()
    got, off = [], 0
    for _ in corpus:
        (n,) = struct.unpack_from("<I", data, off)
        got.append(list(struct.unpack_from(f"<{n}I", data, off + 4)))
        off += 4 + 4 * n
    bad = []
    for s, g in zip(corpus, got):
        ref = hf.encode(s, add_special_tokens=False).ids
        if ref != g:
            bad.append((s, ref, g))
    print(f"{len(corpus) - len(bad)}/{len(corpus)} strings tokenized identically")
    for s, ref, g in bad[: a.show]:
        i = next((k for k in range(min(len(ref), len(g))) if ref[k] != g[k]), min(len(ref), len(g)))
        print(f"  {s[:60]!r}: first diff at token {i}: HF {[hf.decode([t]) for t in ref[i:i + 4]]} C {[hf.decode([t]) for t in g[i:i + 4]]}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
