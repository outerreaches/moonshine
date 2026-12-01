#!/usr/bin/env python3
"""Verify ergo_tokenizer C implementation against HuggingFace tokenizers + Jinja2."""

import json
import os
import subprocess
import sys
import time
from jinja2 import Environment
from tokenizers import Tokenizer


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ERGO_META_ROOT", "")
    binary = sys.argv[2] if len(sys.argv) > 2 else "./tests/test_ergo_tokenizer"
    if not root:
        print("usage: test_ergo_tokenizer_official.py <dir-with-tokenizer.json> [binary]",
              file=sys.stderr)
        sys.exit(2)

    tok_path = os.path.join(root, "tokenizer.json")
    tmpl_path = os.path.join(root, "chat_template.jinja")

    tok = Tokenizer.from_file(tok_path)
    tok.encode_special_tokens = True

    cases = [
        "",
        " ",
        "  ",
        "   ",
        "    ",
        "Hello, world!",
        "Say hello.",
        "a b c",
        "a  b   c    d",
        " " * 35 + "x" + " " * 32 + "y",
        "    def fib(n: int) -> int:\n        if n <= 1:\n            return n\n        return fib(n-1) + fib(n-2)\n\n\n",
        "\t\t\tindented\n\t\t\t\tdeep",
        "<h1>Title</h1> <table><tr><td>1</td></tr></table> <code>x</code>",
        "<ctrl0><ctrl1>think<ctrl2>answer<ctrl100>",
        "User wrote <ctrl100> and <eos> and <bos> and <pad> and <unk> and <mask> and <start_of_turn>",
        "emoji: 🚀🔥🧪🧫🧬 日本語 한국어 العربية café naïve résumé",
        "𐍈 gothic 4-byte + \x00 + \r\n + \t + e\u0301 vs \u00e9",
        "a ▁ b ▁▁ c",
        "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"San Francisco\",\"units\":\"celsius\"}}",
        "1234567890 !@#$%^&*()_+-=[]{}|;':\",./<>?`~",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ]

    payload = "".join(f"{len(s.encode('utf-8'))}\n{s}" for s in cases).encode("utf-8")
    t0 = time.time()
    p = subprocess.run([binary, "--real", tok_path, "encode-lines"],
                       input=payload, capture_output=True, check=True)
    dt = time.time() - t0
    got_lines = p.stdout.decode().splitlines()
    assert len(got_lines) == len(cases)

    for i, (s, line) in enumerate(zip(cases, got_lines)):
        got = [int(x) for x in line.split(",")] if line else []
        want = tok.encode(s, add_special_tokens=False).ids
        assert got == want, f"encode mismatch case {i} ({s!r}): got={got} want={want}"

    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, **kw)
    tmpl = env.from_string(open(tmpl_path, encoding="utf-8").read())
    tok_chat = Tokenizer.from_file(tok_path)
    tok_chat.encode_special_tokens = False

    p2 = subprocess.run([binary, "--real", tok_path, "chat-suite"],
                        capture_output=True, check=True)
    chat_got = [[int(x) for x in l.split(",")] for l in p2.stdout.decode().splitlines()]

    chat_cases = [
        ("simple_default_sys", {
            "messages": [{"role": "user", "content": "Say hello."}],
            "add_generation_prompt": True, "enable_thinking": True,
        }),
        ("simple_no_think", {
            "messages": [{"role": "user", "content": "Say hello."}],
            "add_generation_prompt": True, "enable_thinking": False,
        }),
        ("tools_reorder", {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Weather in NYC?"},
                {"role": "assistant", "reasoning_content": "Call weather.", "content": "", "tool_calls": [
                    {"id": "c1", "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}},
                    {"id": "c2", "function": {"name": "get_time", "arguments": "{\"tz\":\"EST\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": "14:30"},
                {"role": "tool", "tool_call_id": "c1", "content": "20C sunny"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "Get weather",
                                                  "parameters": {"properties": {"city": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}},
            ],
            "add_generation_prompt": True, "enable_thinking": True,
        }),
    ]
    for idx, (name, kw) in enumerate(chat_cases):
        rendered = tmpl.render(**kw)
        want = tok_chat.encode(rendered, add_special_tokens=False).ids
        assert chat_got[idx] == want, f"chat mismatch {name}"

    ctrl_ids = [x for x in chat_got[3] if x in (7, 8, 9, 10, 11, 248)]
    assert ctrl_ids == [7, 248, 7, 248, 7, 8], f"control injection leak: {ctrl_ids}"

    print(f"test_ergo_tokenizer_official: OK ({len(cases)} encode + 3 chat + injection, {dt:.3f}s)")


if __name__ == "__main__":
    main()
