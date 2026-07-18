#!/usr/bin/env python3
"""Build batch-parity fixture lanes from the OWNER'S OWN Claude Code transcripts.

Reads ~/.claude/projects/*/*.jsonl, extracts text-only conversation turns, and
renders them in the DSv4 chat marker format that ds4_tokenize_rendered_chat()
understands.  Each lane is one conversation cut at a generation point (ends
with the Assistant marker), so the parity harness prefills realistic KV state
and decodes from a realistic frontier.

Privacy: fixture text is real conversation content belonging to the machine
owner.  The lanes/ output directory is gitignored on purpose; only this script
and the directory layout are committed.  Do not point this at data you do not
own.

Usage: ./extract_fixtures.py [--lanes N] [--max-chars N] [--seed N] [--out DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
EOS = "<｜end▁of▁sentence｜>"


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
    return "\n".join(p for p in parts if p.strip())


def load_turns(path: str):
    """Yield ('user'|'assistant', text) turns with tool traffic dropped."""
    turns = []
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") not in ("user", "assistant"):
                continue
            if obj.get("isSidechain") or obj.get("isMeta"):
                continue
            msg = obj.get("message") or {}
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            text = text_of(msg.get("content")).strip()
            if not text:
                continue
            # Collapse consecutive same-role entries (tool loops emit many).
            if turns and turns[-1][0] == role:
                turns[-1] = (role, turns[-1][1] + "\n" + text)
            else:
                turns.append((role, text))
    return turns


def render(turns, max_chars: int) -> str | None:
    """Render turns to marker format, ending at an Assistant generation point."""
    # End the lane right where an assistant reply would begin.
    while turns and turns[-1][0] == "assistant":
        turns = turns[:-1]
    if not turns:
        return None
    out = []
    for role, text in turns:
        if role == "user":
            out.append(USER + text)
        else:
            out.append(ASSISTANT + text + EOS)
    rendered = "".join(out) + ASSISTANT
    if len(rendered) > max_chars:
        # Keep the newest tail, re-aligned to the next marker so the text
        # starts at a role boundary.
        tail = rendered[-max_chars:]
        cut = min((i for i in (tail.find(USER), tail.find(ASSISTANT)) if i >= 0),
                  default=None)
        if cut is None:
            return None
        rendered = tail[cut:]
    return rendered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--min-chars", type=int, default=0,
                    help="skip lanes shorter than this after rendering "
                         "(use for long-context regimes where short lanes "
                         "would not exercise the target code paths)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "lanes"))
    ap.add_argument("--projects", default=os.path.expanduser("~/.claude/projects"))
    args = ap.parse_args()

    candidates = []
    for path in sorted(glob.glob(os.path.join(args.projects, "*", "*.jsonl"))):
        turns = load_turns(path)
        if len(turns) < 2:
            continue
        total = sum(len(t) for _, t in turns)
        if total < 400:
            continue
        # Two cut depths per conversation: early (first user turn only) and
        # full depth, so lanes cover shallow and deep KV states.
        candidates.append((path, turns[:1]))
        candidates.append((path, turns))

    rng = random.Random(args.seed)
    rng.shuffle(candidates)

    os.makedirs(args.out, exist_ok=True)
    lanes = []
    seen = set()
    for path, turns in candidates:
        if len(lanes) >= args.lanes:
            break
        rendered = render(list(turns), args.max_chars)
        if not rendered:
            continue
        if len(rendered) < args.min_chars:
            continue
        key = hash(rendered)
        if key in seen:
            continue
        seen.add(key)
        name = f"lane_{len(lanes):02d}.txt"
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as fp:
            fp.write(rendered)
        lanes.append(name)
        print(f"{name}: {len(rendered):6d} chars  depth {len(turns):3d}  from {os.path.basename(path)}")

    if not lanes:
        raise SystemExit("no usable conversations found")

    with open(os.path.join(args.out, "manifest.txt"), "w", encoding="utf-8") as fp:
        fp.write("# generated by extract_fixtures.py; owner's own conversation data\n")
        for name in lanes:
            fp.write(name + "\n")
    print(f"wrote {len(lanes)} lanes + manifest to {args.out}")


if __name__ == "__main__":
    main()
