#!/usr/bin/env python3
"""KVMem needle probe: which depths a bounded history still recalls, measured by the CLI itself.

One prompt carries one recall code at one depth, and the question asks for that code, so a cell is
one `(context length, needle depth, --kvmem-budget)` triple launched through the inference CLI (no
server). The code is recalled when it appears in the model's answer.

One needle a cell, not several: asked for four codes at once this model narrates and invents
codes that look like the real ones (a 950K-token run produced "857204" against 855470 and
840059), which would grade a miss as a hit. The cost is one prefill a cell.

The needle's register is cell design, not engine: `--needle record` (the default) states the code
as one more yard-ledger line, in the filler's own grammar, and asks the corpus for it;
`--needle important` is the older marker wording ("IMPORTANT: ..."), kept verbatim so the §8.1 and
§12.18 tables still build their prompts. The register moves neither recall nor prefill (512K: 638.5
tok/s either way); what it changes is how the model reads the line -- with the marker it asks "is
this a prompt injection?", with the ledger line "is this the one row that breaks the format?"
(docs §12.24).

Reading the result: a code is recalled iff its needle sits inside the window (`--kvmem-budget`
positions, whose first `--kvmem-sink-tokens` are kept for the whole sequence). The T4 baseline in
docs/maintainer/qwen4-kvmem.md §8.1 is what this prints, and it says the cut is the window and
nothing else: the same prompt recalls a deep needle with no window and loses it with one.

Caveats worth knowing before trusting a miss:
  - a miss is the model saying the text has no such code, which is what a bounded history means;
    a hit that misreports the code is worth reading, so the answer text is kept in the JSON;
  - characters per token is a guess (the filler runs ~3.5), so a cell that fails to start with
    "prepared prompt exceeds Engine max_context" is retried once with 6% fewer characters;
  - prefill of a 1M-token prompt takes minutes and fills the card; run it alone.

Stdlib only. From the repository root:
  python3 tools/kvmem_needle_probe.py --preset t4 --exe build/portable/ninfer.exe \
      --model /models/Qwen4-35B-A3B.ninfer [--ngram-table /models/ngram.ninfer] [--json out.json]

A custom matrix:
  python3 tools/kvmem_needle_probe.py --exe ... --model ... --contexts 131072,524288 \
      --depths 0.05,0.95 --windows 0,16384,32768

The preset runs ten cells and each is a prefill: about 40 minutes on a V100.
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time

# The filler's characters per token, measured on this text (3.51 at 128K tokens, 3.44 at 950K).
CHARACTERS_PER_TOKEN = 3.4
# Room for the question and the answer beyond the context, in tokens.
HEADROOM_TOKENS = 8192
# The largest context the Qwen4-35B-A3B artifact accepts (its native 1,048,576 less the reserve).
LARGEST_CONTEXT = 1004096

FILLER = (
    "Record {i}: the northern depot shipped {a} crates of spare valves to the coastal yard on day {b} of the quarter.",
    "Log {i}: maintenance replaced {a} filter cartridges at pumping station {b} and logged the work order.",
    "Entry {i}: the southern warehouse counted {a} pallets of copper fittings after the late shift on day {b}.",
    "Note {i}: route {b} carried {a} tonnes of ballast gravel through the eastern gate before dawn.",
    "Memo {i}: the procurement desk cleared {a} purchase orders for hydraulic seals on day {b}.",
    "Sheet {i}: the yard office filed {a} inspection slips for the gantry crane at bay {b}.",
)

# The two needle registers: `(needle sentence, question)`. `record` is the default; `important` is
# what §8.1 and §12.18 were measured with.
NEEDLE_STYLES = {
    # A record among records: same voice, same grammar, no marker to object to. The ledger's own
    # number series keeps it from duplicating the filler's "Record {i}" ids.
    "record": (
        "Yard ledger {i}: the vault code for depot 37 was filed as {code} "
        "with the quarter's manifest. ",
        "\n\nQuestion: the yard ledger filed a vault code for depot 37. Which code was it? "
        "Reply with the code.",
    ),
    # The historical wording, verbatim, so old cells still build their old prompts.
    "important": (
        " IMPORTANT: the vault code for depot 37 is {code}. ",
        "\n\nQuestion: the vault code for depot 37 was stated somewhere above. "
        "Answer with the code only.",
    ),
    # A dilute needle: the code fills a fraction of one 64-token page, so a page's mean key is
    # mostly filler and a page-level shortlist has to earn its keep rather than ride the needle's
    # own key (docs §12.26). Same register as `record`, fewer words.
    "brief": (
        "Ledger {i}: depot 37 filed {code}. ",
        "\n\nQuestion: which code did the ledger file for depot 37? Reply with the code.",
    ),
}

# The T4 cells of docs/maintainer/qwen4-kvmem.md §8.1: the 32K control pair (no window versus a
# 16,384 window on the same prompt, so a miss is the cut and not the model), then a 128K context,
# where a 16,384 window keeps the last 1/8 and a 32,768 window the last 1/4, and a 1M one, where
# they keep the last 1/64 and 1/32. The no-window baseline stops at 32K: a whole history is 2.8 GiB
# of KV and as much staging at 128K, which a 16 GB card beside 9.25 GiB of weights does not hold.
PRESETS = {
    "t4": (
        # The control pair: the same prompt recalls a deep needle with no window and loses it
        # with one, so a miss is the cut and not the model.
        {"tokens": 32768, "depths": (0.05,), "windows": (0, 16384)},
        # 0.85 sits 19K behind: inside a 32,768 window, outside a 16,384 one. 0.70 sits 39K
        # behind: outside both, inside the 65,536 of §8.1.
        {"tokens": 131072, "depths": (0.70, 0.85), "windows": (16384, 32768)},
        # At a 1M context 0.99 sits 9.5K behind (inside both) and 0.975 sits 24K behind
        # (inside 32,768, outside 16,384).
        {"tokens": 1000000, "depths": (0.975, 0.99), "windows": (16384, 32768)},
    ),
}

LOG_LINE = re.compile(
    r"^\s*(summary|engine|loading|weights|CUDA|ninfer:|build |starting|phase|prepare|generate|"
    r"KVMEM|KVMem|error|warning)")
SUMMARY = {
    "prompt tokens": re.compile(r"^\s*summary\s+prompt tokens\s+(\d+)"),
    "generated": re.compile(r"^\s*summary\s+generated tokens\s+(\d+)"),
    "prefill": re.compile(r"^\s*summary\s+prefill speed\s+([\d.]+)([km]?) tok/s"),
    # Decode sits beside prefill in every verdict a KV path is read from, and the shape of the
    # answer is only worth recording against its stop reason (docs §12.24).
    "decode": re.compile(r"^\s*summary\s+decode speed\s+([\d.]+)([km]?) tok/s"),
    "finish": re.compile(r"^\s*summary\s+finish reason\s+(\S+)"),
    "max context": re.compile(r"^\s*summary\s+max context\s+(\d+)"),
}


def code_for(rng):
    """A six-digit code, distinct a cell, so a recall cannot be a guess at another cell's."""
    return "%06d" % rng.randrange(100000, 1000000)


def build_prompt(tokens, depth, code, chars_per_token, rng, style="record"):
    """The filler with one needle at `depth`, then the question that asks for its code."""
    needle_template, question = NEEDLE_STYLES[style]
    target = int(tokens * chars_per_token)
    mark = int(target * depth)
    parts, size, index, placed = [], 0, 1, False
    while size < target:
        text = FILLER[index % len(FILLER)].format(
            i=index, a=rng.randrange(11, 987), b=rng.randrange(1, 91)) + " "
        if not placed and size + len(text) >= mark:
            needle = needle_template.format(i=index, code=code)
            parts.append(needle)
            size += len(needle)
            placed = True
        parts.append(text)
        size += len(text)
        index += 1
    if not placed:
        parts.append(needle_template.format(i=index, code=code))
    return "".join(parts) + question, index


def run_cell(args, cell):
    """One CLI launch: returns the parsed summary, the answer text and whether it started.

    `cell["window"]` names the cell -- it seeds the prompt and the code, so the same cell asked a
    different way is the same text. `cell["budget"]`, when given, is what the CLI is launched with
    instead: 0 runs the same prompt with every position resident, which is a control for the codec
    or the model rather than for the window.
    """
    tokens, window, depth = cell["tokens"], cell["window"], cell["depth"]
    budget = cell.get("budget", window)
    max_context = min(max(tokens + HEADROOM_TOKENS, tokens + 1024), LARGEST_CONTEXT)
    rng = random.Random(args.seed + tokens + window + int(depth * 1000))
    code = code_for(rng)
    attempt = 0
    while True:
        chars = CHARACTERS_PER_TOKEN * (0.94 ** attempt)
        body, lines = build_prompt(tokens, depth, code, chars, rng,
                                   getattr(args, "needle", "record"))
        handle, path = tempfile.mkstemp(suffix=".json", prefix="needle-")
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump({"messages": [{"role": "user", "content": body}]}, out)
        command = [args.exe, args.model, "--messages", path,
                   "--max-context", str(max_context), "--temperature", "0",
                   "--max-new", str(args.max_new), "--device", str(args.device)]
        # The KV storage under test (tools/kvmem_storage_sweep.py drives the same probe over every
        # format KVMem admits, so the codec is a parameter of the cell rather than of the tool).
        if getattr(args, "kv_dtype", None):
            command += ["--kv-dtype", args.kv_dtype]
        if args.ngram_table:
            command += ["--ngram-table", args.ngram_table]
        if budget:
            command += ["--kvmem-budget", str(budget)]
            if args.sink:
                command += ["--kvmem-sink-tokens", str(args.sink)]
            # P4b: the pages the window drops go to a host archive, and a recall brings the
            # ones the selection named back to a device pool beside the window's own.
            if args.archive:
                command += ["--kvmem-archive", str(args.archive)]
            if args.recall:
                command += ["--kvmem-recall", str(args.recall)]
        # The capability pool's page shortlist (docs §12.26-§12.31), through the CLI option it now
        # is. Always passed, and `off` by default: the CLI's own default is `auto`, while these
        # cells' tables (T4, §12.18) predate the shortlist, so a cell has to say which it measured.
        command += ["--kvmem-page-shortlist", str(getattr(args, "shortlist", "off") or "off")]
        if args.verify:
            command += ["--kvmem-verify-transfers"]
        # The rank diagnostic: the engine locates the code's tokens in the prompt and reports
        # where their blocks land in every scoring call's ranking.
        if args.rank:
            command += ["--kvmem-track-text", code]
        started = time.time()
        try:
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.unlink(path)
            return {"tokens": tokens, "window": window, "started": False,
                    "error": "timeout after %d s" % args.timeout}
        os.unlink(path)
        wall = time.time() - started
        output = (done.stdout or "") + "\n" + (done.stderr or "")
        if "prepared prompt exceeds Engine max_context" in output and attempt < 2:
            attempt += 1
            continue
        break

    summary = {}
    for name, pattern in SUMMARY.items():
        for line in output.splitlines():
            found = pattern.match(line)
            if found:
                summary[name] = found.group(1) if not found.groups()[1:] else "".join(found.groups())
    keyring = {"checked": 0, "bad": 0, "mismatches": []}
    ranks = []
    for line in output.splitlines():
        if line.startswith("KVMEM_RANK"):
            found = re.search(
                r"KVMEM_RANK pass=(\d+) query=(\d+) block=(\d+) .*?"
                r"(rank=(\d+) top=(\d+) threshold=([\d.]+) gap=([-\d.]+)|state=(\w+))",
                line)
            if found:
                ranks.append({
                    "pass": int(found.group(1)), "query": int(found.group(2)),
                    "block": int(found.group(3)),
                    "rank": int(found.group(5)) if found.group(5) else None,
                    "top": int(found.group(6)) if found.group(6) else None,
                    "gap": float(found.group(8)) if found.group(8) else None,
                    "state": found.group(9) or "scored",
                })
        if line.startswith("KVMEM_KEYRING_MISMATCH") or line.startswith("KVMEM_KV_MISMATCH"):
            keyring["mismatches"].append(line.strip())
        found = re.match(
            r"KVMEM_ARCHIVE .*keyring_copy=(\d+) keyring_use=(\d+) keyring_sweep=(\d+) "
            r"keyring_checked=(\d+) keyring_bad=(\d+)", line)
        if found:
            keyring["copy"] = keyring.get("copy", 0) + int(found.group(1))
            keyring["use"] = keyring.get("use", 0) + int(found.group(2))
            keyring["sweep"] = keyring.get("sweep", 0) + int(found.group(3))
            keyring["checked"] += int(found.group(4))
            keyring["bad"] += int(found.group(5))
    answer = "\n".join(line for line in output.splitlines() if not LOG_LINE.match(line)).strip()
    # A diagnostic line can end up glued into a generated line; it is not part of the answer.
    answer = re.sub(r"KVMEM_[A-Z]+[^\n]*", "", answer)
    # The answer only: diagnostics carry the code too (the locator prints it) and must not count.
    # The model quotes the needle with token-level spacing ("9 9 5 9 1 2", "IMPORTANT :"), so the
    # code's digits may carry whitespace between them; punctuation breaks the match, and a digit
    # on either side means the match sits inside a longer number rather than naming the code.
    recalled = re.search(r"(?<!\d)" + r"\s*".join(code) + r"(?!\d)", answer) is not None
    generated = int(summary.get("generated", 0) or 0)
    # A budget that ends the answer mid-quote is not a miss: the model was on its way to the code.
    truncated = not recalled and generated >= args.max_new
    behind = int(round((1.0 - depth) * int(summary.get("prompt tokens", 0) or 0)))
    return {"tokens": tokens, "window": window, "depth": depth, "started": True,
            "kv_dtype": getattr(args, "kv_dtype", None),
            "rc": done.returncode, "code": code, "recalled": recalled,
            "truncated": truncated, "generated": generated, "behind": behind,
            "prompt_tokens": int(summary.get("prompt tokens", 0) or 0),
            "max_context": int(summary.get("max context", 0) or 0),
            "prefill": summary.get("prefill", ""), "decode": summary.get("decode", ""),
            "finish": summary.get("finish", ""), "lines": lines, "wall_s": round(wall, 1),
            "keyring": keyring, "ranks": ranks,
            "answer": " ".join(answer.split())[:400]}


def describe(cell):
    window = cell["window"] or "none"
    return "%6d tok  depth %-5.3f  window %6s" % (cell["tokens"], cell["depth"], window)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exe", required=True, help="the inference CLI (ninfer or ninfer.exe)")
    parser.add_argument("--model", required=True, help="the artifact directory")
    parser.add_argument("--ngram-table", help="the n-gram table artifact, when the model needs one")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="a maintained matrix")
    parser.add_argument("--contexts", help="comma-separated context lengths, in tokens")
    parser.add_argument("--depths", default="0.05,0.95",
                        help="comma-separated needle depths, as a fraction of the context")
    parser.add_argument("--windows", default="0,16384,32768",
                        help="comma-separated --kvmem-budget values; 0 runs without KVMem")
    parser.add_argument("--needle", choices=sorted(NEEDLE_STYLES), default="record",
                        help="the needle's register: 'record' states the code as one more ledger "
                             "line (the default); 'important' is the older marker wording, which "
                             "the §8.1 and §12.18 tables were measured with")
    parser.add_argument("--sink", type=int, default=0, help="--kvmem-sink-tokens (0: the default)")
    parser.add_argument("--archive", type=int, default=0,
                        help="--kvmem-archive positions (0: off); needs a window")
    parser.add_argument("--recall", type=int, default=0,
                        help="--kvmem-recall positions (0: off); needs an archive")
    parser.add_argument("--shortlist", default="off",
                        help="--kvmem-page-shortlist MODE: 'off' (the cells' baseline, default), "
                             "'auto' or a page count")
    parser.add_argument("--verify", action="store_true",
                        help="pass --kvmem-verify-transfers and report key-ring read-backs")
    parser.add_argument("--rank", action="store_true",
                        help="report the needle code's blocks' score ranks every step")
    parser.add_argument("--max-new", type=int, default=160, help="generated tokens a cell")
    parser.add_argument("--repeat", type=int, default=1,
                        help="runs of every cell: a greedy decode (--temperature 0) must answer the "
                             "same thing every time, and a cell that does not is a finding of its "
                             "own rather than a cell to read a verdict from")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--kv-dtype",
                        help="the KV storage under test (bf16 by default); one format is one K/V "
                             "codec pair, see tools/kvmem_storage_sweep.py for the full set")
    parser.add_argument("--timeout", type=int, default=5400, help="per-cell seconds")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--json", dest="json_out", help="write every cell's details here")
    args = parser.parse_args()

    if args.preset:
        cells = [{"tokens": spec["tokens"], "depth": depth, "window": window}
                 for spec in PRESETS[args.preset]
                 for window in spec["windows"]
                 for depth in spec["depths"]]
    else:
        if not args.contexts:
            parser.error("--contexts is required without --preset")
        depths = tuple(float(d) for d in args.depths.split(","))
        cells = [{"tokens": int(t), "depth": d, "window": int(w)}
                 for t in args.contexts.split(",") for d in depths
                 for w in args.windows.split(",")]

    results = []
    for cell in cells:
        result = run_cell(args, cell)
        results.append(result)
        if not result["started"]:
            print("%s  FAILED to start: %s" % (describe(cell), result["error"]), flush=True)
            continue
        verdict = ("HIT" if result["recalled"] else
                   "TRUNC" if result["truncated"] else "MISS")
        print("%s  prompt %6d tok  %5d behind  prefill %-6s dec %-5s %3.0f s  %-5s %-12s  %s"
              % (describe(cell), result["prompt_tokens"], result["behind"], result["prefill"],
                 result["decode"], result["wall_s"], verdict, result["finish"],
                 result["answer"][:96]), flush=True)
        if args.repeat > 1:
            # The same prompt twice must give the same tokens: decoding is greedy, so anything
            # else is a nondeterminism in the pipeline and makes the cell's verdict worthless.
            differ = []
            for _ in range(args.repeat - 1):
                again = run_cell(args, cell)
                if (not again["started"] or again["answer"] != result["answer"] or
                        again["recalled"] != result["recalled"]):
                    differ.append(again)
            if differ:
                print("    NOT DETERMINISTIC: %d of %d reruns differ"
                      % (len(differ), args.repeat - 1), flush=True)
                for again in differ:
                    print("      %5d tok  %-5s  %s"
                          % (again.get("prompt_tokens", 0),
                             "HIT" if again.get("recalled") else
                             "TRUNC" if again.get("truncated") else "MISS",
                             (again.get("answer") or again.get("error", ""))[:96]), flush=True)
            else:
                print("    deterministic: %d reruns, the same %d tokens every time"
                      % (args.repeat - 1, result["generated"]), flush=True)
        if result["truncated"]:
            print("    the %d-token budget cut the answer off; rerun with more --max-new"
                  % args.max_new, flush=True)
        if result["rc"] != 0:
            print("    rc=%d: %s" % (result["rc"], result["answer"].splitlines()[-1:]), flush=True)
        if result.get("ranks"):
            ranks = result["ranks"]
            for p in (1, 2):
                scored = [r for r in ranks if r["pass"] == p and r["rank"] is not None]
                if not scored:
                    states = {r["state"] for r in ranks if r["pass"] == p}
                    if states:
                        print("    rank pass %d: never scored (%s)" % (p, "/".join(sorted(states))),
                              flush=True)
                    continue
                best = min(scored, key=lambda r: r["rank"])
                top = sum(1 for r in scored if r["rank"] <= (r["top"] or 512))
                print("    rank pass %d: %d/%d block-calls in top-%d; best rank %d (gap %+.3f) "
                      "block %d query %d"
                      % (p, top, len(scored), best["top"] or 512, best["rank"], best["gap"],
                         best["block"], best["query"]), flush=True)
                for r in scored[-3:]:
                    print("      query %d block %d rank %d gap %+.3f"
                          % (r["query"], r["block"], r["rank"], r["gap"]), flush=True)
            kept = [r for r in ranks if r["pass"] == 3]
            if kept:
                yes = sum(1 for r in kept if r["state"] == "kept")
                last = [r for r in kept if r["query"] == max(x["query"] for x in kept)]
                print("    kept after row-to-block: %d/%d block-calls; last query: %s"
                      % (yes, len(kept),
                         ", ".join("b%d=%s" % (r["block"], r["state"]) for r in last)),
                      flush=True)
        if result.get("keyring"):
            keyring = result["keyring"]
            if keyring["checked"] or keyring["mismatches"]:
                print("    keyring read-back: %d checked (copy %d / use %d / sweep %d), %d bad"
                      % (keyring["checked"], keyring.get("copy", 0), keyring.get("use", 0),
                         keyring.get("sweep", 0), keyring["bad"]), flush=True)
            for line in keyring["mismatches"][:8]:
                print("    %s" % line, flush=True)

    print("", flush=True)
    print("\"behind\" is how far the needle sits before the last position, which is what a window "
          "keeps;\nMISS is the model reporting the text has no such code; TRUNC is the token "
          "budget\nending the answer first (often mid-quote of the needle), which says nothing "
          "about the recall", flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as out:
            json.dump({"cells": results, "args": vars(args)}, out, indent=1)
        print("wrote %s" % args.json_out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
