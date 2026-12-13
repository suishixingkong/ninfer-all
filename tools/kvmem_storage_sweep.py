#!/usr/bin/env python3
"""Every KV storage KVMem admits, through the same recall cells, each beside a control that fits.

The two recall fixes of docs/maintainer/qwen4-kvmem.md §12.17 were measured on BF16, and a KV
storage is not one knob: each `--kv-dtype` is a whole K/V codec pair (key plane coding, value plane
coding, their scale groups), and `paged_kv_storage_layout` only accepts whole formats. So a format
that answers a needle says the archive/recall path is format-independent; a format that misses says
nothing at all until its control also misses.

One control an arm, therefore, and the control is the same prompt with **no window** (`--kvmem-budget`
absent, every position resident): the codec alone decides, no eviction, no archive, no recall. A
windowed cell is read only against its own control:

  control HIT + cell HIT     the recall path works under this codec
  control MISS + cell MISS   the codec itself does not keep this code; not a recall finding
  control HIT + cell MISS    a recall finding, and the cell to open first

Cells (a needle near the head, so the window must have dropped it long before the question):

  mech  16,384 tokens / window 4,096 / archive 8,192 / pool 8,192   needle at 30%
  deep  65,536 tokens / window 32,768 / archive 65,536 / pool 32,768  needle at 20%

The needle depths are chosen against the **sink**, not just the window: --kvmem-sink-tokens defaults
to 1,024, so a needle at 5% of 16K (~819) is still readable with no recall at all -- it measured a
HIT on all four arms and would have certified a recall path it never exercised (docs §12.19).

The formats KVMem refuses on this build are listed with the reason rather than run: `fp16` (the
admission message lists BF16/INT8/FP8/NVFP4/K8V4/RK8V4/RK4V4/RK4V4-E8/RK2V4-E8 and no FP16),
`bf16p` (needs sm_75; a V100 is sm_70) and `mxfp8` (Inkling 2's own cache). --dtypes still accepts
any of them, so a run on a newer card needs no edit.

Stdlib only, and the cells themselves come from kvmem_needle_probe: same prompt builder, same seed
per cell, so a storage's run is comparable with the probe's own BF16 cells. `--needle important`
rebuilds the §12.18 prompts, which were taken with that wording; the default is that tool's current
one (`record`, docs §12.24).

From the repository root:
  python3 tools/kvmem_storage_sweep.py --exe build/portable/ninfer.exe \
      --model /models/Qwen4-35B-A3B.ninfer --ngram-table /models/ngram.ninfer --json sweep.json

Resumable: every run is written to --json as it finishes, and a rerun skips what is already there.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kvmem_needle_probe as probe

# Every storage KVMem admits, in the order its admission message names them, with the pair each
# flag stands for. `--kv-dtype` has no K/V mixing: these nine are the whole reachable set.
STORAGES = {
    "bf16": "BF16 keys and values",
    "int8": "INT8 G64 keys and values",
    "fp8": "FP8 E4M3 keys, one FP16 row scale",
    "nvfp4": "NVFP4 e2m1 keys and values, G16 scales",
    "k8v4": "FP8 keys, NVFP4 values",
    "rk8v4": "rotated INT8 keys, packed INT4 values",
    "rk4v4": "rotated Lloyd-Max 4-bit keys, packed INT4 values",
    "rk4v4-e8": "E8-snapped INT4 keys, packed INT4 values",
    "rk2v4-e8": "E8 root-code keys, packed INT4 values",
}
REFUSED = {
    "fp16": "KVMem admission lists no FP16: 'KVMem requires ... BF16/INT8/FP8/NVFP4/K8V4/RK8V4/"
            "RK4V4/RK4V4-E8/RK2V4-E8'",
    "bf16p": "needs sm_75 or newer; a V100 is sm_70",
    "mxfp8": "Inkling 2's own cache",
}
CELLS = (
    {"name": "mech", "tokens": 16384, "depth": 0.30, "window": 4096, "archive": 8192,
     "recall": 8192},
    {"name": "deep", "tokens": 65536, "depth": 0.20, "window": 32768, "archive": 65536,
     "recall": 8192},
)


def run(args, storage, cell, control):
    """One probe launch: the cell's prompt, this storage, and (control) no window at all."""
    cell_args = argparse.Namespace(
        exe=args.exe, model=args.model, ngram_table=args.ngram_table, device=args.device,
        # No --kvmem-track-text: the rank diagnostic makes every pass eager (track_diag), which
        # would measure the pre-graph path rather than the one a run takes.
        max_new=args.max_new, timeout=args.timeout, seed=args.seed, verify=False, rank=False,
        sink=0, kv_dtype=storage, needle=args.needle,
        archive=0 if control else cell["archive"], recall=0 if control else cell["recall"])
    spec = {"tokens": cell["tokens"], "depth": cell["depth"], "window": cell["window"]}
    if control:
        # The same text and the same code, launched with no window: the probe keys the prompt off
        # `window`, so the control has to name the cell's window and only the budget differ.
        spec["budget"] = 0
    result = probe.run_cell(cell_args, spec)
    result["storage"] = storage
    result["cell"] = cell["name"]
    result["control"] = control
    result["needle"] = args.needle
    result.pop("ranks", None)
    return result


def verdict(result):
    if not result.get("started"):
        return "FAILED"
    if result.get("recalled"):
        return "HIT"
    return "TRUNC" if result.get("truncated") else "MISS"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exe", required=True, help="the inference CLI (ninfer or ninfer.exe)")
    parser.add_argument("--model", required=True, help="the artifact directory")
    parser.add_argument("--ngram-table", help="the n-gram table artifact, when the model needs one")
    parser.add_argument("--dtypes", default=",".join(STORAGES),
                        help="comma-separated --kv-dtype values (default: every storage KVMem "
                             "admits; any other name is passed through as-is)")
    parser.add_argument("--cells", default="mech,deep",
                        help="comma-separated cell names: mech, deep")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=400,
                        help="generated tokens a run; the answer is one code, so this only has to "
                             "cover a model that thinks first")
    parser.add_argument("--timeout", type=int, default=3600, help="per-run seconds")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--needle", choices=("record", "important"), default="record",
                        help="the needle's register (see kvmem_needle_probe --needle); 'important' "
                             "reproduces the §12.18 table")
    parser.add_argument("--json", dest="json_out", default="kvmem_storage_sweep.json",
                        help="results file; an existing file is resumed, not overwritten")
    args = parser.parse_args()

    wanted = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    cells = [c for c in CELLS if c["name"] in args.cells.split(",")]
    if not cells:
        parser.error("no cell named in --cells")
    results = {}
    if os.path.exists(args.json_out):
        with open(args.json_out, encoding="utf-8") as f:
            results = json.load(f).get("cells", {})

    for storage in wanted:
        for cell in cells:
            for control in (True, False):
                key = "%s/%s/%s" % (storage, cell["name"], "control" if control else "cell")
                # A finished run of another needle register is not this file's answer: the code
                # and the prompt both come from the register, so the keys would otherwise blend
                # two different cells under one name.
                if (key in results and results[key].get("started") and
                        results[key].get("needle", "important") == args.needle):
                    print("skip %-24s %s" % (key, verdict(results[key])), flush=True)
                    continue
                print("run  %-24s %s" % (key, STORAGES.get(storage, "(not a known storage)")),
                      flush=True)
                result = run(args, storage, cell, control)
                results[key] = result
                with open(args.json_out, "w", encoding="utf-8") as f:
                    json.dump({"cells": results, "storages": STORAGES, "refused": REFUSED,
                               "args": vars(args)}, f, indent=1)
                print("     %-6s code %s  prefill %-6s  %s"
                      % (verdict(result), result.get("code", "-"),
                         result.get("prefill", "-"), (result.get("answer") or "")[:80]),
                      flush=True)

    print("\n%-10s %-6s %-8s %s" % ("storage", "cell", "control", "windowed"))
    findings = []
    for storage in wanted:
        for cell in cells:
            control = results.get("%s/%s/control" % (storage, cell["name"]))
            windowed = results.get("%s/%s/cell" % (storage, cell["name"]))
            if not control or not windowed:
                continue
            print("%-10s %-6s %-8s %s" % (storage, cell["name"], verdict(control),
                                          verdict(windowed)))
            if verdict(control) != "HIT":
                print("    control missed: the codec does not keep this code at this size, so the "
                      "windowed arm cannot be read as a recall finding", flush=True)
            elif verdict(windowed) != "HIT":
                findings.append((storage, cell["name"], windowed))
    print("\n%d storage-cells ran; %d windowed arm(s) missed over a control that hit"
          % (len(wanted) * len(cells), len(findings)), flush=True)
    for storage, name, result in findings:
        print("  FINDING %s/%s: %s" % (storage, name, (result.get("answer") or "")[:120]),
              flush=True)
    print("wrote %s" % args.json_out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
