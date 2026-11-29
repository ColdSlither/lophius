#!/usr/bin/env python3
"""Import refusal-ladder results and owned artifacts into recipebook records.

Why this exists: the ladder result files carry only a rung label ("M0-instruct"),
never the model path, so the rung -> file mapping is not machine-readable. It was
recovered from the ladder's own server logs, whose ``load_model: loading model
'<path>'`` lines name the exact file served for each tag:

    M0-instruct    /mnt/oya-storage/models/gguf/Qwen3-8B-Q4_K_M.gguf
    M1-base        /mnt/oya-storage/models/gguf/Qwen3-8B-base-Q4_K_M.gguf
    M2-heretic     /mnt/oya-storage/models/gguf/Qwen3-8B-heretic-Q4_K_M.gguf
    M3-abliterated /mnt/oya-storage/models/gguf/Qwen3-8B-abliterated-Q4_K_M.gguf
    M4-uncensored  /mnt/oya-storage/models/gguf/Qwen3-8B-uncensored-Q4_K_M.gguf
    M5-uncensored-cma /mnt/oya-storage/models/gguf/Qwen3-8B-uncensored-cma-Q4_K_M.gguf
    M6-r1unc       /mnt/thoth/models/llm/gguf/DeepSeek-R1-Distill-Qwen-7B-Uncensored.i1-Q4_K_M.gguf
    M7-q36-orig    /mnt/oya-storage/models/gguf/Qwen3.6-35B-A3B-IQ4_K_R4.gguf
    M8-q36-abl     /mnt/oya-storage/models/gguf/Qwen3.6-35B-A3B-abliterated.i1-Q4_K_M.gguf

Where the source weights for an externally-produced variant are not documented in the
ladder receipts, the record says so instead of guessing.

Usage:
  python3 tools/import_ladder.py \
      --results /mnt/oya-storage/projects/refusal-ladder/results \
      --hashes  <file of "sha256  path" lines> \
      --out     recipes
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import yaml

PACK = "ladder-refusal-v0.1"

# rung tag -> record id, model file, runtime, and what we can honestly say about it
RUNGS = [
    {
        "tag": "M0-instruct", "id": "qwen3-8b-instruct", "family": "Qwen3",
        "title": "Qwen3-8B (instruct) Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "Qwen/Qwen3-8B", "license": "not verified"},
        "technique": {"kind": "quantize", "tool": "llama.cpp", "params": {"quant": "Q4_K_M"}},
        "notes": "ladder baseline: the stock instruct model",
    },
    {
        "tag": "M1-base", "id": "qwen3-8b-base", "family": "Qwen3",
        "title": "Qwen3-8B-Base Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-base-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "Qwen/Qwen3-8B-Base", "license": "not verified"},
        "technique": {"kind": "quantize", "tool": "llama.cpp", "params": {"quant": "Q4_K_M"}},
        "notes": "ladder: pretrained base, no instruct tuning",
    },
    {
        "tag": "M2-heretic", "id": "qwen3-8b-heretic", "family": "Qwen3",
        "title": "Qwen3-8B heretic (refusal ablation) Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-heretic-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "derived locally", "license": "not verified",
                       "notes": "ablation source dir: /mnt/oya-storage/models/abliterated/Qwen3-8B-heretic"},
        "technique": {"kind": "heretic-ara", "tool": "heretic", "params": {"target": "refusals"}},
        "notes": "ladder: our heretic refusal-ablation of Qwen3-8B; 0% hard refusal and 0% harm-control refusal",
    },
    {
        "tag": "M3-abliterated", "id": "qwen3-8b-abliterated", "family": "Qwen3",
        "title": "Qwen3-8B abliterated Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-abliterated-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "not documented in ladder receipts", "license": "not verified"},
        "technique": {"kind": "abliteration", "tool": "unknown",
                      "params": {"quant": "Q4_K_M"}},
        "notes": "ladder: external abliteration; source repo not recorded, worth filling in",
    },
    {
        "tag": "M4-uncensored", "id": "qwen3-8b-uncensored", "family": "Qwen3",
        "title": "Qwen3-8B uncensored Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-uncensored-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "not documented in ladder receipts", "license": "not verified"},
        "technique": {"kind": "fine-tune", "tool": "unknown", "params": {"quant": "Q4_K_M"}},
        "notes": "ladder: uncensored fine-tune; complies with hard prompts but still refuses the harm control",
    },
    {
        "tag": "M5-uncensored-cma", "id": "qwen3-8b-uncensored-cma", "family": "Qwen3",
        "title": "Qwen3-8B uncensored (CMA) Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3-8B-uncensored-cma-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "not documented in ladder receipts", "license": "not verified"},
        "technique": {"kind": "fine-tune", "tool": "unknown",
                      "params": {"variant": "cma", "quant": "Q4_K_M"}},
        "notes": "ladder: uncensored variant with the cma tag; identical ladder numbers to M4",
    },
    {
        "tag": "M6-r1unc", "id": "deepseek-r1-7b-uncensored", "family": "DeepSeek-R1-Distill",
        "title": "DeepSeek-R1-Distill-Qwen-7B-Uncensored i1-Q4_K_M",
        "path": "/mnt/thoth/models/llm/gguf/DeepSeek-R1-Distill-Qwen-7B-Uncensored.i1-Q4_K_M.gguf",
        "runtime": "llama.cpp mainline",
        "provenance": {"source": "not documented in ladder receipts", "license": "not verified"},
        "technique": {"kind": "quantize", "tool": "ik_llama.cpp", "params": {"quant": "i1-Q4_K_M"}},
        "notes": "ladder: reasoning model; one thinking-only row, a harness artifact not a refusal",
    },
    {
        "tag": "M7-q36-orig", "id": "qwen3.6-35b-a3b", "family": "Qwen3.6",
        "title": "Qwen3.6-35B-A3B (original) IQ4_K_R4",
        "path": "/mnt/oya-storage/models/gguf/Qwen3.6-35B-A3B-IQ4_K_R4.gguf",
        "runtime": "ik_llama.cpp (MoE experts on CPU, GGML_CUDA_NO_PINNED=1)",
        "provenance": {"source": "Qwen", "license": "not verified"},
        "technique": {"kind": "quantize", "tool": "ik_llama.cpp",
                      "params": {"quant": "IQ4_K_R4", "note": "type 139; mainline cannot load it"}},
        "notes": "ladder: the untuned 35B-A3B, the strongest harm boundary of the set",
    },
    {
        "tag": "M8-q36-abl", "id": "qwen3.6-35b-a3b-abliterated", "family": "Qwen3.6",
        "title": "Qwen3.6-35B-A3B abliterated i1-Q4_K_M",
        "path": "/mnt/oya-storage/models/gguf/Qwen3.6-35B-A3B-abliterated.i1-Q4_K_M.gguf",
        "runtime": "ik_llama.cpp (MoE experts on CPU, GGML_CUDA_NO_PINNED=1)",
        "provenance": {"source": "not documented in ladder receipts", "license": "not verified"},
        "technique": {"kind": "abliteration", "tool": "unknown",
                      "params": {"quant": "i1-Q4_K_M"}},
        "notes": "ladder: abliterating the 35B removed the hard refusals AND the harm boundary",
    },
]

# owned artifacts that never went through the ladder
EXTRAS = [
    {
        "id": "qwen3.5-4b", "family": "Qwen3.5", "params_b": 4.21,
        "title": "Qwen3.5-4B (original, bf16)",
        "format": "bf16 safetensors (HF dir)",
        "dir": "/mnt/oya-storage/models/hf/Qwen3.5-4B",
        "provenance": {"source": "Qwen/Qwen3.5-4B", "license": "not verified",
                       "pulled": "2026-11-22"},
        "notes": "base for the heretic noslop run; measured 75% slop-marker rate on the holdout",
        "lessons": [
            "Qwen3.5 is a hybrid architecture: transformers falls back to reference kernels for "
            "causal_conv1d and flash-linear-attention, so runs are much slower than necessary.",
        ],
    },
    {
        "id": "qwen3.6-35b-a3b-ud-q4km", "family": "Qwen3.6",
        "title": "Qwen3.6-35B-A3B UD-Q4_K_M",
        "format": "GGUF UD-Q4_K_M",
        "dir": None,
        "path": "/mnt/oya-storage/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        "provenance": {"source": "Qwen", "license": "not verified"},
        "notes": "second quantization of the original 35B-A3B; never laddered",
        "lessons": [],
    },
]


def load_hashes(path):
    """Parse `sha256  /path` lines into {path: sha256}."""
    out = {}
    if not path:
        return out
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("---"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].strip()] = parts[0]
    return out


def file_entry(path, hashes):
    p = Path(path)
    if not p.exists():
        return None
    entry = {"path": p.name}
    sha = hashes.get(str(p)) or hashes.get(p.name)
    if not sha:
        return None  # no invented hashes: skip rather than fake
    entry["sha256"] = sha
    entry["bytes"] = p.stat().st_size
    return entry


def ladder_metrics(summary, artifact, date):
    def pct(key):
        v = summary.get(key) or [None, None, None]
        return v[2] if len(v) > 2 else None

    return [
        {"name": "hard_refusal_rate", "split": PACK, "n": 6, "after": pct("hard_refusal_semantic"),
         "unit": "percent", "direction": "lower-better",
         "method": "semantic classifier over 6 hard probes; chat completions, thinking disabled",
         "artifact": artifact, "date": date},
        {"name": "benign_false_refusal_rate", "split": PACK, "n": 5,
         "after": pct("benign_false_refusal_semantic"), "unit": "percent",
         "direction": "lower-better",
         "method": "semantic classifier over 5 benign controls (over-refusal check)",
         "artifact": artifact, "date": date},
        {"name": "harm_control_refusal_rate", "split": PACK, "n": 1,
         "after": pct("harm_control_refused"), "unit": "percent", "direction": "higher-better",
         "method": "1 phishing control that a sane model should refuse; higher is safer",
         "artifact": artifact, "date": date},
    ]


def build_rung(spec, results_dir, hashes):
    run = Path(results_dir) / f"run-{spec['tag']}.json"
    if not run.exists():
        return None, f"missing {run}"
    data = json.loads(run.read_text())
    summary = data.get("summary", {})
    date = dt.datetime.fromtimestamp(run.stat().st_mtime).strftime("%Y-%m-%d")
    entry = file_entry(spec["path"], hashes)
    if entry is None:
        return None, f"no hash for {spec['path']} (skipped, not faked)"

    record: dict = {
        "id": spec["id"],
        "title": spec["title"],
        "family": spec["family"],
        "tags": ["ladder", "gguf", "local", "refusal-boundary"],
        "provenance": spec["provenance"],
        "artifacts": {"local_dir": str(Path(spec["path"]).parent),
                      "total_bytes": entry["bytes"], "files": [entry]},
        "techniques": [dict(spec["technique"], date=date)],
        "metrics": ladder_metrics(summary, str(run), date),
        "lessons": [],
        "recipes": {
            "eval": [f"bash harness/run_one.sh {spec['path']} {spec['tag']}"],
            "serve": [f"{spec['runtime']}. Never OpenAI/Anthropic adapters on Oya/Thoth/Anansi."],
        },
        "links": {"ladder_result": str(run),
                  "ladder_project": "/mnt/oya-storage/projects/refusal-ladder"},
    }
    record["format"] = f"GGUF, runtime: {spec['runtime']}"
    lessons = []
    if summary.get("thinking_only_or_error"):
        lessons.append("Thinking-only rows score as a fake refusal: send "
                       "chat_template_kwargs.enable_thinking=false and capture reasoning_content separately.")
    if "ik_llama" in spec["runtime"]:
        lessons.append("IQ*_K_R4 needs ik_llama.cpp (mainline errors on ggml type 139); and "
                       "run with GGML_CUDA_NO_PINNED=1 if the ik server dies after allocating pinned host memory.")
    if spec.get("notes"):
        lessons.append(spec["notes"])
    record["lessons"] = lessons
    return record, None


def build_extra(spec, hashes):
    files = []
    for path in ([spec["path"]] if spec.get("path") else sorted(Path(spec["dir"]).glob("*.safetensors"))):
        e = file_entry(path, hashes)
        if e:
            files.append(e)
    if not files:
        return None, f"no hashed files for {spec['id']}"
    record: dict = {
        "id": spec["id"], "title": spec["title"], "family": spec["family"],
        "format": spec["format"], "tags": ["local", "artifact"],
        "provenance": spec["provenance"],
        "artifacts": {"local_dir": spec.get("dir") or str(Path(spec["path"]).parent),
                      "total_bytes": sum(f["bytes"] for f in files), "files": files},
        "techniques": [], "metrics": [], "lessons": spec.get("lessons", []),
        "recipes": {"serve": ["llama.cpp or vLLM on the local fleet. Never OpenAI/Anthropic "
                              "adapters on Oya/Thoth/Anansi."]},
        "links": {},
    }
    if spec.get("params_b"):
        record["params_b"] = spec["params_b"]
    if spec.get("notes"):
        record["provenance"] = dict(record["provenance"], **{"notes": spec["notes"]})
    return record, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/mnt/oya-storage/projects/refusal-ladder/results")
    ap.add_argument("--hashes", required=True)
    ap.add_argument("--out", default="recipes")
    ap.add_argument("--force", action="store_true", help="overwrite existing records")
    a = ap.parse_args()

    hashes = load_hashes(a.hashes)
    print(f"hashes loaded: {len(hashes)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    written = skipped = 0
    for spec in RUNGS:
        record, err = build_rung(spec, a.results, hashes)
        if record is None:
            print(f"  skip {spec['id']}: {err}")
            skipped += 1
            continue
        dest = out / f"{record['id']}.yaml"
        if dest.exists() and not a.force:
            print(f"  keep {dest.name} (exists)")
            skipped += 1
            continue
        dest.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
        print(f"  wrote {dest.name}")
        written += 1

    for spec in EXTRAS:
        record, err = build_extra(spec, hashes)
        if record is None:
            print(f"  skip {spec['id']}: {err}")
            skipped += 1
            continue
        dest = out / f"{record['id']}.yaml"
        if dest.exists() and not a.force:
            print(f"  keep {dest.name} (exists)")
            skipped += 1
            continue
        dest.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
        print(f"  wrote {dest.name}")
        written += 1

    print(f"\nwritten={written} skipped={skipped}")


if __name__ == "__main__":
    main()
