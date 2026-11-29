"""CLI for the model registry (recipebook).

    PYTHONPATH=src python3 -m recipebook.cli list
    PYTHONPATH=src python3 -m recipebook.cli show qwen3.5-4b-noslop
    PYTHONPATH=src python3 -m recipebook.cli validate
    PYTHONPATH=src python3 -m recipebook.cli export-obsidian --out /path/to/vault/Models

Runs without loading the workbench's heavy dependencies (panel, torch).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:  # installed / run as a module
    from . import registry
except ImportError:  # allow `python src/recipebook/cli.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from recipebook import registry

import yaml


def cmd_list(args) -> int:
    rows = registry.load_all(args.recipes_dir)
    if not rows:
        print(f"no records in {args.recipes_dir}")
        return 0
    width = max(len(r.id) for r in rows)
    for r in rows:
        print(f"{r.id:<{width}}  {r.headline_metric()}")
    print(f"\n{len(rows)} record(s)")
    return 0


def cmd_show(args) -> int:
    try:
        record = registry.get(args.id, args.recipes_dir)
    except KeyError:
        print(f"no such record: {args.id}", file=sys.stderr)
        return 2
    print(yaml.safe_dump(record.data, sort_keys=False, allow_unicode=True))
    return 0


def cmd_validate(args) -> int:
    bad = 0
    for record in registry.load_all(args.recipes_dir):
        errs = registry.validate(record)
        if errs:
            bad += 1
            print(f"FAIL {record.id}")
            for e in errs:
                print(f"   {e}")
        else:
            print(f"ok   {record.id}")
    if not bad:
        print("all records valid")
    return 1 if bad else 0


def render_note(record: registry.Record) -> str:
    d = record.data
    out = [
        "---",
        f"id: {record.id}",
        f"family: {record.family}",
        f"tags: [{', '.join(record.tags)}]",
        "generated: true",
        "source: recipebook registry",
        "---",
        "",
        f"# {record.title}",
        "",
        f"*Generated from `recipes/{record.id}.yaml`. Do not edit by hand.*",
        "",
    ]
    if record.params_b:
        out.append(f"- **Params**: {record.params_b:g}B")
    if d.get("format"):
        out.append(f"- **Format**: {d['format']}")
    if record.parents:
        out.append(f"- **Derived from**: {', '.join(record.parents)}")
    if (d.get("artifacts") or {}).get("local_dir"):
        out.append(f"- **Local**: `{d['artifacts']['local_dir']}`")
    out.append("")

    if record.techniques:
        out += ["## Techniques", ""]
        for t in record.techniques:
            head = f"- **{t.get('kind', '?')}**"
            if t.get("tool"):
                head += f" ({t['tool']} {t.get('tool_version', '')})".replace(" )", ")")
            out.append(head)
            if t.get("kl_divergence") is not None:
                out.append(f"  - KL divergence: {t['kl_divergence']}")
            if t.get("params"):
                out.append("  - Params: "
                           + ", ".join(f"{k}={v}" for k, v in t["params"].items()))
        out.append("")

    if record.metrics:
        out += ["## Metrics", ""]
        for m in record.metrics:
            line = f"- **{m['name']}**: "
            if m.get("before") is not None and m.get("after") is not None:
                line += f"{m['before']} -> {m['after']}"
            elif m.get("after") is not None:
                line += f"{m['after']}"
            else:
                line += f"{m.get('before', '?')}"
            if m.get("unit"):
                line += f" {m['unit']}"
            if m.get("n"):
                line += f" (n={m['n']})"
            out.append(line)
            if m.get("method"):
                out.append(f"  - Method: {m['method']}")
            if m.get("split"):
                out.append(f"  - Split: `{m['split']}`")
        out.append("")

    if record.lessons:
        out += ["## Lessons learned", ""]
        out += [f"- {x}" for x in record.lessons]
        out.append("")

    recipes = d.get("recipes") or {}
    if recipes:
        for kind in ("train", "eval", "serve"):
            for cmd in recipes.get(kind) or []:
                out += [f"## Recipe: {kind}", "", "```bash", cmd, "```", ""]

    links = d.get("links") or {}
    if links:
        out += ["## Links", ""]
        out += [f"- **{k}**: {v}" for k, v in links.items()]
        out.append("")
    return "\n".join(out)


def cmd_export_obsidian(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for record in registry.load_all(args.recipes_dir):
        (out / f"{record.id}.md").write_text(render_note(record))
        written += 1
    print(f"wrote {written} note(s) to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="recipebook", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes-dir", default=str(registry.DEFAULT_RECIPES_DIR))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="one line per record").set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", help="print one record as YAML")
    p_show.add_argument("id")
    p_show.set_defaults(func=cmd_show)

    sub.add_parser("validate",
                   help="validate every record against the schema").set_defaults(func=cmd_validate)

    p_exp = sub.add_parser("export-obsidian", help="write one markdown note per record")
    p_exp.add_argument("--out", required=True, help="target directory, e.g. a vault folder")
    p_exp.set_defaults(func=cmd_export_obsidian)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
