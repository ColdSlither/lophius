# Model registry

One YAML record per model artifact: what it is, where it came from, how it was made,
what it measured, and what we learned.

- Schema: [`../schema/registry.schema.json`](../schema/registry.schema.json)
- Loader: `src/lophius/registry.py` (stdlib + PyYAML only, no torch/panel)
- CLI: `src/lophius/registry_cli.py`

This store is the **single source of truth**. Obsidian notes are generated from it, so
the notes never drift.

## Use it

```bash
cd <repo root>
PYTHONPATH=src python3 -m lophius.registry_cli list
PYTHONPATH=src python3 -m lophius.registry_cli show qwen3.5-4b-noslop
PYTHONPATH=src python3 -m lophius.registry_cli validate
PYTHONPATH=src python3 -m lophius.registry_cli export-obsidian --out /path/to/vault/Models
```

## Add a record

1. Copy an existing `recipes/*.yaml` and set a unique `id` (it must equal the filename stem).
2. Fill `artifacts.files` with real `sha256` values (use `sha256sum`).
3. Every metric carries its own `method`, `split` and `artifact` so numbers stay comparable
   and circularity is visible.
4. Run `validate` before committing.
