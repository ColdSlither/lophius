<img width="128" align="right" alt="Logo" src="docs/images/logo.png" />

# Lophius: A workbench for language model research<br><br>[![Discord](https://img.shields.io/discord/1535898067386236928?color=5865F2&label=discord&labelColor=black&logo=discord&logoColor=white&style=for-the-badge)](https://discord.gg/jKSzmWMBAH) [![Follow us on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/follow-us-on-hf-md-dark.svg)](https://huggingface.co/lophius-org)

### See https://lophius.org for details!

<picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/model_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/model_light.png">
    <img alt="Screenshot" src="docs/images/model_light.png">
</picture>


## License

Copyright &copy; 2026  Philipp Emanuel Weidmann (<pew@worldwidemann.com>) + contributors

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.

**By contributing to this project, you agree to release your
contributions under the same license.**

---

## Fork additions (ColdSlither)

This is a fork of [p-e-w/lophius](https://github.com/p-e-w/lophius) with a **model
registry** added: a per-model recipe book, so a model's provenance, techniques,
benchmarks and lessons travel with the model instead of dying in a chat log.

Added here, and not present upstream:

| path | what it is |
|---|---|
| `recipes/` | one YAML record per model artifact (identity, provenance, techniques, metrics, lessons, exact recipes) |
| `schema/registry.schema.json` | the JSON Schema every record is validated against |
| `src/recipebook/` | dependency-free data layer (standard library + PyYAML) and CLI |
| `src/lophius/registry_ui.py` | a Panel viewer (`RegistryViewer`) listing records with a detail pane |
| `tools/import_ladder.py` | imports refusal-ladder results into records |

```bash
# registry CLI (no workbench stack needed)
PYTHONPATH=src python3 -m recipebook.cli list
PYTHONPATH=src python3 -m recipebook.cli validate
PYTHONPATH=src python3 -m recipebook.cli export-obsidian --out /path/to/vault/Models
```

`recipes/` is the single source of truth; Obsidian notes are generated from it, so the
notes cannot drift. All additions are licensed **AGPL-3.0-or-later**, inherited from
upstream.
