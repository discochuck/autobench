# Contributing to Autobench

Pull requests for new engine sources, model profiles, adapters, and backend improvements are welcome!

## Adding a New Source

1. Add a `[[profiles]]` entry to [sources.example.toml](sources.example.toml) (and a `[channels]` entry if it uses `stable_git_tag` or `git_branch`).
2. Pin `baseline.revision` to a full 40-character commit SHA.
3. Choose a `track` mode:
   - `"release"` (default) — every stable release/tag
   - `"minor"` — major and minor bumps only (skips patch releases)
   - `"major"` — major bumps only
   - `"commits"` — branch HEAD commits (set `branch = "main"` or `"master"`)
4. **Do not include personal file paths** (e.g. `/home/...`), API tokens, or local run artifacts. Engine profiles inherit the user's test model from `[default_model]`.
5. If your source requires a new adapter, place it under `adapters/` and make sure it writes `result.json` with a `verdict` of `improved`, `regressed`, `inconclusive`, or `blocked`.

## Validation & Tests

Before opening a PR, run both checks:

```sh
python3 autobench.py --config sources.example.toml validate
python3 -m unittest -v
```
