## Track & Summary
- **Track:** Track [1 / 2 / 3 / 4 / 5 / 6]
- **Module / Files touched:** `...`
- **What this PR adds:**

## Shared Contract & Quality Checklist
- [ ] Reads exclusively from DuckDB SQL mart views (`sql/`) — no direct raw CSV merges inside `src/`.
- [ ] Emitted records pass Pydantic validation (`outputs/findings.json` 11-key schema).
- [ ] Monthly FRED macro indicators are NOT placed into order-level matching/DML.
- [ ] Local verification passed: `python run_poc.py --skip-api && pytest -v`
- [ ] Updated module docstrings / `TODO(full-solution)` notes for Team KT.
