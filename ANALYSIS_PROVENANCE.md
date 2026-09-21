# Analysis provenance and generated-output policy

## Hygiene baseline

On 2026-09-21, reproducible local artifacts were intentionally removed during
project hygiene: compiled executables, object files, Python caches, generated
root CSVs, root HMM result CSVs, and generated CSV/PNG outputs under
`analysis_outputs/`. Raw `data/`, C/Python source, `.venv/`,
`analysis_outputs/README.md`, `model_validation_panel.py`, and
`sex_state_analysis.py` remain. The cleanup does not change or invalidate the
underlying analysis specification.

## Last inspected analysis summary

- Candidate state counts: K=2 through K=12.
- BIC-selected model: K=7, BIC `19283.1050691562`.
- AIC-selected model: K=11, AIC `18716.42913118978`.
- K=7 total log likelihood: `-9329.788090346192`.
- K=7 restart winner: restart 1, seed `20260823`, final log likelihood
  `-9329.7880903461937`, 100 iterations.

## Reproduction order

```bash
make clean all
./ivsa_pipeline data observations.csv metadata.csv
python3 scripts/generate_k_sweep_outputs.py
make figures
python3 scripts/compare_hmm_models.py
```

The sweep script uses the candidate K values in
`analysis_outputs/k_sweep_results.csv`; retain or restore that input summary
before rerunning a full sweep. The generated `analysis_outputs/README.md`
describes the expected per-K artifact layout.

## Current source state

This provenance record describes the current working tree, including dynamic-K
merge/plot support and K=7 interpretation wiring that were uncommitted at the
time of documentation.
