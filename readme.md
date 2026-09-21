How to run the IVSA pipeline:

```bash
make clean
make
./ivsa_pipeline <data_dir> <observations.csv> <metadata.csv>
```

Example:

```bash
./ivsa_pipeline data observations.csv metadata.csv
```

`observations.csv` is the lean HMM input stream (`sequence_id`, `step_index`, `obs_*`, `exposure_fraction`).
`metadata.csv` contains the remaining analysis/provenance columns and can be joined back using `sequence_id` + `step_index`.

## Standalone NB-HMM forward executable

Build both programs with `make clean all`, then run:

```bash
./ivsa_hmm_forward <observations.csv> <output_prefix> [-k K] [-p params.csv] [--posteriors] [--viterbi] [--train] [--max-iters N] [--tol DELTA] [--restarts N] [--seed N]
```

The observations header must be exactly
`sequence_id,step_index,obs_infusions,obs_active,obs_inactive,exposure_fraction`.
Sequence rows must form contiguous blocks with strictly increasing step indices.
`exposure_fraction` is retained in memory and output inputs but is intentionally
inert in emissions in this v1 implementation. The three negative-binomial
channels are conditionally independent. Without `-p`, deterministic defaults
are generated for `K` (default 3) states and saved as
`<output_prefix>_init_params.csv`.

The parameter CSV has the fixed header
`kind,index_a,index_b,channel,value1,value2`; `states`, `pi`, `transition`, and
`nb` rows store the state count, initial probabilities, transition
probabilities, and NB mean/dispersion values respectively. The executable
writes `<output_prefix>_loglik.csv` and `<output_prefix>_logalpha.csv`.
With the gated `--posteriors` option it additionally writes
`<output_prefix>_logbeta.csv`, `<output_prefix>_gamma.csv`, and
`<output_prefix>_xi.csv`. Log-alpha and log-beta remain in log space;
gamma and xi are normalized probabilities. Gamma rows use the header
`sequence_id,step_index,state,gamma`, xi rows use
`sequence_id,step_index,state_i,state_j,xi`, and xi's step index is
the source (time `t`) of the transition to `t+1`.

Baum-Welch uses a gamma-weighted method-of-moments update for NB parameters.
If a state's weighted variance is less than or equal to its weighted mean,
the NB dispersion fallback is triggered and the previous dispersion is
retained. The training output explicitly lists these final-iteration
fallbacks. This is a known limitation: a negative-binomial emission cannot
represent underdispersed count data; numerical NB maximum-likelihood fitting
or another emission model may be needed in a future version.
With the independently gated `--viterbi` option it additionally writes
`<output_prefix>_viterbi.csv` and `<output_prefix>_viterbi_loglik.csv`,
using the exact headers `sequence_id,step_index,state` and
`sequence_id,best_path_log_prob`, respectively.

### Baum-Welch training

Pass `--train` to fit all sequences jointly with the negative-binomial
Baum-Welch estimator. Training starts from `-p` when supplied, otherwise from
the deterministic defaults (and still writes the initial parameter CSV).
`--max-iters N` defaults to 100 and `--tol DELTA` defaults to 0.001. The
fitted parameters are used by any independently requested `--posteriors` and
`--viterbi` outputs. Training writes
`<output_prefix>_bw_loglik_history.csv` (including iteration 0) and
`<output_prefix>_bw_final_params.csv` in the standard parameter CSV format.
With `--restarts N` (default 1), training runs N independent initializations
and retains the model with the highest final likelihood. Restart 1 uses the
supplied/default parameters; later restarts use reproducible random `pi` and
fully random normalized transition rows, plus ordered state-band NB means
drawn from the observed channel ranges. `--seed N` sets the base seed
(default 1); restart seeds are base seed plus the restart index minus one.
Multi-restart training also writes
`<output_prefix>_bw_restarts_summary.csv` with each restart's seed, final
likelihood, iteration count, and winner flag. Fully random transition rows
are intentional: they explore different solutions without imposing
stickiness that the data may not support.
The implementation reports per-iteration total forward log likelihood,
collapsed-state usage, timing, likelihood decreases, and its convergence
reason on standard error. The negative-binomial method-of-moments update uses
positive finite fallbacks when a state is empty or its weighted variance is
not greater than its mean.

## HMM analysis figures

After generating pipeline outputs and decoding with fitted parameters, install
the Python plotting dependencies (`pandas`, `numpy`, `matplotlib`, and
`seaborn`) and run:

```bash
python3 generate_figures.py observations.csv metadata.csv <hmm_prefix> analysis_outputs \
  --params <winning_params.csv> --diagnostics-prefix <training_prefix>
```

This writes `analysis_merged.csv` and publication-resolution PNG figures.
Acquisition trajectories are plotted per `subject_id` in a facet grid when
there are many animals; induction and reinstatement sessions are excluded
from that chronological figure.

The primary BIC-selected analysis is now the per-k output at
`analysis_outputs/k_sweep_results/k_07/`. Run `make figures` to generate its
dynamic-K interpretation tables and figures. The legacy top-level
`analysis_outputs/analysis_merged.csv` remains a k=3 compatibility artifact.

Interpretation outputs for another already-fitted model can be generated
without retraining:

```bash
python3 scripts/generate_hmm_interpretation.py \
  --model-dir analysis_outputs/k_sweep_results/k_05
```

The interpretation driver discovers K from the merged gamma columns, validates
the merged, posterior, Viterbi, xi, and parameter files in
`interpretation/model_integrity.csv`, and reports generic low-occupancy
diagnostics plus transition self-probabilities and expected dwell/run lengths.
Existing fitted outputs are inputs; the driver does not overwrite model files.

To compare the requested fitted models:

```bash
python3 scripts/compare_hmm_models.py
```

This writes `analysis_outputs/k_sweep_results/model_comparison/`. Profile
matching uses globally standardized behavioral means and Hungarian
minimum-cost assignment. State numbers are local labels within each K and
must not be interpreted as shared biological identities across models.

## Generated-output hygiene

The raw `data/` directory and source files are the reproducible inputs.
`observations.csv`, `metadata.csv`, binaries, object files, root-level
`hmm_results_*.csv`, and generated `analysis_outputs/` figures/tables are
local build or analysis products and may be removed. Regenerate them with the
commands above; see `ANALYSIS_PROVENANCE.md` for the current cleaned-result
record and reproduction order.
