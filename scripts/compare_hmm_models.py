#!/usr/bin/env python3
"""Compare fitted HMMs without treating state numbers as cross-K identities."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SWEEP_ROOT = ROOT / "analysis_outputs" / "k_sweep_results"
DEFAULT_OUTPUT_DIR = DEFAULT_SWEEP_ROOT / "model_comparison"
CHANNELS = ["obs_infusions", "obs_active", "obs_inactive", "exposure_fraction"]
CHANNEL_LABELS = {
    "obs_infusions": "Infusions",
    "obs_active": "Active",
    "obs_inactive": "Inactive",
    "exposure_fraction": "Exposure fraction",
}


def state_columns(data: pd.DataFrame) -> list[str]:
    columns = sorted(
        [c for c in data.columns if c.startswith("gamma_state")],
        key=lambda c: int(c.removeprefix("gamma_state")),
    )
    states = [int(c.removeprefix("gamma_state")) for c in columns]
    if states != list(range(len(states))):
        raise ValueError(f"Non-contiguous local state labels: {states}")
    return columns


def save(fig: plt.Figure, output: Path, aliases: list[str] | None = None) -> None:
    fig.savefig(output, dpi=300, bbox_inches="tight")
    for alias in aliases or []:
        fig.savefig(output.with_name(alias), dpi=300, bbox_inches="tight")
    plt.close(fig)


def transition_matrix(params: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    return params.loc[params["kind"].eq("transition")].pivot(
        index="index_a", columns="index_b", values="value1"
    ).reindex(index=states, columns=states)


def profile_from_data(data: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    rows = []
    for state in states:
        subset = data.loc[data["decoded_state"].eq(state)]
        for channel in CHANNELS:
            values = pd.to_numeric(subset[channel], errors="coerce").dropna()
            rows.append(
                {
                    "state": state,
                    "variable": channel,
                    "mean": values.mean(),
                    "n_observations": len(values),
                }
            )
    return pd.DataFrame(rows)


def load_models(sweep_root: Path, ks: list[int]) -> dict[int, dict]:
    models: dict[int, dict] = {}
    for k in ks:
        model_dir = sweep_root / f"k_{k:02d}"
        data = pd.read_csv(model_dir / "analysis_merged.csv")
        params = pd.read_csv(model_dir / "hmm_results_bw_final_params.csv")
        gamma = state_columns(data)
        states = list(range(len(gamma)))
        if len(states) != k:
            raise ValueError(f"{model_dir}: expected K={k}, found {len(states)} gamma columns")
        interpretation = model_dir / "interpretation"
        profile_path = interpretation / "state_behavior_profiles.csv"
        profile = pd.read_csv(profile_path) if profile_path.exists() else profile_from_data(data, states)
        profile = profile.loc[profile["variable"].isin(CHANNELS), ["state", "variable", "mean"]]
        models[k] = {
            "model_dir": model_dir,
            "data": data,
            "params": params,
            "gamma": gamma,
            "states": states,
            "profile": profile,
            "transition": transition_matrix(params, states),
        }
    return models


def model_summary(models: dict[int, dict], sweep_root: Path) -> pd.DataFrame:
    metrics_path = sweep_root.parent / "k_sweep_results.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    rows = []
    for k, model in models.items():
        data = model["data"]
        probabilities = data[model["gamma"]].clip(lower=1e-12)
        confidence = probabilities.max(axis=1)
        entropy = -(probabilities * np.log(probabilities)).sum(axis=1)
        occupancy = data["decoded_state"].value_counts(normalize=True)
        low_states = [str(s) for s in model["states"] if occupancy.get(s, 0) < 0.05]
        state_confidence = (
            data.assign(_confidence=confidence)
            .groupby("decoded_state")["_confidence"]
            .mean()
            .reindex(model["states"])
        )
        self_transitions = pd.Series({
            state: model["transition"].loc[state, state] for state in model["states"]
        })
        rarest_state = int(occupancy.reindex(model["states"]).idxmin())
        row = {
            "k": k,
            "n_states": len(model["states"]),
            "n_rows": len(data),
            "n_sequences": data["sequence_id"].nunique(),
            "n_subjects": data["subject_id"].nunique(),
            "minimum_state_occupancy": occupancy.reindex(model["states"]).min(),
            "maximum_state_occupancy": occupancy.reindex(model["states"]).max(),
            "number_states_below_5_percent": len(low_states),
            "rarest_state": rarest_state,
            "subjects_in_rarest_state": data.loc[
                data["decoded_state"].eq(rarest_state), "subject_id"
            ].nunique(),
            "mean_posterior_confidence": confidence.mean(),
            "median_posterior_confidence": confidence.median(),
            "mean_posterior_entropy": entropy.mean(),
            "median_posterior_entropy": entropy.median(),
            "minimum_state_posterior_confidence": state_confidence.min(),
            "maximum_state_posterior_confidence": state_confidence.max(),
            "maximum_self_transition_probability": self_transitions.max(),
            "state_with_maximum_self_transition": int(self_transitions.idxmax()),
            "low_occupancy_threshold": 0.05,
            "low_occupancy_local_states": "|".join(low_states),
        }
        if not metrics.empty and k in metrics["k"].astype(int).tolist():
            row.update(metrics.loc[metrics["k"].eq(k)].iloc[0].to_dict())
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("k")
    result["k"] = result["k"].astype(int)
    return result


def standardized_profiles(models: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for k, model in models.items():
        profile = model["profile"].pivot(index="state", columns="variable", values="mean")
        profile = profile.reindex(columns=CHANNELS)
        for state, values in profile.iterrows():
            row = {"k": k, "state": int(state)}
            row.update(values.to_dict())
            rows.append(row)
    result = pd.DataFrame(rows)
    for channel in CHANNELS:
        values = pd.to_numeric(result[channel], errors="coerce")
        result[f"z_{channel}"] = (values - values.mean()) / values.std(ddof=0)
        result[f"z_{channel}"] = result[f"z_{channel}"].replace([np.inf, -np.inf], 0).fillna(0)
    return result


def profile_matches(profiles: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    rows = []
    for reference_k, k in zip(ks, ks[1:]):
        reference = profiles.loc[profiles["k"].eq(reference_k)].sort_values("state")
        comparison = profiles.loc[profiles["k"].eq(k)].sort_values("state")
        ref_values = reference[[f"z_{c}" for c in CHANNELS]].to_numpy()
        cmp_values = comparison[[f"z_{c}" for c in CHANNELS]].to_numpy()
        cost = np.linalg.norm(ref_values[:, None, :] - cmp_values[None, :, :], axis=2)
        ref_indices, cmp_indices = linear_sum_assignment(cost)
        matched_ref = set(ref_indices.tolist())
        matched_cmp = set(cmp_indices.tolist())
        for ref_index, cmp_index in zip(ref_indices, cmp_indices):
            ref_state = int(reference.iloc[ref_index]["state"])
            cmp_state = int(comparison.iloc[cmp_index]["state"])
            rows.append(
                {
                    "reference_k": reference_k,
                    "reference_state": ref_state,
                    "reference_state_label": f"k{reference_k:02d}_state_{ref_state}",
                    "comparison_k": k,
                    "comparison_state": cmp_state,
                    "comparison_state_label": f"k{k:02d}_state_{cmp_state}",
                    "standardized_euclidean_distance": float(cost[ref_index, cmp_index]),
                    "match_status": "matched",
                    "assignment_method": "Hungarian minimum-cost assignment",
                    "identity_note": "Numeric state labels are local to each K; this is a profile match only.",
                }
            )
        for ref_index in sorted(set(range(len(reference))) - matched_ref):
            ref_state = int(reference.iloc[ref_index]["state"])
            rows.append(
                {
                    "reference_k": reference_k,
                    "reference_state": ref_state,
                    "reference_state_label": f"k{reference_k:02d}_state_{ref_state}",
                    "comparison_k": k,
                    "comparison_state": np.nan,
                    "comparison_state_label": "",
                    "standardized_euclidean_distance": np.nan,
                    "match_status": "unmatched_reference_state",
                    "assignment_method": "Hungarian minimum-cost assignment",
                    "identity_note": "Numeric state labels are local to each K; this is a profile match only.",
                }
            )
        for cmp_index in sorted(set(range(len(comparison))) - matched_cmp):
            cmp_state = int(comparison.iloc[cmp_index]["state"])
            rows.append(
                {
                    "reference_k": reference_k,
                    "reference_state": np.nan,
                    "reference_state_label": "",
                    "comparison_k": k,
                    "comparison_state": cmp_state,
                    "comparison_state_label": f"k{k:02d}_state_{cmp_state}",
                    "standardized_euclidean_distance": np.nan,
                    "match_status": "unmatched_comparison_state",
                    "assignment_method": "Hungarian minimum-cost assignment",
                    "identity_note": "Numeric state labels are local to each K; this is a profile match only.",
                }
            )
    return pd.DataFrame(rows)


def plot_occupancy(models: dict[int, dict], output: Path) -> None:
    rows = []
    for k, model in models.items():
        percentages = model["data"]["decoded_state"].value_counts(normalize=True) * 100
        for state in model["states"]:
            rows.append({"k": k, "state": state, "occupancy_percent": percentages.get(state, 0)})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=table, x="state", y="occupancy_percent", hue="k", palette="viridis", ax=ax)
    ax.set(
        title="Occupancy comparison (state labels are local within each K)",
        xlabel="Local state label",
        ylabel="Decoded observations (%)",
    )
    ax.legend(title="K", frameon=False)
    save(fig, output / "occupancy_comparison.png")


def plot_posterior(models: dict[int, dict], output: Path) -> None:
    rows = []
    for k, model in models.items():
        confidence = model["data"][model["gamma"]].max(axis=1)
        probabilities = model["data"][model["gamma"]].clip(lower=1e-12)
        entropy = -(probabilities * np.log(probabilities)).sum(axis=1)
        for state in model["states"]:
            values = confidence.loc[model["data"]["decoded_state"].eq(state)]
            entropy_values = entropy.loc[model["data"]["decoded_state"].eq(state)]
            rows.append(
                {
                    "k": k,
                    "state": state,
                    "mean_confidence": values.mean(),
                    "median_confidence": values.median(),
                    "mean_entropy": entropy_values.mean(),
                }
            )
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    sns.barplot(data=table, x="state", y="mean_confidence", hue="k", palette="viridis", ax=axes[0])
    axes[0].set(
        title="Posterior confidence (local state labels)",
        xlabel="Local state label",
        ylabel="Mean max posterior probability",
    )
    axes[0].legend(title="K", frameon=False)
    sns.barplot(data=table, x="state", y="mean_entropy", hue="k", palette="viridis", ax=axes[1])
    axes[1].set(
        title="Posterior entropy (local state labels)",
        xlabel="Local state label",
        ylabel="Mean posterior entropy",
    )
    axes[1].legend(title="K", frameon=False)
    save(fig, output / "posterior_comparison.png", ["posterior_confidence_comparison.png"])


def plot_transitions(models: dict[int, dict], output: Path) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 5), squeeze=False)
    for ax, (k, model) in zip(axes.flat, sorted(models.items())):
        sns.heatmap(
            model["transition"],
            cmap="Blues",
            vmin=0,
            vmax=1,
            square=True,
            ax=ax,
            cbar=k == max(models),
        )
        ax.set_title(f"K={k}\n(local labels only)")
        ax.set_xlabel("To state")
        ax.set_ylabel("From state")
    fig.tight_layout()
    save(fig, output / "transition_comparison.png")
    dwell_rows = []
    for k, model in models.items():
        for state in model["states"]:
            self_probability = float(model["transition"].loc[state, state])
            expected_length = np.inf if self_probability >= 1 else 1 / (1 - self_probability)
            dwell_rows.append(
                {
                    "k": k,
                    "state": state,
                    "self_transition_probability": self_probability,
                    "expected_dwell_run_length": expected_length,
                }
            )
    dwell = pd.DataFrame(dwell_rows)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=dwell, x="state", y="expected_dwell_run_length", hue="k", palette="viridis", ax=ax)
    ax.set(
        title="Expected dwell/run length comparison (local state labels)",
        xlabel="Local state label",
        ylabel="Expected consecutive observations",
    )
    ax.legend(title="K", frameon=False)
    save(fig, output / "expected_dwell_run_length_comparison.png")


def plot_profiles(profiles: pd.DataFrame, ks: list[int], output: Path) -> None:
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 5), squeeze=False)
    z_columns = [f"z_{c}" for c in CHANNELS]
    for ax, k in zip(axes.flat, ks):
        frame = profiles.loc[profiles["k"].eq(k)].set_index("state")[z_columns]
        frame.columns = [CHANNEL_LABELS[c] for c in CHANNELS]
        sns.heatmap(frame, cmap="vlag", center=0, annot=True, fmt=".2f", ax=ax)
        ax.set_title(f"K={k}\n(local labels only)")
        ax.set_xlabel("")
        ax.set_ylabel("Local state")
    fig.tight_layout()
    save(
        fig,
        output / "standardized_behavior_profile_comparison.png",
        [
            "standardized_behavioral_profile_comparison.png",
            "behavior_profile_comparison.png",
            "behavioral_profile_comparison.png",
        ],
    )


def lavage_comparison(
    models: dict[int, dict], matches: pd.DataFrame, output: Path
) -> None:
    rows = []
    for k, model in sorted(models.items()):
        path = model["model_dir"] / "interpretation" / "lavage_state_occupancy_summary.csv"
        omnibus_path = model["model_dir"] / "interpretation" / "lavage_gee_omnibus.csv"
        pairwise_path = model["model_dir"] / "interpretation" / "lavage_gee_pairwise.csv"
        if not path.exists() or not omnibus_path.exists():
            continue
        summary = pd.read_csv(path)
        omnibus = pd.read_csv(omnibus_path)
        pairwise = pd.read_csv(pairwise_path) if pairwise_path.exists() else pd.DataFrame()
        for state in model["states"]:
            state_summary = summary.loc[summary["latent_state"].eq(state)].copy()
            state_omnibus = omnibus.loc[omnibus["latent_state"].eq(state)]
            if state_summary.empty or state_omnibus.empty:
                continue
            if "model_estimated_occupancy" not in state_summary:
                state_summary["model_estimated_occupancy"] = state_summary["mean_occupancy"]
            else:
                state_summary["model_estimated_occupancy"] = state_summary[
                    "model_estimated_occupancy"
                ].fillna(state_summary["mean_occupancy"])
            high = state_summary.loc[state_summary["model_estimated_occupancy"].idxmax()]
            low = state_summary.loc[state_summary["model_estimated_occupancy"].idxmin()]
            pairwise_effects = ""
            if not pairwise.empty:
                effects = pairwise.loc[
                    (pairwise["latent_state"].eq(state))
                    & (pairwise["p_value_holm"] < 0.05)
                ]
                pairwise_effects = "|".join(
                    f"{int(row.lavage_group_a)}vs{int(row.lavage_group_b)}"
                    for row in effects.itertuples()
                )
            rows.append(
                {
                    "k": k,
                    "latent_state": state,
                    "state_label": f"k{k:02d}_state_{state}",
                    "omnibus_p_value": state_omnibus["p_value_raw"].iloc[0],
                    "omnibus_p_value_holm": state_omnibus["p_value_holm"].iloc[0],
                    "highest_estimated_lavage_group": int(high["lavage_group"]),
                    "lowest_estimated_lavage_group": int(low["lavage_group"]),
                    "estimated_occupancy_difference": float(
                        high["model_estimated_occupancy"] - low["model_estimated_occupancy"]
                    ),
                    "n_unique_subjects": int(state_summary["n_unique_subjects"].max()),
                    "holm_significant_pairwise_effects": pairwise_effects,
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output / "lavage_comparison_summary.csv", index=False)
    if result.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    plotted = result.copy()
    plotted["pattern"] = (
        plotted["highest_estimated_lavage_group"].astype(str)
        + " - "
        + plotted["lowest_estimated_lavage_group"].astype(str)
    )
    sns.scatterplot(
        data=plotted, x="k", y="estimated_occupancy_difference",
        hue="pattern", style="latent_state", palette="tab20", s=90, ax=ax,
    )
    matched = matches.loc[matches["match_status"].eq("matched")]
    for row in matched.itertuples():
        left = plotted.loc[
            (plotted["k"].eq(row.reference_k)) & (plotted["latent_state"].eq(row.reference_state))
        ]
        right = plotted.loc[
            (plotted["k"].eq(row.comparison_k)) & (plotted["latent_state"].eq(row.comparison_state))
        ]
        if len(left) and len(right):
            ax.plot(
                [row.reference_k, row.comparison_k],
                [left["estimated_occupancy_difference"].iloc[0], right["estimated_occupancy_difference"].iloc[0]],
                color="0.65", linewidth=0.8, alpha=0.6, zorder=0,
            )
    ax.set(
        title="Cross-K lavage occupancy differences (profile-matched states linked)",
        xlabel="K", ylabel="Highest minus lowest estimated occupancy",
    )
    ax.legend(title="High - low lavage groups", bbox_to_anchor=(1.02, 1), loc="upper left")
    save(fig, output / "lavage_comparison.png")


def run(
    sweep_root: Path,
    output_dir: Path,
    ks: list[int],
    reference_k: int,
) -> None:
    if reference_k not in ks:
        raise ValueError("reference K must be included in --ks")
    models = load_models(sweep_root, ks)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = model_summary(models, sweep_root)
    if "BIC" in summary.columns:
        bic7 = float(summary.loc[summary["k"].eq(7), "BIC"].iloc[0])
        summary["delta_BIC_from_k7"] = summary["BIC"] - bic7
    summary.to_csv(output_dir / "model_comparison_summary.csv", index=False)
    profiles = standardized_profiles(models)
    profiles.to_csv(output_dir / "standardized_behavioral_profiles.csv", index=False)
    matches = profile_matches(profiles, ks)
    matches.to_csv(output_dir / "state_profile_matches.csv", index=False)
    lavage_comparison(models, matches, output_dir)
    plot_occupancy(models, output_dir)
    plot_posterior(models, output_dir)
    plot_transitions(models, output_dir)
    plot_profiles(profiles, ks, output_dir)
    print(f"Compared K={','.join(map(str, ks))}; outputs written to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-root", type=Path, default=DEFAULT_SWEEP_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 6, 7, 8])
    parser.add_argument("--reference-k", type=int, default=7)
    args = parser.parse_args()
    if len(set(args.ks)) != len(args.ks) or any(k < 1 for k in args.ks):
        parser.error("--ks must contain distinct positive integers")
    run(args.sweep_root, args.output_dir, sorted(args.ks), args.reference_k)


if __name__ == "__main__":
    main()
