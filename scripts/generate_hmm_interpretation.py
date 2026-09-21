#!/usr/bin/env python3
"""Generate interpretation tables and figures for one fitted NB-HMM.

The state labels in a fitted HMM are local to that value of K.  This script
therefore reports state numbers for bookkeeping only; cross-K comparisons are
handled by ``compare_hmm_models.py`` using profile matching.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2, kruskal, mannwhitneyu
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "analysis_outputs" / "k_sweep_results" / "k_07"
BEHAVIOR_CHANNELS = [
    "obs_infusions",
    "obs_active",
    "obs_inactive",
    "exposure_fraction",
]
CHANNEL_LABELS = {
    "obs_infusions": "Infusions",
    "obs_active": "Active",
    "obs_inactive": "Inactive",
    "exposure_fraction": "Exposure fraction",
}
STATE_COLORS = sns.color_palette("husl", 24).as_hex()


def state_color(state: int) -> str:
    return STATE_COLORS[int(state) % len(STATE_COLORS)]


def state_columns(frame: pd.DataFrame) -> list[str]:
    columns = [c for c in frame.columns if c.startswith("gamma_state")]
    if not columns:
        raise ValueError("No gamma_state columns found")
    try:
        columns = sorted(columns, key=lambda c: int(c.removeprefix("gamma_state")))
    except ValueError as error:
        raise ValueError("Gamma columns must use gamma_stateN names") from error
    states = [int(c.removeprefix("gamma_state")) for c in columns]
    if states != list(range(len(states))):
        raise ValueError(f"Gamma states must be contiguous from zero: {states}")
    return columns


def style(
    ax: plt.Axes,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
) -> None:
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontweight="bold")


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize_profile(data: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for state in states:
        subset = data.loc[data["decoded_state"].eq(state)]
        for channel in BEHAVIOR_CHANNELS:
            values = pd.to_numeric(subset[channel], errors="coerce").dropna()
            rows.append(
                {
                    "state": state,
                    "variable": channel,
                    "n_observations": len(values),
                    "mean": values.mean(),
                    "median": values.median(),
                    "sd": values.std(ddof=1),
                    "q1": values.quantile(0.25),
                    "q3": values.quantile(0.75),
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    return pd.DataFrame(rows)


def add_weight_group(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["weight_group"] = pd.NA
    result = result.loc[
        result["sex"].isin(["F", "M"]) & pd.to_numeric(result["weight"], errors="coerce").gt(0)
    ].copy()
    result["weight"] = pd.to_numeric(result["weight"], errors="coerce")
    labels = ["underweight", "normal", "overweight"]
    thresholds = {"M": [-np.inf, 314.9, 500.1, np.inf], "F": [-np.inf, 209.9, 290.1, np.inf]}
    for sex, bins in thresholds.items():
        mask = result["sex"].eq(sex)
        result.loc[mask, "weight_group"] = pd.cut(
            result.loc[mask, "weight"],
            bins=bins,
            labels=labels,
            right=False,
            include_lowest=True,
        )
    return result.dropna(subset=["weight_group"])


def expand_lavage(data: pd.DataFrame) -> pd.DataFrame:
    data = data.loc[data["sex"].eq("F")].copy()
    valid_memberships = {
        "1": [1], "2": [2], "3": [3], "4": [4],
        "12": [1, 2], "23": [2, 3], "34": [3, 4], "41": [4, 1],
    }
    numeric_lavage = pd.to_numeric(data["lavage"], errors="coerce")
    data["lavage_label"] = numeric_lavage.astype("Int64").astype("string")
    data["source_observation_id"] = (
        data["sequence_id"].astype(str) + ":" + data["step_index"].astype(str)
    )
    rows: list[pd.Series] = []
    for _, row in data.loc[data["lavage_label"].isin(valid_memberships)].iterrows():
        for group in valid_memberships[str(row["lavage_label"])]:
            item = row.copy()
            item["lavage_group"] = group
            item["membership_type"] = "transition" if len(str(row["lavage_label"])) == 2 else "pure"
            rows.append(item)
    columns = [*data.columns, "lavage_group", "membership_type"]
    return pd.DataFrame(rows, columns=columns)


def lavage_membership_validation(data: pd.DataFrame, expanded: pd.DataFrame) -> pd.DataFrame:
    expected = {"12": {1, 2}, "23": {2, 3}, "34": {3, 4}, "41": {4, 1}}
    observed = {
        label: set(expanded.loc[expanded["lavage_label"].eq(label), "lavage_group"].astype(int))
        for label in expected
    }
    rows = [
        {
            "check": f"transition_{label}_membership",
            "status": "PASS" if observed[label] == groups else "FAIL",
            "observed": "|".join(map(str, sorted(observed[label]))),
            "expected": "|".join(map(str, sorted(groups))),
        }
        for label, groups in expected.items()
    ]
    all_labels = set(
        pd.to_numeric(data.loc[data["sex"].eq("F"), "lavage"], errors="coerce")
        .dropna().astype(int).astype(str)
    )
    labels = set(expanded["lavage_label"].dropna().astype(str))
    rows.extend(
        [
            {
                "check": "final_lavage_groups",
                "status": "PASS" if set(expanded["lavage_group"]) == {1, 2, 3, 4} else "FAIL",
                "observed": "|".join(map(str, sorted(set(expanded["lavage_group"])))),
                "expected": "1|2|3|4",
            },
            {
                "check": "out_of_design_labels_excluded",
                "status": "PASS" if labels <= {"1", "2", "3", "4", *expected} else "FAIL",
                "observed": "|".join(
                    sorted(all_labels - {"1", "2", "3", "4", *expected})
                ) or "none",
                "expected": "none",
            },
            {
                "check": "source_membership_unique",
                "status": "PASS"
                if not expanded.duplicated(["source_observation_id", "lavage_group"]).any()
                else "FAIL",
                "observed": int(expanded.duplicated(["source_observation_id", "lavage_group"]).sum()),
                "expected": 0,
            },
        ]
    )
    return pd.DataFrame(rows)


def subject_occupancy(data: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    counts = pd.crosstab(data["subject_id"], data["decoded_state"])
    counts = counts.reindex(columns=states, fill_value=0)
    occupancy = counts.div(counts.sum(axis=1), axis=0)
    occupancy.columns = [f"state_{state}" for state in states]
    occupancy = occupancy.reset_index()
    occupancy["n_observations"] = counts.sum(axis=1).to_numpy()
    return occupancy


def group_occupancy(
    occupancy: pd.DataFrame,
    metadata: pd.DataFrame,
    states: list[int],
    group_name: str,
) -> pd.DataFrame:
    groups = metadata[["subject_id", group_name]].drop_duplicates("subject_id")
    joined = occupancy.merge(groups, on="subject_id", how="left", validate="one_to_one")
    rows: list[dict] = []
    for group, subset in joined.dropna(subset=[group_name]).groupby(group_name, observed=True):
        for state in states:
            values = subset[f"state_{state}"]
            rows.append(
                {
                    "grouping": group_name,
                    "group": group,
                    "state": state,
                    "n_subjects": len(values),
                    "mean_occupancy": values.mean(),
                    "median_occupancy": values.median(),
                    "sd_occupancy": values.std(ddof=1),
                    "iqr_occupancy": values.quantile(0.75) - values.quantile(0.25),
                }
            )
    return pd.DataFrame(rows)


def lavage_count_data(expanded: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    totals = (
        expanded.groupby(["subject_id", "lavage_group"], observed=True)
        .agg(total_count=("decoded_state", "size"))
        .reset_index()
    )
    counts = (
        expanded.groupby(["subject_id", "lavage_group", "decoded_state"], observed=True)
        .size()
        .rename("state_count")
        .reset_index()
    )
    subjects = totals[["subject_id", "lavage_group"]].drop_duplicates()
    grid = subjects.assign(_key=1).merge(
        pd.DataFrame({"latent_state": states, "_key": 1}), on="_key"
    ).drop(columns="_key")
    result = grid.merge(
        totals, on=["subject_id", "lavage_group"], how="left", validate="many_to_one"
    ).merge(
        counts.rename(columns={"decoded_state": "latent_state"}),
        on=["subject_id", "lavage_group", "latent_state"],
        how="left",
        validate="one_to_one",
    )
    result["state_count"] = result["state_count"].fillna(0).astype(int)
    result["occupancy"] = result["state_count"] / result["total_count"]
    return result.sort_values(["lavage_group", "subject_id", "latent_state"]).reset_index(drop=True)


def holm_adjust(p_values: pd.Series) -> np.ndarray:
    values = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    adjusted = np.full(len(values), np.nan)
    valid = np.isfinite(values)
    order = np.argsort(values[valid])
    sorted_values = values[valid][order]
    running = 0.0
    sorted_adjusted = np.empty(len(sorted_values))
    for rank in range(len(sorted_values)):
        running = max(running, (len(sorted_values) - rank) * sorted_values[rank])
        sorted_adjusted[rank] = min(running, 1.0)
    valid_indices = np.flatnonzero(valid)
    adjusted[valid_indices[order]] = sorted_adjusted
    return adjusted


def _fit_lavage_gee(frame: pd.DataFrame, formula: str):
    return GEE.from_formula(
        formula,
        groups="subject_id",
        data=frame,
        family=Binomial(),
        cov_struct=Exchangeable(),
        weights=frame["total_count"],
    ).fit(maxiter=200)


def _wald_statistic(result, contrast: np.ndarray) -> tuple[float, float]:
    estimate = contrast @ result.params.to_numpy()
    covariance = contrast @ result.cov_params().to_numpy() @ contrast.T
    covariance = (covariance + covariance.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if not np.isfinite(eigenvalues).all():
        return np.nan, np.nan
    eigenvalues = np.maximum(eigenvalues, np.finfo(float).eps)
    stabilized = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    statistic = float(estimate.T @ np.linalg.solve(stabilized, estimate))
    return statistic, float(chi2.sf(statistic, contrast.shape[0]))


def lavage_gee_analysis(
    expanded: pd.DataFrame, states: list[int], k: int, output: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = lavage_count_data(expanded, states)
    counts.to_csv(output / "lavage_subject_state_counts.csv", index=False)
    summary_rows = []
    for (state, group), subset in counts.groupby(["latent_state", "lavage_group"], observed=True):
        values = subset["occupancy"]
        summary_rows.append(
            {
                "k": k,
                "latent_state": state,
                "lavage_group": group,
                "n_unique_subjects": subset["subject_id"].nunique(),
                "mean_occupancy": values.mean(),
                "median_occupancy": values.median(),
                "sd_occupancy": values.std(ddof=1),
                "iqr_occupancy": values.quantile(0.75) - values.quantile(0.25),
                "total_observations": int(subset["total_count"].sum()),
                "state_observations": int(subset["state_count"].sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "lavage_state_occupancy_summary.csv", index=False)

    omnibus_rows = []
    pairwise_rows = []
    diagnostics = []
    for state in states:
        frame = counts.loc[counts["latent_state"].eq(state)].copy()
        frame["lavage_group"] = pd.Categorical(frame["lavage_group"], categories=[1, 2, 3, 4])
        try:
            model = _fit_lavage_gee(frame, "occupancy ~ C(lavage_group, Treatment(reference=1))")
            params = model.params
            names = list(params.index)
            contrast_names = [name for name in names if name != "Intercept"]
            contrast = np.zeros((len(contrast_names), len(names)))
            for index, name in enumerate(contrast_names):
                contrast[index, names.index(name)] = 1
            omnibus_stat, omnibus_p = _wald_statistic(model, contrast)
            omnibus_df = len(contrast_names)
            diagnostics.append(
                {
                    "k": k, "latent_state": state, "converged": bool(model.converged),
                    "gee_status": "success", "covariance_structure": "exchangeable",
                    "working_correlation": float(model.cov_struct.dep_params),
                    "iterations": getattr(model, "fit_history", {}).get("iteration", np.nan),
                    "error": "",
                }
            )
            prediction_data = pd.DataFrame(
                {"lavage_group": pd.Categorical([1, 2, 3, 4], categories=[1, 2, 3, 4])}
            )
            estimates = model.get_prediction(prediction_data).summary_frame()
            for group, estimate, lower, upper in zip(
                [1, 2, 3, 4],
                estimates["mean"],
                estimates.get("mean_ci_lower", pd.Series([np.nan] * 4)),
                estimates.get("mean_ci_upper", pd.Series([np.nan] * 4)),
            ):
                summary.loc[
                    (summary["latent_state"].eq(state)) & (summary["lavage_group"].eq(group)),
                    ["model_estimated_occupancy", "model_ci95_low", "model_ci95_high"],
                ] = [float(estimate), float(lower), float(upper)]
            for group_a, group_b in [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]:
                pair = frame.loc[frame["lavage_group"].isin([group_a, group_b])].copy()
                pair["lavage_group"] = pd.Categorical(
                    pair["lavage_group"].astype(int), categories=[group_a, group_b]
                )
                pair_model = _fit_lavage_gee(
                    pair, f"occupancy ~ C(lavage_group, Treatment(reference={group_a}))"
                )
                pair_name = [name for name in pair_model.params.index if name != "Intercept"][0]
                coefficient = float(pair_model.params[pair_name])
                ci = pair_model.conf_int().loc[pair_name]
                pairwise_rows.append(
                    {
                        "k": k, "latent_state": state, "lavage_group_a": group_a,
                        "lavage_group_b": group_b, "contrast": coefficient,
                        "odds_ratio": np.exp(coefficient), "ci95_low": np.exp(ci.iloc[0]),
                        "ci95_high": np.exp(ci.iloc[1]), "p_value_raw": float(pair_model.pvalues[pair_name]),
                        "omnibus_significant": omnibus_p < 0.05,
                        "interpretation": "confirmatory" if omnibus_p < 0.05 else "exploratory",
                    }
                )
        except Exception as error:
            omnibus_p = omnibus_stat = np.nan
            omnibus_df = 3
            diagnostics.append(
                {
                    "k": k, "latent_state": state, "converged": False,
                    "gee_status": "failed", "covariance_structure": "exchangeable",
                    "working_correlation": np.nan, "iterations": np.nan, "error": str(error),
                }
            )
        state_subjects = frame["subject_id"].nunique()
        omnibus_rows.append(
            {
                "k": k, "latent_state": state, "model_test": "Binomial GEE omnibus Wald",
                "n_unique_subjects": state_subjects,
                "n_subject_lavage_observations": len(frame),
                "wald_chi_square": omnibus_stat, "df": omnibus_df,
                "p_value_raw": omnibus_p,
            }
        )
    omnibus = pd.DataFrame(omnibus_rows)
    omnibus["p_value_holm"] = holm_adjust(omnibus["p_value_raw"])
    pairwise = pd.DataFrame(pairwise_rows)
    if not pairwise.empty:
        pairwise["p_value_holm"] = np.nan
        for state, indices in pairwise.groupby("latent_state").groups.items():
            pairwise.loc[indices, "p_value_holm"] = holm_adjust(
                pairwise.loc[indices, "p_value_raw"]
            )
    diagnostics_frame = pd.DataFrame(diagnostics)
    omnibus.to_csv(output / "lavage_gee_omnibus.csv", index=False)
    pairwise.to_csv(output / "lavage_gee_pairwise.csv", index=False)
    diagnostics_frame.to_csv(output / "lavage_gee_model_diagnostics.csv", index=False)
    return counts, summary, omnibus


def statistical_tests(
    occupancy: pd.DataFrame,
    metadata: pd.DataFrame,
    states: list[int],
    group_name: str,
) -> list[dict]:
    joined = occupancy.merge(
        metadata[["subject_id", group_name]].drop_duplicates("subject_id"),
        on="subject_id",
        how="left",
        validate="one_to_one",
    ).dropna(subset=[group_name])
    rows: list[dict] = []
    for state in states:
        grouped = list(joined.groupby(group_name, observed=True))
        values = [part[f"state_{state}"].to_numpy() for _, part in grouped if len(part) >= 2]
        labels = [str(group) for group, part in grouped if len(part) >= 2]
        if len(values) < 2:
            continue
        if len(values) == 2:
            statistic, p_value = mannwhitneyu(*values, alternative="two-sided")
            test = "Mann-Whitney U"
            effect = 1 - 2 * statistic / (len(values[0]) * len(values[1]))
            effect_name = "rank_biserial"
        else:
            statistic, p_value = kruskal(*values)
            test = "Kruskal-Wallis H"
            effect = max(0, (statistic - len(values) + 1) / (sum(map(len, values)) - len(values)))
            effect_name = "epsilon_squared"
        rows.append(
            {
                "grouping": group_name,
                "state": state,
                "test": test,
                "groups": "|".join(labels),
                "n_subjects": sum(map(len, values)),
                "statistic": statistic,
                "p_value_uncorrected": p_value,
                "effect_size": effect,
                "effect_size_name": effect_name,
                "unit": "subject",
            }
        )
    return rows


def transition_matrix(params: pd.DataFrame, states: list[int]) -> pd.DataFrame:
    transition = params.loc[params["kind"].eq("transition")].pivot(
        index="index_a", columns="index_b", values="value1"
    )
    transition = transition.reindex(index=states, columns=states)
    transition.index.name = "from_state"
    transition.columns.name = "to_state"
    return transition


def plot_occupancy(data: pd.DataFrame, states: list[int], figure_dir: Path) -> pd.DataFrame:
    counts = data["decoded_state"].value_counts().reindex(states, fill_value=0)
    percentages = 100 * counts / len(data)
    table = pd.DataFrame(
        {"state": states, "count": counts.to_numpy(), "percent": percentages.to_numpy()}
    )
    table.to_csv(figure_dir.parent / "state_occupancy.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(states, percentages, color=[state_color(s) for s in states])
    for state, value in zip(states, percentages):
        ax.text(state, value + 0.4, f"{value:.1f}%", ha="center", fontsize=9)
    style(ax, "State occupancy (local labels)", "Decoded state", "Observations (%)")
    ax.set_xticks(states)
    save(fig, figure_dir / "state_occupancy.png")
    return table


def plot_profile(data: pd.DataFrame, states: list[int], figure_dir: Path) -> pd.DataFrame:
    profile = summarize_profile(data, states)
    profile.to_csv(figure_dir.parent / "state_behavior_profiles.csv", index=False)
    means = profile.pivot(index="state", columns="variable", values="mean").reindex(states)
    standardized = (means - means.mean()) / means.std(ddof=0).replace(0, 1)
    standardized.index.name = "state"
    standardized.to_csv(figure_dir.parent / "state_behavior_profiles_standardized.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        standardized,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        xticklabels=[CHANNEL_LABELS[c] for c in standardized.columns],
        ax=ax,
    )
    ax.set(xlabel="", ylabel="Latent state (local labels)", title="Standardized behavioral profiles")
    save(fig, figure_dir / "state_behavior_profile_heatmap.png")

    long = data.melt(
        id_vars=["decoded_state"],
        value_vars=BEHAVIOR_CHANNELS,
        var_name="variable",
        value_name="value",
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, channel in zip(axes.flat, BEHAVIOR_CHANNELS):
        subset = long.loc[long["variable"].eq(channel)]
        sns.boxplot(
            data=subset,
            x="decoded_state",
            y="value",
            hue="decoded_state",
            order=states,
            palette=[state_color(s) for s in states],
            legend=False,
            showfliers=False,
            ax=ax,
        )
        style(ax, CHANNEL_LABELS[channel], "Local state", "Raw value")
    save(fig, figure_dir / "state_behavior_profiles_raw.png")
    return profile


def plot_transitions(
    params: pd.DataFrame, states: list[int], figure_dir: Path
) -> pd.DataFrame:
    transition = transition_matrix(params, states)
    transition.to_csv(figure_dir.parent / "transition_matrix.csv")
    rows: list[dict] = []
    for state in states:
        outgoing = transition.loc[state].drop(labels=state)
        incoming = transition[state].drop(labels=state)
        self_probability = float(transition.loc[state, state])
        expected_length = np.inf if self_probability >= 1 else 1 / (1 - self_probability)
        rows.append(
            {
                "state": state,
                "self_transition_probability": self_probability,
                "expected_dwell_length": expected_length,
                "expected_run_length": expected_length,
                "most_likely_outgoing_state": int(outgoing.idxmax()) if len(outgoing) else state,
                "most_likely_outgoing_probability": outgoing.max() if len(outgoing) else np.nan,
                "most_likely_incoming_state": int(incoming.idxmax()) if len(incoming) else state,
                "most_likely_incoming_probability": incoming.max() if len(incoming) else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(figure_dir.parent / "transition_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        transition,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set(xlabel="To state (local labels)", ylabel="From state (local labels)", title="HMM transition matrix")
    save(fig, figure_dir / "transition_matrix.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    dwell = summary.replace([np.inf], np.nan)
    ax.bar(dwell["state"], dwell["expected_run_length"], color=[state_color(s) for s in states])
    style(ax, "Expected dwell/run length", "Local state", "Expected consecutive observations")
    ax.set_xticks(states)
    save(fig, figure_dir / "expected_dwell_run_length.png")
    return transition


def plot_posterior(
    data: pd.DataFrame, gamma: list[str], states: list[int], figure_dir: Path
) -> pd.DataFrame:
    values = data[gamma].clip(lower=1e-12)
    data = data.copy()
    data["posterior_confidence"] = values.max(axis=1)
    data["posterior_entropy"] = -(values * np.log(values)).sum(axis=1)
    summaries = (
        data.groupby("decoded_state", observed=True)
        .agg(
            n_observations=("posterior_confidence", "size"),
            mean_confidence=("posterior_confidence", "mean"),
            median_confidence=("posterior_confidence", "median"),
            sd_confidence=("posterior_confidence", "std"),
            q1_confidence=("posterior_confidence", lambda values: values.quantile(0.25)),
            q3_confidence=("posterior_confidence", lambda values: values.quantile(0.75)),
            min_confidence=("posterior_confidence", "min"),
            mean_entropy=("posterior_entropy", "mean"),
            median_entropy=("posterior_entropy", "median"),
        )
        .reindex(states)
        .reset_index()
    )
    summaries["iqr_confidence"] = summaries["q3_confidence"] - summaries["q1_confidence"]
    summaries.to_csv(figure_dir.parent / "posterior_confidence_by_state.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    sns.histplot(data["posterior_confidence"], bins=30, ax=axes[0], color="#4c78a8")
    style(axes[0], "Overall posterior confidence", "Max gamma", "Observations")
    sns.boxplot(
        data=data,
        x="decoded_state",
        y="posterior_confidence",
        hue="decoded_state",
        order=states,
        palette=[state_color(s) for s in states],
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    style(axes[1], "Confidence by local state", "State", "Max gamma")
    save(fig, figure_dir / "posterior_certainty.png")
    return summaries


def plot_low_occupancy(
    data: pd.DataFrame,
    posterior: pd.DataFrame,
    transition: pd.DataFrame,
    states: list[int],
    figure_dir: Path,
    threshold: float,
) -> pd.DataFrame:
    counts = data["decoded_state"].value_counts().reindex(states, fill_value=0)
    table = pd.DataFrame({"state": states, "n_observations": counts.to_numpy()})
    table["occupancy_fraction"] = table["n_observations"] / len(data)
    table["occupancy_percent"] = 100 * table["occupancy_fraction"]
    table["n_subjects"] = [
        data.loc[data["decoded_state"].eq(state), "subject_id"].nunique() for state in states
    ]
    table = table.merge(
        posterior[["decoded_state", "mean_confidence", "mean_entropy"]].rename(
            columns={"decoded_state": "state"}
        ),
        on="state",
        how="left",
    )
    table["low_occupancy_threshold"] = threshold
    table["low_occupancy_flag"] = table["occupancy_fraction"] < threshold
    table["most_likely_outgoing_state"] = [
        int(transition.loc[state].drop(labels=state).idxmax())
        if len(states) > 1 else state
        for state in states
    ]
    table["most_likely_outgoing_probability"] = [
        transition.loc[state].drop(labels=state).max() if len(states) > 1 else np.nan
        for state in states
    ]
    table["most_likely_incoming_state"] = [
        int(transition[state].drop(labels=state).idxmax())
        if len(states) > 1 else state
        for state in states
    ]
    table["most_likely_incoming_probability"] = [
        transition[state].drop(labels=state).max() if len(states) > 1 else np.nan
        for state in states
    ]
    table["diagnostic"] = np.where(
        table["low_occupancy_flag"],
        "Review low-occupancy local state; do not infer a biological state identity from its number.",
        "No low-occupancy flag",
    )
    output = figure_dir.parent
    table.to_csv(output / "low_occupancy_summary.csv", index=False)
    table.to_csv(output / "low_occupancy_diagnostic.csv", index=False)
    table.loc[table["low_occupancy_flag"]].to_csv(output / "low_occupancy_states.csv", index=False)

    flagged = table.loc[table["low_occupancy_flag"], "state"].astype(int).tolist()
    detail_rows = []
    for state in flagged:
        state_data = data.loc[data["decoded_state"].eq(state)].copy()
        subject_counts = state_data["subject_id"].value_counts()
        session_counts = state_data.groupby(
            ["subject_id", "sequence_id", "day_index", "session_type"],
            dropna=False,
        ).size().reset_index(name="session_state_observations")
        for _, session in session_counts.iterrows():
            subject_id = session["subject_id"]
            detail_rows.append({
                "state": state,
                "occupancy_percent": float(table.loc[table["state"].eq(state), "occupancy_percent"].iloc[0]),
                "n_observations": int(table.loc[table["state"].eq(state), "n_observations"].iloc[0]),
                "n_subjects": int(table.loc[table["state"].eq(state), "n_subjects"].iloc[0]),
                "subject_id": subject_id,
                "subject_state_observations": int(subject_counts.loc[subject_id]),
                "subject_percent_of_state": 100 * subject_counts.loc[subject_id] / len(state_data),
                "subject_percent_of_subject_observations": 100 * subject_counts.loc[subject_id] /
                int((data["subject_id"].eq(subject_id)).sum()),
                "sequence_id": session["sequence_id"],
                "day_index": session["day_index"],
                "session_type": session["session_type"],
                "session_state_observations": int(session["session_state_observations"]),
                "mean_behavior_infusions": state_data["obs_infusions"].mean(),
                "mean_behavior_active": state_data["obs_active"].mean(),
                "mean_behavior_inactive": state_data["obs_inactive"].mean(),
                "mean_exposure_fraction": state_data["exposure_fraction"].mean(),
                "mean_posterior_confidence": float(
                    table.loc[table["state"].eq(state), "mean_confidence"].iloc[0]
                ),
                "mean_posterior_entropy": float(
                    table.loc[table["state"].eq(state), "mean_entropy"].iloc[0]
                ),
                "most_likely_outgoing_state": int(
                    table.loc[table["state"].eq(state), "most_likely_outgoing_state"].iloc[0]
                ),
                "most_likely_outgoing_probability": float(
                    table.loc[table["state"].eq(state), "most_likely_outgoing_probability"].iloc[0]
                ),
                "most_likely_incoming_state": int(
                    table.loc[table["state"].eq(state), "most_likely_incoming_state"].iloc[0]
                ),
                "most_likely_incoming_probability": float(
                    table.loc[table["state"].eq(state), "most_likely_incoming_probability"].iloc[0]
                ),
            })
    detail_columns = [
        "state", "occupancy_percent", "n_observations", "n_subjects", "subject_id",
        "subject_state_observations", "subject_percent_of_state",
        "subject_percent_of_subject_observations", "sequence_id", "day_index",
        "session_type", "session_state_observations", "mean_behavior_infusions",
        "mean_behavior_active", "mean_behavior_inactive", "mean_exposure_fraction",
        "mean_posterior_confidence", "mean_posterior_entropy",
        "most_likely_outgoing_state", "most_likely_outgoing_probability",
        "most_likely_incoming_state", "most_likely_incoming_probability",
    ]
    pd.DataFrame(detail_rows, columns=detail_columns).to_csv(
        output / "low_occupancy_state_diagnostics.csv", index=False
    )
    pd.DataFrame(detail_rows, columns=detail_columns).to_csv(
        output / "low_occupancy_state_diagnostics_detail.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#d1495b" if flag else "#4c78a8" for flag in table["low_occupancy_flag"]]
    ax.bar(table["state"], table["occupancy_percent"], color=colors)
    ax.axhline(100 * threshold, color="#d1495b", linestyle="--", linewidth=1.2)
    style(
        ax,
        f"Low-occupancy diagnostic (<{100 * threshold:.1f}%)",
        "Local state",
        "Observations (%)",
    )
    ax.set_xticks(states)
    save(fig, figure_dir / "low_occupancy_diagnostic.png")
    return table


def plot_subject_occupancy(
    data: pd.DataFrame, states: list[int], figure_dir: Path
) -> pd.DataFrame:
    occupancy = subject_occupancy(data, states)
    occupancy.to_csv(figure_dir.parent / "subject_state_occupancy.csv", index=False)
    counts = occupancy[["subject_id", "n_observations"]].copy()
    for state in states:
        counts[f"state_{state}_count"] = (
            occupancy[f"state_{state}"] * occupancy["n_observations"]
        ).round().astype(int)
    counts.melt(
        id_vars=["subject_id", "n_observations"],
        var_name="state",
        value_name="count",
    ).assign(
        state=lambda frame: frame["state"]
        .str.removeprefix("state_")
        .str.removesuffix("_count")
        .astype(int)
    ).to_csv(figure_dir.parent / "state_subject_counts.csv", index=False)
    heat = occupancy.set_index("subject_id")[[f"state_{s}" for s in states]]
    heat.columns = states
    fig, ax = plt.subplots(figsize=(8, max(5, 0.25 * len(heat))))
    sns.heatmap(heat, cmap="YlGnBu", vmin=0, vmax=1, ax=ax)
    ax.set(xlabel="Local state", ylabel="Subject", title="Subject-level state occupancy")
    save(fig, figure_dir / "subject_state_occupancy.png")
    return occupancy


def plot_groups(
    data: pd.DataFrame, occupancy: pd.DataFrame, states: list[int], figure_dir: Path
) -> pd.DataFrame:
    working = add_weight_group(data)
    metadata = data[["subject_id", "sex"]].drop_duplicates("subject_id")
    weight_meta = working[["subject_id", "weight_group"]].drop_duplicates("subject_id")
    summaries: list[pd.DataFrame] = []
    tests: list[dict] = []
    for group, meta in [
        ("sex", metadata),
        ("weight_group", weight_meta),
    ]:
        summary = group_occupancy(occupancy, meta, states, group)
        summaries.append(summary)
        tests.extend(statistical_tests(occupancy, meta, states, group))
        if summary.empty:
            continue
        pivot = summary.pivot(index="group", columns="state", values="mean_occupancy")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(pivot, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", ax=ax)
        ax.set(xlabel="Local state", ylabel=group, title=f"Subject-level occupancy by {group}")
        save(fig, figure_dir / f"state_occupancy_by_{group}.png")
    combined = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    combined.to_csv(figure_dir.parent / "group_state_occupancy_summary.csv", index=False)
    if tests:
        test_frame = pd.DataFrame(tests)
        test_frame["p_value_holm"] = np.nan
        for group, indices in test_frame.groupby("grouping").groups.items():
            p = test_frame.loc[indices, "p_value_uncorrected"].to_numpy()
            order = np.argsort(p)
            adjusted = np.empty(len(p))
            running = 0.0
            for rank in range(len(p) - 1, -1, -1):
                running = max(running, (len(p) - rank) * p[order[rank]])
                adjusted[order[rank]] = min(running, 1.0)
            test_frame.loc[indices, "p_value_holm"] = adjusted
        test_frame.to_csv(figure_dir.parent / "statistical_tests.csv", index=False)
    else:
        pd.DataFrame().to_csv(figure_dir.parent / "statistical_tests.csv", index=False)
    return combined


def plot_lavage_analysis(
    data: pd.DataFrame, states: list[int], model_dir: Path, output: Path, figure_dir: Path
) -> None:
    expanded = expand_lavage(data)
    expanded.to_csv(output / "lavage_membership_expanded.csv", index=False)
    lavage_membership_validation(data, expanded).to_csv(
        output / "lavage_membership_validation.csv", index=False
    )
    counts, summary, _ = lavage_gee_analysis(
        expanded, states, len(states), output
    )
    subject_values = counts.assign(
        state=lambda frame: frame["latent_state"].astype(str),
        group=lambda frame: frame["lavage_group"].astype(str),
    )
    n_columns = min(4, max(1, len(states)))
    n_rows = int(np.ceil(len(states) / n_columns))
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(4 * n_columns, 3.2 * n_rows),
        squeeze=False, sharex=True, sharey=True, constrained_layout=True,
    )
    rng = np.random.default_rng(20260823)
    for index, state in enumerate(states):
        ax = axes.flat[index]
        subset = subject_values.loc[subject_values["latent_state"].eq(state)]
        for group in [1, 2, 3, 4]:
            values = subset.loc[subset["lavage_group"].eq(str(group)), "occupancy"]
            x = group + rng.uniform(-0.08, 0.08, len(values))
            ax.scatter(x, values, color=state_color(state), alpha=0.35, s=14)
            if len(values):
                mean = values.mean()
                ci = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0
                ax.errorbar(group, mean, yerr=ci, color="black", marker="o", capsize=3)
        ax.set_title(f"State {state}")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#d9d9d9")
    for ax in axes.flat[len(states):]:
        ax.set_visible(False)
    fig.supxlabel("Lavage group")
    fig.supylabel("Subject-level state occupancy")
    fig.suptitle(f"Lavage state occupancy (K={len(states)})")
    save(fig, figure_dir / "lavage_state_occupancy.png")

    heat = summary.pivot(index="latent_state", columns="lavage_group", values="mean_occupancy")
    heat = heat.reindex(index=states, columns=[1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(7, max(4, 0.45 * len(states) + 2)))
    sns.heatmap(heat, cmap="YlGnBu", vmin=0, vmax=1, annot=True, fmt=".2f", ax=ax)
    ax.set(
        xlabel="Lavage group", ylabel="Latent state (K-local)",
        title=f"Mean lavage state occupancy (K={len(states)})",
    )
    save(fig, figure_dir / "lavage_state_occupancy_heatmap.png")


def plot_progression(data: pd.DataFrame, states: list[int], figure_dir: Path) -> None:
    session = (
        data.groupby(["subject_id", "session_type", "day_index"], observed=True)
        .agg(
            **{
                f"state_{s}": (
                    "decoded_state",
                    lambda values, s=s: values.eq(s).mean(),
                )
                for s in states
            }
        )
        .reset_index()
    )
    summary = session.groupby(["session_type", "day_index"], observed=True)[
        [f"state_{s}" for s in states]
    ].mean().reset_index()
    tidy = summary.melt(
        id_vars=["session_type", "day_index"],
        var_name="state",
        value_name="mean_occupancy",
    )
    tidy["state"] = tidy["state"].str.removeprefix("state_").astype(int)
    tidy.to_csv(figure_dir.parent / "state_occupancy_progression.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=tidy,
        x="day_index",
        y="mean_occupancy",
        hue="state",
        style="session_type",
        palette={s: state_color(s) for s in states},
        marker="o",
        ax=ax,
    )
    style(
        ax,
        "State occupancy across experimental progression",
        "Day index (within available sessions)",
        "Mean subject-session occupancy",
    )
    ax.legend(title="Local state / session", frameon=False, ncol=2)
    save(fig, figure_dir / "state_occupancy_progression.png")


def plot_model_summary(
    data: pd.DataFrame,
    profile: pd.DataFrame,
    transition: pd.DataFrame,
    posterior: pd.DataFrame,
    states: list[int],
    figure_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    counts = data["decoded_state"].value_counts().reindex(states, fill_value=0)
    axes[0, 0].bar(states, 100 * counts / len(data), color=[state_color(s) for s in states])
    style(axes[0, 0], "Occupancy", "Local state", "Percent")
    means = profile.pivot(index="state", columns="variable", values="mean").reindex(states)
    z = (means - means.mean()) / means.std(ddof=0).replace(0, 1)
    sns.heatmap(
        z,
        cmap="vlag",
        center=0,
        ax=axes[0, 1],
        xticklabels=[CHANNEL_LABELS[c] for c in z.columns],
    )
    axes[0, 1].set_title("Standardized profiles", fontweight="bold")
    sns.heatmap(transition, cmap="Blues", vmin=0, vmax=1, ax=axes[1, 0])
    axes[1, 0].set_title("Transitions (local labels)", fontweight="bold")
    axes[1, 1].bar(
        states,
        posterior.set_index("decoded_state").reindex(states)["mean_confidence"],
        color=[state_color(s) for s in states],
    )
    style(axes[1, 1], "Posterior confidence", "Local state", "Mean max gamma")
    save(fig, figure_dir / "hmm_model_summary.png")


def _integrity_row(
    check: str,
    status: str,
    actual: object,
    expected: object,
    details: str = "",
) -> dict:
    return {
        "check": check,
        "status": status,
        "actual": actual,
        "expected": expected,
        "details": details,
    }


def validate_model(
    model_dir: Path,
    data: pd.DataFrame,
    params: pd.DataFrame,
    gamma_columns: list[str],
) -> pd.DataFrame:
    """Validate all joined model artifacts before generating interpretation output."""
    states = list(range(len(gamma_columns)))
    rows: list[dict] = []

    def add(check: str, condition: bool, actual: object, expected: object, details: str = "") -> None:
        rows.append(_integrity_row(check, "PASS" if condition else "FAIL", actual, expected, details))

    required = [
        "sequence_id",
        "step_index",
        "decoded_state",
        "subject_id",
        *BEHAVIOR_CHANNELS,
    ]
    missing = sorted(set(required) - set(data.columns))
    add("merged_required_columns", not missing, "|".join(missing) or "none", "none")
    add("merged_row_count", len(data) == 1534, len(data), 1534)
    add(
        "merged_key_uniqueness",
        not data.duplicated(["sequence_id", "step_index"]).any(),
        int(data.duplicated(["sequence_id", "step_index"]).sum()),
        0,
    )
    sequence_steps_valid = True
    for _, sequence in data.groupby("sequence_id", sort=False):
        steps = pd.to_numeric(sequence["step_index"], errors="coerce").to_numpy()
        if len(steps) and not np.array_equal(steps, np.arange(len(steps))):
            sequence_steps_valid = False
            break
    add("merged_sequence_steps_contiguous", sequence_steps_valid, sequence_steps_valid, True)
    decoded = pd.to_numeric(data["decoded_state"], errors="coerce")
    add("decoded_state_range", decoded.notna().all() and decoded.isin(states).all(), "valid", states)
    metadata_columns = ["subject_id", "sex", "weight", "lavage", "session_type", "day_index"]
    metadata_intact = all(column in data.columns for column in metadata_columns) and not data[metadata_columns].isna().any().any()
    add("subject_metadata_intact", metadata_intact, metadata_intact, True)

    probabilities = data[gamma_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    finite = np.isfinite(probabilities).all()
    nonnegative = (probabilities >= -1e-12).all()
    normalized = np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    add("posterior_finite", finite, finite, True)
    add("posterior_nonnegative", nonnegative, nonnegative, True)
    add("posterior_row_sums", normalized, float(np.max(np.abs(probabilities.sum(axis=1) - 1))), "<=1e-5")

    state_rows = params.loc[params["kind"].eq("states")]
    fitted_k = int(round(float(state_rows["value1"].iloc[0]))) if len(state_rows) == 1 else -1
    add("parameter_state_count", fitted_k == len(states), fitted_k, len(states))
    pi = params.loc[params["kind"].eq("pi")]
    transition = params.loc[params["kind"].eq("transition")]
    nb = params.loc[params["kind"].eq("nb")]
    add("parameter_pi_rows", len(pi) == len(states), len(pi), len(states))
    add("parameter_transition_rows", len(transition) == len(states) ** 2, len(transition), len(states) ** 2)
    add("parameter_nb_rows", len(nb) == len(states) * 3, len(nb), len(states) * 3)
    parameter_indices_valid = (
        pi["index_a"].isin(states).all()
        and transition["index_a"].isin(states).all()
        and transition["index_b"].isin(states).all()
        and nb["index_a"].isin(states).all()
        and nb["channel"].isin([0, 1, 2]).all()
    )
    add("parameter_indices_valid", parameter_indices_valid, parameter_indices_valid, True)
    parameter_keys_unique = (
        not pi.duplicated(["index_a"]).any()
        and not transition.duplicated(["index_a", "index_b"]).any()
        and not nb.duplicated(["index_a", "channel"]).any()
    )
    add("parameter_keys_unique", parameter_keys_unique, parameter_keys_unique, True)
    add("parameter_values_finite", np.isfinite(params[["value1", "value2"]]).all().all(), True, True)
    add("pi_normalized", np.isclose(pi["value1"].sum(), 1, atol=1e-5), pi["value1"].sum(), 1)
    transition_rows = transition.groupby("index_a")["value1"].sum()
    add(
        "transition_rows_normalized",
        len(transition_rows) == len(states) and np.allclose(transition_rows, 1, atol=1e-5),
        float(np.max(np.abs(transition_rows.to_numpy() - 1))) if len(transition_rows) else np.nan,
        "<=1e-5",
    )
    add(
        "nb_parameters_positive",
        len(nb) == 0 or ((nb[["value1", "value2"]] > 0).all().all()),
        bool((nb[["value1", "value2"]] > 0).all().all()) if len(nb) else True,
        True,
    )

    gamma_path = model_dir / "hmm_results_gamma.csv"
    viterbi_path = model_dir / "hmm_results_viterbi.csv"
    xi_path = model_dir / "hmm_results_xi.csv"
    gamma_long = pd.read_csv(gamma_path)
    viterbi = pd.read_csv(viterbi_path)
    xi = pd.read_csv(xi_path)
    key = ["sequence_id", "step_index"]
    expected_gamma_rows = len(data) * len(states)
    add("gamma_row_count", len(gamma_long) == expected_gamma_rows, len(gamma_long), expected_gamma_rows)
    add("gamma_key_state_uniqueness", not gamma_long.duplicated(key + ["state"]).any(), "valid", True)
    add(
        "gamma_state_range",
        pd.to_numeric(gamma_long["state"], errors="coerce").isin(states).all(),
        "valid",
        states,
    )
    gamma_values_valid = (
        np.isfinite(gamma_long["gamma"]).all()
        and (gamma_long["gamma"] >= -1e-12).all()
    )
    add("gamma_values_valid", gamma_values_valid, gamma_values_valid, True)
    expected_keys = data[key].sort_values(key).reset_index(drop=True)
    observed_keys = gamma_long[key].drop_duplicates().sort_values(key).reset_index(drop=True)
    add(
        "gamma_keys_match_merged",
        expected_keys.equals(observed_keys),
        len(observed_keys),
        len(expected_keys),
    )
    gamma_pivot = gamma_long.pivot(index=key, columns="state", values="gamma").reset_index()
    gamma_pivot.columns = [
        *key,
        *[f"gamma_state{int(state)}" for state in gamma_pivot.columns[len(key) :]],
    ]
    gamma_compare = data[key + gamma_columns].merge(gamma_pivot, on=key, how="outer", suffixes=("_merged", "_long"))
    gamma_matches = True
    for column in gamma_columns:
        gamma_matches &= np.allclose(
            gamma_compare[f"{column}_merged"],
            gamma_compare[f"{column}_long"],
            atol=1e-10,
            rtol=1e-8,
            equal_nan=False,
        )
    add("gamma_values_match_merged", gamma_matches, gamma_matches, True)
    add("viterbi_row_count", len(viterbi) == len(data), len(viterbi), len(data))
    add("viterbi_key_uniqueness", not viterbi.duplicated(key).any(), "valid", True)
    add(
        "viterbi_state_range",
        pd.to_numeric(viterbi["state"], errors="coerce").isin(states).all(),
        "valid",
        states,
    )
    merged_viterbi = data[key + ["decoded_state"]].merge(viterbi, on=key, how="outer", indicator=True)
    add(
        "viterbi_keys_match_merged",
        merged_viterbi["_merge"].eq("both").all(),
        int((~merged_viterbi["_merge"].eq("both")).sum()),
        0,
    )
    add(
        "viterbi_states_match_merged",
        merged_viterbi.loc[merged_viterbi["_merge"].eq("both"), "decoded_state"].astype(int).equals(
            merged_viterbi.loc[merged_viterbi["_merge"].eq("both"), "state"].astype(int)
        ),
        "match",
        "match",
    )
    expected_xi_rows = sum(max(0, n - 1) for n in data.groupby("sequence_id").size()) * len(states) ** 2
    add("xi_row_count", len(xi) == expected_xi_rows, len(xi), expected_xi_rows)
    add(
        "xi_key_state_uniqueness",
        not xi.duplicated(key + ["state_i", "state_j"]).any(),
        "valid",
        True,
    )
    add(
        "xi_state_range",
        pd.to_numeric(xi["state_i"], errors="coerce").isin(states).all()
        and pd.to_numeric(xi["state_j"], errors="coerce").isin(states).all(),
        "valid",
        states,
    )
    add("xi_finite", np.isfinite(xi["xi"]).all(), bool(np.isfinite(xi["xi"]).all()), True)
    add("xi_nonnegative", (xi["xi"] >= -1e-12).all(), bool((xi["xi"] >= -1e-12).all()), True)
    sequence_lengths = data.groupby("sequence_id")["step_index"].agg(["min", "max", "count"])
    xi_valid_steps = xi.merge(sequence_lengths, left_on="sequence_id", right_index=True, how="left")
    valid_xi_steps = xi_valid_steps["step_index"].ge(xi_valid_steps["min"]) & xi_valid_steps["step_index"].lt(
        xi_valid_steps["max"]
    )
    add("xi_source_steps_valid", valid_xi_steps.all(), int((~valid_xi_steps).sum()), 0)

    summary = pd.DataFrame(rows)
    summary["model_directory"] = str(model_dir)
    summary["n_rows"] = len(data)
    summary["n_states"] = len(states)
    summary["gamma_columns"] = "|".join(gamma_columns)
    summary["n_subjects"] = data["subject_id"].nunique()
    return summary


def run(model_dir: Path, low_occupancy_threshold: float = 0.05) -> None:
    merged_path = model_dir / "analysis_merged.csv"
    params_path = model_dir / "hmm_results_bw_final_params.csv"
    data = pd.read_csv(merged_path)
    params = pd.read_csv(params_path)
    gamma = state_columns(data)
    states = list(range(len(gamma)))
    integrity = validate_model(model_dir, data, params, gamma)
    output = model_dir / "interpretation"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    integrity.to_csv(output / "model_integrity.csv", index=False)
    if integrity["status"].ne("PASS").any():
        failed = integrity.loc[integrity["status"].eq("FAIL"), "check"].tolist()
        raise ValueError(f"Model integrity validation failed: {', '.join(failed)}")

    sns.set_theme(style="whitegrid", context="talk")
    plot_occupancy(data, states, figures)
    profile = plot_profile(data, states, figures)
    transition = plot_transitions(params, states, figures)
    posterior = plot_posterior(data, gamma, states, figures)
    plot_low_occupancy(data, posterior, transition, states, figures, low_occupancy_threshold)
    occupancy = plot_subject_occupancy(data, states, figures)
    plot_groups(data, occupancy, states, figures)
    plot_lavage_analysis(data, states, model_dir, output, figures)
    plot_progression(data, states, figures)
    plot_model_summary(data, profile, transition, posterior, states, figures)
    print(f"Generated k={len(states)} interpretation outputs under {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--low-occupancy-threshold",
        type=float,
        default=0.05,
        help="Flag local states occupying less than this fraction of decoded observations.",
    )
    args = parser.parse_args()
    if not 0 <= args.low_occupancy_threshold <= 1:
        parser.error("--low-occupancy-threshold must be between 0 and 1")
    run(args.model_dir, args.low_occupancy_threshold)


if __name__ == "__main__":
    main()
