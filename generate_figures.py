#!/usr/bin/env python3
"""Merge fitted NB-HMM outputs and generate publication-ready figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests


PHASE_LABELS = {
    1: "Proestrus",
    2: "Estrus",
    3: "Metestrus",
    4: "Diestrus",
}

COLORS = {
    "states": {
        0: "#d1495b",
        1: "#54a24b",
        2: "#4c78a8",
    },
    "channels": {
        "Active": "#e76f51",
        "Infusions": "#2a9d8f",
        "Inactive": "#4c78a8",
    },
    "sex": {
        "F": "#d1495b",
        "M": "#4c78a8",
    },
    "weight_group": {
        "underweight": "#d1495b",
        "normal": "#54a24b",
        "overweight": "#4c78a8",
    },
    "lavage_group": {
        1: "#d1495b",
        2: "#54a24b",
        3: "#4c78a8",
        4: "#7b5ea7",
    },
    "winner": {
        True: "#d1495b",
        False: "#7f7f7f",
    },
}

STATE_FALLBACK_COLORS = sns.color_palette("husl", 24).as_hex()

CHANNEL_PLOT_ORDER = [
    ("active", "Active lever"),
    ("infusions", "Infusions"),
    ("inactive", "Inactive lever"),
]

MULTIPANEL_WSPACE = 0.28
MULTIPANEL_TOP = 0.82
EXAMPLE_SUBJECT_ID = "FW5"


def set_project_theme():
    sns.set_theme(
        style="whitegrid",
        context="talk",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#d9d9d9",
            "grid.linewidth": 0.8,
            "axes.edgecolor": "white",
        },
    )


def apply_publication_style(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="both", labelsize=11)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontweight="bold", fontsize=12)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=12)
    if title is not None:
        ax.set_title(title, fontsize=14, fontweight="bold")


def save(fig, path, description):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{description}: {path}")


def state_color(state):
    """Return a stable color for any zero-based HMM state."""
    state = int(state)
    if state in COLORS["states"]:
        return COLORS["states"][state]
    return STATE_FALLBACK_COLORS[state % len(STATE_FALLBACK_COLORS)]


def gamma_columns(frame):
    """Return gamma columns in numeric state order."""
    columns = [column for column in frame.columns if column.startswith("gamma_state")]
    try:
        return sorted(columns, key=lambda column: int(column.removeprefix("gamma_state")))
    except ValueError as error:
        raise ValueError("Gamma columns must use the gamma_stateN naming convention") from error


def merge_analysis(observations_path, metadata_path, hmm_prefix, params_path, output_path):
    """Merge one fitted k's decoded states and posterior probabilities with metadata."""
    observations = pd.read_csv(observations_path)
    metadata = pd.read_csv(metadata_path)
    viterbi = pd.read_csv(f"{hmm_prefix}_viterbi.csv")
    gamma = pd.read_csv(f"{hmm_prefix}_gamma.csv")
    params = pd.read_csv(params_path)

    state_values = sorted(gamma["state"].dropna().astype(int).unique().tolist())
    if state_values != list(range(len(state_values))):
        raise ValueError(f"Gamma states must be contiguous from zero; found {state_values}")
    gamma_wide = gamma.pivot(index=["sequence_id", "step_index"],
                             columns="state", values="gamma").reset_index()
    gamma_wide = gamma_wide.rename(
        columns={state: f"gamma_state{state}" for state in state_values}
    )
    merged = observations.merge(
        viterbi, on=["sequence_id", "step_index"], validate="one_to_one"
    ).rename(columns={"state": "decoded_state"})
    merged = merged.merge(
        gamma_wide, on=["sequence_id", "step_index"], validate="one_to_one"
    )
    metadata_only = metadata.drop(columns=["exposure_fraction"], errors="ignore")
    merged = merged.merge(
        metadata_only, on=["sequence_id", "step_index"],
        how="left", validate="one_to_one",
    )

    parameter_states = params.loc[params["kind"].eq("states"), "value1"]
    if len(parameter_states) != 1 or int(parameter_states.iloc[0]) != len(state_values):
        raise ValueError(
            f"Parameter state count does not match gamma state count in {params_path}"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"Merged analysis CSV: {output_path} (k={len(state_values)}, rows={len(merged)})")
    return merged


def report_integrity(label, passed, detail):
    status = "PASS" if passed else "FAIL"
    print(f"Integrity check - {label}: {status} ({detail})")


def same_frame(left, right, sort_by):
    left_sorted = left.sort_values(sort_by).reset_index(drop=True)
    right_sorted = right.sort_values(sort_by).reset_index(drop=True)
    left_sorted = left_sorted.reindex(sorted(left_sorted.columns), axis=1)
    right_sorted = right_sorted.reindex(sorted(right_sorted.columns), axis=1)
    if list(left_sorted.columns) != list(right_sorted.columns) or len(left_sorted) != len(right_sorted):
        return False
    for column in left_sorted.columns:
        left_col = left_sorted[column]
        right_col = right_sorted[column]
        if pd.api.types.is_numeric_dtype(left_col) and pd.api.types.is_numeric_dtype(right_col):
            if not np.allclose(left_col.to_numpy(), right_col.to_numpy(), equal_nan=True):
                return False
        else:
            if not left_col.fillna("<NA>").astype(str).equals(right_col.fillna("<NA>").astype(str)):
                return False
    return True


def _significance_label(p_value):
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return None


def _subject_level_values(data, hue, channel):
    required = ["subject_id", "decoded_state", hue, channel]
    values = data.dropna(subset=required).copy()
    return (values.groupby(["subject_id", "decoded_state", hue], observed=True)[channel]
            .mean().reset_index())


def annotate_group_statistics(ax, data, hue, hue_order, state_order, channel, comparison):
    """Test group differences within each state and annotate corrected results."""
    subject_values = _subject_level_values(data, hue, channel)
    group_positions = {
        (state, group): index + (offset - (len(hue_order) - 1) / 2) * 0.9 / len(hue_order)
        for index, state in enumerate(state_order)
        for offset, group in enumerate(hue_order)
    }
    if channel == "active":
        print(
            f"METHOD {comparison} | subject-level aggregation; ANOVA not used because "
            "the outcomes are discrete, strongly skewed counts with repeated observations"
        )
    significant = []

    for state in state_order:
        state_values = subject_values[subject_values["decoded_state"] == state]
        groups = {
            group: state_values.loc[state_values[hue] == group, channel].to_numpy()
            for group in hue_order
        }
        groups = {group: values for group, values in groups.items() if len(values) >= 2}
        if len(groups) < 2:
            print(f"STAT {comparison} | {channel} | state={state} | insufficient groups")
            continue

        group_names = list(groups)
        if len(group_names) == 2:
            statistic, raw_p = mannwhitneyu(groups[group_names[0]], groups[group_names[1]],
                                            alternative="two-sided")
            omnibus = "Mann-Whitney U"
            degrees_of_freedom = "NA"
            posthoc = [(group_names[0], group_names[1], raw_p, raw_p)]
        else:
            statistic, raw_p = kruskal(*(groups[group] for group in group_names))
            omnibus = "Kruskal-Wallis H"
            degrees_of_freedom = len(group_names) - 1
            posthoc = []
            if raw_p < 0.05:
                pairs = []
                raw_values = []
                for left_index, left in enumerate(group_names):
                    for right in group_names[left_index + 1:]:
                        pair_statistic, pair_p = mannwhitneyu(
                            groups[left], groups[right], alternative="two-sided"
                        )
                        pairs.append((left, right, pair_statistic, pair_p))
                        raw_values.append(pair_p)
                corrected = multipletests(raw_values, method="holm")[1]
                posthoc = [(left, right, pair_p, corrected_p)
                           for (left, right, _, pair_p), corrected_p in zip(pairs, corrected)]

        sample_sizes = ", ".join(f"{group}:n={len(groups[group])}" for group in group_names)
        if omnibus == "Kruskal-Wallis H":
            total_n = sum(len(values) for values in groups.values())
            effect = max(0, (statistic - len(group_names) + 1) /
                         (total_n - len(group_names)))
            effect_name = "epsilon_squared"
        else:
            effect = statistic / (len(groups[group_names[0]]) * len(groups[group_names[1]]))
            effect = 1 - 2 * effect
            effect_name = "rank_biserial"
        print(
            f"STAT {comparison} | {channel} | state={state} | test={omnibus} | "
            f"groups={sample_sizes} | statistic={statistic:.6g} | df={degrees_of_freedom} | "
            f"raw_p={raw_p:.6g} | {effect_name}={effect:.6g}"
        )
        for left, right, pair_p, corrected_p in posthoc:
            print(
                f"POSTHOC {comparison} | {channel} | state={state} | "
                f"{left} vs {right} | raw_p={pair_p:.6g} | corrected_p={corrected_p:.6g}"
            )
            label = _significance_label(corrected_p)
            if label is not None:
                significant.append((state, left, right, label, corrected_p))

    if not significant:
        return
    finite_values = subject_values[channel].to_numpy()
    y_max = np.nanmax(finite_values)
    y_min = np.nanmin(finite_values)
    y_span = max(y_max - y_min, 1.0)
    step = y_span * 0.09
    base = y_max + step
    for level, (state, left, right, label, _) in enumerate(significant):
        y = base + level * step
        x1 = group_positions[(state, left)]
        x2 = group_positions[(state, right)]
        ax.plot([x1, x1, x2, x2], [y - step * 0.2, y, y, y - step * 0.2],
                color="black", linewidth=0.9, clip_on=False)
        ax.text((x1 + x2) / 2, y + step * 0.04, label,
                ha="center", va="bottom", fontsize=10)
    ax.set_ylim(top=base + len(significant) * step)


def plot_grouped_state_boxplots(
    data,
    hue,
    hue_order,
    palette,
    output_path,
    legend_title,
    legend_label_map=None,
    showfliers=True,
    comparison=None,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False,
                             gridspec_kw={"wspace": MULTIPANEL_WSPACE})
    legend_handles = None
    legend_labels = None
    state_order = sorted(data["decoded_state"].dropna().astype(int).unique().tolist())
    for ax, (channel, label) in zip(axes, CHANNEL_PLOT_ORDER):
        sns.boxplot(
            data=data,
            x="decoded_state",
            y=channel,
            hue=hue,
            hue_order=hue_order,
            palette=palette,
            gap=0,
            width=0.9,
            ax=ax,
            showfliers=showfliers,
        )
        ax.set(xlabel="decoded_state", ylabel=f'{label} (Count)')
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            legend_handles = handles
            legend_labels = labels
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        if comparison is not None:
            annotate_group_statistics(
                ax, data, hue, hue_order, state_order, channel, comparison
            )
    if legend_handles:
        if legend_label_map is not None:
            legend_labels = [legend_label_map.get(label, label) for label in legend_labels]
        fig.legend(legend_handles, legend_labels, title=legend_title, loc="upper center",
                   ncol=len(hue_order), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(top=MULTIPANEL_TOP, wspace=MULTIPANEL_WSPACE)
    save(fig, output_path, output_path.stem.replace("_", " ").title())


def expand_lavage_phase_data(merged):
    female = merged[merged["sex"] == "F"].copy()
    valid_single = {"1", "2", "3", "4"}
    valid_transition = {"12", "23", "24", "34", "41"}
    work = female.copy()
    work["lavage_text"] = work["lavage"].astype("Int64").astype(str)
    valid = work["lavage_text"].isin(valid_single | valid_transition)
    work = work.loc[valid].copy()
    rows = []
    for _, row in work.iterrows():
        code = row["lavage_text"]
        phases = [int(code)] if code in valid_single else [int(ch) for ch in code]
        for phase in phases:
            expanded = row.copy()
            expanded["lavage_group"] = phase
            rows.append(expanded)
    if not rows:
        return pd.DataFrame(columns=list(work.columns) + ["lavage_group"])
    expanded = pd.DataFrame(rows).drop(columns=["lavage_text"])
    expanded["lavage_group"] = expanded["lavage_group"].astype(int)
    return expanded


def plot_state_emission_boxwhisker(nb, output_path):
    nb = nb.copy()
    nb["channel_name"] = nb["channel"].map({0: "Infusions", 1: "Active", 2: "Inactive"})
    nb["sd"] = np.sqrt(nb["value1"] + (nb["value1"] ** 2) / nb["value2"])
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False,
                             gridspec_kw={"wspace": MULTIPANEL_WSPACE})
    channel_order = ["Active", "Infusions", "Inactive"]
    state_order = sorted(nb["index_a"].astype(int).unique().tolist())
    state_colors = [state_color(state) for state in state_order]

    for ax, channel_name in zip(axes, channel_order):
        stats = []
        channel_rows = nb[nb["channel_name"] == channel_name].copy()
        for state in state_order:
            row = channel_rows[channel_rows["index_a"].astype(int) == state].iloc[0]
            mean = float(row["value1"])
            sd = float(row["sd"])
            lower = mean - sd
            if lower < 0:
                lower = 0.0
            upper = mean + sd
            stats.append({
                "label": str(state),
                "mean": mean,
                "med": mean,
                "q1": lower,
                "q3": upper,
                "whislo": lower,
                "whishi": upper,
                "fliers": [],
            })
        artists = ax.bxp(
            stats,
            positions=state_order,
            widths=0.7,
            patch_artist=True,
            showmeans=True,
            meanline=False,
            manage_ticks=False,
        )
        whisker_colors = [color for color in state_colors for _ in range(2)]
        for box, color in zip(artists["boxes"], state_colors):
            box.set(facecolor=color, edgecolor='black', alpha=1.00, linewidth=0.8)
        for whisker, color in zip(artists["whiskers"], whisker_colors):
            whisker.set(color=color, linewidth=1.2)
        for cap, color in zip(artists["caps"], whisker_colors):
            cap.set(color=color, linewidth=1.2)
        for median in artists["medians"]:
            median.set(color="black", linewidth=1.1)
        for mean_artist, color in zip(artists["means"], state_colors):
            mean_artist.set(marker="o", markerfacecolor=color, markeredgecolor='black',
                            markersize=5, linestyle="none")
        ax.set_xticks(state_order)
        ax.set_xticklabels([str(state) for state in state_order])
        apply_publication_style(
            ax,
            xlabel="Decoded State",
            ylabel="Fitted Emission Mean ± SD",
            title=channel_name,
        )

    handles = [
        plt.Line2D([0], [0], color=state_color(state), lw=8, alpha=0.65, label=f"State {state}")
        for state in state_order
    ]
    fig.legend(handles=handles, title="State", frameon=False, loc="upper center",
               ncol=len(state_order), bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(top=MULTIPANEL_TOP, wspace=MULTIPANEL_WSPACE)
    save(fig, output_path, "State emission profile")


def build_subject_continuous_table(subject_data, days, bins):
    grid = pd.MultiIndex.from_product([days, bins], names=["day_index", "bin"]).to_frame(index=False)
    merged = grid.merge(
        subject_data[["day_index", "bin", "active", "infusions", "inactive"]],
        on=["day_index", "bin"],
        how="left",
        validate="one_to_one",
    )
    bins_per_day = len(bins)
    merged["continuous_bin"] = (merged["day_index"] - days[0]) * bins_per_day + merged["bin"] + 1
    return merged


def build_acquisition_structure(merged):
    acquisition = merged[merged["session_type"] == "acquisition"].copy()
    valid = acquisition[acquisition["bin"] != -1].copy()
    days = sorted(valid["day_index"].dropna().astype(int).unique().tolist())
    bins = sorted(valid["bin"].dropna().astype(int).unique().tolist())
    bins_per_day = len(bins)
    return acquisition, valid, days, bins, bins_per_day


def draw_subject_trace(ax, subject_table, bins_per_day):
    colors = {
        "active": COLORS["channels"]["Active"],
        "infusions": COLORS["channels"]["Infusions"],
        "inactive": COLORS["channels"]["Inactive"],
    }
    days = sorted(subject_table["day_index"].unique().tolist())
    for day in days:
        day_data = subject_table[subject_table["day_index"] == day].sort_values("bin")
        for metric, color in colors.items():
            ax.plot(day_data["continuous_bin"], day_data[metric], color=color,
                    linewidth=1.9 if metric == "active" else 1.6,
                    label=metric if day == days[0] else None)
    for day in days:
        left = (day - days[0]) * bins_per_day + 0.5
        right = left + bins_per_day
        if day % 2 == 0:
            ax.axvspan(left, right, color="#d9e6f2", alpha=0.25, linewidth=0)
    for boundary in range(bins_per_day, len(days) * bins_per_day, bins_per_day):
        ax.axvline(boundary + 0.5, color="#555555", linewidth=0.9, linestyle=":")
    ax.set_xlim(1, len(days) * bins_per_day)
    #ax.grid(axis="y", alpha=0.25, linewidth=0.8)


def choose_example_subject(valid_acquisition, days, bins):
    complete_slots = len(days) * len(bins)
    preferred = valid_acquisition[valid_acquisition["subject_id"] == EXAMPLE_SUBJECT_ID].copy()
    if not preferred.empty and len(preferred[["day_index", "bin"]].drop_duplicates()) == complete_slots:
        return EXAMPLE_SUBJECT_ID
    for subject_id in sorted(valid_acquisition["subject_id"].dropna().unique().tolist()):
        subject_data = valid_acquisition[valid_acquisition["subject_id"] == subject_id].copy()
        if len(subject_data[["day_index", "bin"]].drop_duplicates()) == complete_slots:
            return subject_id
    raise ValueError("No acquisition subject has complete day/bin coverage for the example trace.")


def plot_example_continuous_trace(merged, output_path):
    _, valid, days, bins, bins_per_day = build_acquisition_structure(merged)
    example_subject = choose_example_subject(valid, days, bins)
    subject_data = valid[valid["subject_id"] == example_subject].copy()
    subject_table = build_subject_continuous_table(subject_data, days, bins).sort_values("continuous_bin")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(subject_table["continuous_bin"], subject_table["active"],
            color=COLORS["channels"]["Active"], linewidth=2.0, label="Active")
    for boundary in range(bins_per_day, len(days) * bins_per_day, bins_per_day):
        ax.axvline(boundary, color="0.55", linewidth=0.9, linestyle=":")
    ax.set_xlim(1, len(days) * bins_per_day)
    ax.set_xticks([1] + list(range(bins_per_day, len(days) * bins_per_day + 1, bins_per_day)))
    apply_publication_style(
        ax,
        xlabel="Continuous Bin",
        ylabel="Active Lever Presses",
        title=f"Continuous Acquisition Trace: {example_subject}",
    )
    ax.legend(title="Channel", loc="upper right", frameon=False)
    save(fig, output_path, "Example acquisition continuous trace")


def plot_all_subject_continuous_traces(acquisition, output_dir):
    _, valid, days, bins, bins_per_day = build_acquisition_structure(acquisition)

    bins_by_day = (valid.groupby("day_index")["bin"]
                   .apply(lambda s: tuple(sorted(pd.Series(s).dropna().astype(int).unique().tolist()))))
    consistent_bins = all(day_bins == tuple(bins) for day_bins in bins_by_day.tolist())
    report_integrity(
        "acquisition bin structure",
        consistent_bins,
        f"days={days}; bins={bins}; bins_per_day={bins_per_day}",
    )

    subject_tables = {}
    for subject_id in sorted(valid["subject_id"].dropna().unique().tolist()):
        subject_data = valid[valid["subject_id"] == subject_id].copy()
        subject_tables[subject_id] = build_subject_continuous_table(subject_data, days, bins)

    n_subjects = len(subject_tables)
    cols = 4
    rows = int(np.ceil(n_subjects / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, 3.2 * rows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, subject_id in zip(axes, sorted(subject_tables)):
        table = subject_tables[subject_id]
        draw_subject_trace(ax, table, bins_per_day)
        rows_used = table["active"].notna().sum()
        missing = len(table) - rows_used
        ax.set_title(f"{subject_id} (rows={rows_used}, missing={missing})", fontsize=10)
    for ax in axes[n_subjects:]:
        ax.axis("off")
    for ax in axes[::cols]:
        ax.set_ylabel("Count")
    for ax in axes[-cols:]:
        if ax.has_data():
            ax.set_xlabel("continuous_bin")
    for ax in axes[:n_subjects]:
        max_x = len(days) * bins_per_day
        ax.set_xticks([1] + list(range(bins_per_day, max_x + 1, bins_per_day)))
    handles = [
        plt.Line2D([0], [0], color=COLORS["channels"]["Active"], lw=2.0, label="active"),
        plt.Line2D([0], [0], color=COLORS["channels"]["Infusions"], lw=1.7, label="infusions"),
        plt.Line2D([0], [0], color=COLORS["channels"]["Inactive"], lw=1.7, label="inactive"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Acquisition continuous traces by subject", y=1.04, fontsize=14)
    fig.tight_layout()
    save(fig, output_dir / "all_subjects_60bin_continuous_metrics.png",
         "All-subject acquisition continuous traces")

    fw6 = subject_tables.get("FW6")
    if fw6 is not None:
        total_bins = len(fw6)
        day_count = fw6["day_index"].nunique()
        evenly_divides = total_bins % day_count == 0
        report_integrity(
            "FW6 acquisition structure",
            evenly_divides,
            f"total_bins={total_bins}; day_count={day_count}; bins_per_day={bins_per_day}",
        )

    for subject_id, table in subject_tables.items():
        fig, ax = plt.subplots(figsize=(12, 4.5))
        draw_subject_trace(ax, table, bins_per_day)
        rows_used = table["active"].notna().sum()
        missing = len(table) - rows_used
        ax.set_xticks([1] + list(range(bins_per_day, len(days) * bins_per_day + 1, bins_per_day)))
        ax.set_xlabel("continuous_bin")
        ax.set_ylabel("Count")
        ax.set_title(
            f"Acquisition continuous trace: {subject_id} "
            f"(rows={rows_used}, missing={missing}, bins/day={bins_per_day})"
        )
        ax.legend(frameon=False, loc="upper right")
        save(fig, output_dir / f"{subject_id}_60bin_continuous_metrics.png",
             f"{subject_id} acquisition continuous trace")


def plot_behavioral_state_boxplots(merged, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=False,
                             gridspec_kw={"wspace": MULTIPANEL_WSPACE})
    state_order = sorted(merged["decoded_state"].dropna().astype(int).unique().tolist())
    state_palette = [state_color(state) for state in state_order]
    for ax, channel, label in zip(axes, ["obs_active", "obs_infusions", "obs_inactive"],
                                  ["Active lever", "Infusions", "Inactive lever"]):
        sns.boxplot(data=merged, x="decoded_state", y=channel, ax=ax,
                    hue="decoded_state", palette=state_palette, dodge=False,
                    showfliers=True, legend=False)
        ax.set(xlabel="Decoded state", ylabel="Count", title=f"{label} by state")
    fig.subplots_adjust(top=0.9, wspace=MULTIPANEL_WSPACE)
    save(fig, output_path, "Behavioral count distributions by decoded state")


def plot_weight_group_boxplots(merged, output_path):
    # Hard-coded thresholds (adjust these)
    MALE_UNDERWEIGHT_MAX = 314.9 
    MALE_OVERWEIGHT_MIN = 500.1 
    FEMALE_UNDERWEIGHT_MAX = 209.9 
    FEMALE_OVERWEIGHT_MIN = 290.1 

    weight_data = merged.copy()
    
    # Keep only positive weights and F/M sexes (mirroring plot_sex_boxplots)
    weight_data = weight_data[weight_data["weight"] > 0]
    weight_data = weight_data[weight_data["sex"].isin(["F", "M"])].copy()
    if weight_data.empty:
        return

    # Initialize group column
    weight_data["weight_group"] = None

    # Define bins (right=False for [left, right) logic)
    male_bins = [-float("inf"), MALE_UNDERWEIGHT_MAX, MALE_OVERWEIGHT_MIN, float("inf")]
    female_bins = [-float("inf"), FEMALE_UNDERWEIGHT_MAX, FEMALE_OVERWEIGHT_MIN, float("inf")]
    labels = ["underweight", "normal", "overweight"]

    # Apply to males
    male_mask = weight_data["sex"] == "M"
    weight_data.loc[male_mask, "weight_group"] = pd.cut(
        weight_data.loc[male_mask, "weight"],
        bins=male_bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    # Apply to females
    female_mask = weight_data["sex"] == "F"
    weight_data.loc[female_mask, "weight_group"] = pd.cut(
        weight_data.loc[female_mask, "weight"],
        bins=female_bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    # Remove any rows that didn't get a group (should be none if F/M and positive)
    weight_data = weight_data[weight_data["weight_group"].notna()].copy()
    if weight_data.empty:
        return

    # Final plotting logic (exactly as provided)
    plot_grouped_state_boxplots(
        weight_data,
        hue="weight_group",
        hue_order=["underweight", "normal", "overweight"],
        palette=COLORS["weight_group"],
        output_path=output_path,
        legend_title="weight_group",
        comparison="state × weight",
    )

def plot_sex_boxplots(merged, output_path):
    sex_data = merged[merged["sex"].isin(["F", "M"])].copy()
    if sex_data.empty:
        return
    plot_grouped_state_boxplots(
        sex_data,
        hue="sex",
        hue_order=["F", "M"],
        palette=COLORS["sex"],
        output_path=output_path,
        legend_title="sex",
        comparison="state × sex",
    )


def plot_lavage_boxplots(merged, output_path):
    lavage_data = expand_lavage_phase_data(merged)
    if lavage_data.empty:
        return
    plot_grouped_state_boxplots(
        lavage_data,
        hue="lavage_group",
        hue_order=[1, 2, 3, 4],
        palette=COLORS["lavage_group"],
        output_path=output_path,
        legend_title="Estrous phase",
        legend_label_map={str(k): v for k, v in PHASE_LABELS.items()},
        showfliers=True,
        comparison="state × lavage phase",
    )


def regenerate_from_merged_only(merged_path, output_dir):
    merged = pd.read_csv(merged_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_project_theme()

    plot_behavioral_state_boxplots(merged, out / "active_lever_by_state.png")
    plot_sex_boxplots(merged, out / "state_by_sex.png")
    plot_weight_group_boxplots(merged, out / "state_by_weight_group.png")
    plot_lavage_boxplots(merged, out / "state_by_lavage_phase.png")
    plot_example_continuous_trace(merged, out / "example_rat_60bin_continuous.png")
    print("Skipped state_emission_profile.png in merged-only mode: original figure depends on parameter data not present in analysis_merged.csv.")


def regenerate_style_targets(merged_path, params_path, output_dir):
    merged = pd.read_csv(merged_path)
    params = pd.read_csv(params_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_project_theme()

    nb = params[params["kind"] == "nb"].copy()
    plot_state_emission_boxwhisker(nb, out / "state_emission_profile.png")
    plot_example_continuous_trace(merged, out / "example_rat_60bin_continuous.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observations", nargs="?")
    parser.add_argument("metadata", nargs="?")
    parser.add_argument("hmm_prefix", nargs="?")
    parser.add_argument("output_dir", nargs="?")
    parser.add_argument("--params", default=None)
    parser.add_argument("--diagnostics-prefix", default=None)
    parser.add_argument("--merged-only", default=None,
                        help="Regenerate merged-data-based figures from an existing analysis_merged.csv.")
    parser.add_argument("--merge-only", action="store_true",
                        help="Merge one fitted HMM output into analysis_merged.csv without plotting.")
    parser.add_argument("--restyle-targets", action="store_true",
                        help="Regenerate the emissions and example 60-bin figures from analysis_merged.csv and params only.")
    args = parser.parse_args()

    if args.restyle_targets:
        if args.merged_only is None or args.params is None:
            parser.error("--restyle-targets requires --merged-only <analysis_merged.csv> and --params <params.csv>")
        output_dir = args.output_dir or str(Path(args.merged_only).resolve().parent)
        regenerate_style_targets(args.merged_only, args.params, output_dir)
        return

    if args.merged_only is not None:
        output_dir = args.output_dir or str(Path(args.merged_only).resolve().parent)
        regenerate_from_merged_only(args.merged_only, output_dir)
        return

    if args.merge_only:
        if not all([args.observations, args.metadata, args.hmm_prefix, args.output_dir]):
            parser.error("observations, metadata, hmm_prefix, and output_dir are required with --merge-only")
        out = Path(args.output_dir)
        params_path = args.params or f"{args.hmm_prefix}_bw_final_params.csv"
        merge_analysis(
            args.observations,
            args.metadata,
            args.hmm_prefix,
            params_path,
            out / "analysis_merged.csv",
        )
        return

    if not all([args.observations, args.metadata, args.hmm_prefix, args.output_dir]):
        parser.error("observations, metadata, hmm_prefix, and output_dir are required unless --merged-only is used")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_project_theme()

    existing_merged = None
    merged_path = out / "analysis_merged.csv"
    if merged_path.exists():
        existing_merged = pd.read_csv(merged_path)

    params_prefix = args.diagnostics_prefix or args.hmm_prefix
    params_path = args.params or f"{params_prefix}_bw_final_params.csv"
    observations = pd.read_csv(args.observations)
    params = pd.read_csv(params_path)
    history = pd.read_csv(f"{params_prefix}_bw_loglik_history.csv")
    restarts = pd.read_csv(f"{params_prefix}_bw_restarts_summary.csv")

    merged = merge_analysis(
        args.observations,
        args.metadata,
        args.hmm_prefix,
        params_path,
        merged_path,
    )
    if existing_merged is not None:
        report_integrity(
            "analysis_merged baseline",
            same_frame(existing_merged, merged, ["sequence_id", "step_index"]),
            f"rows={len(merged)}",
        )
    merged.to_csv(merged_path, index=False)
    print(f"Merged analysis CSV: {merged_path}")

    nb = params[params.kind == "nb"].copy()
    nb["channel_name"] = nb.channel.map({0: "Infusions", 1: "Active", 2: "Inactive"})
    means = nb.pivot(index="index_a", columns="channel_name", values="value1")
    plot_state_emission_boxwhisker(nb, out / "state_emission_profile.png")

    trans = params[params.kind == "transition"].pivot(index="index_a", columns="index_b", values="value1")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(trans, annot=True, fmt=".3f", cmap="RdBu_r", vmin=0, vmax=1, ax=ax)
    ax.set(xlabel="Next state", ylabel="Current state", title="Fitted transition matrix")
    save(fig, out / "transition_matrix_heatmap.png", "Transition matrix heatmap")

    plot_behavioral_state_boxplots(merged, out / "active_lever_by_state.png")

    switching = merged.groupby("sequence_id").decoded_state.nunique()
    examples = switching[switching > 1].sort_values(ascending=False).head(3).index
    if len(examples):
        fig, axes = plt.subplots(len(examples), 1, figsize=(13, 3.5 * len(examples)),
                                 squeeze=False, sharex=False)
        for ax, sequence_id in zip(axes[:, 0], examples):
            session = merged[merged.sequence_id == sequence_id].sort_values("step_index")
            palette = {
                int(state): state_color(state)
                for state in session["decoded_state"].dropna().astype(int).unique()
            }
            sns.scatterplot(data=session, x="step_index", y="obs_active",
                            hue="decoded_state", palette=palette, s=70, ax=ax, legend=True)
            ax.plot(session.step_index, session.obs_active, color="0.5", alpha=.5)
            ax.set_title(f"Sequence {sequence_id}: active pressing and decoded states")
            ax.set_ylabel("Active lever presses")
        axes[-1, 0].set_xlabel("Step index")
        save(fig, out / "example_session_timeseries.png",
             "Example switching-session time series")

    occupancy_columns = gamma_columns(merged)
    occupancy = merged[occupancy_columns].mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    occupancy_states = [int(column.removeprefix("gamma_state")) for column in occupancy_columns]
    (100 * occupancy).plot.bar(
        ax=ax, color=[state_color(state) for state in occupancy_states]
    )
    ax.set(xlabel="Hidden state", ylabel="Mean posterior occupancy (%)",
           title="Overall posterior state occupancy")
    save(fig, out / "state_occupancy_overall.png", "Overall state occupancy")

    acquisition = merged[merged.session_type == "acquisition"].copy()
    subject_count = acquisition.subject_id.nunique()
    fig, ax = plt.subplots(figsize=(12, 7))
    high_state = int(means["Active"].idxmax())
    per_session = (acquisition.groupby(["subject_id", "day_index"])
                   [f"gamma_state{high_state}"].mean().reset_index())
    if subject_count > 12:
        grid = sns.FacetGrid(per_session, col="subject_id", col_wrap=4, height=2.7,
                             sharey=True)
        grid.map_dataframe(
            sns.lineplot, x="day_index", y=f"gamma_state{high_state}",
            marker="o", color=state_color(high_state)
        ).set_axis_labels("Acquisition day", "High-state probability")
        plt.suptitle("Acquisition trajectories by animal", y=1.02)
        plt.savefig(out / "state_occupancy_by_session_order.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("Acquisition occupancy by animal (facet grid): "
              f"{out / 'state_occupancy_by_session_order.png'}")
    else:
        sns.lineplot(data=per_session, x="day_index", y=f"gamma_state{high_state}",
                     hue="subject_id", style="subject_id", marker="o", ax=ax)
        ax.set(xlabel="Acquisition day", ylabel=f"Posterior probability of state {high_state}",
               title="Acquisition trajectories by animal")
        save(fig, out / "state_occupancy_by_session_order.png",
             "Acquisition occupancy by animal")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=history, x="iteration", y="total_log_likelihood", marker="o",
                 color=state_color(0), ax=ax)
    ax.set(title="Baum-Welch log-likelihood convergence", ylabel="Total log-likelihood")
    save(fig, out / "loglik_convergence.png", "Log-likelihood convergence")

    plot_sex_boxplots(merged, out / "state_by_sex.png")
    plot_weight_group_boxplots(merged, out / "state_by_weight_group.png")
    plot_lavage_boxplots(merged, out / "state_by_lavage_phase.png")
    plot_example_continuous_trace(merged, out / "example_rat_60bin_continuous.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=restarts, x="restart_index", y="final_log_likelihood",
                hue="is_winner", dodge=False, palette=COLORS["winner"],
                ax=ax)
    ax.set(title="Multi-restart final likelihood comparison",
           xlabel="Restart", ylabel="Final log-likelihood")
    ax.get_legend().set_title("Winner")
    save(fig, out / "restart_comparison.png", "Restart likelihood comparison")

    plot_all_subject_continuous_traces(acquisition, out)

    print("\nActive-lever summary by decoded state:")
    print(merged.groupby("decoded_state").obs_active.agg(["count", "mean", "median"]).to_string())
    print(f"\nMerged rows: {len(merged)}; source observation rows: {len(observations)}")
    print(f"Decoded states: {sorted(merged.decoded_state.dropna().unique().tolist())}")
    print(f"Acquisition animals in figure 6: {subject_count}; high state: {high_state}")


if __name__ == "__main__":
    main()
