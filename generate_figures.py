#!/usr/bin/env python3
"""Merge fitted NB-HMM outputs and generate publication-ready figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save(fig, path, description):
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{description}: {path}")


def plot_grouped_state_boxplots(data, hue, hue_order, palette, output_path, legend_title):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False,
                             gridspec_kw={"wspace": 0.04})
    for ax, channel, label in zip(axes, ["active", "infusions", "inactive"],
                                  ["Active lever", "Infusions", "Inactive lever"]):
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
        )
        ax.set(xlabel="decoded_state", ylabel=label, title=label)
        if ax is not axes[0]:
            ax.get_legend().remove()
        else:
            legend = ax.get_legend()
            if legend is not None:
                legend.set_title(legend_title)
    save(fig, output_path, output_path.stem.replace("_", " ").title())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observations")
    parser.add_argument("metadata")
    parser.add_argument("hmm_prefix")
    parser.add_argument("output_dir")
    parser.add_argument("--params", default=None)
    parser.add_argument("--diagnostics-prefix", default=None)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")

    observations = pd.read_csv(args.observations)
    metadata = pd.read_csv(args.metadata)
    viterbi = pd.read_csv(f"{args.hmm_prefix}_viterbi.csv")
    gamma = pd.read_csv(f"{args.hmm_prefix}_gamma.csv")
    params_prefix = args.diagnostics_prefix or args.hmm_prefix
    params = pd.read_csv(args.params or f"{params_prefix}_bw_final_params.csv")
    history = pd.read_csv(f"{params_prefix}_bw_loglik_history.csv")
    restarts = pd.read_csv(f"{params_prefix}_bw_restarts_summary.csv")

    gamma_wide = gamma.pivot(index=["sequence_id", "step_index"],
                              columns="state", values="gamma").reset_index()
    gamma_wide = gamma_wide.rename(columns={s: f"gamma_state{s}" for s in range(3)})
    merged = observations.merge(viterbi, on=["sequence_id", "step_index"], validate="one_to_one")
    merged = merged.rename(columns={"state": "decoded_state"})
    merged = merged.merge(gamma_wide, on=["sequence_id", "step_index"], validate="one_to_one")
    metadata_only = metadata.drop(columns=["exposure_fraction"], errors="ignore")
    merged = merged.merge(metadata_only, on=["sequence_id", "step_index"],
                          how="left", validate="one_to_one")
    merged.to_csv(out / "analysis_merged.csv", index=False)
    print(f"Merged analysis CSV: {out / 'analysis_merged.csv'}")

    nb = params[params.kind == "nb"].copy()
    nb["channel_name"] = nb.channel.map({0: "Infusions", 1: "Active", 2: "Inactive"})
    means = nb.pivot(index="index_a", columns="channel_name", values="value1")
    fig, ax = plt.subplots(figsize=(10, 6))
    means[["Infusions", "Active", "Inactive"]].plot.bar(ax=ax)
    ax.set(xlabel="Hidden state", ylabel="Fitted NB mean", title="Fitted state emission profiles")
    ax.legend(title="Channel")
    save(fig, out / "state_emission_profile.png", "State emission profile")

    trans = params[params.kind == "transition"].pivot(index="index_a", columns="index_b", values="value1")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(trans, annot=True, fmt=".3f", cmap="viridis", vmin=0, vmax=1, ax=ax)
    ax.set(xlabel="Next state", ylabel="Current state", title="Fitted transition matrix")
    save(fig, out / "transition_matrix_heatmap.png", "Transition matrix heatmap")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=False)
    for ax, channel, label in zip(axes, ["obs_active", "obs_infusions", "obs_inactive"],
                                  ["Active lever", "Infusions", "Inactive lever"]):
        sns.boxplot(data=merged, x="decoded_state", y=channel, ax=ax, color="#8ecae6")
        ax.set(xlabel="Decoded state", ylabel=label, title=f"{label} by state")
    save(fig, out / "active_lever_by_state.png",
         "Behavioral count distributions by decoded state")

    switching = merged.groupby("sequence_id").decoded_state.nunique()
    examples = switching[switching > 1].sort_values(ascending=False).head(3).index
    if len(examples):
        fig, axes = plt.subplots(len(examples), 1, figsize=(13, 3.5 * len(examples)),
                                 squeeze=False, sharex=False)
        for ax, sequence_id in zip(axes[:, 0], examples):
            session = merged[merged.sequence_id == sequence_id].sort_values("step_index")
            sns.scatterplot(data=session, x="step_index", y="obs_active",
                            hue="decoded_state", palette="deep", s=70, ax=ax, legend=True)
            ax.plot(session.step_index, session.obs_active, color="0.5", alpha=.5)
            ax.set_title(f"Sequence {sequence_id}: active pressing and decoded states")
            ax.set_ylabel("Active lever presses")
        axes[-1, 0].set_xlabel("Step index")
        save(fig, out / "example_session_timeseries.png",
             "Example switching-session time series")

    occupancy = merged[[f"gamma_state{s}" for s in range(3)]].mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    (100 * occupancy).plot.bar(ax=ax, color=["#264653", "#2a9d8f", "#e9c46a"])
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
        sns.FacetGrid(per_session, col="subject_id", col_wrap=4, height=2.7,
                      sharey=True).map_dataframe(
                          sns.lineplot, x="day_index", y=f"gamma_state{high_state}",
                          marker="o").set_axis_labels("Acquisition day", "High-state probability")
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
    sns.lineplot(data=history, x="iteration", y="total_log_likelihood", marker="o", ax=ax)
    ax.set(title="Baum-Welch log-likelihood convergence", ylabel="Total log-likelihood")
    save(fig, out / "loglik_convergence.png", "Log-likelihood convergence")

    sex_data = merged[merged["sex"].isin(["F", "M"])].copy()
    if not sex_data.empty:
        plot_grouped_state_boxplots(
            sex_data,
            hue="sex",
            hue_order=["F", "M"],
            palette={"F": "#e45756", "M": "#4c78a8"},
            output_path=out / "state_by_sex.png",
            legend_title="sex",
        )

    weight_data = merged.copy()
    positive_weight = weight_data["weight"] > 0
    if positive_weight.any():
        quantiles = weight_data.loc[positive_weight, "weight"].quantile([1 / 3, 2 / 3]).to_list()
        weight_data.loc[positive_weight, "weight_group"] = pd.cut(
            weight_data.loc[positive_weight, "weight"],
            bins=[-float("inf"), quantiles[0], quantiles[1], float("inf")],
            labels=["underweight", "normal", "overweight"],
            include_lowest=True,
        )
        weight_data = weight_data[weight_data["weight_group"].notna()].copy()
        if not weight_data.empty:
            plot_grouped_state_boxplots(
                weight_data,
                hue="weight_group",
                hue_order=["underweight", "normal", "overweight"],
                palette={"underweight": "#4c78a8", "normal": "#f58518", "overweight": "#54a24b"},
                output_path=out / "state_by_weight_group.png",
                legend_title="weight_group",
            )

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=restarts, x="restart_index", y="final_log_likelihood",
                hue="is_winner", dodge=False, palette={True: "#d62728", False: "#7f7f7f"},
                ax=ax)
    ax.set(title="Multi-restart final likelihood comparison",
           xlabel="Restart", ylabel="Final log-likelihood")
    ax.get_legend().set_title("Winner")
    save(fig, out / "restart_comparison.png", "Restart likelihood comparison")

    print("\nActive-lever summary by decoded state:")
    print(merged.groupby("decoded_state").obs_active.agg(["count", "mean", "median"]).to_string())
    print(f"\nMerged rows: {len(merged)}; source observation rows: {len(observations)}")
    print(f"Decoded states: {sorted(merged.decoded_state.dropna().unique().tolist())}")
    print(f"Acquisition animals in figure 6: {subject_count}; high state: {high_state}")


if __name__ == "__main__":
    main()
