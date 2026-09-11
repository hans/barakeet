# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: barakeet (3.12.13)
#     language: python
#     name: python3
# ---

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import mne
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import statsmodels.api as sm
from matplotlib import pyplot as plt
from scipy import stats
from statsmodels.formula import api as smf
from tqdm.auto import tqdm, trange

from src.data import add_metadata_features
from src.stimuli import WORD_END_TO_PHONEME_PAIR
from src.viz_paper import resampled_cmap

sys.path.append(str(Path.cwd() / "notebooks" / "causal46_joined"))
import _trial_level_correlation as _tc

# %%
speech_responsive_path = "outputs/causal6/find_speech_responsive"
lpp_path = "outputs/causal46_joined/late_perceptual_projection/results.csv"

# bootstrap results
b4_per_window_path = "outputs/causal46_joined/t_tests/b4_per_window.parquet"
a_per_window_by_word_end_path = "outputs/causal46_joined/acoustic_bootstrap/a_per_window_by_word_end_all.parquet"

early_acoustic_decoding_summary_path = "outputs/causal46_joined/acoustic_early/acoustic_early_summary.csv"
early_acoustic_decoding_results_path = "outputs/causal46_joined/acoustic_early/acoustic_early_results.csv"
late_acoustic_decoding_summary_path = "outputs/causal46_joined/acoustic_late/acoustic_late_summary.csv"
late_acoustic_decoding_results_path = "outputs/causal46_joined/acoustic_late/acoustic_late_results.csv"

epoch_sfreq = 100
epoch_tmin = -0.4

# %%
behavior_cmap = sns.color_palette("Set2", n_colors=2)
behavior_listed_cmap = mcolors.ListedColormap(behavior_cmap)
behavior_norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5], behavior_listed_cmap.N)

resampled_listed_cmap = mcolors.ListedColormap(list(resampled_cmap.values()))
resampled_norm = mcolors.BoundaryNorm([step - 0.5 for step in range(1, 7)] + [6.5],
                                      resampled_listed_cmap.N)

# %% [markdown]
# ## Load

# %%
epochs_dict = {}
for p in Path("outputs/epochs_preprocessed").glob("*.fif"):
    ep = mne.read_epochs(p, verbose=False)
    ep.metadata = add_metadata_features(ep.metadata)
    epochs_dict[p.stem.rstrip("_epo")] = ep

# %%
speech_responsive_df = pd.concat([
    pd.read_csv(p) for p in Path(speech_responsive_path).glob("*.csv")
])

# %%
lpp = pd.read_csv(lpp_path)

# %%
a_per_window_by_word_end = pl.read_parquet(a_per_window_by_word_end_path)
b4_per_window = pl.read_parquet(b4_per_window_path)

# %%
early_sig_df, early_acoustic_windows = _tc.prepare_early_acoustic_windows(
    early_acoustic_decoding_summary=pd.read_csv(early_acoustic_decoding_summary_path),
    early_acoustic_decoding_results=pd.read_csv(early_acoustic_decoding_results_path),
    a_per_window_by_word_end=a_per_window_by_word_end,
)

# %%
late_sig_df, late_acoustic_windows = _tc.prepare_late_acoustic_windows(
    late_acoustic_decoding_summary=pd.read_csv(late_acoustic_decoding_summary_path),
    late_acoustic_decoding_results=pd.read_csv(late_acoustic_decoding_results_path),
    a_per_window_by_word_end=a_per_window_by_word_end,
)

# %%
late_acoustic_early_comp_df = pd.merge(
    late_acoustic_windows,
    (
        early_acoustic_windows
        .rename(columns={"mean_diff_raw_med": "early_mean_diff_raw_med",
                         "smin": "early_smin",
                         "smax": "early_smax"})
        .reset_index()
    ),
    suffixes=("_late", "_early"),
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    how="left", validate="1:1", indicator=True
)

sns.regplot(data=late_acoustic_early_comp_df,
            x="mean_diff_raw_med",
            y="early_mean_diff_raw_med")

# %%
lpp_tuning_df = _tc.prepare_lpp_tuning_df(lpp, early_acoustic_windows,
                                          b4_per_window, a_per_window_by_word_end)

sns.regplot(data=lpp_tuning_df,
            x="sum_ambig_effect",
            y="early_acoustic_mean_diff_raw_med")

# %% [markdown]
# ### Prepare dataset

# %%
baseline_smin, baseline_smax = 0, 40

# %%
# collect responses that enter into correlation analysis
# there may be duplicates here -- e.g. for an electrode showing both
# a late perceptual and late acoustic response, there will be two entries
# and it will be analyzed separately using its late acoustic window
# and late perceptual window. this is fine for the analyses that group
# by acoustic/perceptual response below; just need to de-dupe for any
# subsequent per-electrode analyses
early_late_sites = pd.concat([
    # late perceptual responses
    (
        pd.merge(
            (
                lpp_tuning_df
                .query("projection_significant_uncorrected")
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                  "smin", "smax",
                  "sum_ambig_effect", "early_acoustic_mean_diff_raw_med"]]
                .rename(columns={"smin": "smin_late", "smax": "smax_late",
                                 "sum_ambig_effect": "late_effect",
                                 "early_acoustic_mean_diff_raw_med": "early_acoustic_effect"})
            ),
            (
                early_acoustic_windows
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                "significant_target", "smin_bootstrap", "smax_bootstrap"]]
                .rename(columns={"significant_target": "early_significant",
                                 "smin_bootstrap": "smin_early", "smax_bootstrap": "smax_early"})
            ),
            on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            how="left",
        )
        .assign(late_category="perceptual")
    ),
    # late acoustic responses
    (
        pd.merge(
            (
                late_acoustic_windows
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                  "smin_bootstrap", "smax_bootstrap", "mean_diff_raw_med"]]
                .rename(columns={"smin_bootstrap": "smin_late",
                                 "smax_bootstrap": "smax_late",
                                 "mean_diff_raw_med": "late_effect"})
            ),
            (
                early_acoustic_windows
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                                "significant_target", "mean_diff_raw_med", "smin_bootstrap", "smax_bootstrap"]]
                                .rename(columns={"significant_target": "early_significant",
                                                "mean_diff_raw_med": "early_acoustic_effect",
                                                "smin_bootstrap": "smin_early", "smax_bootstrap": "smax_early"})
            ),
            on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            how="left",
        )
        .assign(late_category="acoustic")
    )
])

# Generate some fake late windows, which are at acoustically selective
# sites that don't have a late perceptual or acoustic response for this word end
early_late_alt_sites = pd.merge(
    (
        early_acoustic_windows.query("significant_target")
        [["subject", "electrode_idx", "phoneme_pair", "word_end",
          "significant_target", "mean_diff_raw_med", "smin_bootstrap", "smax_bootstrap"]]
          .rename(columns={"significant_target": "early_significant",
                           "mean_diff_raw_med": "early_acoustic_effect",
                           "smin_bootstrap": "smin_early", "smax_bootstrap": "smax_early"})
    ),
    (
        late_sig_df.query("not significant_target and real_test_roc_auc < 0.6")
        [["subject", "electrode_idx", "phoneme_pair", "word_end",
          "real_test_roc_auc", "p_value_target"]]
        .rename(columns={"real_test_roc_auc": "late_decoding_roc_auc",
                         "p_value_target": "late_decoding_p_value"})
    ),
    how='inner',
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
)
# rule out late perceptual sites too
early_late_alt_sites = pd.merge(
    early_late_alt_sites,
    lpp.query("not projection_significant_uncorrected"),
    how="inner",
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"]
)

# Now confabulate a late smin/smax. Just sample from the observed smin/smax set
early_late_alt_sites[["smin_late", "smax_late"]] = (
    early_late_sites[["smin_late", "smax_late"]]
    .sample(n=len(early_late_alt_sites), replace=True, random_state=42).values
)
early_late_alt_sites["late_category"] = "fake"

# Draw in the relevant late effect
early_late_alt_sites = pd.merge(
    early_late_alt_sites,
    (
        pd.merge(
            early_late_alt_sites,
            (
                b4_per_window.to_pandas()
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                "smin", "smax", "mean_diff_raw_med"]]
                .rename(columns={"smin": "smin_b4", "smax": "smax_b4"})
            ),
            on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            how="left",
        )
        .query("smin_b4 >= smin_late and smax_b4 <= smax_late")
        .groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])
        .mean_diff_raw_med.mean()
        .rename("late_effect")
    ),
    how="inner",
    left_on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    right_index=True
)

# Also draw in late acoustic effect
early_late_alt_sites = pd.merge(
    early_late_alt_sites,
    (
        pd.merge(
            early_late_alt_sites,
            (
                a_per_window_by_word_end.to_pandas()
                [["subject", "electrode_idx", "phoneme_pair", "word_end",
                  "smin", "smax", "mean_diff_raw_med"]]
                .rename(columns={"smin": "smin_b4", "smax": "smax_b4"})
            ),
            on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            how="left",
        )
        .query("smin_b4 >= smin_late and smax_b4 <= smax_late")
        .groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])
        .mean_diff_raw_med.mean()
        .rename("late_acoustic_effect")
    ),
    how="inner",
    left_on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    right_index=True
)

# # Size-match with the existing early_late_sites groups
# early_late_alt_sites = (
#     early_late_alt_sites.sample(n=min(
#         len(early_late_alt_sites),
#         early_late_sites.groupby("late_category").size().max()
#     ),
#     random_state=42)
# )

non_speech_responsive_sites = speech_responsive_df.query("not speech_responsive")
# Now confabulate an early smin/smax. Just sample from the observed smin/smax set
non_speech_responsive_sites[["smin_early", "smax_early"]] = (
    early_late_sites[["smin_early", "smax_early"]]
    .sample(n=len(non_speech_responsive_sites), replace=True, random_state=42).values
)
# Now confabulate a late smin/smax. Just sample from the observed smin/smax set
non_speech_responsive_sites[["smin_late", "smax_late"]] = (
    early_late_sites[["smin_late", "smax_late"]]
    .sample(n=len(non_speech_responsive_sites), replace=True, random_state=42).values
)
# dummy values
non_speech_responsive_sites["word_end"] = early_late_sites["word_end"].sample(
    n=len(non_speech_responsive_sites), replace=True, random_state=42
).values
non_speech_responsive_sites["phoneme_pair"] = non_speech_responsive_sites.word_end.map(WORD_END_TO_PHONEME_PAIR)
non_speech_responsive_sites["late_category"] = "non_speech_responsive"
non_speech_responsive_sites["early_acoustic_effect"] = 0.
non_speech_responsive_sites["late_effect"] = 0.
# small sample
non_speech_responsive_sites = non_speech_responsive_sites.sample(
    n=min(len(non_speech_responsive_sites), 25),
    random_state=42
)

early_late_sites = pd.concat([
    early_late_sites,
    early_late_alt_sites,
    non_speech_responsive_sites
], ignore_index=True)

# %%
sns.catplot(data=early_late_sites, x="late_category", y="late_effect")

# %%
early_late_trial_rows = []

for loop_idx, (_, row) in enumerate(tqdm(early_late_sites.iterrows(), total=early_late_sites.shape[0], desc="Extracting early+late HGA")):
    ep_i = epochs_dict[row.subject]
    md_i = ep_i.metadata
    we_mask = (md_i.word_end == row.word_end).values
    if not we_mask.any():
        continue
    md_we = md_i[we_mask]

    data_i = ep_i.get_data(picks=row.electrode_idx).squeeze()

    baseline_i = data_i[:, baseline_smin:baseline_smax + 1].mean(axis=1)

    early_smin_i, early_smax_i = int(row.smin_early), int(row.smax_early)
    hga_early_i = data_i[:, early_smin_i:early_smax_i + 1].mean(axis=1)

    late_smin_i, late_smax_i = int(row.smin_late), int(row.smax_late)
    hga_late_i = data_i[:, late_smin_i:late_smax_i + 1].mean(axis=1)

    early_late_trial_rows.append(pd.DataFrame({
        **{k: row[k] for k in [
            "subject", "electrode_idx", "phoneme_pair", "word_end",
            "late_category", "late_effect", "early_acoustic_effect"
        ]},

        "epoch_idx": md_we.index,
        "resampled": md_we.resampled,
        "behavior_dummy_forced": md_we.behavior_dummy_forced,

        "smin_early": early_smin_i,
        "smax_early": early_smax_i,
        "smin_late": late_smin_i,
        "smax_late": late_smax_i,

        "hga_baseline": baseline_i[we_mask],
        "hga_early": hga_early_i[we_mask],
        "hga_late": hga_late_i[we_mask]
    }))

early_late_trial_df = pd.concat(early_late_trial_rows, ignore_index=True)

# %%
early_late_reg_df = early_late_trial_df.copy()

early_late_reg_df["site"] = (
    early_late_reg_df["subject"].astype(str) + "_" + early_late_reg_df["electrode_idx"].astype(str) + "_"
    + early_late_reg_df["phoneme_pair"] + "_" + early_late_reg_df["word_end"]
)
early_late_reg_df["subject_electrode_we"] = (
    early_late_reg_df["subject"].astype(str) + ":" + early_late_reg_df["electrode_idx"].astype(str) + ":" + early_late_reg_df["word_end"]
)
early_late_reg_df["subject_epoch"] = (
    early_late_reg_df["subject"].astype(str) + ":" + early_late_reg_df["electrode_idx"].astype(str) + ":" + early_late_reg_df["epoch_idx"].astype(str)
)

# drop outlier late HGA values
early_late_reg_df["hga_late_z"] = early_late_reg_df.groupby(["site", "late_category"]).hga_late.transform(lambda x: (x - x.mean()) / x.std()).sort_values()
early_late_reg_df["hga_late_drop"] = early_late_reg_df["hga_late_z"].abs() >= 3
print("Dropping sites with outlier late HGA:")
print(early_late_reg_df.groupby(["site"])["hga_late_drop"].sum().sort_values(ascending=False))
early_late_reg_df = early_late_reg_df[~early_late_reg_df.hga_late_drop].drop(columns=["hga_late_drop"])

# %%
print("Sanity check: partial correlation between early HGA and resampled step, controlling for baseline HGA")
early_sanity_check = early_late_reg_df.groupby(["subject", "electrode_idx", "word_end", "late_category"]).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        # _tc.partial_corr(xs["hga_early"], xs["resampled"], xs[["hga_baseline", "epoch_idx"]]))))
        stats.pearsonr(xs["hga_early"], xs["resampled"])
    )))
).sort_values("pval")
early_sanity_check

# %%
g = sns.displot(data=early_sanity_check.assign(logp=np.log10(early_sanity_check["pval"])), x="logp",
                bins=10, height=3, aspect=2)
g.ax.axvline(np.log10(0.05), color='red', linestyle='--')
g.set_axis_labels("log10(p-value of early HGA ~ acoustic step)", "Count")

# %%
late_sanity_check = early_late_reg_df.groupby(["subject", "electrode_idx", "word_end", "late_category"]).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        # _tc.partial_corr(xs["hga_early"], xs["resampled"], xs[["hga_baseline", "epoch_idx"]]))))
        stats.pearsonr(xs["hga_late"], xs["resampled"])
    )))
).sort_values("pval")
late_sanity_check["logp"] = np.log10(late_sanity_check["pval"])
late_sanity_check.head()

# %%
g = sns.displot(data=late_sanity_check.assign(logp=np.log10(late_sanity_check["pval"])),
                x="logp", hue="late_category",
                kind="kde", fill=True, clip=(None, 0), common_norm=True,
                height=2.5, aspect=2)
g.ax.axvline(np.log10(0.05), color='red', linestyle='--')
g.set_axis_labels("log10(p-value) of corr(late HGA, acoustic step)", "Density")

# %% [markdown]
# ## Basic correlation analysis

# %%
early_late_correlations = early_late_reg_df.groupby(["subject", "electrode_idx", "word_end",
                                                     "late_category", "early_acoustic_effect", "late_effect"]).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        stats.pearsonr(xs["hga_early"], xs["hga_late"])
    )))
).reset_index().sort_values("pval")
early_late_correlations["rval_abs"] = early_late_correlations["rval"].abs()
early_late_correlations["significant_uncorrected"] = early_late_correlations["pval"] < 0.05

# merge in early window sanity / SNR check
early_late_correlations = pd.merge(
    early_late_correlations,
    early_sanity_check,
    on=["subject", "electrode_idx", "word_end", "late_category"],
    how="left",
    suffixes=("", "_early_sanity")
)

early_late_correlations = pd.merge(
    early_late_correlations,
    late_sanity_check,
    on=["subject", "electrode_idx", "word_end", "late_category"],
    how="left",
    suffixes=("", "_late_sanity")
)

# %%
early_late_correlations.groupby("late_category").significant_uncorrected.value_counts().unstack()


# %%
def plot_correlation_examples(early_late_correlations, hue="resampled",
                              plot_example_n=None):
    if hue not in ["resampled", "behavior_dummy_forced"]:
        raise ValueError()

    plot_example_n = plot_example_n or len(early_late_correlations)
    n_cols = 4
    n_rows = (plot_example_n + n_cols - 1) // n_cols
    f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))

    for ax, (_, row) in tqdm(zip(axs.flat, early_late_correlations.iterrows()), total=plot_example_n):
        early_late_df_i = early_late_reg_df[
            (early_late_reg_df["subject"] == row["subject"]) &
            (early_late_reg_df["electrode_idx"] == row["electrode_idx"]) &
            (early_late_reg_df["word_end"] == row["word_end"]) &
            (early_late_reg_df["late_category"] == row["late_category"])
        ]

        if hue == "resampled":
            palette = resampled_cmap
        elif hue == "behavior_dummy_forced":
            palette = behavior_cmap

        sns.scatterplot(
            data=early_late_df_i,
            x="hga_early", y="hga_late",
            hue=hue, palette=palette,
            legend=False, ax=ax
        )
        ax.set_xlabel("early HGA")
        ax.set_ylabel("late HGA")
        ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end}")

        ax.text(
            0.05, 0.95,
            (
                f"r={row.rval:.2f}\np={row.pval:.2e}\n"
                # f"ac r={row.rval_early_sanity:.2f}\nac p={row.pval_early_sanity:.2e}"
            ),
            transform=ax.transAxes,
            ha="left", va="top"
        )

    f.subplots_adjust(hspace=0.4, wspace=0.3)
    cbar_ax = f.add_axes([0.92, 0.15, 0.02, 0.7])

    if hue == "resampled":
        sm = plt.cm.ScalarMappable(cmap=resampled_listed_cmap, norm=resampled_norm)
        f.colorbar(sm, ticks=range(1, 7), cax=cbar_ax)
    elif hue == "behavior_dummy_forced":
        sm = plt.cm.ScalarMappable(cmap=behavior_listed_cmap, norm=behavior_norm)
        f.colorbar(sm, ticks=[0, 1], cax=cbar_ax)

    return f


# %%
for late_category, cat_rows in early_late_correlations.groupby("late_category"):
    f = plot_correlation_examples(cat_rows, hue="resampled")
    f.suptitle(f"late ~ early, from {late_category} windows, colored by acoustic step", y=0.94, fontsize=16)

# %%
for late_category, cat_rows in early_late_correlations.groupby("late_category"):
    f = plot_correlation_examples(cat_rows, hue="behavior_dummy_forced")
    f.suptitle(f"late ~ early, from {late_category} windows, colored by behavior", y=0.94, fontsize=16)

# %%
palette = dict(zip(early_late_correlations["late_category"].unique(),
                   sns.color_palette("tab10", n_colors=early_late_correlations["late_category"].nunique())))
ax = sns.scatterplot(data=early_late_correlations,#.query("significant_uncorrected"),
                     x="rval_late_sanity",
                     y="rval",
                     hue="late_category",
                     palette=palette,
                     alpha=0.3)

handles, labels = ax.get_legend_handles_labels()
# create handles with full opacity
for handle in handles:
    handle.set_alpha(1)
ax.legend(handles, labels)

ax.set_xlabel("corr(early HGA, acoustic step)")
ax.set_ylabel("corr(late HGA, early HGA)")
for _, row in early_late_correlations.query("significant_uncorrected").iterrows():
    ax.scatter(row["rval_late_sanity"], row["rval"],
               facecolor=palette[row.late_category])
ax.axvline(0, color='gray', linestyle='--')
ax.axhline(0, color='gray', linestyle='--')
ax.axline((0, 0), slope=1, color='gray', linestyle='--')

# %%
palette = dict(zip(early_late_correlations["late_category"].unique(),
                   sns.color_palette("tab10", n_colors=early_late_correlations["late_category"].nunique())))
plot_df = early_late_correlations.assign(logp_late_sanity=-np.log10(early_late_correlations["pval_late_sanity"]),
                                         logp=-np.log10(early_late_correlations["pval"])
)
ax = sns.scatterplot(data=plot_df,
                     x="logp_late_sanity",
                     y="logp",
                     hue="late_category",
                     palette=palette,
                     alpha=0.3)

handles, labels = ax.get_legend_handles_labels()
# create handles with full opacity
for handle in handles:
    handle.set_alpha(1)
ax.legend(handles, labels)

ax.set_xlabel("log p-value of corr(early HGA, acoustic step)")
ax.set_ylabel("log p-value of\ncorr(late HGA, early HGA)",
              rotation=0, labelpad=70)
for _, row in plot_df.query("significant_uncorrected").iterrows():
    ax.scatter(row["logp_late_sanity"], row["logp"],
               facecolor=palette[row.late_category])
ax.axvline(0, color='gray', linestyle='--')
ax.axhline(0, color='gray', linestyle='--')
ax.axline((0, 0), slope=1, color='gray', linestyle='--')

# %%
early_late_correlations.pivot_table(
    index=["subject", "electrode_idx", "word_end"],
    values=["rval", "pval"],
    columns="late_category"
)

# %% [markdown]
# ## Partial correlation analysis

# %%
early_late_partial_correlations = early_late_reg_df.groupby(
    ["subject", "electrode_idx", "word_end",
     "late_category"]
).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        _tc.partial_corr_with_dummies(xs["hga_early"], xs["hga_late"], None, xs["resampled"])
    )))
).reset_index().sort_values("pval")
early_late_partial_correlations["rval_abs"] = early_late_partial_correlations["rval"].abs()
early_late_partial_correlations["significant_uncorrected"] = early_late_partial_correlations["pval"] < 0.05

# merge in basic correlation
early_late_partial_correlations = pd.merge(
    early_late_partial_correlations,
    early_late_correlations,
    on=["subject", "electrode_idx", "word_end", "late_category"],
    how="left",
    suffixes=("", "_basic")
)

# %%
early_late_partial_correlations.groupby("late_category").significant_uncorrected.value_counts().unstack()

# %%
early_late_partial_correlations


# %%
def plot_partial_correlation_examples(early_late_partial_correlations):
    plot_example_n = len(early_late_partial_correlations)
    n_cols = 4
    n_rows = (plot_example_n + n_cols - 1) // n_cols
    f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
    axs = axs.flatten()

    for ax, (_, row) in tqdm(zip(axs, early_late_partial_correlations.iterrows()), total=plot_example_n):
        early_late_df_i = early_late_reg_df[
            (early_late_reg_df["subject"] == row["subject"]) &
            (early_late_reg_df["electrode_idx"] == row["electrode_idx"]) &
            (early_late_reg_df["word_end"] == row["word_end"]) &
            (early_late_reg_df["late_category"] == row["late_category"])
        ]

        early_resid = _tc._resid_with_dummies(
            early_late_df_i["hga_early"],
            None,
            early_late_df_i["resampled"]
        )
        late_resid = _tc._resid_with_dummies(
            early_late_df_i["hga_late"],
            None,
            early_late_df_i["resampled"]
        )

        sns.regplot(x=early_resid, y=late_resid, ax=ax)
        ax.set_xlabel("early | controls")
        ax.set_ylabel("late | controls")
        ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end}")

        ax.text(
            0.05, 0.95,
            (
                f"r={row.rval:.2f}\np={row.pval:.2e}"
            ),
            transform=ax.transAxes,
            verticalalignment='top'
        )

    f.subplots_adjust(hspace=0.4, wspace=0.3)
    return f


# %%
for late_category, cat_rows in early_late_partial_correlations.groupby("late_category"):
    f = plot_partial_correlation_examples(cat_rows)
    f.suptitle(f"late ~ early | acoustic step, from {late_category} windows", y=0.94, fontsize=16)

# %%
ax = sns.scatterplot(data=early_late_partial_correlations.query("significant_uncorrected"), x="rval", y="rval_basic",
                     hue="late_category")
ax.set_xlabel("Partial correlation\n(late ~ early HGA | acoustic step)")
ax.set_ylabel("Basic correlation\n(late ~ early HGA)", rotation=0, labelpad=40)
ax.axhline(0, color='k', linestyle='--', alpha=0.5)
ax.axvline(0, color='k', linestyle='--', alpha=0.5)
ax.axline((0, 0), slope=1, color='k', linestyle='--', alpha=0.5)

# %%
ax = sns.scatterplot(data=early_late_partial_correlations.query("significant_uncorrected"),
                     x="rval", y="rval_late_sanity", hue="late_category")
ax.axhline(0, color='gray', linestyle='--')
ax.axvline(0, color='gray', linestyle='--')

# %%
ax = sns.scatterplot(data=early_late_partial_correlations.query("significant_uncorrected"),
                     x="rval", y="late_effect", hue="late_category")
ax.axhline(0, color='gray', linestyle='--')
ax.axvline(0, color='gray', linestyle='--')

# %% [markdown]
# ## Show examples of the fake sites

# %%
from src._star_gallery import matched_n_star_plot_paper

# %%
for _, row in early_late_alt_sites.iterrows():
    print(row[["subject", "electrode_idx", "word_end",
               "late_effect", "late_acoustic_effect"]])
    f = matched_n_star_plot_paper(
        row.subject,
        row.electrode_idx,
        row.phoneme_pair,
        row.word_end,
        qualifying_steps=[2,3,4,5],
        resampled_cmap=resampled_cmap,
        epochs_dict=epochs_dict,
        plot_phonemes=True,
        textgrid_dir="textgrids",
        xlim=1.0,
    )
    tmin_late = row.smin_late / epoch_sfreq + epoch_tmin
    tmax_late = row.smax_late / epoch_sfreq + epoch_tmin
    for ax in f.axes:
        ax.axvspan(tmin_late, tmax_late, alpha=0.7)
    f.suptitle(f"{row.subject} {row.electrode_idx} {row.word_end}", y=1.04)
