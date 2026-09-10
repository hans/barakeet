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
from src.stimuli import WORD_PHASE_DF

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

# %% [markdown]
# ## Prepare early--late acoustic df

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

# %%
sns.regplot(data=late_acoustic_early_comp_df,
            x="mean_diff_raw_med",
            y="early_mean_diff_raw_med")

# %% [markdown]
# ## Prepare perceptual windows

# %%
lpp_tuning_df = _tc.prepare_lpp_tuning_df(lpp, early_acoustic_windows,
                                          b4_per_window, a_per_window_by_word_end)

# %%
sns.regplot(data=lpp_tuning_df,
            x="sum_ambig_effect",
            y="early_acoustic_mean_diff_raw_med")


# %% [markdown]
# ## Helpers

# %%
def partial_corr(x, y, z):
    """
    Compute the partial correlation between x and y, controlling for z.
    """
    x_resid = sm.OLS(x, sm.add_constant(z)).fit().resid
    y_resid = sm.OLS(y, sm.add_constant(z)).fit().resid
    return stats.pearsonr(x_resid, y_resid)


def partial_corr_with_dummies(x, y, z, dummy_variable):
    """
    Compute partial correlation between x and y, controlling for continuous values z
    and dummy-coded categorical variables.
    """
    assert len(x) == len(y) == len(z) == len(dummy_variable), "All inputs must have the same length."
    dummies = pd.get_dummies(dummy_variable.astype("category"), drop_first=True, dtype=float)
    Z = np.column_stack([sm.add_constant(z), dummies.to_numpy()])
    x_resid = sm.OLS(x, Z).fit().resid
    y_resid = sm.OLS(y, Z).fit().resid
    return stats.pearsonr(x_resid, y_resid)


def _resid(y, Z):
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ beta


def _resid_with_dummies(y, z, dummy_variable):
    dummies = pd.get_dummies(dummy_variable.astype("category"), drop_first=True, dtype=float)
    Z = np.column_stack([sm.add_constant(z), dummies.to_numpy()])
    return _resid(y, Z)


def _unit(x):
    x = x - x.mean()
    n = np.linalg.norm(x)
    return x / n if n > 0 else None


def _partial_r(early, late, Z):
    ex, lt = _unit(_resid(early, Z)), _unit(_resid(late, Z))
    if ex is None or lt is None:
        return np.nan
    return float(np.clip(ex @ lt, -1.0, 1.0))


def _partial_p(r, n, k):
    df = n - k - 2
    t = r * np.sqrt(df / (1 - r**2))
    return 2 * stats.t.sf(np.abs(t), df)


def _design(xs, cols, steps):
    """Design matrix: constant + continuous controls + optional step dummies.

    Step enters as dummies rather than a linear term because neither response
    is expected to be linear in continuum step; a linear term underfits and
    leaves residual stimulus-driven covariance behind.
    """
    parts = [np.ones((len(xs), 1))]
    if cols:
        parts.append(xs[cols].to_numpy(float))
    if steps:
        D = pd.get_dummies(xs["resampled"].astype("category"),
                           drop_first=True, dtype=float)
        parts.append(D.to_numpy())
    return np.column_stack(parts)


# %% [markdown]
# ## Prepare dataset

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

# %%
print("Sanity check: partial correlation between early HGA and resampled step, controlling for baseline HGA")
early_sanity_check = early_late_reg_df.groupby(["subject", "electrode_idx", "word_end", "late_category"]).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        partial_corr(xs["hga_early"], xs["resampled"], xs[["hga_baseline", "epoch_idx"]]))))
)
early_sanity_check.head()

# %%
early_late_correlations = early_late_reg_df.groupby(["subject", "electrode_idx", "word_end",
                                                     "late_category", "early_acoustic_effect", "late_effect"]).apply(
    lambda xs: pd.Series(dict(zip(
        ["rval", "pval"],
        partial_corr_with_dummies(xs["hga_early"], xs["hga_late"], xs[["hga_baseline"]], xs["resampled"])
    )))
).reset_index().sort_values("pval")
early_late_correlations["rval_abs"] = early_late_correlations["rval"].abs()
early_late_correlations["significant_uncorrected"] = early_late_correlations["pval"] < 0.05

# merge in sanity / SNR check
early_late_correlations = pd.merge(
    early_late_correlations,
    early_sanity_check,
    on=["subject", "electrode_idx", "word_end", "late_category"],
    how="left",
    suffixes=("", "_early_sanity")
)

# %%
early_late_correlations

# %%
sns.catplot(data=early_late_correlations, x="late_category", y="rval_abs", kind="box")

# %%
plot_example_n = 4
f, axs = plt.subplots(1, plot_example_n, figsize=(plot_example_n * 4, 3))

for ax, (_, row) in zip(axs, early_late_correlations.iterrows()):
    early_late_df_i = early_late_reg_df[
        (early_late_reg_df["subject"] == row["subject"]) &
        (early_late_reg_df["electrode_idx"] == row["electrode_idx"]) &
        (early_late_reg_df["word_end"] == row["word_end"]) &
        (early_late_reg_df["late_category"] == row["late_category"])
    ]

    early_resid = _resid_with_dummies(
        early_late_df_i["hga_early"],
        early_late_df_i[["hga_baseline"]],
        early_late_df_i["resampled"]
    )
    late_resid = _resid_with_dummies(
        early_late_df_i["hga_late"],
        early_late_df_i[["hga_baseline"]],
        early_late_df_i["resampled"]
    )

    sns.regplot(x=early_resid, y=late_resid, ax=ax)
    ax.set_xlabel("early | controls")
    ax.set_ylabel("late | controls")
    ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end}")

# %%
ax = sns.scatterplot(data=early_late_correlations.query("significant_uncorrected"),
                     x="rval", y="late_effect")
ax.axhline(0, color='gray', linestyle='--')
ax.axvline(0, color='gray', linestyle='--')
