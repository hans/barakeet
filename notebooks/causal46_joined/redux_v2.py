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
import itertools
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import mne
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import statsmodels.api as sm
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import blended_transform_factory
from matplotlib_venn import venn2, venn3
from scipy import stats
from statsmodels.formula import api as smf
from tqdm.auto import tqdm, trange

from src._star_gallery import matched_n_star_plot_paper
from src.data import add_metadata_features
from src.stimuli import (
    OFFSET_DICT,
    PHONEME_PAIR_TO_WORD_ENDS,
    WORD_END_TO_PHONEME_PAIR,
    WORD_PHASE_DF,
)
from src.viz_paper import (
    EPP_COLOR,
    LPP_COLOR,
    Factor,
    F_PHASE,
    plot_behav_barplot,
    resampled_cmap,
)

sys.path.append(str(Path.cwd() / "notebooks" / "causal46_joined"))
import _redux as _r

# %%
speech_responsive_path = "outputs/causal6/find_speech_responsive"

trial_balance_index_path = "outputs/causal46_joined/trial_balance_index.csv"

outdir = "outputs/causal46_joined/redux"

# sliding window parameters
window_size = 10
window_stride = 2
window_smin = 0
# window_smax is set per word completion

epoch_sfreq = 100
epoch_tmin = -0.4

alpha = 0.01
# significance level for joint tests
alpha_joint = 0.025

roi_filter = ["superiortemporal", "middletemporal", "postcentral",
              "precentral", "parstriangularis", "parsopercularis",
              "inferiorfrontal", "supramarginal"]
plot_roi_filter = ["superiortemporal", "middletemporal", "postcentral",
              "precentral", "parstriangularis", "parsopercularis",
              "inferiorfrontal", "supramarginal"]

# %%
Path(outdir).mkdir(parents=True, exist_ok=True)
tqdm.pandas()

# %%
FIG_DIR = Path(outdir) / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# %%
matplotlib.rcParams.update(
    {
        "figure.dpi": 300,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.25,
        "ytick.minor.width": 0.25,
        "lines.linewidth": 1.0,
        "font.family": "Helvetica",
        "font.sans-serif": ["Helvetica", "Arial"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,

        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica",
        "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold",

        "svg.fonttype": "none",
    }
)

LABEL_FONT_SIZE = plt.rcParams["axes.labelsize"]

STAR_FIGSIZE = (3.5, 4.5)
STAR_NARROW_FIGSIZE = (2.5, 4.5)
STAR_2COL_FIGSIZE = (5, 4.5)
STAR_1ROW_2COL_FIGSIZE = (5, 2)
STAR_1ROW_1COL_FIGSIZE = (3, 2)

STAR_KWARGS = dict(
    figsize=STAR_FIGSIZE,
)

STAR_2COL_KWARGS = dict(
    figsize=STAR_2COL_FIGSIZE,
)

PDF_SAVEFIG_KWARGS = dict(
    bbox_inches="tight",
    dpi=300,
    transparent=True,
)

SUBPLOTS_KWARGS = dict(
    layout="constrained",
)
PDF_SAVEFIG_KWARGS_NEW = dict(
    dpi=300,
    transparent=True,
)


# Global configuration
# on perceptual plots, where relevant, show the report distribution for the given acoustic step.
# this helps readers understand the sample size / and report variability
# behind the data supporting the plot, but also adds a lot of visual complexity
SHOW_REPORT_DISTRIBUTION = False

# %%
F_TYPE = Factor.from_tuples(
    ("acoustic", "#004D80", "Acoustic"),
    ("perceptual", "#F27200", "Perceptual")
)

# %% [markdown]
# ## Load

# %%
speech_responsive_df = pd.concat([
    pd.read_csv(p) for p in Path(speech_responsive_path).glob("*.csv")
])

# %%
epochs_dict = {}
for p in Path("outputs/epochs_preprocessed").glob("*.fif"):
    ep = mne.read_epochs(p, verbose=False)
    ep.metadata = add_metadata_features(ep.metadata)
    epochs_dict[p.stem.removesuffix("_epo")] = ep

# %%
all_md = pd.concat([
    ep.metadata.assign(subject=subject).rename_axis("epoch_idx").reset_index()
    for subject, ep in epochs_dict.items()
])

# %%
epoch_data = {
    subject: ep.copy().apply_baseline((None, 0)).get_data() for subject, ep in epochs_dict.items()
}

# %%
gallery_kwargs = dict(
    epochs_dict=epochs_dict, textgrid_dir="textgrids",
    plot_pod=True, plot_phonemes=True
)

# %% [markdown]
# ## Supporting figures

# %%
import polars as pl
f, ax = plt.subplots(figsize=(2, 2))
plot_behav_barplot(
    all_md=pl.from_pandas(all_md[["subject", "phoneme_pair", "word_end", "resampled",
                                  "behavior_dummy_forced", "label_behavior"]]),
    plot_subject="EC253",
    plot_phoneme_pair="dn",
    plot_word_end="desolate",
    plot_resampled_steps=[1,2,3,4,5,6],
    resampled_palette=resampled_cmap,
    legend=False,
    collapse_zero_bars=False,
    ax=ax
)


# %% [markdown]
# ## Compute sliding window

# %%
def window_means(x, smins, smaxes) -> np.ndarray:
    """x: (trials, elec, time) -> (trials, windows, elec); mean over [smin, smax)."""
    c = np.cumsum(x, axis=-1, dtype=np.float64)  # float64 avoids cancellation error
    c = np.concatenate([np.zeros_like(c[..., :1]), c], axis=-1)
    out = (c[..., smaxes] - c[..., smins]) / (smaxes - smins)
    return np.moveaxis(out, -1, 1)

def compare(pos, neg, smins, smaxes) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Returns (diff, U, p, n_minority, n_majority),
    each of first three (windows * elec,) flattened (window-major)."""
    n_elec = pos.shape[1]
    n_out = len(smins) * n_elec

    n_minority = min(len(pos), len(neg))
    n_majority = max(len(pos), len(neg))

    if len(pos) == 0 or len(neg) == 0:
        nan = np.full(n_out, np.nan)
        return nan, nan.copy(), nan.copy(), n_minority, n_majority

    pos_w = window_means(pos, smins, smaxes)
    neg_w = window_means(neg, smins, smaxes)
    diff = pos_w.mean(0) - neg_w.mean(0)
    u, p = stats.mannwhitneyu(pos_w, neg_w, axis=0, method="auto")
    return diff.ravel(), u.ravel(), p.ravel(), n_minority, n_majority


# %%
frames = []
for phoneme_pair, word_ends in tqdm(PHONEME_PAIR_TO_WORD_ENDS.items(), unit="pp"):
    window_smax_i = max(
        int(round((OFFSET_DICT[we] + 0.1 - epoch_tmin) * epoch_sfreq)) for we in word_ends
    )
    smins = np.arange(window_smin, window_smax_i - window_size + 1, step=window_stride)
    smaxes = smins + window_size

    for subject, ep_i in tqdm(epochs_dict.items(), unit="subject", leave=False):
        md = ep_i.metadata
        data = epoch_data[subject]
        n_elec = data.shape[1]

        # window/electrode grid, shared by every condition for this subject
        grid = pd.DataFrame({
            "electrode_idx": np.tile(np.arange(n_elec), len(smins)),
            "smin": np.repeat(smins, n_elec),
            "smax": np.repeat(smaxes, n_elec),
        })

        # metadata as arrays, computed once per subject
        word_end_arr = md.word_end.to_numpy()
        resampled_arr = md.resampled.to_numpy()
        behav = md.behavior_dummy_forced.to_numpy()

        for word_end in word_ends:
            we_mask = word_end_arr == word_end

            def add(kind, resampled, pos_mask, neg_mask):
                d, u, p, n_minority, n_majority = \
                    compare(data[pos_mask], data[neg_mask], smins, smaxes)
                frames.append(grid.assign(
                    subject=subject, phoneme_pair=phoneme_pair, word_end=word_end,
                    resampled=resampled, kind=kind, diff=d, u=u, p=p,
                    n_minority=n_minority, n_majority=n_majority,
                ))

            for resampled in np.unique(resampled_arr):
                m = we_mask & (resampled_arr == resampled)
                add("behavior", resampled, m & (behav == 1), m & (behav == 0))

            add("acoustic", None,
                we_mask & (resampled_arr == 6),
                we_mask & (resampled_arr == 1))

all_diffs = pd.concat(frames, ignore_index=True)
for col in ["subject", "phoneme_pair", "word_end", "kind"]:
    all_diffs[col] = all_diffs[col].astype("category")  # big memory savings

all_diffs["sig_uncorrected"] = all_diffs["p"] < alpha

# electrode filters: speech responsive and optional ROI filtering
electrode_filter = speech_responsive_df.query("speech_responsive")
if roi_filter:
    electrode_filter = electrode_filter.query("roi in @roi_filter")

all_diffs = pd.merge(
    all_diffs,
    electrode_filter[["subject", "electrode_idx", "roi"]],
    on=["subject", "electrode_idx"],
    how="inner",
)

# %% [markdown]
# ## First pass: fixed windows

# %%
LATE_RIGHT_PADDING = 0.0

stim_phases = WORD_PHASE_DF.set_index(["word", "phase"])
late_windows = (
    (np.ceil(stim_phases.xs("pod", level="phase").start * epoch_sfreq) / epoch_sfreq)
    .rename("tmin")
    .to_frame()
)
late_windows["tmax"] = (
    np.ceil(stim_phases.xs("offset", level="phase").start * epoch_sfreq) / epoch_sfreq
)

# align across word-ends: take the max of the late window smax
late_windows["phoneme_pair"] = late_windows.index.get_level_values("word").map(WORD_END_TO_PHONEME_PAIR)
late_windows["tmax"] = late_windows.groupby("phoneme_pair")["tmax"].transform("max")
late_windows = late_windows.drop(columns="phoneme_pair")

early_windows = pd.DataFrame({
        "tmin": 0.0,
        "tmax": 0.2
    }, index=late_windows.index)

gap_windows = pd.concat([early_windows["tmax"].rename("tmin"),
                         late_windows["tmin"].rename("tmax")], axis=1)

search_windows = pd.concat({
    "early": early_windows,
    "late": late_windows,
    "gap": gap_windows
}, names=["window"])

for col in ["tmin", "tmax"]:
    sample_col = "s" + col[1:]
    search_windows[sample_col] = np.ceil((search_windows[col] - epoch_tmin) * epoch_sfreq).astype(int)

assert not (search_windows.loc["late", "smin"] - search_windows.loc["early", "smax"] <= 0).any(), \
    "Late window starts before early window ends for some stimulus"

search_windows

# %%
sw = (
    search_windows.reset_index()          # index levels: window, word
    .rename(columns={"word": "word_end", "smin": "ws_smin", "smax": "ws_smax"})
    [["word_end", "window", "ws_smin", "ws_smax"]]
    .sort_values("ws_smin")               # merge_asof needs the right key sorted
)

wins = (
    all_diffs[["word_end", "smin", "smax"]]
    .drop_duplicates()
    .astype({"word_end": str})
    .sort_values("smin")                  # merge_asof needs the left key sorted
    .reset_index(drop=True)
)

missing = set(wins.word_end) - set(sw.word_end)
assert not missing, f"word_ends with no search window (name mismatch with 'word'?): {missing}"

labeled = pd.merge_asof(
    wins, sw,
    left_on="smin", right_on="ws_smin",
    by="word_end", direction="backward",
)

# containment check: analysis window must also END inside the matched search window
# (NaN ws_smax, i.e. no earlier search window, compares False -> "neither")
inside = labeled["smax"] <= labeled["ws_smax"]
labeled["phase"] = np.where(inside, labeled["window"], "neither")

print(
    labeled.groupby(["word_end", "phase"])
    .agg(n_windows=("smin", "size"), first_smin=("smin", "min"), last_smax=("smax", "max"))
)

# %%
all_diffs = all_diffs.merge(
    labeled[["word_end", "smin", "smax", "phase"]],
    on=["word_end", "smin", "smax"], how="left", validate="many_to_one",
)
all_diffs["phase"] = all_diffs["phase"].astype("category")

# %% [markdown]
# ## Search for behavioral effects

# %%
# constrain to ambiguous trials -- minority class report >= 4
behav_diff_search = all_diffs.query("kind == 'behavior' and resampled > 1 and resampled < 6"
                                    " and n_minority >= 4")
behav_results = (
    behav_diff_search
    .groupby(["subject", "electrode_idx", "phase"])
    .sig_uncorrected.any()
    .unstack()
)

# %%
behav_intersection = behav_diff_search.pivot_table(
    index=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    columns="phase",
    values="sig_uncorrected",
    aggfunc="max",
    fill_value=False,
)
behav_intersection

# %%
# counts of electrodes with any significant effect
behav_intersection_counts_by_electrode = (
    behav_intersection.assign(earlyandlate=lambda x: x["early"] & x["late"])
    .groupby(["subject", "electrode_idx", "roi"])[["early", "late", "earlyandlate"]].any()
    .agg(["mean", "sum", "count"])
)
behav_intersection_counts_by_electrode

# %%
f, ax = plt.subplots(figsize=(2, 1.5), **SUBPLOTS_KWARGS)
venn2(
    subsets={
        "01": behav_intersection_counts_by_electrode.loc["count", "late"].astype(int),
        "10": 0,
        "11": behav_intersection_counts_by_electrode.loc["sum", "late"].astype(int)
    },
    set_labels=("Late\nperceptual\ncontrast", "Speech\nresponsive"),
    set_colors=(LPP_COLOR, "gray"),
    alpha=0.8,
    subset_label_formatter=lambda x: f"{int(x) if int(x) > 0 else ''}",
)

# %%
behav_venn_data = pd.crosstab(
    index=behav_intersection["early"],
    columns=behav_intersection["late"]
)

from matplotlib_venn import venn2

f, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
venn2(subsets=(
    behav_venn_data.loc[False, False],
    behav_venn_data.loc[True, False],
    behav_venn_data.loc[False, True]
), set_labels=("Early perceptual", "Late perceptual"))

# %%
# counts of electrodes with any significant effect by ROI
(
    behav_intersection
    .groupby(["subject", "electrode_idx", "roi"])[["early", "late"]].any()
    .groupby("roi").agg(["sum", "mean", "count"])
    .sort_values(("early", "sum"), ascending=False)
).head(10)

# %% [markdown]
# #### Early perceptual

# %%
early_behav_summary = (
    behav_diff_search
    .query("phase == 'early'")
    .sort_values("p")
    .groupby(["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"])
    .first()
)
early_behav_summary.to_csv(Path(outdir) / "early_behav_summary.csv")
early_behav_summary

# %%
# _r.plot_gallery(behav_diff_search.query("phase == 'early'"),
#                 spans=[("smin", "smax", "orange", "bottom")],
#                 qualifying="resampled", sort_by="p",
#                 **gallery_kwargs)
# None

# %%
# g = sns.displot(data=early_behav_summary.query("sig_uncorrected")
#                  .assign(tmin=lambda xs: (xs.smin + xs.smax) / 2 / epoch_sfreq + epoch_tmin),
#             x="tmin", bins=3, height=2, aspect=2)
# g.set_axis_labels("Peak window\n(sec since onset)")
# g.ax.axvline(0, color="gray", ls="--")

# %% [markdown]
# #### Late perceptual

# %%
late_behav_summary = (
    behav_diff_search
    .query("phase == 'late'")
    .sort_values("p")
    .groupby(["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"])
    .first()
)
# merge in PoD information
late_behav_summary = pd.merge(
    late_behav_summary.reset_index(),
    (np.ceil(WORD_PHASE_DF.query("phase == 'pod'").set_index("word").start.rename("t_pod") * epoch_sfreq) / epoch_sfreq),
    left_on="word_end",
    right_on="word"
)
late_behav_summary["s_pod"] = (late_behav_summary.t_pod - epoch_tmin) * epoch_sfreq
late_behav_summary["s_from_pod"] = late_behav_summary["smin"] - late_behav_summary["s_pod"]
late_behav_summary["t_from_pod"] = late_behav_summary["s_from_pod"] / epoch_sfreq

late_behav_summary.to_csv(Path(outdir) / "late_behav_summary.csv")
late_behav_summary

# %%
# _r.plot_gallery(behav_diff_search.query("phase == 'late'"),
#                 spans=[("smin", "smax", "orange", "bottom")],
#                 qualifying="resampled", sort_by="p", **gallery_kwargs)
# None

# %%
# # ROI specific
# _r.plot_gallery(behav_diff_search.query("phase == 'late' and roi == 'middletemporal' and sig_uncorrected").sort_values("p", ascending=False),
#                 spans=[("smin", "smax", "orange", "bottom")], plot_n=24,
#                 qualifying="resampled", **gallery_kwargs)

# %%
late_behav_summary.reset_index().assign(lexical_evidence=lambda xs: xs.word_end.str[0] == xs.phoneme_pair.str[0]).pivot_table(
    index=["subject", "electrode_idx", "phoneme_pair"],
    columns="lexical_evidence",
    values="sig_uncorrected",
    aggfunc="first"
).value_counts()

# %%
# g = sns.displot(data=(
#     late_behav_summary.query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .assign(tmin=lambda xs: (xs.smin + xs.smax) / 2 / epoch_sfreq + epoch_tmin)),
#             x="tmin", bins=5, height=1.5, aspect=2.5)
# g.set_axis_labels("Peak window\n(time since word onset)")

# %%
# g = sns.displot(data=(
#     late_behav_summary.query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .assign(tmin=lambda xs: (xs.smin + xs.smax) / 2 / epoch_sfreq + epoch_tmin)),
#             x="t_from_pod", bins=5, height=1.5, aspect=2)
# g.set_axis_labels("Peak window\n(time since point of disambiguation)")
# g.ax.axvline(0, color="red", lw=2, ls="--")

# %% [markdown]
# ## Search for acoustic effects

# %%
acoustic_diff_search = all_diffs.query("kind == 'acoustic'")
acoustic_diff_search

# %%
acoustic_results = (
    acoustic_diff_search
    .groupby(["subject", "electrode_idx", "roi", "phase"])
    .sig_uncorrected.any()
    .unstack()
)
acoustic_results

# %%
acoustic_intersection = acoustic_diff_search.pivot_table(
    index=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    columns="phase",
    values="sig_uncorrected",
    aggfunc="max",
    fill_value=False,
)
acoustic_intersection

# %%
acoustic_venn_data = pd.crosstab(
    index=acoustic_intersection["early"],
    columns=acoustic_intersection["late"]
)

from matplotlib_venn import venn2

f, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
venn2(subsets=(
    acoustic_venn_data.loc[False, False],
    acoustic_venn_data.loc[True, False],
    acoustic_venn_data.loc[False, True]
), set_labels=("Early acoustic", "Late acoustic"))

# %%
# counts of electrodes with any significant effect
acoustic_intersection_counts_by_electrode = (
    acoustic_intersection.assign(earlyandlate=lambda x: x["early"] & x["late"])
    .groupby(["subject", "electrode_idx", "roi"])[["early", "late", "earlyandlate"]].any()
    .agg(["mean", "sum", "count"])
)
acoustic_intersection_counts_by_electrode

# %%
f, ax = plt.subplots(figsize=(2, 1.5), **SUBPLOTS_KWARGS)
venn2(
    subsets={
        "01": acoustic_intersection_counts_by_electrode.loc["count", "early"].astype(int),
        "10": 0,
        "11": acoustic_intersection_counts_by_electrode.loc["sum", "early"].astype(int)
    },
    set_labels=("Acoustic\ncontrast", "Speech\nresponsive"),
    set_colors=(EPP_COLOR, "gray"),
    alpha=0.8,
    subset_label_formatter=lambda x: f"{int(x) if int(x) > 0 else ''}",
)

# %%
f, ax = plt.subplots(figsize=(2.5, 2), **SUBPLOTS_KWARGS)
venn3(
    subsets={
        "001": acoustic_intersection_counts_by_electrode.loc["count", "early"].astype(int),
        "011": acoustic_intersection_counts_by_electrode.loc["sum", "late"].astype(int) - acoustic_intersection_counts_by_electrode.loc["sum", "earlyandlate"].astype(int),
        "101": acoustic_intersection_counts_by_electrode.loc["sum", "early"].astype(int) - acoustic_intersection_counts_by_electrode.loc["sum", "earlyandlate"].astype(int),
        "111": acoustic_intersection_counts_by_electrode.loc["sum", "earlyandlate"].astype(int),
    },
    set_labels=("Early", "Late", "Speech responsive"),
    set_colors=(EPP_COLOR, LPP_COLOR, "gray"),
    alpha=0.6,
)

# %%
# counts of electrodes with any significant effect by ROI
(
    acoustic_intersection
    .groupby(["subject", "electrode_idx", "roi"])[["early", "late"]].any()
    .groupby("roi").agg(["sum", "mean", "count"])
    .sort_values(("early", "sum"), ascending=False)
)

# %% [markdown]
# #### Early acoustic

# %%
# _r.plot_gallery(acoustic_diff_search.query("phase == 'early'"),
#                 spans=[("smin", "smax", "orange", "top")],
#                 qualifying=[3], two_panel=False, sort_by="p", **gallery_kwargs)
# None

# %%
early_acoustic_summary = (
    acoustic_diff_search
    .query("phase == 'early'")
    .sort_values("p")
    .groupby(["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"])
    .first()
)
early_acoustic_summary.to_csv(Path(outdir) / "early_acoustic_summary.csv")
early_acoustic_summary

# %%
early_acoustic_summary.sort_values("p")

# %%
# g = sns.displot(data=early_acoustic_summary.query("sig_uncorrected")
#                  .assign(tmin=lambda xs: (xs.smin + xs.smax) / 2 / epoch_sfreq + epoch_tmin),
#             x="tmin", bins=4, height=2, aspect=2)
# g.set_axis_labels("Peak window\n(time since onset)")
# g.ax.set_xlim(0, 0.2)


# %%
early_acoustic_generalization = early_acoustic_summary.reset_index().assign(lexical_evidence=lambda xs: (xs.word_end.str[0] == xs.phoneme_pair.str[0]).astype(int)).pivot_table(
    index=["subject", "electrode_idx", "phoneme_pair"],
    columns="lexical_evidence",
    values=["sig_uncorrected", "diff"],
    aggfunc="first"
)
early_acoustic_generalization_sig = early_acoustic_generalization.xs("sig_uncorrected", level=0, axis=1)
early_acoustic_generalization_sig.any(axis=1).sum(), early_acoustic_generalization_sig.all(axis=1).sum(), early_acoustic_generalization_sig.all(axis=1).sum() / early_acoustic_generalization_sig.any(axis=1).sum()

# %%
early_acoustic_generalization_sign_test = early_acoustic_generalization[early_acoustic_generalization.sig_uncorrected.any(axis=1)]
np.sign(early_acoustic_generalization_sign_test["diff"]).prod(axis=1).value_counts(), \
    np.sign(early_acoustic_generalization_sign_test["diff"]).prod(axis=1).value_counts(normalize=True)

# %%
early_acoustic_generalization_sign_test_strict = early_acoustic_generalization[early_acoustic_generalization.sig_uncorrected.all(axis=1)]
np.sign(early_acoustic_generalization_sign_test_strict["diff"]).prod(axis=1).value_counts(), \
    np.sign(early_acoustic_generalization_sign_test_strict["diff"]).prod(axis=1).value_counts(normalize=True)

# %% [markdown]
# #### Late acoustic

# %%
# _r.plot_gallery(acoustic_diff_search.query("phase == 'late'"),
#                 spans=[("smin", "smax", "orange", "top")],
#                 qualifying=[3], two_panel=False, sort_by="p", **gallery_kwargs)
# None

# %%
late_acoustic_summary = (
    acoustic_diff_search
    .query("phase == 'late'")
    .sort_values("p")
    .groupby(["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"])
    .first()
)
late_acoustic_summary.to_csv(Path(outdir) / "late_acoustic_summary.csv")
late_acoustic_summary

# %%
late_acoustic_summary.reset_index().assign(lexical_evidence=lambda xs: xs.word_end.str[0] == xs.phoneme_pair.str[0]).pivot_table(
    index=["subject", "electrode_idx", "phoneme_pair"],
    columns="lexical_evidence",
    values="sig_uncorrected",
    aggfunc="first"
).value_counts()

# %%
# g = sns.displot(data=late_acoustic_summary.query("sig_uncorrected")
#                  .assign(tmin=lambda xs: xs.smin / epoch_sfreq + epoch_tmin),
#             x="tmin", bins=5, height=2, aspect=2)
# g.set_axis_labels("Left edge of strongest 100ms window\n(time since onset)")

# %% [markdown]
# ## Intersection

# %% [markdown]
# #### Early

# %%
early_intersection = pd.merge(
    (
        early_acoustic_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
         "smin", "smax", "n_minority", "n_majority",
         "diff", "u", "p", "sig_uncorrected"]]
    ),
    (
        early_behav_summary.reset_index()
        [["subject", "electrode_idx", "roi","phoneme_pair", "word_end", "resampled",
          "smin", "smax", "n_minority", "n_majority",
          "diff", "u", "p", "sig_uncorrected"]]
    ),
    on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    how="inner",
    suffixes=("_acoustic", "_behav")
)
early_intersection

# %%
early_venn_data = pd.crosstab(
    index=early_intersection["sig_uncorrected_acoustic"],
    columns=early_intersection["sig_uncorrected_behav"]
)

from matplotlib_venn import venn2

f, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
venn2(subsets=(
    early_venn_data.loc[False, False],
    early_venn_data.loc[True, False],
    early_venn_data.loc[False, True]
), set_labels=("Early acoustic", "Early behav"))

# %% [markdown]
# ### Late

# %%
late_intersection = pd.merge(
    (
        late_acoustic_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
         "smin", "smax", "n_minority", "n_majority",
         "diff", "u", "p", "sig_uncorrected"]]
    ),
    (
        late_behav_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end", "resampled",
          "smin", "smax", "n_minority", "n_majority",
          "diff", "u", "p", "sig_uncorrected"]]
    ),
    on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    how="inner",
    suffixes=("_acoustic", "_behav")
)
late_intersection

# %%
keys = ["subject", "electrode_idx"]

ac = (late_acoustic_summary.reset_index()
      .groupby(keys).sig_uncorrected.any().rename("ac"))
be = (late_behav_summary.reset_index()
      .groupby(keys).sig_uncorrected.any().rename("behav"))

el = pd.concat([ac, be], axis=1, join="inner")    # electrodes tested for both

f, ax = plt.subplots(figsize=(2, 2), **SUBPLOTS_KWARGS)
venn2(
    subsets={
        "01": (~el.ac & el.behav).sum(),
        "10": (el.ac & ~el.behav).sum(),
        "11": (el.ac & el.behav).sum(),
    },
    set_labels=("Late\nacoustic", "Late\nperceptual"),
    set_colors=(F_TYPE.colors["acoustic"], F_TYPE.colors["perceptual"]),
    alpha=0.7
)
venn = {"acoustic only": (el.ac & ~el.behav).sum(),
        "perceptual only": (~el.ac & el.behav).sum(),
        "both": (el.ac & el.behav).sum()}
venn

f.savefig(Path(FIG_DIR) / "late_acoustic_vs_perceptual_venn.pdf", **PDF_SAVEFIG_KWARGS)

# %%
late_venn_data = pd.crosstab(
    index=late_intersection["sig_uncorrected_acoustic"],
    columns=late_intersection["sig_uncorrected_behav"]
)

from matplotlib_venn import venn2

f, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
venn2(subsets=(
    late_venn_data.loc[False, False],
    late_venn_data.loc[True, False],
    late_venn_data.loc[False, True]
), set_labels=("Late acoustic", "Late behav"))

# %%
_plot_df = late_intersection.query(f"p_behav < {alpha_joint} and p_acoustic < {alpha_joint} and roi in @plot_roi_filter")
f, ax = plt.subplots(figsize=(2.5, 1.9), **SUBPLOTS_KWARGS)
ax = sns.scatterplot(data=_plot_df,
                     x="diff_behav", y="diff_acoustic", color="k", alpha=0.6)

sns.regplot(data=_plot_df, x="diff_behav", y="diff_acoustic", scatter=False, ax=ax, color="k",
            line_kws={"alpha": 0.7})

_r.fancy_x(ax, [
    _r.swatched_label("perceptual", F_TYPE.colors["perceptual"], uncolored_text_pre="Late", uncolored_text_post="contrast"),
], bbox_to_anchor=(1.0, -0.2), ha="right")
_r.fancy_y(ax, [
    _r.line("Late"),
    _r.swatched_label("acoustic", F_TYPE.colors["acoustic"]),
    _r.line("contrast")
], bbox_to_anchor=(-0.2, 0.5))

# ax.axvline(0, color='gray', linestyle='--')
# ax.axhline(0, color='gray', linestyle='--')
ax.set_xticks([-2, 0, 2])
ax.set_yticks([-1, 0, 1])

rval, pval = stats.pearsonr(_plot_df["diff_behav"], _plot_df["diff_acoustic"])
print(f"r = {rval:.3f}, p = {pval:.3g}")

print(_plot_df.groupby("roi").apply(lambda x: stats.pearsonr(x["diff_behav"], x["diff_acoustic"])))

# ax.text(0.05, 0.95, f"r = {rval:.3f}, p = {pval:.3g}", transform=ax.transAxes,
#         verticalalignment='top')
sns.despine(ax=ax)

f.savefig(Path(FIG_DIR) / "late_acoustic_vs_behav.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %% [markdown]
# ## Early--late relationships

# %% [markdown]
# ### Acoustic

# %%
acoustic_earlylate_intersection = pd.merge(
    (
        early_acoustic_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
         "smin", "smax", "n_minority", "n_majority",
         "diff", "u", "p", "sig_uncorrected"]]
    ),
    (
        late_acoustic_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
          "smin", "smax", "n_minority", "n_majority",
          "diff", "u", "p", "sig_uncorrected"]]
    ),
    on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    how="inner",
    suffixes=("_early", "_late")
)

# %%
acoustic_earlylate_intersection["max_p"] = acoustic_earlylate_intersection[["p_early", "p_late"]].max(axis=1)
acoustic_earlylate_intersection.sort_values("max_p", inplace=True)
acoustic_earlylate_intersection

# %%
# _plot_df = (
#     acoustic_earlylate_intersection
#     .query("sig_uncorrected_early and sig_uncorrected_late and roi in @plot_roi_filter")
#     .assign(logp_early=lambda xs: -np.log10(xs["p_early"]))
# )
# ax = sns.scatterplot(
#     data=_plot_df,
#     x="diff_early",
#     y="diff_late",
#     hue="roi"
# )
# rval, pval = stats.pearsonr(_plot_df["diff_early"], _plot_df["diff_late"])
# print(_plot_df.groupby("roi").apply(lambda xs: stats.pearsonr(xs["diff_early"], xs["diff_late"])))
# ax.set_xlabel("HGA acoustic effect (early)")
# ax.set_ylabel("HGA acoustic effect (late)")
# ax.axvline(0, color="gray", linestyle="--")
# ax.axhline(0, color="gray", linestyle="--")
# ax.axline((0, 0), slope=1, color="gray", linestyle="--")

# ax.text(0.05, 0.95, f"r={rval:.2f}, p={pval:.3g}", transform=ax.transAxes, verticalalignment='top')

# %%
# _r.plot_gallery(acoustic_earlylate_intersection,
#                 spans=[("smin_early", "smax_early", "orange", "top"),
#                        ("smin_late",  "smax_late",  "blue",   "top")],
#                 qualifying=[3], two_panel=False, sort_by="max_p",
#                 **gallery_kwargs)
# None

# %% [markdown]
# ### Perceptual

# %%
behav_earlylate_intersection = pd.merge(
    (
        early_behav_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end", "resampled",
          "smin", "smax", "n_minority", "n_majority",
          "diff", "u", "p", "sig_uncorrected"]]
    ),
    (
        late_behav_summary.reset_index()
        [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end", "resampled",
          "smin", "smax", "n_minority", "n_majority",
          "diff", "u", "p", "sig_uncorrected"]]
    ),
    on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
    how="inner",
    suffixes=("_early", "_late")
)

# %%
behav_earlylate_intersection["max_p"] = behav_earlylate_intersection[["p_early", "p_late"]].max(axis=1)
behav_earlylate_intersection.sort_values("max_p", inplace=True)
behav_earlylate_intersection

# %%
# _plot_df = (
#     behav_earlylate_intersection
#     .sort_values("max_p")
#     .query(f"p_early < {alpha_joint} and p_late < {alpha_joint} and roi in @plot_roi_filter")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
# )
# f, ax = plt.subplots(figsize=(3.5, 3), **SUBPLOTS_KWARGS)
# ax = sns.scatterplot(
#     data=_plot_df,
#     x="diff_early",
#     y="diff_late",
#     alpha=0.7,
#     s=15,
#     # hue="roi",
# )
# rval, pval = stats.pearsonr(_plot_df["diff_early"], _plot_df["diff_late"])
# # print(_plot_df.groupby("roi").apply(lambda xs: stats.pearsonr(xs["diff_early"], xs["diff_late"])))
# ax.axvline(0, color="gray", linestyle="--")
# ax.axhline(0, color="gray", linestyle="--")
# ax.axline((0, 0), slope=1, color="gray", linestyle="--")

# ax.set_xticks([-2, 0, 2])
# ax.set_yticks([-2, 0, 2])

# _r.fancy_x(ax, [
#     _r.swatched_label("Early", F_PHASE.colors["early"]),
#     _r.line("perceptual contrast")
# ])
# _r.fancy_y(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"]),
#     _r.line("perceptual"),
#     _r.line("contrast")
# ])

# ax.text(0.05, 0.95, f"r={rval:.2f}{_r.get_significance_stars(pval)}", transform=ax.transAxes, verticalalignment='top')
# # ax.legend(loc="lower right")

# sns.despine(ax=ax)

# %%
# _r.plot_gallery(behav_earlylate_intersection,
#                 spans=[("smin_early", "smax_early", "orange", "bottom"),
#                        ("smin_late",  "smax_late",  "blue",   "bottom")],
#                 qualifying="resampled_early", sort_by="max_p",
#                 **gallery_kwargs)
# None

# %% [markdown]
# ### Both??

# %%
all_intersection = pd.merge(
    pd.merge(
        (
            early_acoustic_summary.reset_index()
            [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
            "smin", "smax", "n_minority", "n_majority",
            "diff", "u", "p", "sig_uncorrected"]]
        ),
        (
            late_acoustic_summary.reset_index()
            [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end",
            "smin", "smax", "n_minority", "n_majority",
            "diff", "u", "p", "sig_uncorrected"]]
        ),
        on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
        how="inner",
        suffixes=("_early_acoustic", "_late_acoustic")
    ),
    pd.merge(
        (
            early_behav_summary.reset_index()
            [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end", "resampled",
            "smin", "smax", "n_minority", "n_majority",
            "diff", "u", "p", "sig_uncorrected"]]
        ),
        (
            late_behav_summary.reset_index()
            [["subject", "electrode_idx", "roi", "phoneme_pair", "word_end", "resampled",
            "smin", "smax", "n_minority", "n_majority",
            "diff", "u", "p", "sig_uncorrected"]]
        ),
        on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
        how="inner",
        suffixes=("_early_behav", "_late_behav")
    ),
    how="inner",
    on=["subject", "electrode_idx", "roi", "phoneme_pair", "word_end"],
)
all_intersection["max_p"] = all_intersection[["p_early_acoustic", "p_late_acoustic", "p_early_behav", "p_late_behav"]].max(axis=1)

# %%
# _plot_df = (
#     all_intersection
#     .query("sig_uncorrected_early_behav and sig_uncorrected_late_behav and roi in @plot_roi_filter")
# )
# ax = sns.scatterplot(
#     data=_plot_df,
#     x="diff_early_acoustic",
#     y="diff_late_acoustic",
#     hue="roi",
# )
# rval, pval = stats.pearsonr(_plot_df["diff_early_acoustic"], _plot_df["diff_late_acoustic"])
# print(rval, pval)
# ax.set_xlabel("HGA acoustic effect (early)")
# ax.set_ylabel("HGA acoustic effect (late)")
# ax.axvline(0, color="gray", linestyle="--")
# ax.axhline(0, color="gray", linestyle="--")
# ax.axline((0, 0), slope=1, color="gray", linestyle="--")

# ax.text(0.05, 0.95, f"r={rval:.2f}, p={pval:.3g}", transform=ax.transAxes, verticalalignment='top')

# %%
# _plot_df = (
#     all_intersection
#     .query("sig_uncorrected_early_acoustic and sig_uncorrected_late_acoustic and roi in @plot_roi_filter")
# )
# ax = sns.scatterplot(
#     data=_plot_df,
#     x="diff_early_behav",
#     y="diff_late_behav",
#     hue="roi",
# )
# rval, pval = stats.pearsonr(_plot_df["diff_early_behav"], _plot_df["diff_late_behav"])
# print(rval, pval)
# ax.set_xlabel("HGA perceptual effect (early)")
# ax.set_ylabel("HGA perceptual effect (late)")
# ax.axvline(0, color="gray", linestyle="--")
# ax.axhline(0, color="gray", linestyle="--")
# ax.axline((0, 0), slope=1, color="gray", linestyle="--")

# ax.text(0.05, 0.95, f"r={rval:.2f}, p={pval:.3g}", transform=ax.transAxes, verticalalignment='top')

# %%
# _r.plot_gallery(all_intersection.query("sig_uncorrected_early_acoustic and sig_uncorrected_late_acoustic "
#                                        "and sig_uncorrected_early_behav and sig_uncorrected_late_behav"),
#                 spans=[("smin_early_acoustic", "smax_early_acoustic", "orange", "top"),
#                        ("smin_late_acoustic",  "smax_late_acoustic",  "blue",   "top"),
#                        ("smin_early_behav",    "smax_early_behav",    "orange", "bottom"),
#                        ("smin_late_behav",     "smax_late_behav",     "blue",   "bottom")],
#                 qualifying="resampled_early_behav", sort_by="max_p", dedupe=None,
#                 **gallery_kwargs)
# None

# %% [markdown]
# ## Highlight plots

# %% [markdown]
# #### Acoustic

# %%
# Headline late acoustic response
f = _r.plot_both(
    acoustic_earlylate_intersection.reset_index().query("subject == 'EC243' and electrode_idx == 102 and phoneme_pair == 'dn'"),
    qualifying_steps=3,
    spans=[
        # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
        ("smin_late", "smax_late", F_PHASE.colors["late"], "top")
    ],
    panels=("top",),
    figsize=(3.5, 2),
    plot_first_sound=False,
    **gallery_kwargs
)

f.savefig(FIG_DIR / "headline-late_acoustic.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# # Late acoustic responses don't always have prior early acoustic responses
# _r.plot_both(
#     acoustic_earlylate_intersection.reset_index().query("subject == 'EC243' and electrode_idx == 105 and phoneme_pair == 'dn'"),
#     qualifying_steps=3,
#     spans=[
#         ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
#         ("smin_late", "smax_late", F_PHASE.colors["late"], "top")
#     ],
#     two_panel=False,
#     **gallery_kwargs
# )

# %%
# # Late acoustic responses are mostly mismatch responses
# for subject, electrode_idx, phoneme_pair in [("EC278", 27, "bm"), ("EC260", 93, "pb"), ("EC260", 76, "dn")]:
#     print(subject, electrode_idx, phoneme_pair)
#     rows_i = acoustic_earlylate_intersection.reset_index().query(f"subject == '{subject}' and electrode_idx == {electrode_idx} and phoneme_pair == '{phoneme_pair}'")
#     figsize = np.array([6, 5]) * 0.8
#     _r.plot_both(
#         rows_i,
#         qualifying_steps=3,
#         spans=[
#             # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
#             ("smin_late", "smax_late", F_PHASE.colors["late"], "top")
#         ],
#         two_panel=False,
#         figsize=figsize,
#         **gallery_kwargs
#     )

# %% [markdown]
# #### Perceptual

# %%
# Headline late perceptual response
plot_rows = behav_earlylate_intersection.reset_index().query("subject == 'EC243' and electrode_idx == 102 and phoneme_pair == 'bm'")
f = _r.plot_both(
    plot_rows,
    qualifying_steps="resampled_late",
    spans=[
        # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
        ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
    ],
    panels=("bottom",),
    figsize=(3.5, 2),
    plot_first_sound=False,
    **gallery_kwargs
)

for ax in plt.gcf().get_axes():
    ax.set_xticks([0., 0.2, 0.5])

    # add report distribution
    if SHOW_REPORT_DISTRIBUTION and "perceptual" in ax.get_gid():
        subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
        qualifying_steps = eval(qualifying_steps)
        md_i = (
            all_md
            .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
            .astype({"resampled": int})
        )

        ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
        behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
        phoneme_pair = md_i.phoneme_pair.iloc[0]
        sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
                    hue="label_behavior", hue_order=list(phoneme_pair),
                    palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
                    legend=False, ax=ax_behav)
        sns.despine(ax=ax_behav)
        ax_behav.set_xlabel(None)
        ax_behav.set_ylabel(None)
        ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

f.savefig(FIG_DIR / "headline-late_perceptual.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# Successful transfer from late -> early
plot_rows = behav_earlylate_intersection.reset_index().query("subject == 'EC260' and electrode_idx == 91 and word_end == 'beneficial'")
f = _r.plot_gallery(
    plot_rows,
    qualifying="resampled_late",
    spans=[
        ("smin_early", "smax_early", F_PHASE.colors["early"], "bottom"),
        ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
    ],
    panels=("bottom",),
    facet_size=(3, 1.5),
    title=lambda x: "",
    **gallery_kwargs
)

for ax in f.get_axes():
    ax.set_xticks([0., 0.2, 0.5])

    # remove xlabel from this top plot in the stack
    ax.set_xlabel(None)

    # add report distribution
    if SHOW_REPORT_DISTRIBUTION and ax.get_gid() is not None and "perceptual" in ax.get_gid():
        subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
        qualifying_steps = eval(qualifying_steps)
        md_i = (
            all_md
            .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
            .astype({"resampled": int})
        )

        ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
        behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
        phoneme_pair = md_i.phoneme_pair.iloc[0]
        sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
                    hue="label_behavior", hue_order=list(phoneme_pair),
                    palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
                    legend=False, ax=ax_behav)
        sns.despine(ax=ax_behav)
        ax_behav.set_xlabel(None)
        ax_behav.set_ylabel(None)
        ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

f.savefig(FIG_DIR / "headline-late_perceptual-good_transfer.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# Inverted transfer from late -> early
plot_rows = behav_earlylate_intersection.reset_index().query("subject == 'EC287' and electrode_idx == 53 and word_end == 'bountiful'")
f = _r.plot_gallery(
    plot_rows,
    qualifying="resampled_late",
    spans=[
        ("smin_early", "smax_early", F_PHASE.colors["early"], "bottom"),
        ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
    ],
    panels=("bottom",),
    facet_size=(3, 1.5),
    title=lambda x: "",
    **gallery_kwargs
)

for ax in plt.gcf().get_axes():
    ax.set_xticks([0., 0.2, 0.5])

    # add report distribution
    if SHOW_REPORT_DISTRIBUTION and ax.get_gid() is not None and "perceptual" in ax.get_gid():
        subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
        qualifying_steps = eval(qualifying_steps)
        md_i = (
            all_md
            .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
            .astype({"resampled": int})
        )

        ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
        behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
        phoneme_pair = md_i.phoneme_pair.iloc[0]
        sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
                    hue="label_behavior", hue_order=list(phoneme_pair),
                    palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
                    legend=False, ax=ax_behav)
        sns.despine(ax=ax_behav)
        ax_behav.set_xlabel(None)
        ax_behav.set_ylabel(None)
        ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

f.savefig(FIG_DIR / "headline-late_perceptual-inverted_transfer.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)


# %%
# # Perceptual responses often appear without acoustic responses
# for subject, electrode_idx, word_end in [("EC270", 87, "desolate"), ("EC287", 41, "penecillin")]:
#     plot_rows = behav_earlylate_intersection.reset_index().query(f"subject == '{subject}' and electrode_idx == {electrode_idx} and word_end == '{word_end}'")
#     assert len(plot_rows) == 1

#     _r.plot_gallery(
#         plot_rows,
#         qualifying="resampled_late",
#         spans=[
#             # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
#             ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
#         ],
#         two_panel=True,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
#             print(behavior_i)
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %%
# # Perceptual responses are consistent across words
# for subject, electrode_idx, phoneme_pair in [("EC243", 102, "bm"), ("EC287", 53, "pb"), ("EC278", 105, "bm")]:
#     print(subject, electrode_idx, phoneme_pair)
#     rows_i = behav_earlylate_intersection.reset_index().query(f"subject == '{subject}' and electrode_idx == {electrode_idx} and phoneme_pair == '{phoneme_pair}'")
#     figsize = np.array([6, 5]) * 0.8
#     _r.plot_both(
#         rows_i,
#         qualifying_steps="resampled_late",
#         spans=[
#             # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
#             ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
#         ],
#         panels=("top", "bottom"),
#         figsize=figsize,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior_forced.value_counts().reset_index()
#             print(behavior_i)
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior_forced", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %%
# # Co-located but independent signals
# # plot_keys = (
# #     all_intersection
# #     .query(f"p_late_acoustic < {alpha} and p_late_behav < {alpha}")
# #     .assign(max_p=lambda df: df[["p_late_acoustic", "p_late_behav"]].max())
# #     .sort_values("max_p")
# # )[["subject", "electrode_idx", "phoneme_pair"]].drop_duplicates().head(10).to_records(index=False)
# plot_keys = [("EC243", 66, "necessary")]

# for subject, electrode_idx, word_end in plot_keys:
#     plot_rows = all_intersection.reset_index().query(
#         f"subject == '{subject}' and electrode_idx == {electrode_idx} and word_end == '{word_end}'"
#     )
#     _r.plot_gallery(
#         plot_rows,
#         qualifying="resampled_late_behav",
#         spans=[
#             ("smin_late_acoustic", "smax_late_acoustic", F_PHASE.colors["late"], "top"),
#             ("smin_late_behav", "smax_late_behav", F_PHASE.colors["late"], "bottom")
#         ],
#         two_panel=True,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
#             print(behavior_i)
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %%
# # Listener's percept is immediately encoded
# plot_keys = [("EC287", 83, "beneficial"),
#              ("EC260", 207, "beneficial"),
#              ("EC243", 108, "mountains")]

# for subject, electrode_idx, word_end in plot_keys:
#     plot_rows = early_intersection.reset_index().query(
#         f"subject == '{subject}' and electrode_idx == {electrode_idx} and word_end == '{word_end}'"
#     )
#     _r.plot_gallery(
#         plot_rows,
#         qualifying="resampled",
#         spans=[
#             # ("smin_acoustic", "smax_acoustic", F_PHASE.colors["early"], "top"),
#             ("smin_behav", "smax_behav", F_PHASE.colors["early"], "bottom")
#         ],
#         two_panel=True,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
#             print(behavior_i)
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %%
# # Perceptual states are consistently encoded across the word
# for subject, electrode_idx, word_end in [("EC287", 99, "mountains"), ("EC270", 87, "desolate"),
#                                          ("EC253", 84, "desolate")]:
#     plot_rows = behav_earlylate_intersection.reset_index().query(f"subject == '{subject}' and electrode_idx == {electrode_idx} and word_end == '{word_end}'")
#     assert len(plot_rows) == 1

#     _r.plot_gallery(
#         plot_rows,
#         qualifying="resampled_late",
#         spans=[
#             ("smin_early", "smax_early", F_PHASE.colors["early"], "bottom"),
#             ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
#         ],
#         two_panel=True,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
#             print(behavior_i)
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %% [markdown]
# ## Decoding analysis

# %%
def run_iter(subject, elec, phoneme_pair, word_end, md,
             epoch_data, window_smin, window_size, window_stride,
             min_behav_minority_class, C=1.0):
    results = []

    we_arr = md.word_end.to_numpy()
    we_mask = we_arr == word_end
    res_arr = md.resampled.to_numpy()
    behav = md.behavior_dummy_forced.to_numpy()
    
    # acoustic: step 6 vs 1
    m = we_mask & np.isin(res_arr, [1, 6])
    if m.sum():
        windows, X = _r.elec_window_feats(
            elec, m, phoneme_pair,
            epoch_data=epoch_data,
            window_smin=window_smin,
            window_size=window_size,
            window_stride=window_stride)
        tg = _r.tg_matrix(X, (res_arr[m] == 6).astype(int), C=C)
        results.append(dict(subject=subject, electrode_idx=elec,
            phoneme_pair=phoneme_pair, word_end=word_end,
            kind="acoustic", resampled=None,
            windows=windows, tg=tg))

    # behavior: per ambiguous step 2-5, heard-/n/ vs heard-/d/
    for step in [2, 3, 4, 5]:
        m = we_mask & (res_arr == step)
        if m.sum():
            result_dict = {
                "subject": subject,
                "electrode_idx": elec,
                "phoneme_pair": phoneme_pair,
                "word_end": word_end,
                "kind": "behavior",
                "resampled": step,
                "tg": None,
            }

            class_counts = np.bincount(behav[m].astype(int), minlength=2)
            if class_counts.min() >= min_behav_minority_class:
                pass # results.append(result_dict)

            windows, X = _r.elec_window_feats(
                elec, m, phoneme_pair,
                epoch_data=epoch_data,
                window_smin=window_smin,
                window_size=window_size,
                window_stride=window_stride)
            tg = _r.tg_matrix(
                X,
                behav[m].astype(int),
                class_weight="balanced",
                C=C
            )
            result_dict["tg"] = tg
            result_dict["windows"] = windows
            results.append(result_dict)

    return results


# %%
decoding_targets = pd.concat([
    summary_df.query("sig_uncorrected").reset_index().sort_values("p")[["subject", "electrode_idx", "phoneme_pair"]]
    for summary_df in [
        early_acoustic_summary,
        late_acoustic_summary,
        early_behav_summary,
        late_behav_summary
    ]
]).drop_duplicates()
decoding_targets

# %%
# raise ValueError("don't rerun this lol")
# tg_results = []

# min_behav_minority_class = 4

# for target in tqdm(decoding_targets.itertuples(), unit="target"):
#     subject = target.subject
#     elec = target.electrode_idx
#     phoneme_pair = target.phoneme_pair
#     ep = epochs_dict[subject]
#     md = ep.metadata

#     we_arr = md.word_end.to_numpy()
#     res_arr = md.resampled.to_numpy()
#     behav = md.behavior_dummy_forced.to_numpy()

#     for word_end in PHONEME_PAIR_TO_WORD_ENDS[phoneme_pair]:
#         we_mask = we_arr == word_end
#         tg_results.extend(run_iter(
#             subject=subject,
#             elec=elec,
#             phoneme_pair=phoneme_pair,
#             word_end=word_end,
#             md=md,
#             epoch_data=epoch_data[subject],
#             window_smin=window_smin,
#             window_size=window_size,
#             window_stride=window_stride,
#             min_behav_minority_class=min_behav_minority_class
#         ))

# %%
# tg_results_df = []
# for res in tg_results:
#     row = {
#         k: res[k] for k in ["subject", "electrode_idx", "phoneme_pair", "word_end", "kind", "resampled"]
#     }
#     roc_auc_max = np.diag(res["tg"]).max()
#     row["roc_auc_max"] = roc_auc_max
#     tg_results_df.append(row)

# tg_results_df = pd.DataFrame(tg_results_df)
# tg_results_df.to_csv(Path(outdir) / "tg_results_df.csv")

# %%
# import pickle
# with open(Path(outdir) / "tg_results.pkl", "wb") as f:
#     pickle.dump({
#         "tg_results": tg_results
#     }, f)

# %%
import pickle
tg_results_df = pd.read_csv(Path(outdir) / "tg_results_df.csv")
with (Path(outdir) / "tg_results.pkl").open("rb") as f:
    tg_results = pickle.load(f)["tg_results"]

# %%
tg_results_acoustic = {
    (x["subject"], x["electrode_idx"], x["word_end"]): x
    for x in tg_results
    if x["kind"] == "acoustic"
}
tg_results_behav = {
    (x["subject"], x["electrode_idx"], x["word_end"], x["resampled"]): x
    for x in tg_results
    if x["kind"] == "behavior"
    and not np.isnan(x["tg"]).any()
}


# %%
def plot_tg_acoustic(subject, electrode_idx, word_end, ax=None):
    row = tg_results_acoustic[subject, electrode_idx, word_end]
    tg_windows_i = row["windows"]
    tg_windows_i = tg_windows_i / epoch_sfreq + epoch_tmin

    if ax is None:
        f, ax = plt.subplots(figsize=(5, 5))
    centers = tg_windows_i.mean(axis=1)
    ax.pcolormesh(centers, centers, row["tg"], cmap="RdBu_r",
                  vmin=0, vmax=1)

    ax.set_title(f"{row['subject']} {row['electrode_idx']} {row['phoneme_pair']} {row['word_end']}",
                y=1.05, x=0.23)

    t_pod = WORD_PHASE_DF.query(f"word == '{word_end}' and phase == 'pod'").start.iloc[0]
    t_offset = WORD_PHASE_DF.query(f"word == '{word_end}' and phase == 'offset'").start.iloc[0]

    ax.axvline(0, color="gray", linestyle="--")
    ax.axvline(t_pod, color='red', linestyle='--')
    ax.axvline(t_offset, color='blue', linestyle='--')

    ax.axhline(0, color="gray", linestyle="--")
    ax.axhline(t_pod, color='red', linestyle='--')
    ax.axhline(t_offset, color='blue', linestyle='--')

    inset_ax = ax.inset_axes([0.75, 1.09, 0.2, 0.07])
    md_i = all_md[
        (all_md.subject == subject) &
        (all_md.phoneme_pair == row["phoneme_pair"]) &
        (all_md.word_end == row["word_end"]) &
        (all_md.resampled.isin([1, 6]))
    ].astype({"resampled": int})
    behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
    sns.barplot(ax=inset_ax, data=behavior_i, y="count",
                x="resampled", order=[1, 6],
                hue="label_behavior", hue_order=list(row["phoneme_pair"]),
                legend=False)
    inset_ax.set_xlabel(None)
    inset_ax.set_ylabel(None)
    sns.despine(ax=inset_ax)

plot_tg_acoustic("EC250", 215, "desolate")


# %%
def plot_tg_behav(subject, electrode_idx, word_end, resampled, ax=None):
    row = tg_results_behav[subject, electrode_idx, word_end, resampled]
    tg_windows_i = row["windows"]
    tg_windows_i = tg_windows_i / epoch_sfreq + epoch_tmin

    if ax is None:
        f, ax = plt.subplots(figsize=(5, 5))
    centers = tg_windows_i.mean(axis=1)
    ax.pcolormesh(centers, centers, row["tg"], cmap="RdBu_r",
                  vmin=0, vmax=1)

    ax.set_title(f"{row['subject']} {row['electrode_idx']} {row['phoneme_pair']} {row['word_end']} {int(row['resampled'])}",
                y=1.05, x=0.23)

    t_pod = WORD_PHASE_DF.query(f"word == '{word_end}' and phase == 'pod'").start.iloc[0]
    t_offset = WORD_PHASE_DF.query(f"word == '{word_end}' and phase == 'offset'").start.iloc[0]

    ax.set_xlim(-0.2, t_offset + 0.1)
    ax.set_ylim(-0.2, t_offset + 0.1)

    ax.axvline(0, color="gray", linestyle="--")
    ax.axvline(t_pod, color='red', linestyle='--')
    ax.axvline(t_offset, color='blue', linestyle='--')

    ax.axhline(0, color="gray", linestyle="--")
    ax.axhline(t_pod, color='red', linestyle='--')
    ax.axhline(t_offset, color='blue', linestyle='--')

    inset_ax = ax.inset_axes([0.75, 1.09, 0.2, 0.07])
    md_i = all_md[
        (all_md.subject == subject) &
        (all_md.phoneme_pair == row["phoneme_pair"]) &
        (all_md.word_end == row["word_end"]) &
        (all_md.resampled == resampled)
    ].astype({"resampled": int})
    behavior_i = md_i.groupby("resampled").label_behavior.value_counts().reset_index()
    sns.barplot(ax=inset_ax, data=behavior_i, y="count",
                hue="label_behavior", hue_order=list(row["phoneme_pair"]),
                legend=False)
    inset_ax.set_xlabel(None)
    inset_ax.set_ylabel(None)
    sns.despine(ax=inset_ax)

plot_tg_behav("EC248", 23, "bountiful", 3)


# %% [markdown]
# ### Transfer timecourses
#
# Plot how decoding transfers over time, from early -> late window and late -> early window, of both acoustic and perceptual effects.
#
# We'll do this by taking columns of the TG matrix (time courses of transfer decoding performance) at the single-electrode level and then clustering across electrodes.

# %%
acoustic_earlylate_decoding_df = _r.build_early_late_transfer_df(
    acoustic_earlylate_intersection,
    get_tg=lambda r: tg_results_acoustic[r.subject, r.electrode_idx, r.word_end],
    key_cols=["subject", "electrode_idx", "word_end"],
)

behav_earlylate_decoding_df = _r.build_early_late_transfer_df(
    behav_earlylate_intersection.query("resampled_early == resampled_late"),
    get_tg=lambda r: tg_results_behav[r.subject, r.electrode_idx, r.word_end, r.resampled_early],
    key_cols=["subject", "electrode_idx", "word_end", "resampled_early", "resampled_late"],
)

# transfer_clusterings = {}
# for name, transfer_df, n_clusters, plot_tg_fn in [
#     ("acoustic",
#      acoustic_earlylate_decoding_df.query(f"p_early < {alpha_joint} or p_late < {alpha_joint}"),
#      3,
#      lambda r, ax: plot_tg_acoustic(r.subject, r.electrode_idx, r.word_end, ax=ax)),
#     ("behav",
#      behav_earlylate_decoding_df.query(f"p_early < {alpha_joint} or p_late < {alpha_joint}"),
#      3,
#      lambda r, ax: plot_tg_behav(r.subject, r.electrode_idx, r.word_end, r.resampled_early, ax=ax)),
# ]:
#     for direction in _r.TRANSFER_DIRECTIONS:
#         print(name, direction)
#         transfer_clusterings[name, direction] = _r.cluster_transfer_trajectories(
#             transfer_df, direction, n_clusters, plot_tg_fn,
#             epoch_sfreq=epoch_sfreq, epoch_tmin=epoch_tmin,
#             normalize="source",
#             alpha=None, # DEV: rather than `alpha_joint` here, don't limit. just show all that have ANY effect in either window
#             title=f"{name}: {direction.replace('_', ' → ')}",
#         )

# %%
# GALLERY_SPECS = {
#     "acoustic": dict(
#         spans=[("smin_early", "smax_early", "y", "top"),
#                ("smin_late", "smax_late", "b", "top")],
#         qualifying=[3],
#         panels=("top",),
#         axes_per_site=1,
#     ),
#     "behav": dict(
#         spans=[("smin_early", "smax_early", "y", "top"),
#                ("smin_late", "smax_late", "b", "top"),
#                ("smin_early", "smax_early", "y", "bottom"),
#                ("smin_late", "smax_late", "b", "bottom")],
#         qualifying="resampled_early",
#         axes_per_site=2,
#     ),
# }

# for (name, direction), clustering in transfer_clusterings.items():
#     gallery_spec = dict(GALLERY_SPECS[name])
#     axes_per_site = gallery_spec.pop("axes_per_site")

#     hga_exemplars = pd.DataFrame(_r.kmeans_centroid_exemplars(
#         clustering["sites_df"], clustering["traj_matrix"], clustering["kmeans"],
#         n_per_cluster=2,
#     ))

#     gallery_fig = _r.plot_gallery(
#         hga_exemplars, plot_n=len(hga_exemplars), **gallery_spec, **gallery_kwargs
#     )
#     for (_, exemplar), ax in zip(hga_exemplars.iterrows(), gallery_fig.axes[::axes_per_site]):
#         ax.text(1.0, 1.0,
#                 f"Cluster {exemplar.cluster} ({exemplar.cluster_n}) · #{exemplar.exemplar_rank + 1}",
#                 transform=ax.transAxes, ha="right", va="top")
#         ax.set_xlim(-0.4, ax.get_xlim()[1])
#     gallery_fig.suptitle(f"{name}: {direction.replace('_', ' → ')}")

# %% [markdown]
# #### Acoustic

# %%
acoustic_earlylate_decoding = []
misses = 0

for _, row in acoustic_earlylate_intersection.iterrows():
    try:
        tg_i = tg_results_acoustic[
            row.subject, row.electrode_idx, row.word_end
        ]
    except KeyError:
        misses += 1
        continue

    tg_mat_i = tg_i["tg"]
    tg_windows_i = tg_i["windows"] / epoch_sfreq + epoch_tmin

    # mask the TG to extract early phase / late phase values
    early_mask = (
        (tg_i["windows"][:, 0] >= row.smin_early)
        & (tg_i["windows"][:, 1] <= row.smax_early)
    )
    late_mask = (
        (tg_i["windows"][:, 0] >= row.smin_late)
        & (tg_i["windows"][:, 1] <= row.smax_late)
    )
    gap_mask = np.zeros_like(late_mask)
    gap_mask[early_mask.nonzero()[0][-1]:] = True
    gap_mask[late_mask.nonzero()[0][0]:] = False
    # DEV: keep just the middle sample of the gap. this helps us avoid
    # statistical issues in comparing a wider gap region with a narrow early/late region
    gap_idxs = gap_mask.nonzero()[0]
    gap_mask[:] = False
    gap_mask[gap_idxs[len(gap_idxs) // 2]] = True

    assert early_mask.sum() >= 1
    assert late_mask.sum() >= 1
    assert gap_mask.sum() >= 1
    assert not (early_mask & late_mask).any()

    result = {
        "subject": row.subject,
        "electrode_idx": row.electrode_idx,
        "word_end": row.word_end,
    }
    for (src_name, src_mask), (tgt_name, tgt_mask) in itertools.product([("early", early_mask), ("late", late_mask), ("gap", gap_mask)], repeat=2):
        roc_auc_vals = tg_mat_i[src_mask, tgt_mask]
        result[f"{src_name}_to_{tgt_name}_mean"] = roc_auc_vals.mean()
        result[f"{src_name}_to_{tgt_name}_std"] = roc_auc_vals.std()
        result[f"{src_name}_to_{tgt_name}_count"] = roc_auc_vals.size
        result[f"{src_name}_to_{tgt_name}_min"] = roc_auc_vals.min()
        result[f"{src_name}_to_{tgt_name}_max"] = roc_auc_vals.max()

    early_start = early_mask.nonzero()[0][0]
    late_end = late_mask.nonzero()[0][-1]
    result["early_to_late_traj"] = tg_mat_i[early_mask, early_start:late_end + 1].mean(axis=0)

    acoustic_earlylate_decoding.append(result)

    ### plot

    # tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
    # tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

    # t_pod = WORD_PHASE_DF.query(f"phase == 'pod' and word == '{row.word_end}'").start.iloc[0]

    # centers = tg_i["windows"].mean(axis=1) / epoch_sfreq + epoch_tmin
    # left_edges = tg_i["windows"][:, 0] / epoch_sfreq + epoch_tmin

    # f, ax = plt.subplots(figsize=(5, 5))

    # plot_tg_acoustic(subject=row.subject, electrode_idx=row.electrode_idx,
    #                  word_end=row.word_end, ax=ax)

    # ax.axvspan(tmin_early, tmax_early, color='y', alpha=0.2)
    # ax.axhspan(tmin_early, tmax_early, color='y', alpha=0.2)
    # ax.axvspan(tmin_late, tmax_late, color='b', alpha=0.2)
    # ax.axhspan(tmin_late, tmax_late, color='b', alpha=0.2)

print(misses)

# %%
acoustic_earlylate_decoding_df = pd.merge(
    pd.DataFrame(acoustic_earlylate_decoding),
    acoustic_earlylate_intersection,
    on=["subject", "electrode_idx", "word_end"]
)

# %%
# g = sns.catplot(data=acoustic_earlylate_decoding_df.query("sig_uncorrected_early"),
#             x="early_to_early_mean",
#             kind="swarm", height=2, aspect=2, color=EPP_COLOR, alpha=0.7)
# g.set_axis_labels("Acoustic decoding (ROC-AUC)")
# g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
# g = sns.catplot(data=acoustic_earlylate_decoding_df.query("sig_uncorrected_late"),
#             x="late_to_late_mean",
#             kind="swarm", height=2.5, aspect=2,
#             color=LPP_COLOR, alpha=0.7)
# g.set_axis_labels("Acoustic decoding (ROC-AUC)")
# g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
# f, ax = plt.subplots(figsize=(4, 3), **SUBPLOTS_KWARGS)
# ax = sns.scatterplot(data=acoustic_earlylate_decoding_df.query("sig_uncorrected_late"),
#             x="late_to_late_mean",
#             y="early_to_early_mean",
#             color=LPP_COLOR, alpha=0.7)
# ax.axhline(0.5, color="gray", linestyle="--")
# ax.axvline(0.5, color="gray", linestyle="--")
# sns.despine(ax=ax)

# _r.fancy_x(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"]),
#     _r.line("acoustic decoding")
# ])
# _r.fancy_y(ax, [
#     _r.swatched_label("Early", F_PHASE.colors["early"]),
#     _r.line("acoustic"),
#     _r.line("decoding"),
#     _r.line("(ROC-AUC)"),
# ], bbox_to_anchor=(-0.15, 0.5))

# ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# # g.set_axis_labels("Acoustic decoding (ROC-AUC)")
# # g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
# _plot_df = acoustic_earlylate_decoding_df.query(f"p_early < {alpha_joint} and p_late < {alpha_joint}")
# f, ax = plt.subplots(figsize=(4, 3.5))
# sns.scatterplot(
#     data=_plot_df,
#     x="early_to_early_mean",
#     y="early_to_late_mean",
#     ax=ax
# )
# ax.axline((0, 0), slope=1, color='gray', linestyle='--')
# ax.axvline(0.5, color='gray', linestyle='--')
# ax.axhline(0.5, color='gray', linestyle='--')
# ax.set_xlabel("Early -> Early ROC-AUC")
# ax.set_ylabel("Early -> Late ROC-AUC")
# sns.despine(ax=ax)
# rval, pval = stats.pearsonr(
#     _plot_df["early_to_early_mean"],
#     _plot_df["early_to_late_mean"]
# )
# print(f"Pearson r: {rval}, p-value: {pval}")
# ax.text(0.05, 0.95, f"r = {rval:.2f}, p = {pval:.3g}", transform=ax.transAxes,
#         verticalalignment='top')

# (_plot_df.query("early_to_early_mean > 0.5").early_to_late_mean > 0.5).agg(["mean", "sum", "count"])

# %%
# plot_tg_acoustic("EC250", 216, "penecillin")
# row = acoustic_earlylate_decoding_df.query("subject == 'EC250' and electrode_idx == 216 and word_end == 'penecillin'").iloc[0]
# ax = plt.gca()
# tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
# tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

# ax.axvspan(tmin_early, tmax_early, color='y', alpha=0.2)
# ax.axvspan(tmin_late, tmax_late, color='b', alpha=0.2)
# ax.axhspan(tmin_early, tmax_early, color='y', alpha=0.2)
# ax.axhspan(tmin_late, tmax_late, color='b', alpha=0.2)

# f, ax = plt.subplots(figsize=(3, 3))
# xs = np.arange(len(row.early_to_late_traj)) / epoch_sfreq
# ax.plot(xs, row.early_to_late_traj)
# ax.set_xlabel("sec since early window")
# ax.set_ylabel("Early -> target transfer ROC-AUC")
# ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# ax.axvline(0, color='y', linestyle='--')
# ax.text(0, 0.1, "Early window onset", rotation=90, ha="left", verticalalignment='bottom',
#         transform=blended_transform_factory(ax.transData, ax.transAxes))
# ax.axvline(xs[-1], color='b', linestyle='--')
# ax.text(xs[-1], 0.9, "Late window onset", rotation=90, ha="right", verticalalignment='top',
#         transform=blended_transform_factory(ax.transData, ax.transAxes))
# sns.despine(ax=ax)

# %%
_cluster_df = acoustic_earlylate_decoding_df.query(f"p_early < {alpha_joint} and p_late < {alpha_joint}")
n_clusters = 5

# 1. Define a common mesh — resolution independent of any individual trajectory
n_mesh = _cluster_df.early_to_late_traj.str.len().max()
common_x = np.linspace(0, 1, n_mesh)

# 2. Interpolate every trajectory onto that shared grid
traj_matrix = []
raw_trajs = []  # keep originals around if you still want to plot true-resolution lines
for _, row in _cluster_df.iterrows():
    xs = np.arange(row.early_to_late_traj.size) / (row.early_to_late_traj.size - 1)  # 0 to 1 inclusive

    traj = row.early_to_late_traj
    ys = traj / traj.max()
    raw_trajs.append((xs, ys))

    ys_interp = np.interp(common_x, xs, ys)
    traj_matrix.append(ys_interp)

traj_matrix = np.array(traj_matrix)  # shape: (n_trajectories, n_mesh)

# 3. Cluster
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
kmeans.fit(traj_matrix)
labels = kmeans.labels_

# 4. Plot
n_cols = 3
n_rows = (n_clusters + n_cols - 1) // n_cols
# f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3), sharey=True, sharex=True)
# for ax, label in zip(axs.flat, range(n_clusters)):
#     for traj, traj_label in zip(traj_matrix, labels):
#         if traj_label == label:
#             ax.plot(common_x, traj)

#     mean_traj = traj_matrix[labels == label].mean(axis=0)
#     ax.plot(common_x, mean_traj, color='black', linewidth=2)
#     ax.set_title(f"Cluster {label} ({(labels == label).sum()})")
#     ax.axvline(0, color='y', linestyle='--')
#     ax.axvline(1, color='b', linestyle='--')
#     sns.despine(ax=ax)

# 5. Store exemplars for each centroid
acoustic_centroid_exemplars = []
for label in range(kmeans.n_clusters):
    # find the traj closest to centroid
    centroid = kmeans.cluster_centers_[label]
    closest_traj_idx = np.argmin(np.linalg.norm(traj_matrix - centroid, axis=1))

    exemplar_row = _cluster_df.iloc[closest_traj_idx].copy()
    exemplar_row["cluster"] = label
    exemplar_row["cluster_n"] = (labels == label).sum()
    acoustic_centroid_exemplars.append(exemplar_row)

# %%
# n_cols = 3
# n_rows = int(np.ceil(len(acoustic_centroid_exemplars) / n_cols))
# f, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
# for ax, row in zip(axs.flat, acoustic_centroid_exemplars):
#     plot_tg_acoustic(
#         row.subject,
#         row.electrode_idx,
#         row.word_end,
#         ax=ax
#     )

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     ax.axvspan(tmin_early, tmax_early, color='yellow', alpha=0.2)
#     ax.axhspan(tmin_early, tmax_early, color='yellow', alpha=0.2)
#     ax.axhspan(tmin_late, tmax_late, color='blue', alpha=0.2)

#     ax.text(0.5, 1.15, f"Cluster {row['cluster']} ({row['cluster_n']})",
#             transform=ax.transAxes, ha="center")

# f.subplots_adjust(hspace=0.4)

# %%
# f = _r.plot_gallery(
#     pd.DataFrame(acoustic_centroid_exemplars),
#     spans=[("smin_early", "smax_early", "y", "top"),
#            ("smin_late", "smax_late", "b", "top")],
#     qualifying=[3],
#     plot_n=len(acoustic_centroid_exemplars),
#     two_panel=False,
#     **gallery_kwargs
# )
# for exemplar, ax in zip(acoustic_centroid_exemplars, f.axes):
#     ax.text(1.0, 1.0, f"Cluster {exemplar.cluster} ({exemplar.cluster_n})",
#             transform=ax.transAxes, ha='right', va='top')

# %% [markdown]
# #### Perceptual

# %%
behav_earlylate_decoding = []
misses = 0

for _, row in behav_earlylate_intersection.query("resampled_early == resampled_late").iterrows():
    try:
        tg_i = tg_results_behav[
            row.subject, row.electrode_idx, row.word_end, row.resampled_early
        ]
    except KeyError:
        misses += 1
        continue

    tg_mat_i = tg_i["tg"]
    tg_windows_i = tg_i["windows"] / epoch_sfreq + epoch_tmin

    # mask the TG to extract early phase / late phase values
    early_mask = (
        (tg_i["windows"][:, 0] >= row.smin_early)
        & (tg_i["windows"][:, 1] <= row.smax_early)
    )
    late_mask = (
        (tg_i["windows"][:, 0] >= row.smin_late)
        & (tg_i["windows"][:, 1] <= row.smax_late)
    )
    gap_mask = np.zeros_like(late_mask)
    gap_mask[early_mask.nonzero()[0][-1]:] = True
    gap_mask[late_mask.nonzero()[0][0]:] = False
    # DEV: keep just the middle sample of the gap. this helps us avoid
    # statistical issues in comparing a wider gap region with a narrow early/late region
    gap_idxs = gap_mask.nonzero()[0]
    gap_mask[:] = False
    gap_mask[gap_idxs[len(gap_idxs) // 2]] = True

    assert early_mask.sum() >= 1
    assert late_mask.sum() >= 1
    assert gap_mask.sum() >= 1
    assert not (early_mask & late_mask).any()

    result = {
        "subject": row.subject,
        "electrode_idx": row.electrode_idx,
        "word_end": row.word_end,
        "resampled_early": row.resampled_early,
        "resampled_late": row.resampled_late,
    }
    for (src_name, src_mask), (tgt_name, tgt_mask) in itertools.product([("early", early_mask), ("late", late_mask), ("gap", gap_mask)], repeat=2):
        roc_auc_vals = tg_mat_i[src_mask, tgt_mask]
        result[f"{src_name}_to_{tgt_name}_mean"] = roc_auc_vals.mean()
        result[f"{src_name}_to_{tgt_name}_std"] = roc_auc_vals.std()
        result[f"{src_name}_to_{tgt_name}_count"] = roc_auc_vals.size
        result[f"{src_name}_to_{tgt_name}_min"] = roc_auc_vals.min()
        result[f"{src_name}_to_{tgt_name}_max"] = roc_auc_vals.max()

    early_start = early_mask.nonzero()[0][0]
    late_end = late_mask.nonzero()[0][-1]
    result["early_to_late_traj"] = tg_mat_i[early_mask, early_start:late_end + 1].mean(axis=0)

    behav_earlylate_decoding.append(result)

    ### plot

    # tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
    # tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

    # t_pod = WORD_PHASE_DF.query(f"phase == 'pod' and word == '{row.word_end}'").start.iloc[0]

    # centers = tg_i["windows"].mean(axis=1) / epoch_sfreq + epoch_tmin
    # left_edges = tg_i["windows"][:, 0] / epoch_sfreq + epoch_tmin

    # f, ax = plt.subplots(figsize=(5, 5))

    # plot_tg_behav(subject=row.subject, electrode_idx=row.electrode_idx,
    #               word_end=row.word_end, resampled=row.resampled_early, ax=ax)

    # ax.axvspan(tmin_early, tmax_early, color='y', alpha=0.2)
    # ax.axhspan(tmin_early, tmax_early, color='y', alpha=0.2)
    # ax.axvspan(tmin_late, tmax_late, color='b', alpha=0.2)
    # ax.axhspan(tmin_late, tmax_late, color='b', alpha=0.2)

print(misses)

# %%
behav_earlylate_decoding_df = pd.merge(
    pd.DataFrame(behav_earlylate_decoding),
    behav_earlylate_intersection,
    on=["subject", "electrode_idx", "word_end", "resampled_early", "resampled_late"]
)

# %%
# g = sns.catplot(data=behav_earlylate_decoding_df.query("sig_uncorrected_early"),
#             x="early_to_early_mean",
#             kind="swarm", height=2, aspect=2, color=EPP_COLOR, alpha=0.7)
# g.set_axis_labels("Perceptual decoding (ROC-AUC)")
# g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
# g = sns.catplot(data=behav_earlylate_decoding_df.query("sig_uncorrected_late"),
#             x="late_to_late_mean",
#             kind="swarm", height=2.5, aspect=2, color=LPP_COLOR, alpha=0.7)
# g.set_axis_labels("Perceptual decoding (ROC-AUC)")
# g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
# f, ax = plt.subplots(figsize=(4, 3), **SUBPLOTS_KWARGS)
# ax = sns.scatterplot(data=behav_earlylate_decoding_df.query("sig_uncorrected_late"),
#             x="late_to_late_mean",
#             y="early_to_early_mean",
#             color=LPP_COLOR, alpha=0.7)
# ax.axhline(0.5, color="gray", linestyle="--")
# ax.axvline(0.5, color="gray", linestyle="--")
# sns.despine(ax=ax)
# ax.set_xlabel("Perceptual decoding (late; ROC-AUC)")
# ax.set_ylabel("Perceptual decoding\n(early; ROC-AUC)", rotation=0, labelpad=50)
# ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# # g.set_axis_labels("Acoustic decoding (ROC-AUC)")
# # g.ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))

# %%
_plot_df = behav_earlylate_decoding_df.query(f"p_early < {alpha_joint} and p_late < {alpha_joint}")
# f, ax = plt.subplots(figsize=(4, 3.5))
# sns.scatterplot(
#     data=_plot_df,
#     x="early_to_early_mean",
#     y="early_to_late_mean",
#     ax=ax
# )
# ax.axline((0, 0), slope=1, color='gray', linestyle='--')
# ax.axvline(0.5, color='gray', linestyle='--')
# ax.axhline(0.5, color='gray', linestyle='--')
# ax.set_xlabel("Early -> Early ROC-AUC")
# ax.set_ylabel("Early -> Late ROC-AUC")
# sns.despine(ax=ax)
rval, pval = stats.pearsonr(
    _plot_df["early_to_early_mean"],
    _plot_df["early_to_late_mean"]
)
print(f"Pearson r: {rval}, p-value: {pval}")
# # ax.text(0.05, 0.95, f"r = {rval:.2f}, p = {pval:.3g}", transform=ax.transAxes,
# #         verticalalignment='top')

# (_plot_df.query("early_to_early_mean > 0.5").early_to_late_mean > 0.5).agg(["mean", "sum", "count"])

# %%
# plot_tg_behav("EC287", 105, "penecillin", 5)
# row = behav_earlylate_decoding_df.query(
#     "subject == 'EC287' and electrode_idx == 105 and word_end == 'penecillin' and resampled_early == 5 and resampled_late == 5").iloc[0]
# ax = plt.gca()
# tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
# tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

# ax.axvspan(tmin_early, tmax_early, color='y', alpha=0.2)
# ax.axvspan(tmin_late, tmax_late, color='b', alpha=0.2)
# ax.axhspan(tmin_early, tmax_early, color='y', alpha=0.2)
# ax.axhspan(tmin_late, tmax_late, color='b', alpha=0.2)

# f, ax = plt.subplots(figsize=(3, 3))
# xs = np.arange(len(row.early_to_late_traj)) / epoch_sfreq
# ax.plot(xs, row.early_to_late_traj)
# ax.set_xlabel("sec since early window")
# ax.set_ylabel("Early -> target transfer ROC-AUC")
# ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
# ax.axvline(0, color='y', linestyle='--')
# ax.text(0, 0.1, "Early window onset", rotation=90, ha="left", verticalalignment='bottom',
#         transform=blended_transform_factory(ax.transData, ax.transAxes))
# ax.axvline(xs[-1], color='b', linestyle='--')
# ax.text(xs[-1], 0.9, "Late window onset", rotation=90, ha="right", verticalalignment='top',
#         transform=blended_transform_factory(ax.transData, ax.transAxes))
# sns.despine(ax=ax)

# %%
_cluster_df = behav_earlylate_decoding_df.query(f"p_early < {alpha_joint} and p_late < {alpha_joint}")
n_clusters = 4

# 1. Define a common mesh — resolution independent of any individual trajectory
n_mesh = _cluster_df.early_to_late_traj.str.len().max()
common_x = np.linspace(0, 1, n_mesh)

# 2. Interpolate every trajectory onto that shared grid
traj_matrix = []
raw_trajs = []  # keep originals around if you still want to plot true-resolution lines
for _, row in _cluster_df.iterrows():
    xs = np.arange(row.early_to_late_traj.size) / (row.early_to_late_traj.size - 1)  # 0 to 1 inclusive

    traj = row.early_to_late_traj
    ys = traj / traj.max()
    raw_trajs.append((xs, ys))

    ys_interp = np.interp(common_x, xs, ys)
    traj_matrix.append(ys_interp)

traj_matrix = np.array(traj_matrix)  # shape: (n_trajectories, n_mesh)

# 3. Cluster
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
kmeans.fit(traj_matrix)
labels = kmeans.labels_

# 4. Plot
n_cols = 3
n_rows = (n_clusters + n_cols - 1) // n_cols
# f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3), sharey=True, sharex=True)
# for ax, label in zip(axs.flat, range(n_clusters)):
#     for traj, traj_label in zip(traj_matrix, labels):
#         if traj_label == label:
#             ax.plot(common_x, traj)

#     mean_traj = traj_matrix[labels == label].mean(axis=0)
#     ax.plot(common_x, mean_traj, color='black', linewidth=2)
#     ax.set_title(f"Cluster {label} ({(labels == label).sum()})")
#     ax.axvline(0, color='y', linestyle='--')
#     ax.axvline(1, color='b', linestyle='--')
#     sns.despine(ax=ax)

# 5. Store exemplars for each centroid
behav_centroid_exemplars = []
for label in range(kmeans.n_clusters):
    # find the traj closest to centroid
    centroid = kmeans.cluster_centers_[label]
    closest_traj_idx = np.argmin(np.linalg.norm(traj_matrix - centroid, axis=1))

    exemplar_row = _cluster_df.iloc[closest_traj_idx].copy()
    exemplar_row["cluster"] = label
    exemplar_row["cluster_n"] = (labels == label).sum()
    behav_centroid_exemplars.append(exemplar_row)

# %%
# n_cols = 3
# n_rows = int(np.ceil(len(behav_centroid_exemplars) / n_cols))
# f, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
# for ax, row in zip(axs.flat, behav_centroid_exemplars):
#     plot_tg_behav(
#         row.subject,
#         row.electrode_idx,
#         row.word_end,
#         row.resampled_early,
#         ax=ax
#     )

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     ax.axvspan(tmin_early, tmax_early, color='yellow', alpha=0.2)
#     ax.axhspan(tmin_early, tmax_early, color='yellow', alpha=0.2)
#     ax.axhspan(tmin_late, tmax_late, color='blue', alpha=0.2)

#     ax.text(0.5, 1.15, f"Cluster {row['cluster']} ({row['cluster_n']})",
#             transform=ax.transAxes, ha="center")

# f.subplots_adjust(hspace=0.4)

# %%
# f = _r.plot_gallery(
#     pd.DataFrame(behav_centroid_exemplars),
#     spans=[("smin_early", "smax_early", "y", "top"),
#            ("smin_late", "smax_late", "b", "top"),
#            ("smin_early", "smax_early", "y", "bottom"),
#            ("smin_late", "smax_late", "b", "bottom")],
#     qualifying="resampled_early",
#     plot_n=len(behav_centroid_exemplars),
#     **gallery_kwargs
# )
# for exemplar, ax in zip(behav_centroid_exemplars, f.axes[::2]):
#     ax.text(1.0, 1.0, f"Cluster {exemplar.cluster} ({exemplar.cluster_n})",
#             transform=ax.transAxes, ha='right', va='top')

# %% [markdown]
# ### Late perceptual sites that do / don't show early acoustic responses

# %%
behav_comp_early_acoustic_df = pd.merge(
    behav_earlylate_decoding_df.query(f"p_late < {alpha_joint}"),
    acoustic_earlylate_decoding_df.query(f"p_early < {alpha_joint}"),
    how="outer",
    indicator=True,
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    suffixes=("_behav", "_acoustic")
)

# %%
behav_comp_early_acoustic_df._merge.value_counts()

# %%
# % of electrodes that have perceptual responses but NO early acoustic responses
(
    behav_comp_early_acoustic_df
    .query("sig_uncorrected_late_behav == True")
    .groupby(["subject", "electrode_idx"])
    .apply(lambda xs: (xs._merge == "left_only").all())
    .agg(["sum", "count", "mean"])
)

# %%
# _r.plot_gallery(behav_comp_early_acoustic_df.query("_merge == 'left_only'"),
#                 spans=[("smin_late_behav", "smax_late_behav", "orange", "bottom")],
#                 qualifying="resampled_late", sort_by="max_p_behav",
#                 plot_n=12,
#                 **gallery_kwargs)
# None

# %% [markdown]
# #### Acoustic sites that also show perceptual responses

# %%
acbeh_earlylate_decoding_df = pd.merge(
    acoustic_earlylate_decoding_df,
    behav_earlylate_decoding_df.query("sig_uncorrected_early or sig_uncorrected_late")[["subject", "electrode_idx", "word_end"]].drop_duplicates(),
    how="inner"
)

# %%
_cluster_df = acbeh_earlylate_decoding_df.query(f"p_early < {alpha_joint} and p_late < {alpha_joint}")
n_clusters = 5

# 1. Define a common mesh — resolution independent of any individual trajectory
n_mesh = _cluster_df.early_to_late_traj.str.len().max()
common_x = np.linspace(0, 1, n_mesh)

# 2. Interpolate every trajectory onto that shared grid
traj_matrix = []
raw_trajs = []  # keep originals around if you still want to plot true-resolution lines
for _, row in _cluster_df.iterrows():
    xs = np.arange(row.early_to_late_traj.size) / (row.early_to_late_traj.size - 1)  # 0 to 1 inclusive

    traj = row.early_to_late_traj
    ys = traj / traj.max()
    raw_trajs.append((xs, ys))

    ys_interp = np.interp(common_x, xs, ys)
    traj_matrix.append(ys_interp)

traj_matrix = np.array(traj_matrix)  # shape: (n_trajectories, n_mesh)

# 3. Cluster
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto")
kmeans.fit(traj_matrix)
labels = kmeans.labels_

# 4. Plot
n_cols = 3
n_rows = (n_clusters + n_cols - 1) // n_cols
# f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3), sharey=True, sharex=True)
# for ax, label in zip(axs.flat, range(n_clusters)):
#     for traj, traj_label in zip(traj_matrix, labels):
#         if traj_label == label:
#             ax.plot(common_x, traj)

#     mean_traj = traj_matrix[labels == label].mean(axis=0)
#     ax.plot(common_x, mean_traj, color='black', linewidth=2)
#     ax.set_title(f"Cluster {label} ({(labels == label).sum()})")
#     ax.axvline(0, color='y', linestyle='--')
#     ax.axvline(1, color='b', linestyle='--')
#     sns.despine(ax=ax)

# 5. Store exemplars for each centroid
acoustic_centroid_exemplars = []
for label in range(kmeans.n_clusters):
    # find the traj closest to centroid
    centroid = kmeans.cluster_centers_[label]
    closest_traj_idx = np.argmin(np.linalg.norm(traj_matrix - centroid, axis=1))

    exemplar_row = _cluster_df.iloc[closest_traj_idx].copy()
    exemplar_row["cluster"] = label
    exemplar_row["cluster_n"] = (labels == label).sum()
    acoustic_centroid_exemplars.append(exemplar_row)

# %% [markdown]
# ## Tuning–completion relationship

# %%
late_acoustic_tuning_df = late_acoustic_summary.reset_index()
late_acoustic_tuning_df["tuning"] = np.where(late_acoustic_tuning_df["diff"] > 0, 1, 0)
late_acoustic_tuning_df["lexical_evidence"] = (late_acoustic_tuning_df.word_end.str[0] != late_acoustic_tuning_df.phoneme_pair.str[0]).astype(int)
late_acoustic_tuning_df["tuning_mismatch"] = late_acoustic_tuning_df["tuning"] != late_acoustic_tuning_df["lexical_evidence"]
late_acoustic_tuning_df.query("sig_uncorrected").groupby("lexical_evidence").tuning.value_counts()

# %%
# print(
#     late_acoustic_tuning_df
#     .query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .tuning_mismatch.mean()
# )
# late_acoustic_tuning_plot_df = (
#     late_acoustic_tuning_df
#     .query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .groupby("lexical_evidence").tuning.value_counts().reset_index()
# )
# late_acoustic_tuning_plot_df["lexical_evidence_pretty"] = late_acoustic_tuning_plot_df["lexical_evidence"].map({0: "-esolate", 1: "-ecessary"})
# late_acoustic_tuning_plot_df["late_acoustic_tuning_pretty"] = late_acoustic_tuning_plot_df.tuning.map({0: "/d/", 1: "/n/"})
# print(stats.chi2_contingency(late_acoustic_tuning_plot_df.set_index(["lexical_evidence", "tuning"])["count"].unstack()))
# print(stats.binomtest(late_acoustic_tuning_plot_df.query("lexical_evidence != tuning")["count"].sum(),
#                       late_acoustic_tuning_plot_df["count"].sum(), p=0.5))

# f, ax = plt.subplots(figsize=(2.5, 2), **SUBPLOTS_KWARGS)
# sns.barplot(data=late_acoustic_tuning_plot_df, x="lexical_evidence_pretty",
#             hue="late_acoustic_tuning_pretty", hue_order=["/d/", "/n/"],
#             palette={"/d/": resampled_cmap[1], "/n/": resampled_cmap[6]},
#             y="count", ax=ax)
# ax.legend(title="Late acoustic\ntuning")
# ax.set_xlabel("Word completion")
# ax.set_ylabel("Count")
# sns.despine(ax=ax)

# f.savefig(Path(FIG_DIR) / "late_acoustic_mismatch_tuning.pdf", **PDF_SAVEFIG_KWARGS_NEW)
# plt.close(f)

# %%
late_acoustic_cum_tuning_df = late_acoustic_tuning_df.query("sig_uncorrected").sort_values("p")
late_acoustic_cum_tuning_df["tuning_mismatch_cumsum"] = late_acoustic_cum_tuning_df["tuning_mismatch"].cumsum()
late_acoustic_cum_tuning_df["tuning_mismatch_cumprop"] = late_acoustic_cum_tuning_df["tuning_mismatch_cumsum"] / np.arange(1, len(late_acoustic_cum_tuning_df) + 1)

# %%
late_behav_tuning_df = late_behav_summary.reset_index()
late_behav_tuning_df["tuning"] = np.where(late_behav_tuning_df["diff"] > 0, 1, 0)
late_behav_tuning_df["lexical_evidence"] = (late_behav_tuning_df.word_end.str[0] != late_behav_tuning_df.phoneme_pair.str[0]).astype(int)
late_behav_tuning_df["tuning_mismatch"] = late_behav_tuning_df["tuning"] != late_behav_tuning_df["lexical_evidence"]
late_behav_tuning_df.query("sig_uncorrected").groupby("lexical_evidence").tuning.value_counts()

# %%
from statsmodels.stats.proportion import proportion_confint

def plot_tuning_match(tuning_dfs, fname,
                      order: list | None = None,
                      colors: list | None = None):
    """tuning_dfs: dict {label: tuning_df}, one bar per population."""
    if colors is not None and order is None:
        raise ValueError("If colors are specified, order must also be specified.")

    rows = []
    for label, df in tuning_dfs.items():
        site_df = (
            df.query("sig_uncorrected")
            .sort_values("p")
            .groupby(["subject", "electrode_idx"], sort=False)
            .first()
            .reset_index()
        )
        k = int((site_df["tuning"] != site_df["lexical_evidence"]).sum())
        n = len(site_df)
        res = stats.binomtest(k, n, p=0.5)
        lo, hi = proportion_confint(k, n, method="wilson")
        print(f"{label}: mismatch = {k/n:.3f} ({k}/{n}), 95% CI [{lo:.3f}, {hi:.3f}], p = {res.pvalue:.3g}")
        rows.append(dict(label=label, k=k, n=n, prop=k / n, lo=lo, hi=hi, p=res.pvalue))
    g = pd.DataFrame(rows)
    print(g)

    f, ax = plt.subplots(figsize=(2.5, 1.6), **SUBPLOTS_KWARGS)
    x = np.arange(len(g))
    ax.bar(x, g["prop"], color=colors, width=0.6)
    ax.errorbar(x, g["prop"], yerr=[g["prop"] - g["lo"], g["hi"] - g["prop"]],
                fmt="none", color="k", alpha=0.7, capsize=2, lw=1)
    ax.axhline(0.5, color="gray", ls="--", lw=1)  # chance
    # for xi, r in zip(x, g.itertuples()):
    #     ax.text(xi, min(r.hi + 0.03, 0.97), f"n={r.n}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, g["label"])#, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylabel("Responses\nwith\nmismatched\ntuning", rotation=0, labelpad=25, y=0.5, va="center")
    sns.despine(ax=ax)

    f.savefig(Path(FIG_DIR) / fname, **PDF_SAVEFIG_KWARGS_NEW)
    return f, g


f, g = plot_tuning_match(
    {
        F_TYPE.label_dict["acoustic"]: late_acoustic_tuning_df,
        F_TYPE.label_dict["perceptual"]: late_behav_tuning_df
    },
    order=[F_TYPE.label_dict["acoustic"], F_TYPE.label_dict["perceptual"]],
    colors=[F_TYPE.colors["acoustic"], F_TYPE.colors["perceptual"]],
    fname="tuning_match_proportion.pdf",
)
plt.close(f)

# %%
# print(
#     late_behav_tuning_df
#     .query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .tuning_mismatch.mean()
# )
# late_behav_tuning_plot_df = (
#     late_behav_tuning_df
#     .query("sig_uncorrected")
#     .sort_values("p")
#     .groupby(["subject", "electrode_idx"], sort=False)
#     .first()
#     .reset_index()
#     .groupby("lexical_evidence").tuning.value_counts().reset_index()
# )
# late_behav_tuning_plot_df["lexical_evidence_pretty"] = late_behav_tuning_plot_df["lexical_evidence"].map({0: "-esolate", 1: "-ecessary"})
# late_behav_tuning_plot_df["late_behav_tuning_pretty"] = late_behav_tuning_plot_df.tuning.map({0: "/d/", 1: "/n/"})
# print(stats.chi2_contingency(late_behav_tuning_plot_df.set_index(["lexical_evidence", "tuning"])["count"].unstack()))
# print(stats.binomtest(late_behav_tuning_plot_df.query("lexical_evidence != tuning")["count"].sum(),
#                       late_behav_tuning_plot_df["count"].sum(), p=0.5))

# f, ax = plt.subplots(figsize=(2.5, 2), **SUBPLOTS_KWARGS)
# sns.barplot(data=late_behav_tuning_plot_df, x="lexical_evidence_pretty",
#             hue="late_behav_tuning_pretty", hue_order=["/d/", "/n/"],
#             palette={"/d/": resampled_cmap[1], "/n/": resampled_cmap[6]},
#             y="count", ax=ax)
# ax.legend(title="Late perceptual\ntuning")
# ax.set_xlabel("Word completion")
# ax.set_ylabel("Count")
# sns.despine(ax=ax)

# f.savefig(Path(FIG_DIR) / "late_perceptual_mismatch_tuning.pdf", **PDF_SAVEFIG_KWARGS_NEW)
# plt.close(f)

# %%
late_behav_cum_tuning_df = late_behav_tuning_df.query("sig_uncorrected").sort_values("p")
late_behav_cum_tuning_df["tuning_mismatch_cumsum"] = late_behav_cum_tuning_df["tuning_mismatch"].cumsum()
late_behav_cum_tuning_df["tuning_mismatch_cumprop"] = late_behav_cum_tuning_df["tuning_mismatch_cumsum"] / np.arange(1, len(late_behav_cum_tuning_df) + 1)

# %%
# plt.plot(np.arange(1, len(late_acoustic_cum_tuning_df) + 1), late_acoustic_cum_tuning_df["tuning_mismatch_cumprop"], label="acoustic")
# plt.plot(np.arange(1, len(late_behav_cum_tuning_df) + 1), late_behav_cum_tuning_df["tuning_mismatch_cumprop"], label="perceptual")
# plt.xlim(0, 100)
# plt.ylim(0, 0.95)
# plt.legend()

# %% [markdown]
# ### Compare across completions

# %%
late_acoustic_across_we = late_acoustic_summary.reset_index()
other_word_end_map = {
    **{we1: we2 for we1, we2 in PHONEME_PAIR_TO_WORD_ENDS.values()},
    **{we2: we1 for we1, we2 in PHONEME_PAIR_TO_WORD_ENDS.values()}
}
late_acoustic_across_we["other_word_end"] = late_acoustic_across_we["word_end"].map(other_word_end_map)

late_acoustic_across_we = pd.merge(
    late_acoustic_across_we.assign(other_word_end=lambda xs: xs["word_end"].map(other_word_end_map)),
    acoustic_diff_search[["subject", "electrode_idx", "roi", "kind", "phoneme_pair", "word_end",
                             "smin", "smax", "phase", "resampled",
                             "diff", "u", "p", "sig_uncorrected"]],
    left_on=["subject", "electrode_idx", "roi", "kind", "phase", "phoneme_pair", "other_word_end", "smin"],
    right_on=["subject", "electrode_idx", "roi", "kind", "phase", "phoneme_pair", "word_end", "smin"],
    suffixes=("_we1", "_we2")
)

late_acoustic_across_we["tuning_we1"] = np.where(late_acoustic_across_we["diff_we1"] > 0, 1, 0)
late_acoustic_across_we["lexical_evidence_we1"] = (late_acoustic_across_we.word_end_we1.str[0] != late_acoustic_across_we.phoneme_pair.str[0]).astype(int)
late_acoustic_across_we["tuning_we2"] = np.where(late_acoustic_across_we["diff_we2"] > 0, 1, 0)
late_acoustic_across_we["lexical_evidence_we2"] = (late_acoustic_across_we.word_end_we2.str[0] != late_acoustic_across_we.phoneme_pair.str[0]).astype(int)
late_acoustic_across_we["tuning_match"] = np.sign(late_acoustic_across_we["diff_we1"]) == np.sign(late_acoustic_across_we["diff_we2"])
late_acoustic_across_we["max_p"] = late_acoustic_across_we[["p_we1", "p_we2"]].max(axis=1)

# bring in the best behav effect at each we
late_acoustic_across_we = pd.merge(
    pd.merge(
        late_acoustic_across_we,
        (
            late_behav_summary.reset_index()
            [["subject", "electrode_idx", "word_end", "resampled", "diff", "u", "p"]]
            .rename(columns={"resampled": "behav_resampled_we1",
                            "diff": "behav_diff_we1",
                            "u": "behav_u_we1",
                            "p": "behav_p_we1"})
        ),
        left_on=["subject", "electrode_idx", "word_end_we1"],
        right_on=["subject", "electrode_idx", "word_end"]
    ),
    (
        late_behav_summary.reset_index()
        [["subject", "electrode_idx", "word_end", "resampled", "diff", "u", "p"]]
        .rename(columns={"resampled": "behav_resampled_we2",
                        "diff": "behav_diff_we2",
                        "u": "behav_u_we2",
                        "p": "behav_p_we2"})
    ),
    left_on=["subject", "electrode_idx", "word_end_we2"],
    right_on=["subject", "electrode_idx", "word_end"]
)
late_acoustic_across_we["behav_resampled_best"] = np.where(
    late_acoustic_across_we["behav_p_we1"] < late_acoustic_across_we["behav_p_we2"],
    late_acoustic_across_we["behav_resampled_we1"],
    late_acoustic_across_we["behav_resampled_we2"]
).astype(int)

late_acoustic_across_we_sig_both = (
    late_acoustic_across_we
    .query(f"p_we1 < {alpha_joint} and p_we2 < {alpha_joint}")
)

# %%
# plot_n = 24
# plot_acoustic_cross_we_example_df = (
#     late_acoustic_across_we
#     .sort_values("max_p")
#     .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False).first()
#     .head(plot_n)
#     .reset_index()
# )
# plot_n = min(plot_n, len(plot_acoustic_cross_we_example_df))
# f, axs = plt.subplots(plot_n * 2, 2, figsize=(6, 5 * plot_n))

# for i, (_, row) in enumerate(plot_acoustic_cross_we_example_df.iterrows()):
#     ax_we1_top = axs[i * 2, 0]
#     ax_we1_bottom = axs[i * 2 + 1, 0]
#     ax_we2_top = axs[i * 2, 1]
#     ax_we2_bottom = axs[i * 2 + 1, 1]

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we1,
#         qualifying_steps=[row.behav_resampled_best],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we1_top, ax_we1_bottom),
#         **gallery_kwargs,
#     )

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we2,
#         qualifying_steps=[row.behav_resampled_best],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we2_top, ax_we2_bottom),
#         **gallery_kwargs,
#     )

#     tmin, tmax = row[["smin", "smax_we1"]] / epoch_sfreq + epoch_tmin
#     ax_we1_top.axvspan(tmin, tmax, color='b', alpha=0.3)
#     tmin, tmax = row[["smin", "smax_we2"]] / epoch_sfreq + epoch_tmin
#     ax_we2_top.axvspan(tmin, tmax, color='b', alpha=0.3)

#     ax_we1_top.text(0.02, 1.1, f"{row.subject} {row.electrode_idx}",
#                     ha="left", va="bottom", transform=ax_we1_top.transAxes)

# %%
(
    late_acoustic_across_we
    .query("sig_uncorrected_we1 or sig_uncorrected_we2")
    .assign(sig_both=lambda xs: (xs.p_we1 < alpha_joint) & (xs.p_we2 < alpha_joint))
    .sig_both.mean()
)

# %%
(
    late_acoustic_across_we
    .query("sig_uncorrected_we1 or sig_uncorrected_we2")
    .assign(sig_both=lambda xs: (xs.p_we1 < alpha_joint) & (xs.p_we2 < alpha_joint))
    .groupby(["subject", "electrode_idx"])
    .sig_both.any()
    .agg(["mean", "sum", "count"])
)

# %%
(
    late_acoustic_across_we
    .query("sig_uncorrected_we1 or sig_uncorrected_we2")
    .assign(sig_both=lambda xs: (xs.p_we1 < alpha_joint) & (xs.p_we2 < alpha_joint))
    .groupby("phoneme_pair")
    .sig_both.mean()
)

# %%
# # significant at one word end but not the other
# plot_n = 12
# plot_acoustic_cross_we_one_sided_example_df = (
#     late_acoustic_across_we
#     .query("(sig_uncorrected_we1 and not sig_uncorrected_we2) "
#            "or (sig_uncorrected_we2 and not sig_uncorrected_we1)")
#     .assign(min_p=lambda xs: xs[["p_we1", "p_we2"]].min(axis=1))
#     .sort_values("min_p")
#     .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False).first()
#     .head(plot_n)
#     .reset_index()
# )
# plot_n = min(plot_n, len(plot_acoustic_cross_we_one_sided_example_df))
# f, axs = plt.subplots(plot_n * 2, 2, figsize=(4, 4 * plot_n))

# for i, (_, row) in enumerate(plot_acoustic_cross_we_one_sided_example_df.iterrows()):
#     ax_we1_top = axs[i * 2, 0]
#     ax_we1_bottom = axs[i * 2 + 1, 0]
#     ax_we2_top = axs[i * 2, 1]
#     ax_we2_bottom = axs[i * 2 + 1, 1]

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we1,
#         qualifying_steps=[row.behav_resampled_best],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we1_top, ax_we1_bottom),
#         **gallery_kwargs,
#     )

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we2,
#         qualifying_steps=[row.behav_resampled_best],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we2_top, ax_we2_bottom),
#         **gallery_kwargs,
#     )

#     tmin, tmax = row[["smin", "smax_we1"]] / epoch_sfreq + epoch_tmin
#     ax_we1_top.axvspan(tmin, tmax, color='b', alpha=0.3)
#     tmin, tmax = row[["smin", "smax_we2"]] / epoch_sfreq + epoch_tmin
#     ax_we2_top.axvspan(tmin, tmax, color='b', alpha=0.3)

#     ax_we1_top.text(0.02, 1.1, f"{row.subject} {row.electrode_idx}",
#                     ha="left", va="bottom", transform=ax_we1_top.transAxes)

# %%
(~(
        late_acoustic_across_we_sig_both
        .sort_values("max_p")
        .groupby(["subject", "electrode_idx"], sort=False)
        .first()
        .reset_index()
        .tuning_match
    )).mean()

# %%
# # calculate rolling mean of tuning mismatch
# plt.plot(
#     (~(
#         late_acoustic_across_we_sig_both
#         .sort_values("max_p")
#         .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False)
#         .first()
#         .reset_index()
#         .tuning_match
#     )).cumsum().transform(lambda xs: xs / (xs.index + 1))
# )

# %%
_plot_df = (
    late_acoustic_across_we_sig_both
    .sort_values("max_p")
    .groupby(["subject", "electrode_idx"], sort=False)
    .first()
    .reset_index()
)
f, ax = plt.subplots(figsize=(1.9, 1.9), **SUBPLOTS_KWARGS)
ax = sns.scatterplot(data=_plot_df,
                x="diff_we1", y="diff_we2",
                color=F_TYPE.colors["acoustic"])
sns.regplot(data=_plot_df, x="diff_we1", y="diff_we2", scatter=False, ax=ax, color=F_TYPE.colors["acoustic"],
            line_kws={"alpha": 0.7})
rval, pval = stats.pearsonr(_plot_df["diff_we1"], _plot_df["diff_we2"])
print(f"Pearson correlation: r = {rval}, p = {pval}")

# ax.axhline(0, color="gray", linestyle="--")
# ax.axvline(0, color="gray", linestyle="--")
ax.axline((0, 0), slope=-1, color="gray", linestyle="--")
sns.despine(ax=ax)

ax.set_xticks([-1, 0, 1])
ax.set_yticks([-1, 0, 1])

highlight_points = [
    ("EC260", 76, "dn"),
]
for subject, electrode_idx, phoneme_pair in highlight_points:
    print(subject, electrode_idx, phoneme_pair)
    row = _plot_df.query("subject == @subject and electrode_idx == @electrode_idx and phoneme_pair == @phoneme_pair").iloc[0]
    ax.scatter(row["diff_we1"], row["diff_we2"], facecolor="none", edgecolor="r")

ax.text(0.99, 0.82, f"$r$ = {rval:.2f}",
        transform=ax.transAxes, verticalalignment='bottom', ha="right")

# misuse fancy_x to render a title
_r.fancy_x(ax, [
    _r.swatched_label("acoustic", F_TYPE.colors["acoustic"], uncolored_text_pre="Late", uncolored_text_post="contrast"),
], bbox_to_anchor=(1, 1.15), ha="right")

ax.set_xlabel("-ecessary", fontstyle="italic")
ax.set_ylabel("-esolate", rotation=0, labelpad=15, fontstyle="italic")

# _r.fancy_x(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"]),
#     _r.line("acoustic contrast (word 1)")
# ], bbox_to_anchor=(0.5, -0.2))
# _r.fancy_y(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"]),
#     _r.line("acoustic"),
#     _r.line("contrast"),
#     _r.line("(word 2)")
# ], bbox_to_anchor=(-0.15, 0.5))

# # highlight the demo electrodes from above
# highlight_points = plot_acoustic_cross_we_example_df[["diff_we1", "diff_we2"]]
# ax.scatter(highlight_points["diff_we1"], highlight_points["diff_we2"],
#            facecolor="none", edgecolor="r")

f.savefig(Path(FIG_DIR) / "late_acoustic_contrast_cross_we.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
late_behav_across_we = late_behav_summary.reset_index()
other_word_end_map = {
    **{we1: we2 for we1, we2 in PHONEME_PAIR_TO_WORD_ENDS.values()},
    **{we2: we1 for we1, we2 in PHONEME_PAIR_TO_WORD_ENDS.values()}
}
late_behav_across_we["other_word_end"] = late_behav_across_we["word_end"].map(other_word_end_map)

late_behav_across_we = pd.merge(
    late_behav_across_we.assign(other_word_end=lambda xs: xs["word_end"].map(other_word_end_map)),
    behav_diff_search[["subject", "electrode_idx", "roi", "kind", "phoneme_pair", "word_end",
                             "smin", "smax", "phase", "resampled",
                             "diff", "u", "p", "sig_uncorrected"]],
    left_on=["subject", "electrode_idx", "roi", "kind", "phase", "phoneme_pair", "other_word_end", "resampled", "smin"],
    right_on=["subject", "electrode_idx", "roi", "kind", "phase", "phoneme_pair", "word_end", "resampled", "smin"],
    suffixes=("_we1", "_we2")
)
late_behav_across_we["tuning_we1"] = np.where(late_behav_across_we["diff_we1"] > 0, 1, 0)
late_behav_across_we["lexical_evidence_we1"] = (late_behav_across_we.word_end_we1.str[0] != late_behav_across_we.phoneme_pair.str[0]).astype(int)
late_behav_across_we["tuning_match"] = np.sign(late_behav_across_we["diff_we1"]) == np.sign(late_behav_across_we["diff_we2"])
late_behav_across_we["max_p"] = late_behav_across_we[["p_we1", "p_we2"]].max(axis=1)

late_behav_across_we_sig_both = (
    late_behav_across_we
    .query(f"p_we1 < {alpha_joint} and p_we2 < {alpha_joint}")
)

# %%
(
    late_behav_across_we
    [(late_behav_across_we.diff_we1.abs() > 0.1) & (late_behav_across_we.diff_we2.abs() > 0.1)]
    .groupby("tuning_match").apply(lambda xs: (xs.tuning_we1 == xs.lexical_evidence_we1).agg(["sum", "count", "mean"]))
)

# %%
_plot_df = (
    late_behav_across_we
    # .query("sig_uncorrected_we1 and sig_uncorrected_we2")
    .groupby(["subject", "electrode_idx", "phoneme_pair"])
    .first()
    .reset_index()
)
f, ax = plt.subplots(figsize=(4, 3))
sns.scatterplot(data=_plot_df,
                x="diff_we1", y="diff_we2", ax=ax)
rval, pval = stats.pearsonr(_plot_df["diff_we1"], _plot_df["diff_we2"])
print(f"Pearson correlation: r = {rval}, p = {pval}")
sns.despine(ax=ax)

ax.axline((0, 0), slope=1, color="gray", linestyle="--")
ax.axvline(0, color="gray", linestyle="--")
ax.axhline(0, color="gray", linestyle="--")
plt.close()

# %%
_plot_df = (
    late_behav_across_we_sig_both
    .groupby(["subject", "electrode_idx", "phoneme_pair"])
    .first()
    .reset_index()
)
f, ax = plt.subplots(figsize=(1.9, 1.9), layout="constrained")
sns.scatterplot(data=_plot_df,
                x="diff_we1", y="diff_we2",
                color=F_TYPE.colors["perceptual"],
                ax=ax)
sns.regplot(data=_plot_df, x="diff_we1", y="diff_we2", scatter=False, ax=ax, color=F_TYPE.colors["perceptual"],
            line_kws={"alpha": 0.7})
rval, pval = stats.pearsonr(_plot_df["diff_we1"], _plot_df["diff_we2"])
print(f"Pearson correlation: r = {rval}, p = {pval}")
ax.text(0.99, 0.05, f"$r$ = {rval:.2f}{_r.get_significance_stars(pval)}",
        transform=ax.transAxes, verticalalignment='bottom', ha="right")
sns.despine(ax=ax)

ax.axline((0, 0), slope=1, color="gray", linestyle="--")
# ax.axvline(0, color="gray", linestyle="--")
# ax.axhline(0, color="gray", linestyle="--")
ax.set_xticks([-2, 0, 2])
ax.set_yticks([-2, 0, 2])

# misuse fancy_x to render a title
_r.fancy_x(ax, [
    _r.swatched_label("perceptual", F_TYPE.colors["perceptual"], uncolored_text_pre="Late", uncolored_text_post="contrast"),
], bbox_to_anchor=(1, 1.15), ha="right")

ax.set_xlabel("-ecessary", fontstyle="italic")
ax.set_ylabel("-esolate", rotation=0, labelpad=15, fontstyle="italic")

# _r.fancy_x(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"], uncolored_text_post="perceptual contrast"),
#     _r.line(r"($\it{-esolate}$)")
# ], bbox_to_anchor=(0.5, -0.2))
# _r.fancy_y(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"],),
#     _r.line("perceptual"),
#     _r.line("contrast"), 
#     _r.line(r"($\it{-ecessary}$)")
# ], bbox_to_anchor=(-0.15, 0.5))

f.savefig(Path(FIG_DIR) / "late_behav_contrast_cross_we.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# plot_n = 32
# _plot_example_df = (
#     late_behav_across_we
#     .query("tuning_match")
#     .sort_values("max_p")
#     .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False).first()
#     .head(plot_n)
#     .reset_index()
# )
# plot_n = min(plot_n, len(_plot_example_df))
# f, axs = plt.subplots(plot_n * 2, 2, figsize=(6, 5 * plot_n))

# for i, (_, row) in enumerate(_plot_example_df.iterrows()):
#     ax_we1_top = axs[i * 2, 0]
#     ax_we1_bottom = axs[i * 2 + 1, 0]
#     ax_we2_top = axs[i * 2, 1]
#     ax_we2_bottom = axs[i * 2 + 1, 1]

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we1,
#         qualifying_steps=[row.resampled],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we1_top, ax_we1_bottom),
#         **gallery_kwargs,
#     )

#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end_we2,
#         qualifying_steps=[row.resampled],
#         resampled_cmap=resampled_cmap,
#         axs=(ax_we2_top, ax_we2_bottom),
#         **gallery_kwargs,
#     )

#     tmin, tmax = row[["smin", "smax_we1"]] / epoch_sfreq + epoch_tmin
#     ax_we1_bottom.axvspan(tmin, tmax, color='b', alpha=0.3)
#     tmin, tmax = row[["smin", "smax_we2"]] / epoch_sfreq + epoch_tmin
#     ax_we2_bottom.axvspan(tmin, tmax, color='b', alpha=0.3)

#     ax_we1_top.text(0.02, 1.1, f"{row.subject} {row.electrode_idx}",
#                     ha="left", va="bottom", transform=ax_we1_top.transAxes)

# %%
late_behav_across_we_sig_both.sort_values("max_p")

# %% [markdown]
# ### Check: late perceptual responses with / without early acoustic

# %%
perc_tuning_check = pd.merge(
    (
        late_behav_summary.drop(columns=["kind"])
        .sort_values("p")
        .reset_index()
        .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False)
        .first()
    ),
    early_acoustic_summary.drop(columns=["kind", "resampled"]),
    how="left",
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    suffixes=("_late_perceptual", "_early_acoustic")
).reset_index()

perc_tuning_check["late_perceptual_tuning"] = np.where(perc_tuning_check.diff_late_perceptual > 0, 1, 0)
perc_tuning_check["lexical_evidence"] = (perc_tuning_check.word_end.str[0] != perc_tuning_check.phoneme_pair.str[0]).astype(int)
perc_tuning_check["mismatch_tuned"] = perc_tuning_check.late_perceptual_tuning != perc_tuning_check.lexical_evidence

# %%
perc_tuning_check.mismatch_tuned.mean()

# %%
(
    perc_tuning_check
    .groupby(["sig_uncorrected_late_perceptual", "sig_uncorrected_early_acoustic"])
    .mismatch_tuned.mean()
)

# %% [markdown]
# ### Check: late perceptual with/without late acoustic

# %%
perc_tuning_check2 = pd.merge(
    (
        late_behav_summary.drop(columns=["kind"])
        .sort_values("p")
        .reset_index()
        .groupby(["subject", "electrode_idx", "phoneme_pair"], sort=False)
        .first()
    ),
    late_acoustic_summary.drop(columns=["kind", "resampled"]),
    how="inner",
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    suffixes=("_late_perceptual", "_late_acoustic")
).reset_index()

perc_tuning_check2["late_perceptual_tuning"] = np.where(perc_tuning_check2.diff_late_perceptual > 0, 1, 0)
perc_tuning_check2["lexical_evidence"] = (perc_tuning_check2.word_end.str[0] != perc_tuning_check2.phoneme_pair.str[0]).astype(int)
perc_tuning_check2["mismatch_tuned"] = perc_tuning_check2.late_perceptual_tuning != perc_tuning_check2.lexical_evidence

perc_tuning_check2.groupby(["sig_uncorrected_late_perceptual", "sig_uncorrected_late_acoustic"]).mismatch_tuned.mean()

# %%
perc_tuning_check2["acoustic_tuning"] = (perc_tuning_check2.diff_late_acoustic > 0).astype(int)
perc_tuning_check2["acoustic_mismatch"] = perc_tuning_check2.acoustic_tuning != perc_tuning_check2.lexical_evidence
perc_tuning_check2.groupby(["sig_uncorrected_late_perceptual", "sig_uncorrected_late_acoustic"]).acoustic_mismatch.mean()

# %%
for pp, g in perc_tuning_check2.query("sig_uncorrected_late_perceptual and sig_uncorrected_late_acoustic").groupby("phoneme_pair"):
    tab = pd.crosstab(g.acoustic_tuning, g.late_perceptual_tuning)
    print(pp, (np.diag(tab).sum() / tab.values.sum()).round(2), stats.fisher_exact(tab).pvalue)

# %% [markdown]
# ### Check: early--late consistency in acoustic mismatch responses

# %% [markdown]
# Two facts to reconcile:
#
# 1. We identified the strongest late acoustic responses as mismatch responses: they are tuned to the sound that forms a nonword together with the word completion eliciting them.
# 2. Overall, early and late acoustic responses are correlated across the time windows at individual electrodes.
#
# These seem contradictory on the surface: late acoustic responses depend on the word eliciting them, and so they should be both positively and negative related with the prior early acoustic response.
# The way to reconcile this would be to show that early acoustic tuning predicts the word that elicits the late acoustic response. Specifically we should expect that if a site is tuned to acoustic /d/, then it should show late responses to -ecessary. This would yield a late acoustic tuning that is consistent with the early acoustic tuning.

# %%
consistency_check_1 = acoustic_earlylate_intersection.query("sig_uncorrected_early and sig_uncorrected_late")
consistency_check_1["early_tuning"] = np.where(consistency_check_1.diff_early > 0, 1, 0)
consistency_check_1["lexical_evidence"] = (consistency_check_1.word_end.str[0] != consistency_check_1.phoneme_pair.str[0]).astype(int)

# %%
consistency_check_1.groupby("phoneme_pair")[["early_tuning", "lexical_evidence"]].value_counts()

# %% [markdown]
# ## Explo

# %%
behav_earlylate_intersection.query("subject == 'EC243' and electrode_idx == 104")

# %%
behav_earlylate_intersection.query("subject == 'EC278' and electrode_idx == 121")

# %%
# # Check original electrodes from Laura's results / my phase 1
# for subject, electrode_idx, phoneme_pair in [("EC243", 102, "bm"), ("EC243", 104, "dn"),
#                                              ("EC278", 122, "dn"), ("EC278", 122, "bm"),
#                                              ("EC278", 121, "dn"), ("EC278", 121, "bm")]:
#     print(subject, electrode_idx, phoneme_pair)
#     rows_i = behav_earlylate_intersection.reset_index().query(f"subject == '{subject}' and electrode_idx == {electrode_idx} and phoneme_pair == '{phoneme_pair}'")
#     figsize = np.array([6, 5]) * 0.8
#     _r.plot_both(
#         rows_i,
#         qualifying_steps="resampled_late",
#         spans=[
#             # ("smin_early", "smax_early", F_PHASE.colors["early"], "top"),
#             ("smin_late", "smax_late", F_PHASE.colors["late"], "bottom")
#         ],
#         two_panel=True,
#         figsize=figsize,
#         **gallery_kwargs
#     )

#     for ax in plt.gcf().get_axes():
#         ax.set_xticks([0., 0.2, 0.5])

#         # add report distribution
#         if "perceptual" in ax.get_gid():
#             subject, electrode_idx, word_end, qualifying_steps = re.findall(r"subj-([\w\d]+)_el-(\d+)_perceptual_we-(\w+)_qs-(.+)$", ax.get_gid())[0]
#             qualifying_steps = eval(qualifying_steps)
#             md_i = (
#                 all_md
#                 .query(f"subject == '{subject}' and word_end == '{word_end}' and resampled in {qualifying_steps}")
#                 .astype({"resampled": int})
#             )

#             ax_behav = ax.inset_axes([0.7, 0.85, 0.25, 0.15])
#             behavior_i = md_i.groupby("resampled").label_behavior_forced.value_counts().reset_index()
#             phoneme_pair = md_i.phoneme_pair.iloc[0]
#             sns.barplot(data=behavior_i, x="resampled", order=sorted(qualifying_steps), y="count",
#                         hue="label_behavior_forced", hue_order=list(phoneme_pair),
#                         palette={phoneme_pair[0]: resampled_cmap[1], phoneme_pair[1]: resampled_cmap[6]},
#                         legend=False, ax=ax_behav)
#             sns.despine(ax=ax_behav)
#             ax_behav.set_xlabel(None)
#             ax_behav.set_ylabel(None)
#             ax_behav.tick_params(axis="x", which="both", labelbottom=False, bottom=False)

# %% [markdown]
# ## Explo: gradient acoustic mismatch

# %%
K_DEMO = [0.15, 0.3, 0.5, 0.75, 1.0]
steps = np.arange(1, 7)
cmap = plt.get_cmap("viridis", len(K_DEMO))

f, ax = plt.subplots(figsize=(3.5, 2.5))
for i, k in enumerate(K_DEMO):
    _r.plot_sigmoid_fit(ax, steps, 3.5, k, color=cmap(i), show_x0=False)
    ax.scatter(np.arange(6), _r.sigmoid_model_2p(steps, 3.5, k), color=cmap(i), s=10, zorder=11)
ax.plot(np.arange(6), (steps - 1) / 5, "k--", lw=1, label="linear 0→1")
ax.set_xticks(np.arange(6), steps)
ax.set_xlabel("step"); ax.set_ylabel("hga_norm")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, len(K_DEMO)))
cb = f.colorbar(sm, ax=ax, ticks=np.arange(len(K_DEMO)) + 0.5); cb.set_ticklabels(K_DEMO); cb.set_label("k")
sns.despine(ax=ax)

plt.close(f)

# %%
from src.models.sigmoid import SIGMOID_2P_BOUNDS, linear_model_2p
SIGMOID_2P_BOUNDS

# %%
base_kw = dict(epochs_dict=epochs_dict, qualifying_steps=[3], resampled_cmap=resampled_cmap,
               plot_pod=True, plot_phonemes=True, textgrid_dir="textgrids")

late_sigmoid_results = _r.run_window_analysis(
    late_acoustic_summary, epoch_data, epochs_dict, resampled_cmap,
    window_color=F_PHASE.colors["late"], n_plot=0,
    base_plot_kwargs=base_kw,
    parameter_bounds=SIGMOID_2P_BOUNDS,
)

# %%
sigmoid_analysis_df = pd.merge(
    late_sigmoid_results["fit_df"],
    late_acoustic_summary.reset_index()[["subject", "electrode_idx", "phoneme_pair", "word_end",
                                         "p", "sig_uncorrected", "smin", "smax"]],
    how="left")

sigmoid_analysis_df[["site_class", "sig_uncorrected"]].value_counts().unstack()

# %%
# # post-hoc plot
# n_plot = 20
# to_plot = sigmoid_analysis_df.query("sig_uncorrected and not site_class.isin(['flat', 'no_interior_transition'])").sort_values("delta_aic", ascending=True)
# to_plot = to_plot.head(n_plot)

# _site_groups = dict(tuple(late_sigmoid_results["normed_df"].query("norm_fold == 0").groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])))
# _fit_df = late_sigmoid_results["fit_df"].set_index(["subject", "electrode_idx", "phoneme_pair", "word_end"])
# for row in to_plot.itertuples():
#     f, ax = plt.subplots(figsize=(3, 2))
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)
#     matched_n_star_plot_paper(
#         subject=row.subject, electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair, word_end=row.word_end,
#         axs=(ax, dummy_ax), **base_kw)
#     _r.plot_step_timecourses(ax, row, epoch_data, epochs_dict, resampled_cmap)

#     ep = epochs_dict[row.subject]
#     sfreq, t0 = ep.info["sfreq"], ep.times[0]
#     ax.axvspan(row.smin / sfreq + t0, row.smax / sfreq + t0,
#                 facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)
#     ax.set_title(f"{row.subject} {row.electrode_idx}", y=1.1)

#     key = tuple(getattr(row, k) for k in ["subject", "electrode_idx", "phoneme_pair", "word_end"])
#     if key in _site_groups and key in _fit_df.index:  # else dropped by endpoint filter
#         _r.add_fit_inset(ax, _site_groups[key], _fit_df.loc[key], resampled_cmap)

# %%
# Highlight for graded late acoustic

highlight_keys = {
    "categorical": ("EC260", 220, "necessary"),
    # ("EC250", 186, "desolate"),
    # ("EC250", 215, "desolate"),
    # ("EC248", 252, "penecillin"),

    "graded": ("EC250", 216, "penecillin"),
    # ("EC250", 215, "mountains"),
    # ("EC253", 179, "penecillin"),
    # ("EC243", 102, "necessary"),
    # ("EC250", 253, "necessary"),
    # ("EC250", 195, "beneficial"),
    # ("EC253", 20, "desolate"),
    
    # ("EC253", 52, "bountiful"),
    # ("EC243", 72, "necessary"),
}

_analysis_lookup = sigmoid_analysis_df.set_index(["subject", "electrode_idx", "word_end"])
to_plot = {label: _analysis_lookup.loc[[key]].reset_index() for label, key in highlight_keys.items()}

_site_groups = dict(tuple(late_sigmoid_results["normed_df"].query("norm_fold == 0").groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])))
_fit_df = late_sigmoid_results["fit_df"].set_index(["subject", "electrode_idx", "phoneme_pair", "word_end"])
for label, df in to_plot.items():
    assert len(df) == 1
    row = df.iloc[0]

    f, ax = plt.subplots(figsize=(3, 1.5), **SUBPLOTS_KWARGS)
    dummy_ax = f.add_subplot(111)
    dummy_ax.set_visible(False)
    matched_n_star_plot_paper(
        subject=row.subject, electrode_idx=row.electrode_idx,
        phoneme_pair=row.phoneme_pair, word_end=row.word_end,
        axs=(ax, dummy_ax), **base_kw)
    _r.plot_step_timecourses(ax, row, epoch_data, epochs_dict, resampled_cmap,
                             linewidth=1.5  )

    ep = epochs_dict[row.subject]
    sfreq, t0 = ep.info["sfreq"], ep.times[0]
    ax.axvspan(row.smin / sfreq + t0, row.smax / sfreq + t0,
                facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)
    # ax.set_title(f"{row.subject} {row.electrode_idx}", y=1.1)

    # key = tuple(getattr(row, k) for k in ["subject", "electrode_idx", "phoneme_pair", "word_end"])
    # if key in _site_groups and key in _fit_df.index:  # else dropped by endpoint filter
    #     _r.add_fit_inset(ax, _site_groups[key], _fit_df.loc[key], resampled_cmap)

    f.savefig(FIG_DIR / f"late_acoustic-class_{label}.pdf", **PDF_SAVEFIG_KWARGS_NEW)
    plt.close(f)

# %%
# ---------------------------------------------------------------------------
# Shared class definitions
# ---------------------------------------------------------------------------
DAIC_THR = 1.0
K_CMAP, K_NORM = "viridis", mcolors.LogNorm(0.15, 1.0)
SLOPE_CMAP, SLOPE_NORM = "magma_r", mcolors.Normalize(0.1, 0.35)
CLASS_COLORS = {
    "categorical": plt.get_cmap(K_CMAP)(K_NORM(0.34)),        # middle k demo
    "graded": plt.get_cmap(SLOPE_CMAP)(SLOPE_NORM(0.2)),      # middle slope demo
    "ambiguous": "0.75",
}


def model_class(daic, thr=DAIC_THR):
    """categorical: ΔAIC > thr; graded: ΔAIC < -thr; ambiguous otherwise."""
    return np.select([daic > thr, daic < -thr], ["categorical", "graded"], "ambiguous")


# ---------------------------------------------------------------------------
# Demo figure: shapes + population histogram per class
# ---------------------------------------------------------------------------
def _shape_row(ax, ax_h, model, demo_vals, fitted, norm, cmap, bins, param_label, fmt, plot_yx=True):
    """Demo curves of `model` at `demo_vals` (x0=3.5) + horizontal histogram of fitted
    values on the same color scale, so the histogram doubles as the legend."""
    steps = np.arange(1, 7)
    xs = np.linspace(1, 6, 200)
    for v in demo_vals:
        c = cmap(norm(v))
        ax.plot(xs - 1, model(xs, 3.5, v), color=c, lw=1.5)
        ax.scatter(steps - 1, model(steps, 3.5, v), color=c, s=10, zorder=3)

    if plot_yx:
        ax.plot(steps - 1, (steps - 1) / 5, "k--", lw=1)
    ax.set_xticks(steps - 1, steps)
    ax.set_yticks([])
    ax.set_ylim(-0.31, 1.31)  # same scale in both rows
    sns.despine(ax=ax)

    fitted = np.clip(np.asarray(fitted, float), bins[0], bins[-1])
    counts, _ = np.histogram(fitted, bins=bins)
    centers = (np.sqrt(bins[:-1] * bins[1:]) if isinstance(norm, mcolors.LogNorm)
               else (bins[:-1] + bins[1:]) / 2)
    ax_h.barh(bins[:-1], counts, height=np.diff(bins), align="edge",
              color=cmap(norm(centers)), edgecolor="white", lw=0.5)
    if isinstance(norm, mcolors.LogNorm):
        ax_h.set_yscale("log")
    ax_h.set_ylim(bins[0], bins[-1])
    ax_h.set_yticks(demo_vals, [fmt(v) for v in demo_vals]); ax_h.minorticks_off()
    ax_h.yaxis.tick_right(); ax_h.yaxis.set_label_position("right")
    ax_h.set_ylabel(param_label, rotation=0, labelpad=-15, y=-0.12, ha="left", fontsize=7)
    ax_h.set_title(f"n = {len(fitted)}", fontsize=7, loc="left", pad=2)
    sns.despine(ax=ax_h, left=False, right=True)


def plot_fit_demo_with_population(
    fit_df, daic_thr=DAIC_THR,
    k_demo=np.geomspace(0.15, 0.75, 3), k_bins=8,
    slope_demo=(0.1, 0.2, 0.3), slope_bins=8,
    gap=0.3, figsize=(4, 1.5),
):
    """Left: sigmoid shapes + fitted-k histogram for categorical sites (ΔAIC > thr).
    Right: linear shapes + fitted-slope histogram for graded sites (ΔAIC < -thr).
    Ambiguous sites appear in neither; their count is returned for the caption."""
    cls = model_class(fit_df["delta_aic"], daic_thr)
    cat_df, grad_df = fit_df[cls == "categorical"], fit_df[cls == "graded"]

    f, axs = plt.subplots(1, 5, figsize=figsize, width_ratios=[3, 1, gap, 3, 1],
                          **SUBPLOTS_KWARGS)
    ax_s, ax_sh, ax_gap, ax_l, ax_lh = axs
    ax_gap.set_visible(False)

    _shape_row(ax_s, ax_sh, _r.sigmoid_model_2p, k_demo, cat_df["sigmoid_k"],
               K_NORM, plt.get_cmap(K_CMAP),
               np.geomspace(K_NORM.vmin, K_NORM.vmax, k_bins + 1), "$k$", lambda v: f"{v:.2f}")
    _shape_row(ax_l, ax_lh, _r.linear_model_2p, slope_demo, grad_df["linear_slope"],
               SLOPE_NORM, plt.get_cmap(SLOPE_CMAP),
               np.linspace(SLOPE_NORM.vmin, SLOPE_NORM.vmax, slope_bins + 1), "slope",
               lambda v: f"{v:g}", plot_yx=False)

    ax_s.set_title("Categorical", fontsize=8, loc="left", color=CLASS_COLORS["categorical"])
    ax_l.set_title("Graded", fontsize=8, loc="left", color=CLASS_COLORS["graded"])
    ax_s.set_xlabel("Step")
    ax_sh.set_xlabel("Sites")
    return f, int((cls == "ambiguous").sum())


_plot_df = (sigmoid_analysis_df.query("sig_uncorrected and not site_class.isin(['flat'])")
            .assign(model_class=lambda d: model_class(d.delta_aic)))

f, n_ambiguous = plot_fit_demo_with_population(_plot_df)
print(f"n ambiguous = {n_ambiguous}")
f.savefig(FIG_DIR / "late_acoustic-model_demo.pdf", **PDF_SAVEFIG_KWARGS_NEW)

# ---------------------------------------------------------------------------
# ΔAIC histogram, colored by class
# ---------------------------------------------------------------------------
binwidth = 1.0  # 2*DAIC_THR must be a multiple of binwidth so both ±thr fall on edges
bins = np.arange(-20, 20 + binwidth, binwidth) + (DAIC_THR % binwidth)

# plot inverted to match the order of the figures in the other plot
_plot_df = _plot_df.assign(delta_aic_plot=-_plot_df["delta_aic"])

f_hist, ax = plt.subplots(figsize=(4, 1.5), **SUBPLOTS_KWARGS)  # same width as the demo figure
sns.histplot(data=_plot_df, x="delta_aic_plot", hue="model_class", palette=CLASS_COLORS,
             hue_order=["graded", "ambiguous", "categorical"],
             bins=bins, multiple="stack", legend=False,
             edgecolor="white", linewidth=0.3, ax=ax)
ax.set_xlabel(r"$\Delta$AIC")
ax.set_ylabel(None)
for x in (-DAIC_THR, DAIC_THR):
    ax.axvline(x, color="0.3", linestyle="--", lw=0.8)
ax.set_xticks([-15, 0, 15])
ax.set_xlim(-20, 20)
ax.set_yticks([0, 30])
sns.despine(ax=ax)

print(stats.wilcoxon(_plot_df.delta_aic))
print(_plot_df.model_class.value_counts())

xform = ax.get_xaxis_transform()
kw = dict(xycoords=xform, textcoords="offset points", va="center", fontsize=9)
ax.annotate(r"$\leftarrow$ categorical", xy=(-DAIC_THR, 0.75), xytext=(-6, 0), ha="right",
            color=CLASS_COLORS["categorical"], **kw)
ax.annotate(r"graded $\rightarrow$", xy=(DAIC_THR, 0.75), xytext=(18, 0), ha="left",
            color=CLASS_COLORS["graded"], **kw)

f_hist.savefig(FIG_DIR / "late_acoustic-model_daic_hist.pdf", **PDF_SAVEFIG_KWARGS_NEW)

plt.close(f_hist)
plt.close(f)

# %%
# sns.scatterplot(data=sigmoid_analysis_df.query("sigmoid_r2 > 0"), x="sigmoid_k", y="sigmoid_r2",
#                 hue="sig_uncorrected", alpha=0.3)

# %%
# # Explo plots
# f, ax = plt.subplots(figsize=(4, 3))

# plot_df = sigmoid_analysis_df.query("sig_uncorrected")#.query("sigmoid_r2_early > 0.075 & sigmoid_r2_late > 0.075")
# plot_df = plot_df.sort_values("delta_aic", ascending=False)
# plot_df = plot_df.head(5)

# late_site_groups = dict(tuple(late_sigmoid_results["normed_df"].groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])))
# late_fits = sigmoid_analysis_df.set_index(["subject", "electrode_idx", "phoneme_pair", "word_end"])
# for _, row in plot_df.iterrows():
#     key = (row.subject, row.electrode_idx, row.phoneme_pair, row.word_end)
#     if key not in late_site_groups:  # dropped by the endpoint-separation filter
#         continue
#     site_df = late_site_groups[key]
#     steps = np.sort(site_df["resampled"].unique())

#     f, (hga_ax, late_ax) = plt.subplots(1, 2, figsize=(8, 3), width_ratios=[2,1])
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)

#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         epochs_dict=epochs_dict,
#         qualifying_steps=[3],
#         resampled_cmap=resampled_cmap,
#         plot_pod=True,
#         plot_phonemes=True,
#         axs=(hga_ax, dummy_ax),
#         textgrid_dir="textgrids",
#     )

#     # intermediate steps (data extraction for all sites; drawing only for plotted ones)
#     data_i = epoch_data[row.subject]
#     md_i = epochs_dict[row.subject].metadata
#     times_i = epochs_dict[row.subject].times

#     resampled_df = []
#     for resampled in md_i.resampled.unique():
#         if resampled in [1, 6]:
#             continue

#         mask = (md_i.word_end == row.word_end) & (md_i.resampled == resampled)
#         data_resampled = data_i[mask, row.electrode_idx]

#         mean = data_resampled.mean(0)
#         se = data_resampled.std(0) / np.sqrt(data_resampled.shape[0])
#         color = resampled_cmap[resampled]
#         hga_ax.plot(times_i, mean, color=color, lw=2)
#         hga_ax.fill_between(times_i, mean - se, mean + se, color=color, alpha=0.3)

#     tmin_late = row.smin / epoch_sfreq + epoch_tmin
#     tmax_late = row.smax / epoch_sfreq + epoch_tmin
#     hga_ax.axvspan(tmin_late, tmax_late, facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)

#     hga_ax.set_title(f"{row.subject} {row.electrode_idx}", y=1.1)

#     ####

#     if key not in late_site_groups:  # dropped by the endpoint-separation filter
#         continue
#     site_df = late_site_groups[key]
#     late_fit = late_fits.loc[key]
#     steps = np.sort(site_df["resampled"].unique())

#     sns.boxplot(x="resampled", y="hga_norm", data=site_df, order=steps,
#                 hue="resampled", palette=resampled_cmap, legend=False, fill=False,
#                 showfliers=False, ax=late_ax)
#     if np.isfinite(late_fit["sigmoid_x0"]):
#         _r.plot_sigmoid_fit(late_ax, steps, late_fit["sigmoid_x0"], late_fit["sigmoid_k"],
#                             color="gray", show_x0=False)

#     sns.despine(ax=late_ax)
#     late_ax.set_ylabel(None)
#     late_ax.set_xlabel(None)
#     late_ax.tick_params(axis="y", left=False, labelleft=False)
#     late_ax.tick_params(axis="x", labelsize=6)
#     late_ax.patch.set_alpha(0.5)
#     late_ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end} late")

# %% [markdown]
# #### Compare with early sigmoid fit

# %%
base_kw = dict(epochs_dict=epochs_dict, qualifying_steps=[3], resampled_cmap=resampled_cmap,
               plot_pod=True, plot_phonemes=True, textgrid_dir="textgrids")

early_sigmoid_results = _r.run_window_analysis(
    early_acoustic_summary, epoch_data, epochs_dict, resampled_cmap,
    n_plot=0,
    window_color=F_PHASE.colors["early"],
    base_plot_kwargs=base_kw,
    parameter_bounds=SIGMOID_2P_BOUNDS,
)

# %%
both_sigmoid_df = pd.merge(
    early_sigmoid_results["fit_df"],
    late_sigmoid_results["fit_df"],
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    suffixes=("_early", "_late")
)

# bring back data from the summary rows
both_sigmoid_df = pd.merge(
    pd.merge(
        early_acoustic_summary[["smin", "smax", "sig_uncorrected"]].rename(columns=lambda x: f"{x}_early"),
        both_sigmoid_df,
        on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    ),
    late_acoustic_summary[["smin", "smax", "sig_uncorrected"]].rename(columns=lambda x: f"{x}_late"),
    on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
)

# %%
f, ax = plt.subplots(figsize=(4, 3))
sns.regplot(
    data=both_sigmoid_df.query("sig_uncorrected_early and sig_uncorrected_late"),
    x="sigmoid_k_early", y="sigmoid_k_late", ax=ax)
sns.despine(ax=ax)

test_df = both_sigmoid_df.query("sig_uncorrected_early and sig_uncorrected_late")#.query("sigmoid_r2_early > 0.075 & sigmoid_r2_late > 0.075")
print(stats.pearsonr(test_df["sigmoid_k_early"], test_df["sigmoid_k_late"]))

plot_df = test_df.copy()
plot_df["min_sigmoid_r2"] = plot_df[["sigmoid_r2_early", "sigmoid_r2_late"]].min(axis=1)
plot_df = plot_df.sort_values("min_sigmoid_r2", ascending=False)
plot_df = plot_df.head(5)

plt.close(f)

# early_site_groups = dict(tuple(early_acoustic_hga_normed_df.groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])))
# early_fits = early_sigmoid_fit_df.set_index(["subject", "electrode_idx", "phoneme_pair", "word_end"])
# late_site_groups = dict(tuple(late_acoustic_hga_normed_df.groupby(["subject", "electrode_idx", "phoneme_pair", "word_end"])))
# late_fits = sigmoid_fit_df.set_index(["subject", "electrode_idx", "phoneme_pair", "word_end"])
# for _, row in plot_df.iterrows():
#     key = (row.subject, row.electrode_idx, row.phoneme_pair, row.word_end)
#     if key not in early_site_groups:  # dropped by the endpoint-separation filter
#         continue
#     site_df = early_site_groups[key]
#     early_fit = early_fits.loc[key]
#     steps = np.sort(site_df["resampled"].unique())

#     f, (hga_ax, early_ax, late_ax) = plt.subplots(1, 3, figsize=(8, 3), width_ratios=[2,1,1])
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)

#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         epochs_dict=epochs_dict,
#         qualifying_steps=[3],
#         resampled_cmap=resampled_cmap,
#         plot_pod=True,
#         plot_phonemes=True,
#         axs=(hga_ax, dummy_ax),
#         textgrid_dir="textgrids",
#     )

#     # intermediate steps (data extraction for all sites; drawing only for plotted ones)
#     data_i = epoch_data[row.subject]
#     md_i = epochs_dict[row.subject].metadata
#     times_i = epochs_dict[row.subject].times

#     resampled_df = []
#     for resampled in md_i.resampled.unique():
#         if resampled in [1, 6]:
#             continue

#         mask = (md_i.word_end == row.word_end) & (md_i.resampled == resampled)
#         data_resampled = data_i[mask, row.electrode_idx]

#         mean = data_resampled.mean(0)
#         se = data_resampled.std(0) / np.sqrt(data_resampled.shape[0])
#         color = resampled_cmap[resampled]
#         hga_ax.plot(times_i, mean, color=color, lw=2)
#         hga_ax.fill_between(times_i, mean - se, mean + se, color=color, alpha=0.3)

#     tmin_early = row.smin_early / epoch_sfreq + epoch_tmin
#     tmax_early = row.smax_early / epoch_sfreq + epoch_tmin
#     hga_ax.axvspan(tmin_early, tmax_early, facecolor=F_PHASE.colors["early"], edgecolor="none", alpha=0.3)

#     tmin_late = row.smin_late / epoch_sfreq + epoch_tmin
#     tmax_late = row.smax_late / epoch_sfreq + epoch_tmin
#     hga_ax.axvspan(tmin_late, tmax_late, facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)

#     hga_ax.set_title(f"{row.subject} {row.electrode_idx}", y=1.1)

#     ####

#     sns.boxplot(x="resampled", y="hga_norm", data=site_df, order=steps,
#                 hue="resampled", palette=resampled_cmap, legend=False, fill=False,
#                 showfliers=False, ax=early_ax)
#     if np.isfinite(early_fit["sigmoid_x0"]):
#         _r.plot_sigmoid_fit(early_ax, steps, early_fit["sigmoid_x0"], early_fit["sigmoid_k"],
#                             color="gray", show_x0=False)

#     sns.despine(ax=early_ax)
#     early_ax.set_ylabel(None)
#     early_ax.set_xlabel(None)
#     early_ax.tick_params(axis="y", left=False, labelleft=False)
#     early_ax.tick_params(axis="x", labelsize=6)
#     early_ax.patch.set_alpha(0.5)

#     early_ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end} early")

#     ####

#     if key not in late_site_groups:  # dropped by the endpoint-separation filter
#         continue
#     site_df = late_site_groups[key]
#     late_fit = late_fits.loc[key]
#     steps = np.sort(site_df["resampled"].unique())

#     sns.boxplot(x="resampled", y="hga_norm", data=site_df, order=steps,
#                 hue="resampled", palette=resampled_cmap, legend=False, fill=False,
#                 showfliers=False, ax=late_ax)
#     if np.isfinite(late_fit["sigmoid_x0"]):
#         _r.plot_sigmoid_fit(late_ax, steps, late_fit["sigmoid_x0"], late_fit["sigmoid_k"],
#                             color="gray", show_x0=False)

#     sns.despine(ax=late_ax)
#     late_ax.set_ylabel(None)
#     late_ax.set_xlabel(None)
#     late_ax.tick_params(axis="y", left=False, labelleft=False)
#     late_ax.tick_params(axis="x", labelsize=6)
#     late_ax.patch.set_alpha(0.5)
#     late_ax.set_title(f"{row.subject} {row.electrode_idx} {row.word_end} late")

# %%
f, ax = plt.subplots(figsize=(4, 3))
sns.regplot(
    data=both_sigmoid_df.query("sig_uncorrected_early and sig_uncorrected_late"),
    x="sigmoid_x0_early", y="sigmoid_x0_late", ax=ax)
sns.despine(ax=ax)

ax.autoscale(False)
ax.axline((0, 0), slope=1, color="gray", linestyle="--")

test_df = both_sigmoid_df.query("sig_uncorrected_early and sig_uncorrected_late")#.query("sigmoid_r2_early > 0.075 & sigmoid_r2_late > 0.075")
print(stats.pearsonr(test_df["sigmoid_x0_early"], test_df["sigmoid_x0_late"]))

plt.close(f)

# %%
sns.scatterplot(data=both_sigmoid_df, x="sigmoid_r2_early", y="sigmoid_r2_late")

# %% [markdown]
# ## Explo: gradient late perceptual

# %%
late_behav_gradient_search_df = pd.merge(
    late_behav_summary.query("sig_uncorrected").sort_values("p"),
    behav_diff_search,
    how="left",
    suffixes=("_anchor", ""),
    on=["subject", "electrode_idx", "phoneme_pair",
        "roi", "phase", "kind",
        "word_end", "smin", "smax"]
).astype({"resampled": int, "resampled_anchor": int})

# %%
KEYS = ["subject", "electrode_idx", "phoneme_pair", "word_end"]

# only keep groups with >= 3 valid steps
late_behav_gradient_search_df = (
    late_behav_gradient_search_df
    .groupby(KEYS)
    .filter(lambda x: len(x) >= 3)
)

# %%
N_PLOT = 0
BEHAV = "behavior_dummy_forced"

late_behav_hga_df = []
site_axes = []  # (row, ax_top, ax_bot) for plotted sites only

site_groups_iter = list(late_behav_gradient_search_df.groupby(KEYS, sort=False))
# NOTE: "first N" follows groupby (sorted-key) order. To rank by significance instead, sort
# this list by a p-value column, e.g. key=lambda kv: kv[1]["p"].min()

for i, ((subject, electrode_idx, phoneme_pair, word_end), rows) in enumerate(tqdm(site_groups_iter)):
    do_plot = i < N_PLOT

    resampled_steps = rows["resampled"].unique().astype(int)
    qualifying = set(resampled_steps)
    smin, smax = rows.smin.iloc[0], rows.smax.iloc[0]

    if do_plot:
        f, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(3, 4))

        matched_n_star_plot_paper(
            subject=subject,
            electrode_idx=electrode_idx,
            phoneme_pair=phoneme_pair,
            word_end=word_end,
            epochs_dict=epochs_dict,
            qualifying_steps=[rows.iloc[0].resampled_anchor],
            resampled_cmap=resampled_cmap,
            plot_pod=True,
            plot_phonemes=True,
            axs=(ax_top, ax_bot),
            textgrid_dir="textgrids",
        )
        tmin = smin / epoch_sfreq + epoch_tmin
        tmax = smax / epoch_sfreq + epoch_tmin
        ax_bot.axvspan(tmin, tmax, facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)

    # data extraction for all sites (qualifying steps only); drawing only for plotted ones
    data_i = epoch_data[subject]
    md_i = epochs_dict[subject].metadata
    times_i = epochs_dict[subject].times

    # same solid/dashed convention as matched_n_star_plot_paper
    bhv_vals = sorted(md_i.loc[md_i.word_end == word_end, BEHAV].dropna().unique())
    bhv_style = {b: ["-", "--"][k % 2] for k, b in enumerate(bhv_vals)}

    resampled_df = []
    for resampled in sorted(qualifying):
        mask = (md_i.word_end == word_end) & (md_i.resampled == resampled)
        data_resampled = data_i[mask, electrode_idx]
        color = resampled_cmap[resampled]

        resampled_df.append(pd.DataFrame({
            "epoch_idx": md_i.loc[mask].index.to_numpy(),
            "resampled": resampled,
            BEHAV: md_i.loc[mask, BEHAV].to_numpy(),
            "hga_raw": data_resampled[:, smin:smax].mean(-1),
        }))

        if not do_plot:
            continue

        # # per-step, per-response timecourses on ax_bot
        # for bhv, ls in bhv_style.items():
        #     trials = data_i[(mask & (md_i[BEHAV] == bhv)).to_numpy(), electrode_idx]
        #     if trials.shape[0] < 2:
        #         continue
        #     mean = trials.mean(0)
        #     se = trials.std(0) / np.sqrt(trials.shape[0])
        #     ax_bot.plot(times_i, mean, color=color, ls=ls, lw=1, alpha=0.9, zorder=2)
        #     ax_bot.fill_between(times_i, mean - se, mean + se, color=color, alpha=0.3)

        # per-step timecourse (pooled over response) on ax_top; endpoints already drawn
        if resampled not in [1, 6]:
            mean = data_resampled.mean(0)
            se = data_resampled.std(0) / np.sqrt(data_resampled.shape[0])
            ax_top.plot(times_i, mean, color=color, lw=2)
            ax_top.fill_between(times_i, mean - se, mean + se, color=color, alpha=0.3)

    late_behav_hga_df.append(pd.concat(resampled_df).assign(
        subject=subject, electrode_idx=electrode_idx, phoneme_pair=phoneme_pair,
        word_end=word_end, resampled_anchor=rows.iloc[0].resampled_anchor,
        smin=smin, smax=smax,
    ))
    if do_plot:
        ax_top.set_title(f"{rows.iloc[0].subject} {rows.iloc[0].electrode_idx}", y=1.1)
        site_axes.append((rows.iloc[0], ax_top, ax_bot))

late_behav_hga_df = pd.concat(late_behav_hga_df)

# graded activation per (site, response, step) for ALL sites; no normalization
behav_graded_df = (
    late_behav_hga_df.groupby(KEYS + [BEHAV, "resampled"])["hga_raw"]
    .agg(mean="mean", sem="sem", n="size")
    .reset_index()
)

# insets only for the plotted sites
site_groups = dict(tuple(late_behav_hga_df.groupby(KEYS)))

for row, ax_top, ax_bot in site_axes:
    key = (row.subject, row.electrode_idx, row.phoneme_pair, row.word_end)
    site_df = site_groups[key]
    steps = np.sort(site_df["resampled"].unique())

    bottom_line_color = ax_bot.get_lines()[0].get_color()

    inset_ax = ax_bot.inset_axes([0.6, 0.65, 0.35, 0.3])
    sns.pointplot(data=site_df, x="resampled", y="hga_raw", order=steps,
                  # we need to have hue here to enforce the ordering alignment with
                  # linestyles. but we don't actually want hue differences so we use
                  # a dummy palette
                  hue=BEHAV, hue_order=[0, 1], palette=[bottom_line_color, bottom_line_color],
                  linestyles=["-", "--"],
                  dodge=0.2, markers=".", errorbar="se", legend=False, ax=inset_ax)
    sns.despine(ax=inset_ax)
    inset_ax.set_ylabel(None)
    inset_ax.set_xlabel(None)
    inset_ax.tick_params(axis="y", left=False, labelleft=False)
    inset_ax.tick_params(axis="x", labelsize=6)
    inset_ax.patch.set_alpha(0.5)

    # highlight the top resampled row in the inset pointplot
    resampled_anchor_value = (steps == row.resampled_anchor).nonzero()[0][0]
    inset_ax.axvspan(
        resampled_anchor_value - 0.5, resampled_anchor_value + 0.5, color="gray", alpha=0.3
    )


# %%
# SO MANY examples of this, great
highlight_plots = [
    ("EC260", 234, "beneficial"),
    # ("EC243", 187, "beneficial"),
    # ("EC260", 219, "beneficial"),
    # ("EC243", 217, "necessary"),
    # ("EC243", 216, "necessary"),
    # ("EC260", 217, "beneficial"),
    # ("EC260", 203, "beneficial"),
    # ("EC248", 220, "beneficial"),
    # ("EC250", 202, "beneficial"),
    # ("EC243", 218, "necessary"),
    # ("EC250", 195, "beneficial"),
    ("EC278", 64, "bountiful"),
    # ("EC250", 192, "beneficial"),
]

site_groups = dict(tuple(late_behav_hga_df.groupby(["subject", "electrode_idx", "word_end"])))
for i, (subject, electrode_idx, word_end) in enumerate(highlight_plots):
    f, ax_bot = plt.subplots(figsize=(3, 2), **SUBPLOTS_KWARGS)
    dummy_ax = f.add_subplot(111)
    dummy_ax.set_visible(False)

    rows = site_groups[(subject, electrode_idx, word_end)]
    resampled_anchor = rows.iloc[0].resampled_anchor
    smin, smax = rows.smin.iloc[0], rows.smax.iloc[0]
    steps = np.sort(rows["resampled"].unique())

    matched_n_star_plot_paper(
        subject=subject,
        electrode_idx=electrode_idx,
        phoneme_pair=WORD_END_TO_PHONEME_PAIR[word_end],
        word_end=word_end,
        epochs_dict=epochs_dict,
        qualifying_steps=[resampled_anchor],
        resampled_cmap=resampled_cmap,
        plot_pod=True,
        plot_phonemes=True,
        axs=(dummy_ax, ax_bot),
        textgrid_dir="textgrids",
    )

    tmin = smin / epoch_sfreq + epoch_tmin
    tmax = smax / epoch_sfreq + epoch_tmin
    ax_bot.axvspan(tmin, tmax, facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)

    bottom_line_color = ax_bot.get_lines()[0].get_color()
    
    inset_ax = ax_bot.inset_axes([0.6, 0.85, 0.35, 0.3])
    sns.pointplot(data=rows, x="resampled", y="hga_raw", order=steps,
                    # we need to have hue here to enforce the ordering alignment with
                    # linestyles. but we don't actually want hue differences so we use
                    # a dummy palette
                    hue=BEHAV, hue_order=[0, 1], palette=[bottom_line_color, bottom_line_color],
                    linestyles=["-", "--"],
                    dodge=0.2, markers=".", errorbar="se", legend=False, ax=inset_ax)
    sns.despine(ax=inset_ax)
    inset_ax.set_ylabel(None)
    inset_ax.set_xlabel(None)
    inset_ax.tick_params(axis="y", left=False, labelleft=False)
    inset_ax.tick_params(axis="x", labelsize=8)
    inset_ax.patch.set_alpha(0.5)

    # highlight the top resampled row in the inset pointplot
    resampled_anchor_value = (steps == resampled_anchor).nonzero()[0][0]
    inset_ax.axvspan(
        resampled_anchor_value - 0.5, resampled_anchor_value + 0.5,
        facecolor="gray", edgecolor="none", alpha=0.3,
    )

    f.savefig(FIG_DIR / f"late_perceptual-example_{i}.pdf", **PDF_SAVEFIG_KWARGS_NEW)
    plt.close(f)

# %%
# --- build the regression frame (your code, plus a sanity check on the anchor merge) ---
d = late_behav_gradient_search_df.copy()
d["distance_from_anchor"] = d.resampled - d.resampled_anchor
d["distance_from_anchor_abs"] = d["distance_from_anchor"].abs()
d["cell"] = (
    d.subject.astype(str) + "_" + d.electrode_idx.astype(str) + "_" +
    d.phoneme_pair.astype(str) + "_" + d.word_end.astype(str)
)

anchor = (
    d.query("resampled == resampled_anchor")
    .set_index("cell")["diff"].rename("anchor_diff").reset_index()
)
assert anchor.cell.is_unique, "more than one anchor row per cell; merge would duplicate rows"

d = d.merge(anchor, on="cell", how="left", validate="many_to_one")
d["anchor_diff_sign"] = np.sign(d["anchor_diff"])
d["diff_sign_corrected"] = d["diff"] * d["anchor_diff_sign"]

# %%
# hypothesis: late perceptual effects are *gradiently* engaged across the spectrum
# more for highly ambiguous inputs than for moderately ambiguous inputs
# estimate a regression relating distance (in acoustic steps) from the peak perceptual
# effect to the scalar perceptual effect


rng = np.random.default_rng(0)
h = (
    late_behav_hga_df.assign(
        cell=lambda x: x.subject.astype(str) + "_" + x.electrode_idx.astype(str) + "_" + x.phoneme_pair.astype(str) + "_" + x.word_end.astype(str)
    )
).reset_index(drop=True)  # concat left duplicate indices

def step_diff(d):  # mean HGA(report 1) - mean HGA(report 0), per cell x step
    m = d.groupby(["cell", "resampled_anchor", "resampled", BEHAV]).hga_raw.mean().unstack(BEHAV)
    return (m.iloc[:, 1] - m.iloc[:, 0]).dropna().rename("diff").reset_index()

strata = h.groupby(["cell", "resampled", BEHAV])

res = []
for _ in trange(50):
    half = strata.hga_raw.transform(lambda x: rng.permutation(len(x)) % 2 == 0).astype(bool)
    sel, ev = step_diff(h[half]), step_diff(h[~half])
    a = sel.query("resampled == resampled_anchor").set_index("cell")  # anchor + sign from half A
    e = ev.join(a[["resampled", "diff"]].rename(columns={"resampled": "anchor", "diff": "adiff"}), on="cell", how="inner")
    e["dist"] = (e.resampled - e.anchor).abs()
    e["y"] = e["diff"] * np.sign(e.adiff)  # evaluated on held-out half B

    # # lmer
    # f = smf.mixedlm("y ~ dist", e, groups=e.cell).fit()
    # res.append((f.params["dist"], f.tvalues["dist"]))

    # OLS
    codes = e.cell.astype("category").cat.codes
    f = smf.ols("y ~ dist", e).fit(cov_type="cluster", cov_kwds={"groups": codes})
    res.append((f.params["dist"], f.tvalues["dist"]))

res = pd.DataFrame(res, columns=["slope", "z"])
print(res.describe().loc[["mean", "std", "min", "max"]])

# %%
# # Is the late perceptual effect graded? Test whether the report effect shrinks with
# # acoustic distance from the step where it peaks (report x distance interaction).
# # Split-half: the anchor step and effect sign come from half A; the effect is evaluated on half B.
# # Cell x step fixed effects (via within-cell-step demeaning) absorb the acoustic gradient.

# import numpy as np
# import pandas as pd
# import statsmodels.formula.api as smf
# from tqdm.auto import trange

# BEHAV = "behavior_dummy_forced"
# N_SPLIT = 20      # splits averaged per estimate
# N_NULL = 50 # DEV 200      # label shuffles for the null
# DROP_ANCHOR = False   # robustness: drop dist == 0 rows from the evaluation half

# rng = np.random.default_rng(0)

# h = late_behav_hga_df.reset_index(drop=True).assign(
#     cell=lambda x: (x.subject.astype(str) + "_" + x.electrode_idx.astype(str) + "_"
#                     + x.phoneme_pair.astype(str) + "_" + x.word_end.astype(str)),
#     report=lambda x: x[BEHAV].astype(int),
# )
# h["hga_z"] = h.groupby("cell").hga_raw.transform(lambda v: (v - v.mean()) / v.std())
# h["cell_step"] = h.cell + "_" + h.resampled.astype(str)


# def one_split(df):
#     # split trials in half within cell x step x report
#     half = (df.groupby(["cell", "resampled", "report"]).hga_z
#               .transform(lambda x: rng.permutation(len(x)) % 2 == 0).astype(bool))
#     A, B = df[half], df[~half]

#     # half A: anchor = step with largest |report difference|; sign = its direction
#     m = A.groupby(["cell", "resampled", "report"]).hga_z.mean().unstack("report").dropna()
#     d = (m[1] - m[0]).rename("diff").reset_index()
#     anchor = d.loc[d.groupby("cell")["diff"].apply(lambda s: s.abs().idxmax())].set_index("cell")

#     # half B: align report to the anchor sign, compute distance
#     B = B.join(anchor[["resampled", "diff"]].rename(columns={"resampled": "anchor", "diff": "adiff"}),
#                on="cell", how="inner")
#     B = B.assign(
#         dist=lambda x: (x.resampled - x.anchor).abs(),
#         r=lambda x: (2 * x.report - 1) * np.sign(x.adiff),   # +1 = report with higher HGA at anchor
#     )
#     if DROP_ANCHOR:
#         B = B[B.dist > 0]

#     # cell x step fixed effects via demeaning (removes the acoustic gradient)
#     g = B.groupby("cell_step")
#     B = B.assign(
#         y=B.hga_z - g.hga_z.transform("mean"),
#         r_dm=B.r - g.r.transform("mean"),
#     )
#     B["r_dist"] = B.r_dm * B.dist
#     B = B[B.r_dm != 0]   # drop cell-steps with only one report in half B

#     f = smf.ols("y ~ 0 + r_dm + r_dist", B).fit(
#         cov_type="cluster", cov_kwds={"groups": B.cell.astype("category").cat.codes})
#     return f.params["r_dist"], f.params["r_dm"]


# def estimate(df):
#     out = np.array([one_split(df) for _ in range(N_SPLIT)])
#     return out.mean(0)   # (interaction slope, report effect at the anchor)


# # observed
# slope_obs, report_obs = estimate(h)

# # null: shuffle reports within cell x step, rerun the whole pipeline
# null = []
# for _ in trange(N_NULL):
#     hs = h.copy()
#     hs["report"] = hs.groupby("cell_step").report.transform(lambda x: rng.permutation(x.values))
#     null.append(estimate(hs)[0])
# null = np.array(null)

# p = (np.sum(null <= slope_obs) + 1) / (N_NULL + 1)   # one-sided: slope < 0 predicted
# print(f"report effect at anchor: {report_obs:.3f}")
# print(f"report x distance slope: {slope_obs:.3f}  (null mean {null.mean():.3f}, sd {null.std():.3f}), p = {p:.3f}")

# %%
# Graded perceptual effect: does the held-out report difference shrink with
# distance from the peak step? One mixed model: y ~ dist + (1 | site).

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BEHAV = "behavior_dummy_forced"
N_SPLITS = 20

h = late_behav_hga_df.reset_index(drop=True).assign(
    cell=lambda x: (x.subject.astype(str) + "_" + x.electrode_idx.astype(str) + "_"
                    + x.phoneme_pair.astype(str) + "_" + x.word_end.astype(str)),
    report=lambda x: x[BEHAV].astype(int),
)
h["hga_z"] = h.groupby("cell").hga_raw.transform(lambda v: (v - v.mean()) / v.std())


def report_diff(df):
    m = df.groupby(["cell", "subject", "electrode_idx", "word_end", "smin", "smax",
                    "resampled", "report"]).hga_z.mean().unstack("report").dropna()
    return (m[1] - m[0]).rename("diff").reset_index()


def held_out_diffs(seed):
    rng = np.random.default_rng(seed)
    half = (h.groupby(["cell", "subject", "electrode_idx", "word_end", "smin", "smax",
                       "resampled", "report"]).hga_z
              .transform(lambda x: rng.permutation(len(x)) % 2 == 0).astype(bool))
    dA, dB = report_diff(h[half]), report_diff(h[~half])

    # anchor and sign from half A; evaluate on half B
    anchor = dA.loc[dA.groupby("cell")["diff"].apply(lambda s: s.abs().idxmax())].set_index("cell")
    dB = dB.join(anchor[["resampled", "diff"]].rename(columns={"resampled": "anchor", "diff": "adiff"}),
                 on="cell", how="inner")
    dB["dist"] = (dB.resampled - dB.anchor).abs()
    dB["y"] = dB["diff"] * np.sign(dB.adiff)
    return dB


# main result: one split
d = held_out_diffs(seed=0)
fit = smf.mixedlm("y ~ dist", d, groups=d.cell).fit()
print(fit.summary().tables[1].loc[["Intercept", "dist"]])

# robustness: slope across other splits
slopes = [smf.mixedlm("y ~ dist", (dd := held_out_diffs(s)), groups=dd.cell).fit().params["dist"]
          for s in range(1, N_SPLITS + 1)]
print(f"slope across {N_SPLITS} splits: median {np.median(slopes):.3f}, range [{min(slopes):.3f}, {max(slopes):.3f}]")

# %%
# main curve: mean held-out report difference by distance from peak, across sites
site_curve = d.groupby(["cell", "dist"]).y.mean().reset_index()
curve = site_curve.groupby("dist").y.agg(["mean", "sem", "size"])

f, ax = plt.subplots(figsize=(2, 2), **SUBPLOTS_KWARGS)

ax.set_xticks([0, 1, 2, 3])

# # per-site lines (faint)
# for _, g in site_curve.groupby("cell"):
#     ax.plot(g.dist, g.y, color="gray", alpha=0.15, lw=0.8)

# population mean ± SEM
ax.errorbar(curve.index, curve["mean"], yerr=curve["sem"],
            marker="o", color=F_TYPE.colors["perceptual"], zorder=3)

# # mixed-model fit line
# xs = np.array([0, curve.index.max()])
# ax.plot(xs, fit.params["Intercept"] + fit.params["dist"] * xs, color="C3", lw=1.5)

ax.axhline(0, color="gray", ls="--", lw=1)
ax.set_xlabel("Distance from\npeak step")
ax.set_ylabel("Perceptual\neffect\n($z$)", rotation=0, labelpad=15, y=0.45, va="center")
# for dist, row in curve.iterrows():
#     ax.annotate(f"n={int(row['size'])}", (dist, row["mean"]), textcoords="offset points",
#                 xytext=(5, 5), fontsize=7)

sns.despine(ax=ax)

f.savefig(FIG_DIR / "late_perceptual-graded_effect.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# def site_fit(g):
#     if g.dist.nunique() < 2:
#         return pd.Series(dtype=float)
#     slope, icpt = np.polyfit(g.dist, g.y, 1)
#     r2 = np.corrcoef(g.dist, g.y)[0, 1] ** 2 if len(g) > 2 else np.nan
#     return pd.Series({"slope": slope, "r2": r2, "n_steps": len(g)})

# site_df = d.groupby(["cell", "subject", "electrode_idx", "word_end", "smin", "smax", "anchor"]).apply(site_fit).reset_index()

# plot_n = 5
# late_behav_hga_grouper = late_behav_hga_df.groupby(["subject", "electrode_idx", "word_end"])
# plot_df = site_df.sort_values("r2", ascending=False).query("n_steps >= 3")
# # plot at max 2 from any given subject
# # plot_df = plot_df.groupby("subject").head(2)
# for plot_row in plot_df.head(plot_n).itertuples():
#     f, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(3, 4))
#     # f, ax_bot = plt.subplots(1, 1, figsize=(3, 2))
#     # ax_top = f.add_subplot(111)
#     # ax_top.set_visible(False)

#     matched_n_star_plot_paper(
#         subject=plot_row.subject,
#         electrode_idx=plot_row.electrode_idx,
#         phoneme_pair=WORD_END_TO_PHONEME_PAIR[plot_row.word_end],
#         word_end=plot_row.word_end,
#         epochs_dict=epochs_dict,
#         qualifying_steps=[plot_row.anchor],
#         resampled_cmap=resampled_cmap,
#         plot_pod=True,
#         plot_phonemes=True,
#         axs=(ax_top, ax_bot),
#         textgrid_dir="textgrids",
#     )

#     ax_bot.set_title(f"{plot_row.subject} {plot_row.electrode_idx}")
#     tmin = plot_row.smin / epoch_sfreq + epoch_tmin
#     tmax = plot_row.smax / epoch_sfreq + epoch_tmin
#     ax_bot.axvspan(tmin, tmax, facecolor=F_PHASE.colors["late"], edgecolor="none", alpha=0.3)

#     site_step_df = late_behav_hga_grouper.get_group((plot_row.subject, plot_row.electrode_idx, plot_row.word_end))
#     steps = np.sort(site_step_df["resampled"].unique())

#     bottom_line_color = ax_bot.get_lines()[0].get_color()
#     inset_ax = ax_bot.inset_axes([0.6, 0.65, 0.35, 0.3])
#     sns.pointplot(data=site_step_df, x="resampled", y="hga_raw", order=steps,
#                     # we need to have hue here to enforce the ordering alignment with
#                     # linestyles. but we don't actually want hue differences so we use
#                     # a dummy palette
#                     hue=BEHAV, hue_order=[0, 1], palette=[bottom_line_color, bottom_line_color],
#                     linestyles=["-", "--"],
#                     dodge=0.2, markers=".", errorbar="se", legend=False, ax=inset_ax)
#     sns.despine(ax=inset_ax)
#     inset_ax.set_ylabel(None)
#     inset_ax.set_xlabel(None)
#     inset_ax.tick_params(axis="y", left=False, labelleft=False)
#     inset_ax.tick_params(axis="x", labelsize=6)
#     inset_ax.patch.set_alpha(0.5)

#     # highlight the top resampled row in the inset pointplot
#     resampled_anchor_value = (steps == plot_row.anchor).nonzero()[0][0]
#     inset_ax.axvspan(
#         resampled_anchor_value - 0.5, resampled_anchor_value + 0.5, color="gray", alpha=0.3
#     )

# %% [markdown]
# ## Explo: late but not early
#
# For sites that have a late response but not an early response, what is happening here?
#
# 1. Late->early transfers successfully. there is encoding in the early window but it is weak.

# %%
# .query("sig_uncorrected_late and early_to_early_mean < 0.6 and n_minority_early >= 8")
perc_check_df = (
    behav_earlylate_decoding_df
    .query("sig_uncorrected_late and n_minority_early >= 5")
    .sort_values("p_late")
)
perc_check_df

# %%
stats.wilcoxon(perc_check_df.late_to_early_mean, 0.5)

# %%
perc_check_w, perc_check_pval = stats.wilcoxon(perc_check_df.late_to_early_mean, perc_check_df.early_to_early_mean)

# %%
behav_variance = all_md.groupby(["subject", "word_end", "resampled"]).behavior_dummy_forced.value_counts().unstack().fillna(0)
behav_variance = behav_variance.div(behav_variance.sum(axis=1), axis=0)
behav_variance = behav_variance[0] * np.log(behav_variance[0] + 1e-10)
behav_variance = behav_variance.rename("behav_variance")

# %%
perc_check_df = pd.merge(perc_check_df, behav_variance, left_on=["subject", "word_end", "resampled_early"], right_index=True)

# %%
# ax = sns.scatterplot(data=check_df,
#     x="late_to_late_mean",
#     y="late_to_early_mean")
# ax.axhline(0.5, color="gray", linestyle="--")
# ax.axvline(0.5, color="gray", linestyle="--")

# %%
# examples 1: early performs very poorly and late transfers well
plot_exs1_df = perc_check_df.query("early_to_early_mean < 0.55 and late_to_early_mean > 0.7").sort_values("late_to_early_mean", ascending=False).head(10)
plot_exs1_df

# %%
# examples 2: early performs well; late transfers below chance (==> change of code to reflect early performing well)
plot_exs2_df = perc_check_df.query("early_to_early_mean > 0.7 and late_to_early_mean < 0.55").sort_values("late_to_early_mean", ascending=False).head(10)
plot_exs2_df

# %%
f, ax = plt.subplots(figsize=(2.65, 2), **SUBPLOTS_KWARGS)
dot_size = 15
ax = sns.scatterplot(data=perc_check_df,
    x="early_to_early_mean",
    y="late_to_early_mean",
    color=F_TYPE.colors["perceptual"],
    alpha=0.8, s=dot_size, rasterized=True)
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
ax.axline((0, 0), slope=1, color="gray", linestyle="--", alpha=0.5)
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)

# # shade region where we are declaring that early region does not encode
# # perceptual information
# # the point is that, in this vertical span, there are plenty of sites
# # that show positive transfer
# xlim = ax.get_xlim()
# ax.axvspan(xlim[0], 0.6, facecolor="gray", alpha=0.3, edgecolor="none")
# ax.set_xlim(xlim)

ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.xaxis.set_major_formatter(PercentFormatter(1))

# outline exs1 and exs2
highlight_ex1 = perc_check_df.query("subject == 'EC260' and electrode_idx == 91 and word_end == 'beneficial'")
ax.scatter(
    highlight_ex1["early_to_early_mean"],
    highlight_ex1["late_to_early_mean"],
    facecolor=F_TYPE.colors["perceptual"],
    edgecolor="red",
    lw=2,
    label="Exs1",
    s=dot_size
)
highlight_ex2 = perc_check_df.query("subject == 'EC287' and electrode_idx == 53 and word_end == 'bountiful'")
ax.scatter(
    highlight_ex2["early_to_early_mean"],
    highlight_ex2["late_to_early_mean"],
    facecolor=F_TYPE.colors["perceptual"],
    edgecolor="red",
    lw=2,
    label="Exs2",
    s=dot_size
)

sns.despine(ax=ax)

ax.set_yticks([.5, 1])
ax.set_xticks([.5, 1])

# Option 1: Fancy x/y
# _r.fancy_x(ax, [
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_post="decoder"),
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_pre="$\\rightarrow$", uncolored_text_post="window")
# ])
# _r.fancy_y(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"], uncolored_text_pre="Train", uncolored_text_post=","),
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_pre="Test"),
# ], bbox_to_anchor=(-0.25, 0.5))

# Option 2: schematic
# ax.set_xlabel(None)
# _r.add_transfer_icon(ax=ax, train="early", test="early", xy=(0.175, -0.2))
# ax.set_ylabel(None)
# _r.add_transfer_icon(ax=ax, train="late", test="early", xy=(-0.25, 0.15))

# Option 3: simple text labels
ax.set_xlabel("Train early, test early")
ax.set_ylabel("Train late,\ntest early", rotation=0, labelpad=25, va="center")

f = plt.gcf()
f.savefig(FIG_DIR / "late_perceptual-transfer_to_early.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# Histogram of y - x for acoustic and perceptual
merged_check_df = pd.concat([
    perc_check_df.assign(type="Perceptual"),
    ac_check_df.assign(type="Acoustic"),
])
merged_check_df["late_minus_early"] = merged_check_df["late_to_early_mean"] - merged_check_df["early_to_early_mean"]

g = sns.displot(data=merged_check_df, x="late_minus_early", lw=0.5,
                hue="type", palette=F_TYPE.label_colors, hue_order=F_TYPE.label_order,
                # kind="kde", fill=True, aspect=2, height=2)
                kind="hist", bins=20, stat="proportion", common_norm=False,
                aspect=1.85, height=1.75)
g.ax.axvline(0, color="black", linestyle="--")
g.legend.set_title(None)
g.legend.set_bbox_to_anchor((0.43, 0.65))
g.set_axis_labels(r"Late$\rightarrow$early transfer improvement", "Proportion")

# plot significance markers at the peak bin of each hue
edges = np.histogram_bin_edges(merged_check_df["late_minus_early"], bins=20)

for t, _sub_df in merged_check_df.groupby("type"):
    counts, _ = np.histogram(_sub_df["late_minus_early"], bins=edges)
    i = counts.argmax()
    mode_val = (edges[i] + edges[i + 1]) / 2   # center of the highest-proportion bin
    if t == "Perceptual":
        pval = perc_check_pval
        y_pos = 0.85
        x_shift = 0.04
    elif t == "Acoustic":
        pval = ac_check_pval
        y_pos = 1.0
        x_shift = 0
    else:
        raise ValueError(f"Unexpected type: {t}")
    g.ax.text(mode_val + x_shift, y_pos, _r.get_significance_stars(pval),
              fontsize=8,
              transform=blended_transform_factory(g.ax.transData, g.ax.transAxes),
              va="bottom", ha="center", color=F_TYPE.label_colors[t])

g.savefig(FIG_DIR / "transfer_improvement-late_to_early.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(g.fig)

# %%
# g = sns.jointplot(data=check_df,
#     x="early_to_early_mean",
#     y="late_to_early_mean",
#     height=5)
# g.ax_marg_x.axvline(0.5, color="gray", linestyle="--")
# g.ax_marg_y.axhline(0.5, color="gray", linestyle="--")
# g.ax_joint.axhline(0.5, color="gray", linestyle="--")
# g.ax_joint.axvline(0.5, color="gray", linestyle="--")
# g.ax_joint.axline((0, 0), slope=1, color="gray", linestyle="--")
# g.set_axis_labels("Early -> early generalization", "Late -> early generalization")
# # ax.axhline(0.5, color="gray", linestyle="--")
# # ax.axvline(0.5, color="gray", linestyle="--")

# %%
# for _, row in plot_exs1_df.iterrows():
#     f, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(3, 4))
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)
#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         qualifying_steps=[row.resampled_late],
#         axs=(ax_top, ax_bot),
#         resampled_cmap=resampled_cmap,
#         **gallery_kwargs,
#     )
#     f.suptitle(f"{row.subject} {row.electrode_idx}", y=1.01)

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     for ax in [ax_top, ax_bot]:
#         ax.axvspan(tmin_early, tmax_early, color=F_PHASE.colors["early"], alpha=0.3)
#         ax.axvspan(tmin_late, tmax_late, color=F_PHASE.colors["late"], alpha=0.3)

# %%
# for _, row in plot_exs2_df.iterrows():
#     f, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(3, 4))
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)
#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         qualifying_steps=[row.resampled_late],
#         axs=(ax_top, ax_bot),
#         resampled_cmap=resampled_cmap,
#         **gallery_kwargs,
#     )
#     f.suptitle(f"{row.subject} {row.electrode_idx}", y=1.01)

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     for ax in [ax_top, ax_bot]:
#         ax.axvspan(tmin_early, tmax_early, color=F_PHASE.colors["early"], alpha=0.3)
#         ax.axvspan(tmin_late, tmax_late, color=F_PHASE.colors["late"], alpha=0.3)

# %%
plot_both_rows = check_df.query("subject == 'EC243' and electrode_idx == 102")
if len(plot_both_rows) == 2:
    f, axs = plt.subplots(2, 2, figsize=(8, 6))
    ref_row = plot_both_rows.iloc[0]
    if plot_both_rows.resampled_early.nunique() > 1:
        print("WARNING resampled not matched between word-ends -- interpret with caution")

    for i, word_end in enumerate(plot_both_rows.word_end.unique()):
        ax_top, ax_bot = axs[:, i]
        matched_n_star_plot_paper(
            subject=ref_row.subject,
            electrode_idx=ref_row.electrode_idx,
            phoneme_pair=ref_row.phoneme_pair,
            word_end=word_end,
            qualifying_steps=[ref_row.resampled_late],
            axs=(ax_top, ax_bot),
            resampled_cmap=resampled_cmap,
            **gallery_kwargs,
        )

        tmin_early, tmax_early = ref_row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
        tmin_late, tmax_late = ref_row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

        for ax in [ax_top, ax_bot]:
            ax.axvspan(tmin_early, tmax_early, color=F_PHASE.colors["early"], alpha=0.3)
            ax.axvspan(tmin_late, tmax_late, color=F_PHASE.colors["late"], alpha=0.3)

    print(plot_both_rows[["word_end", "resampled_early", "early_to_early_mean", "late_to_early_mean"]])

# %% [markdown]
# ### Early--late trial correlation
#
# TODO this is a good first draft but we can get many more control electrodes if we don't draw from `behav_earlylate_decoding_df`. That's already filtered to have the relevant balance of trials across behavioral reports. If we're just looking for a control population that doesn't show a behavioral effect or doesn't clearly show a behavioral effect, we can get a lot more by zooming out. anyway we have the relevant outcome pretty clearly as-is, but it could be made stronger

# %%
sample_size_clause = "n_minority_early >= 4"
perc_df = (
    behav_earlylate_decoding_df
    .query(f"sig_uncorrected_late and {sample_size_clause}")
    .assign(site_type="perceptual")
)
    
# control: clearly no late perceptual effect, same subjects/pairs as the perceptual sites
ctrl1_df = (
    behav_earlylate_decoding_df
    .query(f"not sig_uncorrected_late and p_late > 0.2 and {sample_size_clause}")
    .merge(perc_df[["subject", "phoneme_pair"]].drop_duplicates(), on=["subject", "phoneme_pair"])
    .assign(site_type="control1")
)

ctrl2_df = (
    acoustic_earlylate_decoding_df
    .query(f"sig_uncorrected_late")
    .merge(perc_df[["subject", "phoneme_pair"]].drop_duplicates(), on=["subject", "phoneme_pair"])
    .assign(site_type="control2")
)

# don't let an electrode serve as its own control
perc_elecs = perc_df[["subject", "electrode_idx"]].drop_duplicates()
ctrl_df = (
    # DEV skip ctrl1_df
    pd.concat([ctrl2_df], ignore_index=True)
    .merge(perc_elecs, on=["subject", "electrode_idx"], how="left", indicator=True)
    .query("_merge == 'left_only'")
    .drop(columns="_merge")
)

corr_check_df = pd.concat([perc_df, ctrl_df], ignore_index=True).sort_values("p_late")
print(corr_check_df.site_type.value_counts())

# %%
BEHAV = "behavior_dummy_forced"
STEP_COL = "resampled_late"
SITE_KEYS = ["subject", "electrode_idx", "site_type", "phoneme_pair", "word_end"]

trial_rows = []

for _, row in tqdm(corr_check_df.iterrows(), total=len(corr_check_df)):
    data_i = epoch_data[row.subject]
    md_i = epochs_dict[row.subject].metadata

    if pd.isna(row[STEP_COL]):
        # this is an acoustic effect
        mask = ((md_i.word_end == row.word_end) & md_i.resampled.isin([1, 6])).to_numpy()
    else:
        mask = ((md_i.word_end == row.word_end) & (md_i.resampled == row[STEP_COL])).to_numpy()
    if not mask.any():
        continue

    x = data_i[mask, int(row.electrode_idx)]          # trials x time

    es, ee = int(row.smin_early), int(row.smax_early)
    ls, le = int(row.smin_late), int(row.smax_late)

    trial_rows.append(pd.DataFrame({
        "subject": row.subject,
        "electrode_idx": row.electrode_idx,
        "site_type": row.site_type,
        "phoneme_pair": row.phoneme_pair,
        "word_end": row.word_end,
        "resampled": row[STEP_COL] if not pd.isna(row[STEP_COL]) else md_i.loc[mask, "resampled"].to_numpy(),
        "epoch_idx": md_i.index[mask],
        BEHAV: md_i.loc[mask, BEHAV].to_numpy(),
        "hga_early": x[:, es:ee + 1].mean(-1),
        "hga_late": x[:, ls:le + 1].mean(-1),
    }))

trial_df = pd.concat(trial_rows, ignore_index=True)

# drop outlier trials: |z| >= 3 within site, early or late
for col in ["hga_early", "hga_late"]:
    z = trial_df.groupby(SITE_KEYS)[col].transform(lambda v: (v - v.mean()) / v.std())
    drop = z.abs() >= 3
    print(f"Dropping {drop.sum()} trials with outlier {col}")
    trial_df = trial_df[~drop]

trial_df = trial_df.reset_index(drop=True)
trial_df["lexical_evidence"] = (trial_df.word_end.str[0] != trial_df.phoneme_pair.str[0]).astype(int)

# %%
# filter to just those cells with effects at both word-ends, whose behavior shows clear ganong
filt_trial_df = trial_df.groupby(["subject", "site_type", "electrode_idx", "phoneme_pair"]).filter(lambda xs: xs.word_end.nunique() == 2)
filt_trial_df["supercell"] = filt_trial_df["subject"].astype(str) + "_" + filt_trial_df["phoneme_pair"].astype(str)
print("Total cells: ", filt_trial_df.groupby(["subject", "site_type", "electrode_idx", "phoneme_pair"]).ngroups)

# %%
# # visual check: is there a ganong effect here?
# filt_behav_df = pd.merge(
#     all_md,
#     filt_trial_df[["subject", "phoneme_pair"]].drop_duplicates(),
#     on=["subject", "phoneme_pair"],
#     how="inner"
# )
# filt_behav_df["supercell"] = filt_behav_df["subject"].astype(str) + "_" + filt_behav_df["phoneme_pair"].astype(str)
# sns.catplot(data=filt_behav_df, x="resampled", y="behavior_dummy_forced",
#             kind="point", hue="lexical_evidence", col="supercell", col_wrap=3)

# %%
# before looking to congruent/incongruent, just evaluate overall early--late correlation
cell = ["subject", "electrode_idx", "site_type", "phoneme_pair", "word_end", "resampled"]
rows = []
for k, d in trial_df.groupby(cell):
    if len(d) < 8:          # whatever minimum you're comfortable with
        continue
    r, p = stats.spearmanr(d.hga_early, d.hga_late)
    rows.append(dict(zip(cell, k), n=len(d), r=r, p=p))
corr_df = pd.DataFrame(rows)
corr_df["z"] = np.arctanh(corr_df["r"])

# %%
g = sns.catplot(data=corr_df.reset_index(), x="r", hue="site_type",
                kind="box", aspect=2, height=2)
g.set_axis_labels("Early–late correlation")

stats.mannwhitneyu(corr_df.query("site_type == 'control2'").z,
                   corr_df.query("site_type == 'perceptual'").z)

# %%
rows = []
for (subject, elec, site_type, pair, resampled), d in filt_trial_df.groupby(["subject", "electrode_idx", "site_type", "phoneme_pair", "resampled"]):
    if d.word_end.nunique() != 2:
        continue

    report = d.behavior_dummy_forced
    report_counts = report.value_counts().reindex([0, 1], fill_value=0)
    if report_counts.max() - report_counts.min() < 1:
        print(f"Skipping {subject}, {elec}, {pair}, {resampled} due to insufficient report count difference")
        continue
    majority = report.mode()[0]

    # congruent ending: the one with the higher rate of the majority report
    rate = d.groupby("word_end").behavior_dummy_forced.apply(lambda r: (r == majority).mean())
    congruent_end = rate.idxmax()

    for cond, dd in d.groupby(d.word_end == congruent_end):
        r, p = stats.spearmanr(dd.hga_early, dd.hga_late)
        rows.append(dict(subject=subject, electrode_idx=elec, site_type=site_type,
                         phoneme_pair=pair,
                         resampled=resampled, congruent=cond, n=len(dd), r=r, p=p))

corr_df = pd.DataFrame(rows)
corr_wide = corr_df.pivot_table(index=["subject", "electrode_idx", "site_type", "phoneme_pair", "resampled"],
                                columns="congruent", values="r")
corr_wide["diff"] = corr_wide[True] - corr_wide[False]   # option 2 predicts > 0

n_wide = corr_df.pivot_table(index=["subject", "electrode_idx", "site_type", "phoneme_pair", "resampled"],
                             columns="congruent", values="n")

corr_wide["z_congruent"] = np.arctanh(corr_wide[True])
corr_wide["z_incongruent"] = np.arctanh(corr_wide[False])
# Spearman SE approximation (Fieller et al.): sqrt(1.06 / (n - 3))
se = np.sqrt(1.06 / (n_wide[True] - 3) + 1.06 / (n_wide[False] - 3))

corr_wide["z_diff"] = corr_wide["z_congruent"] - corr_wide["z_incongruent"]
corr_wide["p_diff"] = 2 * stats.norm.sf(np.abs(corr_wide["z_diff"] / se))

corr_wide["site_type_label"] = corr_wide.index.get_level_values("site_type").map({"control2": "Acoustic", "perceptual": "Perceptual"})

# %%
corr_wide

# %%
f, ax = plt.subplots(figsize=(2.5, 2.1), **SUBPLOTS_KWARGS)
_palette = {"perceptual": F_TYPE.colors["perceptual"], "control1": "gray", "control2": F_TYPE.colors["acoustic"]}
sns.scatterplot(data=corr_wide, x=True, y=False,
                hue="site_type", palette=_palette, alpha=0.7, s=15,
                legend=False, ax=ax)
ax.axline((0, 0), slope=1, color="gray", ls="--", alpha=0.5)
# ax.set_xlim(-0.18, 0.95)
# ax.set_ylim(-0.18, 0.95)
ax.set_xticks([0, 0.8])
ax.set_yticks([0, 0.8])
sns.despine(ax=ax)
ax.set_xlabel("Early–late correlation\n(congruent trial)")
ax.set_ylabel("Early–late\ncorrelation\n(incongruent\ntrial)",
              rotation=0, labelpad=25, y=0.55, va="center")

def add_median_crosshairs(ax, df, x_col=True, y_col=False, group_col="site_type",
                          palette=None, order=None, n_boot=2000, ci=95, seed=0,
                          marker="D", ms=6, lw=1.6):
    """Overlay each group's (median x, median y) with bootstrap CI crosshairs."""
    rng = np.random.default_rng(seed)
    order = order or list(palette)
    lo_q, hi_q = (100 - ci) / 2, 100 - (100 - ci) / 2
    out = {}
    for g in order:
        gdf = df[df[group_col] == g]
        # bool column names (True/False) can't go in a list index -- pandas reads it as a mask
        xy = np.column_stack([gdf[x_col].to_numpy(float), gdf[y_col].to_numpy(float)])
        xy = xy[~np.isnan(xy).any(axis=1)]
        if len(xy) == 0:
            continue
        med = np.median(xy, axis=0)
        boot = np.median(xy[rng.integers(0, len(xy), (n_boot, len(xy)))], axis=1)
        (xlo, ylo), (xhi, yhi) = np.percentile(boot, [lo_q, hi_q], axis=0)
        c = palette[g]
        ax.plot([xlo, xhi], [med[1]] * 2, color=c, lw=lw, zorder=10, solid_capstyle="butt")
        ax.plot([med[0]] * 2, [ylo, yhi], color=c, lw=lw, zorder=10, solid_capstyle="butt")
        ax.plot(*med, marker=marker, ms=ms, color=c, mec="white", mew=0.8, zorder=11)
        out[g] = dict(n=len(xy), median=med, ci_x=(xlo, xhi), ci_y=(ylo, yhi))
    return out

_stats = add_median_crosshairs(ax, corr_wide.reset_index(), palette=_palette)

f.savefig(FIG_DIR / "late_perceptual-early_late_correlation.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
corr_wide.groupby("site_type")[True].mean()

# %%
g = sns.catplot(data=corr_wide.reset_index(), x=True, hue="site_type",
                kind="box", aspect=2.5, height=2)
g.set_axis_labels("Early–late HGA correlation")

stats.mannwhitneyu(corr_wide.xs("perceptual", level="site_type")[True],
                   corr_wide.xs("control2", level="site_type")[True])

# %%
corr_test_results = corr_wide.groupby("site_type_label").apply(lambda xs: pd.Series(stats.wilcoxon(xs.z_congruent, xs.z_incongruent), index=["statistic", "pvalue"]))
corr_test_results

# %%
_plot_df = corr_wide.reset_index() \
    .melt(id_vars=["subject", "electrode_idx", "phoneme_pair", "site_type_label"],
          value_vars=[True, False])#["z_congruent", "z_incongruent"])

f, ax = plt.subplots(figsize=(4, 2), **SUBPLOTS_KWARGS)
sns.barplot(data=_plot_df.assign(congruent_label=lambda xs: xs.congruent.map({True: "Real-word\ntrials", False: "Nonword\ntrials"})),
            x="site_type_label", order=F_TYPE.label_order,
            y="value", hue="congruent_label", ax=ax)
sns.move_legend(ax, "center left", bbox_to_anchor=(1, 0.6), title=None, frameon=False)
sns.despine(ax=ax)
ax.set_xlabel(None)
ax.set_ylabel("Early–late\nHGA\ncorrelation", rotation=0, labelpad=30, va="center")

ymax, ymin = ax.get_ylim()
yspan = ymax - ymin
_tick = 0.03
for xi, lab in enumerate(t.get_text() for t in ax.get_xticklabels()):
    if lab not in corr_test_results.index:
        continue
    bars = [c[xi] for c in ax.containers]
    xs = np.array([b.get_x() + b.get_width() / 2 for b in bars])
    tops = [b.get_height() for b in bars]
    tops += [np.nanmax(l.get_ydata()) for l in ax.lines
             if len(l.get_xdata()) and np.isclose(l.get_xdata()[0], xs).any()]
    y = max(tops) - 0.05 * yspan
    ax.plot([xs.min(), xs.min(), xs.max(), xs.max()],
              [y, y - _tick * yspan, y - _tick * yspan, y], color="k", lw=0.8)
    ax.text(xs.mean(), y - _tick * yspan, _r.get_significance_stars(corr_test_results.loc[lab, "pvalue"]),
              ha="center", va="bottom", fontsize=8)

f.savefig(FIG_DIR / "early_late_correlation.pdf", **PDF_SAVEFIG_KWARGS_NEW)


# %%
def paired_slope(ax, df, x_col=True, y_col=False, group_col="site_type",
                 order=("perceptual", "control2"), palette=None, group_labels=None,
                 cond_labels=("Cong.", "Incong."), width=0.6, gap=0.9,
                 shade_by_direction=True, n_boot=2000, ci=95, seed=0,
                 line_kw=None, median_kw=None):
    """One column-pair per group; a thin line per electrode from x_col to y_col,
    plus a thick group-median line with bootstrap CIs at each end."""
    rng = np.random.default_rng(seed)
    line_kw = {"lw": 0.6, "alpha": 0.45, **(line_kw or {})}
    median_kw = {"lw": 2.2, "zorder": 5, **(median_kw or {})}
    group_labels = group_labels or {g: g for g in order}
    lo_q, hi_q = (100 - ci) / 2, 100 - (100 - ci) / 2

    xticks, xticklabels = [], []
    for i, g in enumerate(order):
        gdf = df[df[group_col] == g]
        # bool column names (True/False) can't go in a list index -- pandas reads it as a mask
        sub = np.column_stack([gdf[x_col].to_numpy(float), gdf[y_col].to_numpy(float)])
        sub = sub[~np.isnan(sub).any(axis=1)]
        if len(sub) == 0:
            continue
        x0 = i * (width + gap)
        x1 = x0 + width
        c = palette[g]

        for a, b in sub:
            if shade_by_direction:
                kw = {**line_kw, "alpha": line_kw["alpha"] if b < a else line_kw["alpha"] * 0.4}
            else:
                kw = line_kw
            ax.plot([x0, x1], [a, b], color=c, **kw)

        med = np.median(sub, axis=0)
        boot = np.median(sub[rng.integers(0, len(sub), (n_boot, len(sub)))], axis=1)
        lo, hi = np.percentile(boot, [lo_q, hi_q], axis=0)
        ax.plot([x0, x1], med, color=c, **median_kw)
        ax.vlines([x0, x1], lo, hi, color=c, lw=median_kw["lw"] * 0.6, zorder=5)
        ax.scatter([x0, x1], med, color=c, s=14, zorder=6, edgecolor="white", lw=0.5)

        ax.text((x0 + x1) / 2, 1.02, f"{group_labels[g]}\n(n={len(sub)})",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=c, fontsize="small")
        xticks += [x0, x1]
        xticklabels += list(cond_labels)

    ax.axhline(0, color="gray", ls=":", lw=0.8, zorder=0)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize="small")
    ax.set_xlim(-0.35 * width, xticks[-1] + 0.35 * width)
    return ax

f, ax = plt.subplots(figsize=(3, 2), **SUBPLOTS_KWARGS)
paired_slope(ax, corr_wide.reset_index(),
             order=("perceptual", "control2"),
             palette={"perceptual": F_TYPE.colors["perceptual"], "control2": F_TYPE.colors["acoustic"]},
             group_labels={"perceptual": "Perceptual", "control2": "Acoustic"})
ax.set_yticks([0, 0.8])
ax.set_ylabel("Early–late\ncorrelation", rotation=0, labelpad=12, y=0.5, va="center", ha="right")
sns.despine(ax=ax)

# %% [markdown]
# ### Explo: late acoustic but not early

# %%
ac_check_df = (
    acoustic_earlylate_decoding_df
    .query("sig_uncorrected_late")
    .sort_values("p_late")
)
ac_check_df

# %%
stats.wilcoxon(ac_check_df.late_to_early_mean, 0.5)

# %%
ac_check_w, ac_check_pval = stats.wilcoxon(ac_check_df.late_to_early_mean, ac_check_df.early_to_early_mean)

# %%
# examples 1: early performs very poorly and late transfers well
plot_ac_exs1_df = ac_check_df.query("early_to_early_mean < 0.5 and late_to_early_mean > 0.65").sort_values("late_to_early_mean", ascending=False).head(10)
plot_ac_exs1_df

# %%
# examples 2: early performs well; late transfers below chance (==> change of code to reflect early performing well)
plot_ac_exs2_df = ac_check_df.query("early_to_early_mean > 0.7 and late_to_early_mean < 0.3").sort_values("early_to_early_mean", ascending=False).head(10)
plot_ac_exs2_df

# %%
f, ax = plt.subplots(figsize=(2.65, 2), **SUBPLOTS_KWARGS)
dot_size = 15
ax = sns.scatterplot(data=ac_check_df,
    x="early_to_early_mean",
    y="late_to_early_mean",
    color=F_TYPE.colors["acoustic"],
    alpha=0.8, s=dot_size, rasterized=True)
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
ax.axline((0, 0), slope=1, color="gray", linestyle="--", alpha=0.5)
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)

ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.xaxis.set_major_formatter(PercentFormatter(1))

# # outline exs1 and exs2
# ax.scatter(
#     plot_ac_exs1_df["early_to_early_mean"],
#     plot_ac_exs1_df["late_to_early_mean"],
#     facecolor=F_TYPE.colors["acoustic"],
#     edgecolor="red",
#     lw=2,
#     label="Exs1"
# )
# ax.scatter(
#     plot_ac_exs2_df["early_to_early_mean"],
#     plot_ac_exs2_df["late_to_early_mean"],
#     facecolor=F_TYPE.colors["acoustic"],
#     edgecolor="yellow",
#     lw=2,
#     label="Exs2"
# )

sns.despine(ax=ax)

ax.set_yticks([0, .5, 1])
ax.set_xticks([0, .5, 1])

# Option 1: Fancy x/y
# _r.fancy_x(ax, [
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_post="decoder"),
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_pre="$\\rightarrow$", uncolored_text_post="window")
# ])
# _r.fancy_y(ax, [
#     _r.swatched_label("Late", F_PHASE.colors["late"], uncolored_text_pre="Train", uncolored_text_post=","),
#     _r.swatched_label("Early", F_PHASE.colors["early"], uncolored_text_pre="Test"),
# ], bbox_to_anchor=(-0.25, 0.5))

# Option 2: schematic
# ax.set_xlabel(None)
# _r.add_transfer_icon(ax=ax, train="early", test="early", xy=(0.175, -0.2))
# ax.set_ylabel(None)
# _r.add_transfer_icon(ax=ax, train="late", test="early", xy=(-0.25, 0.15))

# Option 3: simple text labels
ax.set_xlabel("Train early, test early")
ax.set_ylabel("Train late,\ntest early", rotation=0, labelpad=25, va="center")

f = plt.gcf()
f.savefig(FIG_DIR / "late_acoustic-transfer_to_early.pdf", **PDF_SAVEFIG_KWARGS_NEW)
plt.close(f)

# %%
# for _, row in plot_ac_exs1_df.iterrows():
#     f, ax_top = plt.subplots(figsize=(3, 3))
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)
#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         qualifying_steps=[3],
#         axs=(ax_top, dummy_ax),
#         resampled_cmap=resampled_cmap,
#         **gallery_kwargs,
#     )
#     f.suptitle(f"{row.subject} {row.electrode_idx}", y=1.01)

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     for ax in [ax_top]:
#         ax.axvspan(tmin_early, tmax_early, color=F_PHASE.colors["early"], alpha=0.3)
#         ax.axvspan(tmin_late, tmax_late, color=F_PHASE.colors["late"], alpha=0.3)

# %%
# for _, row in plot_ac_exs2_df.iterrows():
#     f, ax_top = plt.subplots(figsize=(3, 3))
#     dummy_ax = f.add_subplot(111)
#     dummy_ax.set_visible(False)
#     matched_n_star_plot_paper(
#         subject=row.subject,
#         electrode_idx=row.electrode_idx,
#         phoneme_pair=row.phoneme_pair,
#         word_end=row.word_end,
#         qualifying_steps=[3],
#         axs=(ax_top, dummy_ax),
#         resampled_cmap=resampled_cmap,
#         **gallery_kwargs,
#     )
#     f.suptitle(f"{row.subject} {row.electrode_idx}", y=1.01)

#     tmin_early, tmax_early = row[["smin_early", "smax_early"]] / epoch_sfreq + epoch_tmin
#     tmin_late, tmax_late = row[["smin_late", "smax_late"]] / epoch_sfreq + epoch_tmin

#     for ax in [ax_top]:
#         ax.axvspan(tmin_early, tmax_early, color=F_PHASE.colors["early"], alpha=0.3)
#         ax.axvspan(tmin_late, tmax_late, color=F_PHASE.colors["late"], alpha=0.3)
