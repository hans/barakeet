import itertools
from typing import Optional, Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import gridspec, transforms
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    DrawingArea,
    HPacker,
    TextArea,
    VPacker,
)
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm, trange

from src._star_gallery import matched_n_star_plot_paper
from src.models.sigmoid import (
    SIGMOID_2P_BOUNDS,
    LINEAR_2P_BOUNDS,
    LINEAR_2P_P0_LIST,
    fit_model,
    grid_p0,
    sigmoid_model_2p,
    linear_model_2p,
)
from src.stimuli import OFFSET_DICT, PHONEME_PAIR_TO_WORD_ENDS
from src.viz_paper import EPP_COLOR, LPP_COLOR, resampled_cmap, F_PHASE

epoch_sfreq = 100
epoch_tmin = -0.4


def get_significance_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "n.s."


def _swatch(color, width=12, height=4, alpha=0.6):
    """Small rectangle matching the highlight-bar style (facecolor, alpha, no edge)."""
    da = DrawingArea(width, height, 0, 0)
    da.add_artist(Rectangle((0, 0), width, height,
                             facecolor=color, edgecolor="none", alpha=alpha))
    return da

def line(text, color="black"):
    return TextArea(text, textprops=dict(color=color))

def fancy_x(ax, parts, bbox_to_anchor=(0.5, -0.15),
            ha="center", va="top", text_align=None):
    """
    ha/va: which point of the label block is pinned to bbox_to_anchor
           (ha: left/center/right, va: top/center/bottom).
    text_align: alignment of the lines within the block; defaults to ha.
    """
    v = {"top": "upper", "center": "center", "bottom": "lower"}[va]
    loc = "center" if (v == "center" and ha == "center") else f"{v} {ha}"

    ax.set_xlabel("")
    xbox = VPacker(pad=0, sep=1, align=text_align or ha, children=parts)
    ax.add_artist(AnchoredOffsetbox(
        loc=loc, child=xbox, frameon=False,
        pad=0., borderpad=0.,
        bbox_to_anchor=bbox_to_anchor,
        bbox_transform=ax.transAxes))

def fancy_y(ax, parts, vpacker_align="center", bbox_to_anchor=(-0.1, 0.5),
            ha="right", va="center"):
    """
    ha/va: which point of the label block is pinned to bbox_to_anchor
           (ha: left/center/right, va: top/center/bottom).
    vpacker_align: alignment of the lines within the block (left/center/right).
    """
    v = {"top": "upper", "center": "center", "bottom": "lower"}[va]
    loc = "center" if (v == "center" and ha == "center") else f"{v} {ha}"

    ax.set_ylabel("")
    ybox = VPacker(pad=0, sep=1, align=vpacker_align, children=parts)
    ax.add_artist(AnchoredOffsetbox(
        loc=loc, child=ybox, frameon=False,
        pad=0., borderpad=0.,
        bbox_to_anchor=bbox_to_anchor,
        bbox_transform=ax.transAxes))

def swatched_label(text, color, uncolored_text_pre=None, uncolored_text_post=None):
    children = [
        _swatch(color),
        line(text, color),
    ]
    if uncolored_text_pre is not None:
        children.insert(0, line(uncolored_text_pre))
    if uncolored_text_post is not None:
        children.append(line(uncolored_text_post))
    return HPacker(pad=0, sep=3, align="center", children=children)


def add_transfer_icon(ax, train, test, xy, size=(0.2, 0.13), label=None,
                      colors=None, fontsize=7, label_fontsize=9, lw=0.6):
    """Draw a two-row (train / test) timeline icon on an existing axis.

    ax      : host axis
    train   : 'early' or 'late' (window the decoder was fit on)
    test    : 'early' or 'late' (window it was evaluated on)
    xy      : lower-left corner of the icon, in ax axes-fraction coords
              (values outside 0-1 put it next to the plot, e.g. under the x ticks)
    size    : (width, height) in axes-fraction coords
    label   : optional text drawn centred under the icon (e.g. 'Late → early (AUC)')
    """
    WINDOW_X = {"early": (0.12, 0.38), "late": (0.60, 0.86)}  # box spans in icon coords

    colors = colors or \
        {"early": F_PHASE.colors["early"], "late": F_PHASE.colors["late"]}
    icon = ax.inset_axes([*xy, *size], transform=ax.transAxes)
    icon.set_xlim(0, 1)
    icon.set_ylim(0, 1)
    icon.axis("off")
    icon.patch.set_alpha(0)

    box_h = 0.22
    rows = {"train": (0.85, train), "test": (0.15, test)}
    for name, (y, active) in rows.items():
        icon.plot([0, 1], [y, y], color="0.4", lw=lw, clip_on=False)
        icon.text(-0.04, y, name, ha="right", va="center", fontsize=fontsize,
                  color="0.3", clip_on=False)
        for win, (x0, x1) in WINDOW_X.items():
            on = win == active
            icon.add_patch(Rectangle(
                (x0, y - box_h / 2), x1 - x0, box_h,
                facecolor=colors[win] if on else "0.85",
                alpha=1 if on else 0.6, edgecolor="none", clip_on=False))

    cx = lambda w: sum(WINDOW_X[w]) / 2
    gap = -0.05
    icon.add_patch(FancyArrowPatch(
        (cx(train), rows["train"][0] - box_h / 2 - gap),
        (cx(test), rows["test"][0] + box_h / 2 + gap),
        arrowstyle="-|>", mutation_scale=8, lw=1.0,
        color=colors[train], clip_on=False))

    if label:
        icon.text(0.5, -0.25, label, ha="center", va="top",
                  fontsize=label_fontsize, clip_on=False)
    return icon


def plot_gallery(
    plot_rows,
    epochs_dict,
    spans,                       # list of (smin_col, smax_col, color, panel)
    qualifying,                  # int | list | column-name str | callable(row)->list
    panels=("top", "bottom"),
    plot_n=12,
    n_cols=3,
    sort_by=None,                # column to sort_values() by first (e.g. "p", "max_p")
    dedupe=("subject", "electrode_idx", "word_end"),
    title=lambda row: f"{row.subject} {row.electrode_idx} {row.word_end}",
    do_tqdm=False,
    facet_size=(4, 5),
    **starplot_kwargs,
):
    """Star-plot gallery of the top `plot_n` rows of `plot_rows`.

    panels: "top", "bottom", or ("top", "bottom"). With one panel, the other
            star-plot panel is drawn to a hidden throwaway axis.
    spans:  each (smin_col, smax_col, color, panel) shades [smin,smax] (in samples,
            converted to time) on the given panel. In single-panel mode both
            "top" and "bottom" map to the one real axis.
    qualifying:  passed as `qualifying_steps`. int/list -> used verbatim; str -> row[str]
            wrapped in a list; callable -> qualifying(row).
    """
    panels = [panels] if isinstance(panels, str) else list(panels)
    assert set(panels) <= {"top", "bottom"} and panels
    two_panel = len(panels) == 2

    def resolve_qual(row):
        if callable(qualifying):
            return qualifying(row)
        if isinstance(qualifying, str):
            return [row[qualifying]]
        if isinstance(qualifying, (list, tuple, np.ndarray)):
            return list(qualifying)
        return [qualifying]

    def shade(ax, row, smin_col, smax_col, color):
        tmin, tmax = row[[smin_col, smax_col]] / epoch_sfreq + epoch_tmin
        ax.axvspan(tmin, tmax, facecolor=color, edgecolor="none", alpha=0.3)

    rows = plot_rows
    if sort_by is not None:
        rows = rows.sort_values(sort_by)
    if dedupe is not None:
        rows = rows.drop_duplicates(subset=list(dedupe))

    plot_n = min(plot_n, len(rows))
    n_rows = (plot_n + n_cols - 1) // n_cols
    if two_panel:
        f = plt.figure(figsize=(n_cols * facet_size[0], n_rows * facet_size[1]), constrained_layout=True)
        outer = gridspec.GridSpec(n_rows, n_cols, figure=f, wspace=0.4, hspace=0.35)
        dummy_ax = None
    else:
        f, axs = plt.subplots(n_rows, n_cols, figsize=(n_cols * facet_size[0], n_rows * facet_size[1]))
        axs = np.atleast_1d(axs).flatten()
        dummy_ax = f.add_subplot(111)     # the unrequested star-plot panel is drawn here, then hidden
        dummy_ax.set_visible(False)

    iter_ = zip(range(plot_n), rows.iterrows())
    if do_tqdm:
        iter_ = tqdm(iter_, total=plot_n)
    for i, (_, row) in iter_:
        if two_panel:
            inner = outer[i // n_cols, i % n_cols].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.05)
            ax_top = f.add_subplot(inner[0])
            ax_bottom = f.add_subplot(inner[1], sharex=ax_top)
            real_axes = {"top": ax_top, "bottom": ax_bottom}
        elif panels == ["top"]:
            ax_top, ax_bottom = axs[i], dummy_ax
            real_axes = {"top": ax_top, "bottom": ax_top}
        else:  # ["bottom"]
            ax_top, ax_bottom = dummy_ax, axs[i]
            real_axes = {"top": ax_bottom, "bottom": ax_bottom}

        qualifying_steps = [int(x) for x in resolve_qual(row)]

        matched_n_star_plot_paper(
            subject=row["subject"], electrode_idx=row["electrode_idx"],
            phoneme_pair=row["phoneme_pair"], word_end=row["word_end"],
            epochs_dict=epochs_dict,
            qualifying_steps=qualifying_steps,
            resampled_cmap=resampled_cmap,
            axs=(ax_top, ax_bottom),
            plot_phoneme_axis=ax_top if "top" in panels else ax_bottom,
            **starplot_kwargs,
        )

        if "top" in panels:
            ax_top.set_gid(f"subj-{row.subject}_el-{row.electrode_idx}_acoustic_we-{row.word_end}")
        if "bottom" in panels:
            ax_bottom.set_gid(f"subj-{row.subject}_el-{row.electrode_idx}_perceptual_we-{row.word_end}_qs-{qualifying_steps}")
        if panels == ["top"]:
            ax_top.set_xlabel(dummy_ax.get_xlabel())  # x label lives on the hidden bottom panel

        for smin_col, smax_col, color, panel in spans:
            shade(real_axes[panel], row, smin_col, smax_col, color)

        real_axes[panels[0]].set_title(title(row), y=1.1)

    for ax in (axs[plot_n:] if not two_panel else []):
        ax.set_visible(False)
    if dummy_ax is not None:
        dummy_ax.remove()

    return f


def plot_both(rows, epochs_dict, qualifying_steps, spans,
              panels=("top", "bottom"),
              axs=None, figsize=(6, 5), **plot_kwargs):
    """panels: "top", "bottom", or ("top", "bottom")."""
    assert len(rows) == 2
    assert rows.phoneme_pair.nunique() == 1
    phoneme_pair = rows.iloc[0].phoneme_pair
    panels = [panels] if isinstance(panels, str) else list(panels)
    assert set(panels) <= {"top", "bottom"} and panels

    def shade(ax, row, smin_col, smax_col, color):
        tmin, tmax = row[[smin_col, smax_col]] / epoch_sfreq + epoch_tmin
        ax.axvspan(tmin, tmax, facecolor=color, edgecolor=None, alpha=0.3)

    if axs is None:
        f, axs = plt.subplots(len(panels), 2, figsize=figsize, sharey=True, constrained_layout=True)
    else:
        f = np.ravel(axs)[0].figure
    axs = np.atleast_2d(axs)

    # one hidden dummy per column so annotations don't mix across word ends
    dummies = []
    for i in range(2):
        d = f.add_axes([0, 0, 1, 1], label=f"_dummy{i}")
        d.set_visible(False)
        dummies.append(d)
    col_axes = {p: axs[i] for i, p in enumerate(panels)}
    tops = col_axes.get("top", dummies)
    bottoms = col_axes.get("bottom", dummies)

    word_ends = PHONEME_PAIR_TO_WORD_ENDS[phoneme_pair]
    rows = rows.set_index("word_end").loc[word_ends]
    for (we, row), ax_top, ax_bottom in zip(rows.iterrows(), tops, bottoms):
        if isinstance(qualifying_steps, str):
            qs = [getattr(row, qualifying_steps)]
        elif isinstance(qualifying_steps, int):
            qs = [qualifying_steps]
        else:
            qs = qualifying_steps
        qs = [int(x) for x in qs]

        matched_n_star_plot_paper(
            subject=row.subject, electrode_idx=row.electrode_idx,
            phoneme_pair=row.phoneme_pair,
            word_end=we,
            epochs_dict=epochs_dict,
            qualifying_steps=qs,
            resampled_cmap=resampled_cmap,
            plot_phoneme_axis=ax_top if "top" in panels else ax_bottom,
            axs=(ax_top, ax_bottom),
            **plot_kwargs,
        )

        panel_axes = {"top": ax_top, "bottom": ax_bottom}
        for smin_col, smax_col, color, panel in spans:
            shade(panel_axes[panel], row, smin_col, smax_col, color)

        ax_top.set_gid(f"subj-{row.subject}_el-{row.electrode_idx}_acoustic_we-{we}")
        ax_bottom.set_gid(f"subj-{row.subject}_el-{row.electrode_idx}_perceptual_we-{we}_qs-{qs}")

    if panels == ["top"]:
        # just top. so bring xlabels up from the hidden bottoms
        for ax_top, d in zip(tops, dummies):
            ax_top.set_xlabel(d.get_xlabel())

    # remove redundant ylabel from the right plot
    tops[-1].set_ylabel(None)
    bottoms[-1].set_ylabel(None)

    # remove redundant xlabel from the rightmost plots
    tops[-1].set_xlabel(None)
    bottoms[-1].set_xlabel(None)

    for d in dummies:
        d.remove()

    return f


def elec_window_feats(elec, mask, phoneme_pair,
                      epoch_data: np.ndarray,
                      window_smin, window_size, window_stride):
    """(trials, windows, win_len) raw HGA samples per window, one electrode.
    Half-open [smin, smax) windows with smax = smin + window_size, so win_len = window_size.
    Returns (windows, feats) where windows is (n_win, 2) of [smin, smax] sample bounds."""
    assert len(mask) == epoch_data.shape[0]

    word_ends = PHONEME_PAIR_TO_WORD_ENDS[phoneme_pair]
    smax_i = max(int(round((OFFSET_DICT[we] + 0.5 - epoch_tmin) * epoch_sfreq)) for we in word_ends)
    smins = np.arange(window_smin, smax_i - window_size + 1, step=window_stride)
    smaxes = smins + window_size

    ts = epoch_data[mask][:, elec, :]            # (trials, time)
    return np.concatenate([smins[:, None], smaxes[:, None]], axis=1), np.stack([ts[:, s:e] for s, e in zip(smins, smaxes)], axis=1)


def _elec_window_means(epoch_data, elec, mask, phoneme_pair,
                       window_smin, window_size, window_stride):
    """Per-window mean HGA for `mask` trials at one electrode -> (n_masked, n_win)."""
    windows, X = elec_window_feats(elec, mask, phoneme_pair, epoch_data,
                                   window_smin=window_smin,
                                   window_size=window_size,
                                   window_stride=window_stride)
    return windows, X.mean(axis=2)


_ref_stats_cache = {}
def _elec_ref_stats(subject, elec, phoneme_pair, metadata, epoch_data,
                    window_smin, window_size, window_stride):
    """Per-window mean/std over ALL of this electrode's trials in the pair (cached).
    Stats depend on phoneme_pair (window grid + reference trials) and the window params,
    so all of them are part of the cache key."""
    key = (subject, elec, phoneme_pair, window_smin, window_size, window_stride)
    if key not in _ref_stats_cache:
        ref_mask = metadata.phoneme_pair.to_numpy() == phoneme_pair
        _, w_ref = _elec_window_means(epoch_data, elec, ref_mask, phoneme_pair,
                                      window_smin=window_smin,
                                      window_size=window_size,
                                      window_stride=window_stride)
        # w_ref is (n_ref_trials, n_win); keep per-window stats
        _ref_stats_cache[key] = (w_ref.mean(0), w_ref.std(0) + 1e-12)
    return _ref_stats_cache[key]


def _elec_outlier_flags(subject, elec, use_mask, phoneme_pair,
                        metadata, epoch_data,
                        window_smin, window_size, window_stride,
                        z_thresh=5.0):
    """Flag the `use_mask` trials whose per-window mean HGA is an outlier vs the electrode's
    full-trial reference. Returns bool over the used trials, aligned to _elec_data's X order."""
    mu, sd = _elec_ref_stats(subject, elec, phoneme_pair,
                             metadata, epoch_data,
                             window_smin=window_smin,
                             window_size=window_size,
                             window_stride=window_stride)
    _, w_use = _elec_window_means(epoch_data, elec, use_mask, phoneme_pair,
                                  window_smin=window_smin,
                                  window_size=window_size,
                                  window_stride=window_stride)
    z = (w_use - mu) / sd
    return (np.abs(z) >= z_thresh).any(axis=1)


def _auc_vec(scores, y):
    """Vectorized ROC-AUC (Mann-Whitney) along the last axis.
    scores: (..., n_trials), y: (n_trials,) binary. Returns AUC with leading shape of scores."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    ranks = stats.rankdata(scores, axis=-1)                       # average ranks handle ties
    pos_rank_sum = ranks[..., y].sum(axis=-1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def tg_matrix(X, y, n_splits=3, seed=0, class_weight=None, C=1.0):
    """X: (trials, windows, win_len), y: binary. (windows, windows) CV'd ROC-AUC; [i,j]=train i, test j."""
    y = np.asarray(y)
    n_win, win_len = X.shape[1], X.shape[2]
    if min(np.bincount(y, minlength=2)) < n_splits:
        return np.full((n_win, n_win), np.nan)

    scores = np.full((n_win, n_win, len(y)), np.nan)             # [train i, test j, trial]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X[:, 0, :], y):
        W = np.empty((n_win, win_len)); B = np.empty(n_win)     # one decoder per train window
        for i in range(n_win):
            clf = LogisticRegression(max_iter=200, class_weight=class_weight, C=C).fit(X[tr, i], y[tr])
            W[i], B[i] = clf.coef_[0], clf.intercept_[0]
        # all train-decoders x all test-windows x test-trials, in one shot (decision scores, not proba)
        scores[:, :, te] = np.einsum("ik,njk->ijn", W, X[te]) + B[:, None, None]

    return _auc_vec(scores, y)




# ----------------------------------------------------------------------------
# Sigmoid fitting
# ----------------------------------------------------------------------------
def fit_sigmoid(df, x_col="resampled", y_col="hga_norm", clip_pct=(2.5, 97.5),
                parameter_bounds=None):
    """Fit 2p sigmoid + 2p linear baseline to one site. Returns a dict with NaNs on failure."""
    if parameter_bounds is None:
        parameter_bounds = SIGMOID_2P_BOUNDS

    failed = {"sigmoid_x0": np.nan, "sigmoid_k": np.nan,
              "sigmoid_r2": np.nan, "sigmoid_mse": np.nan, "k_at_bound": False,
              "linear_x0": np.nan, "linear_slope": np.nan, "linear_mse": np.nan,
              "delta_aic": np.nan, "n": 0}

    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) == 0:
        return failed

    x0_grid = np.linspace(parameter_bounds[0][0], parameter_bounds[1][0], 21)
    k_grid = np.geomspace(parameter_bounds[0][1], parameter_bounds[1][1], 20)   # log-spaced: k matters multiplicatively

    y = np.clip(y, *np.percentile(y, clip_pct))
    p0 = grid_p0(sigmoid_model_2p, x, y, x0_grid=x0_grid, k_grid=k_grid)
    popt, rss_sig = fit_model(sigmoid_model_2p, x, y, [p0], parameter_bounds)

    if popt is None:
        return failed
    lin_popt, rss_lin = fit_model(linear_model_2p, x, y, LINEAR_2P_P0_LIST, LINEAR_2P_BOUNDS)

    n = len(y)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    k_lo = parameter_bounds[0][1]
    out = {
        "sigmoid_x0": popt[0],
        "sigmoid_k": popt[1],
        "sigmoid_r2": 1 - rss_sig / ss_tot if ss_tot > 0 else np.nan,
        "sigmoid_mse": rss_sig / n,
        "k_at_bound": bool(popt[1] <= k_lo * 1.01),
        "x0_at_bound": bool(popt[0] <= parameter_bounds[0][0] * 1.01) or bool(popt[0] >= parameter_bounds[1][0] * 0.99),
        "n": n,
    }
    if lin_popt is None:
        return {**failed, **out}
    # equal param counts -> AIC penalties cancel; >0 favors sigmoid
    eps = 1e-12
    out.update({
        "linear_x0": lin_popt[0],
        "linear_slope": lin_popt[1],
        "linear_mse": rss_lin / n,
        "delta_aic": n * np.log((rss_lin + eps) / (rss_sig + eps)),
    })
    # flat (1 param) vs each 2-param model; AIC = n*log(rss/n) + 2p
    out["daic_sig_vs_flat"] = n * np.log((ss_tot + eps) / (rss_sig + eps)) - 2
    out["daic_lin_vs_flat"] = n * np.log((ss_tot + eps) / (rss_lin + eps)) - 2

    return out
 
 
def fit_all_sites(normed_df,
                  keys=("subject", "electrode_idx", "phoneme_pair", "word_end"),
                  **kwargs):
    rows = [
        {**dict(zip(keys, group_key)), **fit_sigmoid(g, **kwargs)}
        for group_key, g in normed_df.groupby(list(keys))
    ]
    return pd.DataFrame(rows)
 
 
def plot_sigmoid_fit(ax, steps, x0, k, color="crimson", show_x0=True):
    """Overlay the fitted sigmoid on an axis whose x is categorical (positions 0..n-1).
 
    `steps` are the data-unit step values in category order. Interpolating
    positions is valid because steps are evenly spaced.
    """
    steps = np.asarray(steps)
    positions = np.arange(len(steps))
 
    xs = np.linspace(steps.min(), steps.max(), 200)
    ax.plot(np.interp(xs, steps, positions), sigmoid_model_2p(xs, x0, k),
            color=color, lw=1.5, zorder=10)
    if show_x0:
        ax.axvline(np.interp(x0, steps, positions),
                   color=color, ls=":", lw=0.8, zorder=9)
 
 
# ----------------------------------------------------------------------------
# Normalization
# ----------------------------------------------------------------------------
def norm_by_endpoints(df, keys=("subject", "electrode_idx", "phoneme_pair", "word_end"),
                      endpoint_separation_floor=0.1, folds=(0, 1), seed=0, verbose=True):
    """Split-half endpoint normalization, so normalization and fitting don't share trials.

    Endpoint trials (steps 1 and 6) are randomly split in half within each
    site x step. For each fold f:
      - normalization stats (mean1, mean6, std) come from endpoint half f
      - the returned fitting data is ALL middle-step trials plus the OTHER
        endpoint half, min-max scaled with those stats.

    Fit endpoints therefore land near (not exactly at) 0 and 1, which is the
    point: they're held-out data.

    Returns the concatenation of the requested folds with a ``norm_fold``
    column. Middle-step trials appear once per fold, so fit per
    (keys + norm_fold) and AVERAGE (not sum) fold results.

    Sites where |mean1 - mean6| < floor * std in a fold's normalization half
    are dropped from that fold.
    """
    keys = list(keys)
    rng = np.random.default_rng(seed)

    df = df.copy()
    is_end = df["resampled"].isin([1, 6]).to_numpy()
    df["_rank"] = rng.permutation(len(df))
    df["_half"] = -1
    # alternate halves over a random ordering -> balanced halves per site x step
    df.loc[is_end, "_half"] = (
        df[is_end].groupby(keys + ["resampled"])["_rank"]
        .rank(method="first").astype(int) % 2
    )

    out_folds = []
    for f in folds:
        norm_trials = df[is_end & (df["_half"] == f).to_numpy()]
        fit_trials = df[~is_end | (df["_half"] != f).to_numpy()]

        means = (
            norm_trials.groupby(keys + ["resampled"])["hga_raw"].mean()
            .unstack("resampled")
            .rename(columns={1: "mean1", 6: "mean6"})
        )
        stats = means.join(norm_trials.groupby(keys)["hga_raw"].std().rename("std")).reset_index()

        keep = (stats.mean1 - stats.mean6).abs() > endpoint_separation_floor * stats["std"]
        if verbose:
            print(f"fold {f} endpoint filter: {len(stats)} -> {keep.sum()} sites "
                  f"(dropped {(~keep).sum()} below separation floor)")
        stats = stats[keep].copy()

        stats["hga_polarity"] = np.where(stats.mean6 > stats.mean1, 1, -1)
        stats["hga_low"] = stats[["mean1", "mean6"]].min(axis=1)
        stats["hga_high"] = stats[["mean1", "mean6"]].max(axis=1)

        out = fit_trials.merge(stats[keys + ["hga_polarity", "hga_low", "hga_high"]],
                               on=keys, how="inner")
        scaled = (out.hga_raw - out.hga_low) / (out.hga_high - out.hga_low)
        out["hga_norm"] = np.where(out.hga_polarity < 0, 1 - scaled, scaled)
        out["norm_fold"] = f
        out_folds.append(out)

    return pd.concat(out_folds, ignore_index=True).drop(columns=["_rank", "_half"])


# ----------------------------------------------------------------------------
# Window analysis: extract -> split-half normalize -> fit -> classify -> plot
# Paste into _r. Assumes these already live in _r (or are imported there):
#   norm_by_endpoints, fit_all_sites, plot_sigmoid_fit, linear_model_2p
# ----------------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm.auto import tqdm

SITE_KEYS = ["subject", "electrode_idx", "phoneme_pair", "word_end"]


def extract_site_hga(row, epoch_data, epochs_dict):
    """Per-trial window-mean HGA for one site, all morph steps.

    `row` needs subject, electrode_idx, phoneme_pair, word_end, smin, smax;
    p and sig_uncorrected are carried along if present.
    """
    data_i = epoch_data[row.subject]
    md_i = epochs_dict[row.subject].metadata

    parts = []
    for resampled in md_i.resampled.unique():
        mask = ((md_i.word_end == row.word_end) & (md_i.resampled == resampled)).to_numpy()
        hga = data_i[mask, row.electrode_idx, row.smin:row.smax].mean(-1)
        parts.append(pd.DataFrame({"resampled": int(resampled), "hga_raw": hga}))

    extra = {c: getattr(row, c) for c in ("p", "sig_uncorrected") if hasattr(row, c)}
    return pd.concat(parts, ignore_index=True).assign(
        subject=row.subject, electrode_idx=row.electrode_idx,
        phoneme_pair=row.phoneme_pair, word_end=row.word_end,
        smin=row.smin, smax=row.smax, **extra,
    )


def classify_site(r, thr=2.0, interior=(1.5, 5.5)):
    """Label a (fold-averaged) fit row: flat / no_interior_transition /
    categorical / graded / ambiguous."""
    if not np.isfinite(r.sigmoid_x0):
        return "failed"
    if max(r.daic_sig_vs_flat, r.daic_lin_vs_flat) < thr:
        return "flat"
    if not (interior[0] <= r.sigmoid_x0 <= interior[1]):
        return "no_interior_transition"
    if r.delta_aic > thr:
        return "categorical"
    if r.delta_aic < -thr:
        return "graded"
    return "ambiguous"


def fit_window(hga_df, keys=SITE_KEYS, parameter_bounds=None, require_both_folds=True,
               classify_kwargs=None, **norm_kwargs):
    """Split-half normalize, fit sigmoid + linear per fold, average folds, classify.

    Returns (normed_df, fold_fits, fit_df). fit_df has one row per site.
    """
    keys = list(keys)
    normed_df = norm_by_endpoints(hga_df, keys=keys, **norm_kwargs)
    fold_fits = fit_all_sites(normed_df, keys=keys + ["norm_fold"],
                              parameter_bounds=parameter_bounds)
    if require_both_folds:
        fold_fits = fold_fits.groupby(keys).filter(lambda g: g.norm_fold.nunique() == 2)
    # mean, not sum: middle-step trials are shared across folds
    fit_df = (fold_fits.groupby(keys).mean(numeric_only=True)
              .drop(columns="norm_fold").reset_index())
    fit_df["site_class"] = fit_df.apply(classify_site, axis=1, **(classify_kwargs or {}))
    return normed_df, fold_fits, fit_df


def plot_step_timecourses(ax, row, epoch_data, epochs_dict, resampled_cmap,
                          linewidth=2, skip_steps=(1, 6)):
    """Mean +/- SE HGA timecourse per morph step for one site."""
    data_i = epoch_data[row.subject]
    md_i = epochs_dict[row.subject].metadata
    times_i = epochs_dict[row.subject].times
    for resampled in md_i.resampled.unique():
        if resampled in skip_steps:
            continue
        mask = ((md_i.word_end == row.word_end) & (md_i.resampled == resampled)).to_numpy()
        d = data_i[mask, row.electrode_idx]
        mean = d.mean(0)
        se = d.std(0) / np.sqrt(d.shape[0])
        color = resampled_cmap[resampled]
        ax.plot(times_i, mean, color=color, lw=linewidth)
        ax.fill_between(times_i, mean - se, mean + se, color=color, alpha=0.3)


def add_fit_inset(ax, site_df, fit, resampled_cmap, bounds=(0.6, 0.6, 0.35, 0.35)):
    """Boxplot of normalized HGA per step with sigmoid (solid) + linear (dashed) fits."""
    steps = np.sort(site_df["resampled"].unique())
    inset_ax = ax.inset_axes(list(bounds))
    sns.boxplot(x="resampled", y="hga_norm", data=site_df, order=steps,
                hue="resampled", palette=resampled_cmap, legend=False, fill=False,
                showfliers=False, ax=inset_ax)
    if np.isfinite(fit["sigmoid_x0"]):
        plot_sigmoid_fit(inset_ax, steps, fit["sigmoid_x0"], fit["sigmoid_k"],
                         color="gray", show_x0=False)
    if np.isfinite(fit["linear_slope"]):
        inset_ax.plot(np.arange(len(steps)),
                      linear_model_2p(steps, fit["linear_x0"], fit["linear_slope"]),
                      color="gray", ls="--", lw=1, zorder=10)
        inset_ax.set_title(f"ΔAIC={fit['delta_aic']:.1f} ({fit['site_class']})",
                           fontsize=6, pad=2)
    sns.despine(ax=inset_ax)
    inset_ax.set_ylabel(None)
    inset_ax.set_xlabel(None)
    inset_ax.tick_params(axis="y", left=False, labelleft=False)
    inset_ax.tick_params(axis="x", labelsize=6)
    inset_ax.patch.set_alpha(0.5)
    return inset_ax


def run_window_analysis(summary_df, epoch_data, epochs_dict, resampled_cmap, window_color,
                        base_plot_kwargs=None, n_plot=10,
                        keys=SITE_KEYS, parameter_bounds=None, **fit_kwargs):
    """
    Full graded-vs-categorical pipeline for one analysis window (e.g. early or late).

    summary_df : one row per site with keys + smin, smax, p (sorted by p for plotting).
    window_color : shading color for the analysis window on the timecourse plots.

    Returns dict with hga_df, normed_df, fold_fits, fit_df, figs.
    """
    keys = list(keys)
    to_fit = summary_df.sort_values("p").reset_index()

    hga_df = pd.concat(
        [extract_site_hga(row, epoch_data, epochs_dict)
         for row in tqdm(to_fit.itertuples(), total=len(to_fit))],
        ignore_index=True,
    )
    normed_df, fold_fits, fit_df = fit_window(
        hga_df, keys=keys, parameter_bounds=parameter_bounds, **fit_kwargs)

    # plots: one fold only, so middle-step trials aren't duplicated in the insets
    site_groups = dict(tuple(normed_df.query("norm_fold == 0").groupby(keys)))
    fits = fit_df.set_index(keys)
    figs = []
    for row in to_fit.head(n_plot).itertuples():
        f, ax = plt.subplots(figsize=(3, 2))
        dummy_ax = f.add_subplot(111)
        dummy_ax.set_visible(False)
        matched_n_star_plot_paper(subject=row.subject, electrode_idx=row.electrode_idx,
                     phoneme_pair=row.phoneme_pair, word_end=row.word_end,
                     axs=(ax, dummy_ax), **(base_plot_kwargs or {}))
        plot_step_timecourses(ax, row, epoch_data, epochs_dict, resampled_cmap)

        ep = epochs_dict[row.subject]
        sfreq, t0 = ep.info["sfreq"], ep.times[0]
        ax.axvspan(row.smin / sfreq + t0, row.smax / sfreq + t0,
                   facecolor=window_color, edgecolor="none", alpha=0.3)
        ax.set_title(f"{row.subject} {row.electrode_idx}", y=1.1)

        key = tuple(getattr(row, k) for k in keys)
        if key in site_groups and key in fits.index:  # else dropped by endpoint filter
            add_fit_inset(ax, site_groups[key], fits.loc[key], resampled_cmap)
        figs.append(f)

    return {"hga_df": hga_df, "normed_df": normed_df, "fold_fits": fold_fits,
            "fit_df": fit_df, "figs": figs}


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

TRANSFER_DIRECTIONS = ("early_to_late", "late_to_early")
 
def early_late_gap_masks(tg_windows, site_row):
    """Boolean masks over TG windows for the early, late, and single-sample gap regions."""
    early_mask = ((tg_windows[:, 0] >= site_row.smin_early)
                  & (tg_windows[:, 1] <= site_row.smax_early))
    late_mask = ((tg_windows[:, 0] >= site_row.smin_late)
                 & (tg_windows[:, 1] <= site_row.smax_late))
    assert early_mask.sum() >= 1
    assert late_mask.sum() >= 1
    assert not (early_mask & late_mask).any()
 
    # keep only the middle sample of the gap, so a wide gap region isn't
    # compared against narrow early/late regions
    gap_mask = np.zeros_like(late_mask)
    gap_mask[early_mask.nonzero()[0][-1]:] = True
    gap_mask[late_mask.nonzero()[0][0]:] = False
    gap_idxs = gap_mask.nonzero()[0]
    gap_mask[:] = False
    if len(gap_idxs):
        gap_mask[gap_idxs[len(gap_idxs) // 2]] = True
 
    return {"early": early_mask, "late": late_mask, "gap": gap_mask}
 
 
def summarize_early_late_transfer(tg_mat, tg_windows, site_row, key_cols):
    """
    Transfer stats for every (source -> target) region pair plus both
    trajectories, for one site. Returns a flat dict.
    """
    region_masks = early_late_gap_masks(tg_windows, site_row)
    summary = {col: site_row[col] for col in key_cols}
 
    for (src_name, src_mask), (tgt_name, tgt_mask) in itertools.product(
            region_masks.items(), repeat=2):
        if not (src_mask.any() and tgt_mask.any()):
            continue
        auc_vals = tg_mat[np.ix_(src_mask, tgt_mask)]
        prefix = f"{src_name}_to_{tgt_name}"
        summary[f"{prefix}_mean"] = auc_vals.mean()
        summary[f"{prefix}_std"] = auc_vals.std()
        summary[f"{prefix}_count"] = auc_vals.size
        summary[f"{prefix}_min"] = auc_vals.min()
        summary[f"{prefix}_max"] = auc_vals.max()
 
    span_start = region_masks["early"].nonzero()[0][0]
    span_end = region_masks["late"].nonzero()[0][-1]
    test_span = slice(span_start, span_end + 1)
    for direction in TRANSFER_DIRECTIONS:
        train_mask = region_masks["early" if direction == "early_to_late" else "late"]
        summary[f"{direction}_traj"] = tg_mat[train_mask, test_span].mean(axis=0)
 
    summary["early_span_len"] = int(region_masks["early"].sum())
    summary["late_span_len"] = int(region_masks["late"].sum())
    return summary
 
 
def build_early_late_transfer_df(sites_df, get_tg, key_cols):
    """
    sites_df : candidate sites (needs smin/smax_early, smin/smax_late, and key_cols)
    get_tg   : callable(site_row) -> {"tg": matrix, "windows": array}; raise KeyError if missing
    key_cols : columns identifying a site/condition, used to merge back onto sites_df
    """
    summaries, n_missing = [], 0
    for _, site_row in sites_df.iterrows():
        try:
            tg_result = get_tg(site_row)
        except KeyError:
            n_missing += 1
            continue
        summaries.append(summarize_early_late_transfer(
            tg_result["tg"], tg_result["windows"], site_row, key_cols))
    print(f"build_early_late_transfer_df: {n_missing} sites missing TG results")
    return pd.merge(pd.DataFrame(summaries), sites_df, on=key_cols)
 
 
# ---------------------------------------------------------------------------
# Warping / clustering
# ---------------------------------------------------------------------------
 
def _normalize_transfer_traj(traj, site_row, direction, method):
    if method is None:
        return traj
    if method == "max":
        return traj / traj.max()
    if method == "source":
        # chance-centered, relative to performance at the decoder's own training window
        if direction == "early_to_late":
            train_val = traj[:site_row.early_span_len].mean()
        else:
            train_val = traj[-site_row.late_span_len:].mean()
        ret = (traj - 0.5) / (train_val - 0.5)
        return ret
    raise ValueError(f"unknown normalization: {method}")
 

SOURCE_SELF_COL = {"early_to_late": "early_to_early_mean",
                   "late_to_early": "late_to_late_mean"}

def select_transfer_sites(transfer_df, direction, alpha=None, min_source_auc=0.6):
    sites_df = transfer_df
    if alpha is not None:
        sites_df = sites_df.query(f"p_early < {alpha} and p_late < {alpha}")
    n_before = len(sites_df)
    sites_df = sites_df[sites_df[SOURCE_SELF_COL[direction]] > min_source_auc]
    print(f"{direction}: {n_before - len(sites_df)} of {n_before} sites dropped "
          f"(source self-AUC <= {min_source_auc})")
    return sites_df.reset_index(drop=True)

 
def warp_transfer_trajectories(transfer_df, direction, normalize="max"):
    """Resample each trajectory onto a shared [0, 1] grid. Returns (warp_x, traj_matrix)."""
    traj_col = f"{direction}_traj"
    n_mesh = transfer_df[traj_col].str.len().max()
    warp_x = np.linspace(0, 1, n_mesh)
 
    warped = []
    for _, site_row in transfer_df.iterrows():
        traj = site_row[traj_col]
        traj_x = np.arange(traj.size) / (traj.size - 1)
        traj_y = _normalize_transfer_traj(traj, site_row, direction, normalize)
        warped.append(np.interp(warp_x, traj_x, traj_y))
    return warp_x, np.array(warped)
 

def kmeans_silhouette_sweep(feature_matrix, k_range=range(2, 9), random_state=0,
                            ax=None, title=None):
    """
    Fit k-means for each k and score it by mean silhouette and inertia.
    Returns (sweep_df, best_k), where best_k maximizes silhouette. Plots if ax is
    given or ax="new".
    """
    from sklearn.metrics import silhouette_score
 
    n_rows = len(feature_matrix)
    sweep_records = []
    for k in k_range:
        if not 2 <= k < n_rows:
            continue
        kmeans_k = KMeans(n_clusters=k, random_state=random_state,
                          n_init="auto").fit(feature_matrix)
        sweep_records.append({
            "k": k,
            "silhouette": silhouette_score(feature_matrix, kmeans_k.labels_),
            "inertia": kmeans_k.inertia_,
        })
    sweep_df = pd.DataFrame(sweep_records)
    best_k = int(sweep_df.loc[sweep_df.silhouette.idxmax(), "k"])
 
    if ax is not None:
        if isinstance(ax, str) and ax == "new":
            _, ax = plt.subplots(figsize=(4, 3))
        ax.plot(sweep_df.k, sweep_df.silhouette, marker="o", color="k")
        ax.axvline(best_k, color="r", linestyle="--")
        ax.set_xlabel("k")
        ax.set_ylabel("silhouette", color="k")
        inertia_ax = ax.twinx()
        inertia_ax.plot(sweep_df.k, sweep_df.inertia, marker=".", color="gray", alpha=0.6)
        inertia_ax.set_ylabel("inertia", color="gray")
        ax.set_title(title or f"best k = {best_k}")
    return sweep_df, best_k

 
def kmeans_centroid_exemplars(rows_df, feature_matrix, kmeans, n_per_cluster=1):
    """
    For each cluster, the n_per_cluster member rows closest to the centroid
    (fewer if the cluster is smaller). Adds "cluster", "cluster_n", "exemplar_rank".
    """
    exemplars = []
    for cluster_id in range(kmeans.n_clusters):
        member_idxs = np.flatnonzero(kmeans.labels_ == cluster_id)
        dists = np.linalg.norm(
            feature_matrix[member_idxs] - kmeans.cluster_centers_[cluster_id], axis=1)
        for rank, member_idx in enumerate(member_idxs[np.argsort(dists)][:n_per_cluster]):
            exemplar = rows_df.iloc[member_idx].copy()
            exemplar["cluster"] = cluster_id
            exemplar["cluster_n"] = len(member_idxs)
            exemplar["exemplar_rank"] = rank
            exemplars.append(exemplar)
    return exemplars
 
 
# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
 
def _panel_grid(n_panels, n_cols, panel_w, panel_h, **subplot_kw):
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(panel_w * n_cols, panel_h * n_rows),
                            squeeze=False, **subplot_kw)
    for ax in axs.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axs
 
 
def plot_transfer_trajectory_clusters(warp_x, traj_matrix, cluster_labels, direction,
                                      title=None, n_cols=3):
    n_clusters = int(cluster_labels.max()) + 1
    fig, axs = _panel_grid(n_clusters, n_cols, 4, 3, sharey=True, sharex=True)
    train_x = 0 if direction == "early_to_late" else 1
    for ax, cluster_id in zip(axs.flat, range(n_clusters)):
        members = traj_matrix[cluster_labels == cluster_id]
        for traj in members:
            ax.plot(warp_x, traj, alpha=0.6)
        ax.plot(warp_x, members.mean(axis=0), color="black", linewidth=2)
        ax.set_title(f"Cluster {cluster_id} ({len(members)})")
        ax.axvline(0, color="y", linestyle="--")
        ax.axvline(1, color="b", linestyle="--")
        ax.plot([train_x], [ax.get_ylim()[1]], marker="v", color="k", clip_on=False)
        sns.despine(ax=ax)
    fig.suptitle(title or direction.replace("_", " → "))
    return fig
 
 
def plot_transfer_exemplar_tgs(exemplars, plot_tg_fn, direction, epoch_sfreq, epoch_tmin,
                               n_cols=3):
    """
    plot_tg_fn : callable(site_row, ax), hiding the acoustic/behav signature difference
    """
    def samples_to_sec(site_row, cols):
        return site_row[cols].astype(float) / epoch_sfreq + epoch_tmin
 
    fig, axs = _panel_grid(len(exemplars), n_cols, 5, 5)
    for ax, site_row in zip(axs.flat, exemplars):
        plot_tg_fn(site_row, ax)
 
        t_early = samples_to_sec(site_row, ["smin_early", "smax_early"])
        t_late = samples_to_sec(site_row, ["smin_late", "smax_late"])
        if direction == "early_to_late":
            (t_train, c_train), (t_other, c_other) = (t_early, "yellow"), (t_late, "blue")
        else:
            (t_train, c_train), (t_other, c_other) = (t_late, "blue"), (t_early, "yellow")
 
        # rows = training windows: emphasize the training window
        ax.axhspan(*t_train, color=c_train, alpha=0.35)
        ax.axhspan(*t_other, color=c_other, alpha=0.15)
        # columns covered by the trajectory
        ax.axvspan(t_early.iloc[0], t_late.iloc[1], color="gray", alpha=0.08)
 
        ax.text(0.5, 1.15, f"Cluster {site_row['cluster']} ({site_row['cluster_n']})",
                transform=ax.transAxes, ha="center")
    fig.subplots_adjust(hspace=0.4)
    return fig
 
 
# ---------------------------------------------------------------------------
# One-call wrapper
# ---------------------------------------------------------------------------
 
def cluster_transfer_trajectories(transfer_df, direction, n_clusters, plot_tg_fn,
                                  epoch_sfreq, epoch_tmin, alpha=None, normalize="max",
                                  title=None, random_state=0, k_range=range(2, 9)):
    """
    Filter (optional), warp, k-means cluster, and plot transfer trajectories.

    n_clusters : int, or "auto" to pick k by max silhouette over k_range.
                 The sweep is always run and plotted, so a fixed k can be checked against it.
 
    Returns dict: sites_df (with "cluster" column), warp_x, traj_matrix,
    kmeans, exemplars, figs.
    """
    assert direction in TRANSFER_DIRECTIONS, direction
    sites_df = select_transfer_sites(transfer_df, direction, alpha=alpha)
 
    warp_x, traj_matrix = warp_transfer_trajectories(sites_df, direction, normalize)

    sweep_fig, sweep_ax = plt.subplots(figsize=(4, 3))
    silhouette_sweep_df, best_k = kmeans_silhouette_sweep(
        traj_matrix, k_range, random_state, ax=sweep_ax)
    if n_clusters == "auto":
        n_clusters = best_k
    sweep_ax.set_title(f"{title or direction}\nbest k = {best_k}, using k = {n_clusters}")
    sweep_ax.axvline(n_clusters, color="b", linestyle=":")
 
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state,
                    n_init="auto").fit(traj_matrix)
    sites_df = sites_df.assign(cluster=kmeans.labels_)
 
    exemplars = kmeans_centroid_exemplars(sites_df, traj_matrix, kmeans)
    figs = {
        "trajectories": plot_transfer_trajectory_clusters(
            warp_x, traj_matrix, kmeans.labels_, direction, title),
        "exemplar_tgs": plot_transfer_exemplar_tgs(
            exemplars, plot_tg_fn, direction, epoch_sfreq, epoch_tmin),
    }
    return dict(sites_df=sites_df, warp_x=warp_x, traj_matrix=traj_matrix,
                kmeans=kmeans, exemplars=exemplars, figs=figs)

# ----------------------------------------------------------------------------
# Fit-demo figure (late acoustic categorical vs graded)
# ----------------------------------------------------------------------------
def plot_fit_demo_example_site(ax, site_df, fit, winner, class_colors, resampled_cmap,
                               loser_color="0.5", ghost_ks=None, ghost_alpha=0.35):
    """Boxplot of one site's normalized HGA per step with sigmoid + linear fits.

    `site_df` has `resampled` and `hga_norm` (one norm fold); `fit` is that site's
    fit row (sigmoid_x0/k, linear_x0/slope). The `winner` model ("categorical" ->
    sigmoid, "graded" -> linear) is drawn solid in `class_colors[winner]`, the
    other dashed in `loser_color`.

    `ghost_ks` maps k -> color: light reference sigmoids at the site's fitted x0,
    showing what the same transition would look like at other steepnesses.
    """
    steps = np.arange(1, 7)
    xs: np.ndarray[tuple[Any, ...], np.dtype[np.float64]] = np.linspace(1, 6, 200)
    sns.boxplot(x="resampled", y="hga_norm", data=site_df, order=steps,
                hue="resampled", palette=resampled_cmap, legend=False, fill=False,
                showfliers=False, linewidth=0.8, ax=ax)
    # overlay median markers
    sns.pointplot(data=site_df, x="resampled", y="hga_norm", order=steps,
                  errorbar=None, color=class_colors[winner],
                  markers="o", markersize=2.5, linestyles="", ax=ax)
    curves = {
        "categorical": sigmoid_model_2p(xs, fit["sigmoid_x0"], fit["sigmoid_k"]),
        "graded": linear_model_2p(xs, fit["linear_x0"], fit["linear_slope"]),
    }
    for k, color in (ghost_ks or {}).items():
        ax.plot(xs - 1, sigmoid_model_2p(xs, fit["sigmoid_x0"], k), color=color,
                alpha=ghost_alpha, lw=1, zorder=8)
    for label, y in curves.items():
        if label == winner:
            ax.plot(xs - 1, y, color=class_colors[label], lw=1.5, zorder=10)
        # else:
        #     ax.plot(xs - 1, y, color=loser_color, ls="--", lw=1, zorder=9)
    ax.set_xticks(steps - 1, steps)
    ax.set_yticks([])
    ax.set_xlabel(None)
    ax.set_ylabel(None)
    sns.despine(ax=ax)
