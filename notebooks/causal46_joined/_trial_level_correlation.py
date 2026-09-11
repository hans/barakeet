import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from scipy import stats

from src.stimuli import WORD_PHASE_DF

epoch_sfreq = 100
epoch_tmin = -0.4


def prepare_early_acoustic_windows(
    early_acoustic_decoding_summary,
    early_acoustic_decoding_results,
    a_per_window_by_word_end,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # bring in smin, smax from full results
    early_sig_df = pd.merge(
        early_acoustic_decoding_summary,
        (
            early_acoustic_decoding_results
            [["subject", "electrode_idx", "phoneme_pair", "word_end", "smin", "smax"]]
        ).drop_duplicates(),
        how="left",
        on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
        validate="m:1",
    )

    # Early acoustic
    early_acoustic_windows = (
        pd.merge(
            early_sig_df,
            a_per_window_by_word_end.to_pandas(),
            how="left", on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            suffixes=("_decoder", "_bootstrap"),
        )
        .query("smin_bootstrap >= smin_decoder and smax_bootstrap <= smax_decoder")
    )

    early_acoustic_windows["mean_diff_raw_med_abs"] = early_acoustic_windows["mean_diff_raw_med"].abs()

    GROUP_KEYS = ["subject", "electrode_idx", "phoneme_pair", "word_end", "significant_target"]
    MAX_GAP = 2  # samples of separation tolerated within a union

    early_acoustic_windows = (
        early_acoustic_windows
        .sort_values(GROUP_KEYS + ["smin_bootstrap"])
        .reset_index(drop=True)
    )

    early_acoustic_windows["contrast_sign"] = np.sign(early_acoustic_windows["mean_diff_raw_med"])

    # running max of window end within each group
    _run_max = (
        early_acoustic_windows
        .groupby(GROUP_KEYS, sort=False)["smax_bootstrap"]
        .cummax()
    )

    _new_group = (
        early_acoustic_windows[GROUP_KEYS] != early_acoustic_windows[GROUP_KEYS].shift(1)
    ).any(axis=1)
    _gap = early_acoustic_windows["smin_bootstrap"] > _run_max.shift(1) + MAX_GAP
    _sign_flip = (
        early_acoustic_windows["contrast_sign"]
        != early_acoustic_windows["contrast_sign"].shift(1)
    )

    _starts_new = _new_group | _gap | _sign_flip
    _starts_new.iloc[0] = True

    early_acoustic_windows["union_id"] = _starts_new.cumsum()

    # collapse each union to a single interval, scored by mean contrast
    early_acoustic_windows = (
        early_acoustic_windows
        .groupby(GROUP_KEYS + ["union_id"])
        .agg(
            smin_bootstrap=("smin_bootstrap", "min"),
            smax_bootstrap=("smax_bootstrap", "max"),
            smin_decoder=("smin_decoder", "first"),
            smax_decoder=("smax_decoder", "first"),
            mean_diff_raw_med_abs=("mean_diff_raw_med_abs", "mean"),
            mean_diff_raw_med=("mean_diff_raw_med", "mean"),
            n_windows=("smin_bootstrap", "size"),
            n_positive=("mean_diff_raw_med", lambda s: (s > 0).sum()),
        )
        .reset_index()
    )

    # retain union with largest mean contrast
    early_acoustic_windows = (
        early_acoustic_windows
        .sort_values("mean_diff_raw_med_abs")
        .groupby(GROUP_KEYS).last().reset_index()
    )

    # compare to pod
    early_acoustic_windows = pd.merge(
        early_acoustic_windows,
        WORD_PHASE_DF.set_index("phase").loc["pod"][["word", "start"]].rename(columns={"start": "t_pod"}), # type: ignore
        left_on="word_end", right_on="word",
        how="left", validate="m:1"
    )
    early_acoustic_windows["tcenter_bootstrap"] = (early_acoustic_windows["smin_bootstrap"] + early_acoustic_windows["smax_bootstrap"]) / 2 / epoch_sfreq + epoch_tmin
    early_acoustic_windows["tcenter_bootstrap_from_pod"] = early_acoustic_windows["tcenter_bootstrap"] - early_acoustic_windows["t_pod"]
    early_acoustic_windows["twidth"] = (early_acoustic_windows["smax_bootstrap"] - early_acoustic_windows["smin_bootstrap"]) / epoch_sfreq
    early_acoustic_windows["tmin_bootstrap"] = early_acoustic_windows["smin_bootstrap"] / epoch_sfreq + epoch_tmin

    return early_sig_df, early_acoustic_windows


def prepare_late_acoustic_windows(
    late_acoustic_decoding_summary,
    late_acoustic_decoding_results,
    a_per_window_by_word_end,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # bring in smin, smax from full results
    late_sig_df = pd.merge(
        late_acoustic_decoding_summary,
        (
            late_acoustic_decoding_results
            [["subject", "electrode_idx", "phoneme_pair", "word_end", "smin", "smax"]]
        ).drop_duplicates(),
        how="left",
        on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
        validate="m:1",
    )

    # Late acoustic
    late_acoustic_windows = (
        pd.merge(
            late_sig_df.query("significant_target"),
            a_per_window_by_word_end.to_pandas(),
            how="left", on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
            suffixes=("_decoder", "_bootstrap"),
        )
        .query("smin_bootstrap >= smin_decoder and smax_bootstrap <= smax_decoder")
    )

    late_acoustic_windows["mean_diff_raw_med_abs"] = late_acoustic_windows["mean_diff_raw_med"].abs()

    GROUP_KEYS = ["subject", "electrode_idx", "phoneme_pair", "word_end"]
    MAX_GAP = 2  # samples of separation tolerated within a union

    late_acoustic_windows = (
        late_acoustic_windows
        .sort_values(GROUP_KEYS + ["smin_bootstrap"])
        .reset_index(drop=True)
    )

    late_acoustic_windows["contrast_sign"] = np.sign(late_acoustic_windows["mean_diff_raw_med"])

    # running max of window end within each group
    _run_max = (
        late_acoustic_windows
        .groupby(GROUP_KEYS, sort=False)["smax_bootstrap"]
        .cummax()
    )

    _new_group = (
        late_acoustic_windows[GROUP_KEYS] != late_acoustic_windows[GROUP_KEYS].shift(1)
    ).any(axis=1)
    _gap = late_acoustic_windows["smin_bootstrap"] > _run_max.shift(1) + MAX_GAP
    _sign_flip = (
        late_acoustic_windows["contrast_sign"]
        != late_acoustic_windows["contrast_sign"].shift(1)
    )

    _starts_new = _new_group | _gap | _sign_flip
    _starts_new.iloc[0] = True

    late_acoustic_windows["union_id"] = _starts_new.cumsum()

    # collapse each union to a single interval, scored by mean contrast
    late_acoustic_windows = (
        late_acoustic_windows
        .groupby(GROUP_KEYS + ["union_id", "s_early_offset"])
        .agg(
            smin_bootstrap=("smin_bootstrap", "min"),
            smax_bootstrap=("smax_bootstrap", "max"),
            smin_decoder=("smin_decoder", "first"),
            smax_decoder=("smax_decoder", "first"),
            mean_diff_raw_med_abs=("mean_diff_raw_med_abs", "mean"),
            mean_diff_raw_med=("mean_diff_raw_med", "mean"),
            n_windows=("smin_bootstrap", "size"),
            n_positive=("mean_diff_raw_med", lambda s: (s > 0).sum()),
        )
        .reset_index()
    )

    # retain union with largest mean contrast
    late_acoustic_windows = (
        late_acoustic_windows
        .sort_values("mean_diff_raw_med_abs")
        .groupby(GROUP_KEYS + ["s_early_offset"]).last().reset_index()
    )

    # compare to pod
    late_acoustic_windows = pd.merge(
        late_acoustic_windows,
        WORD_PHASE_DF.set_index("phase").loc["pod"][["word", "start"]].rename(columns={"start": "t_pod"}), # type: ignore
        left_on="word_end", right_on="word",
        how="left", validate="m:1"
    )
    late_acoustic_windows["tcenter_bootstrap"] = (late_acoustic_windows["smin_bootstrap"] + late_acoustic_windows["smax_bootstrap"]) / 2 / epoch_sfreq + epoch_tmin
    late_acoustic_windows["tcenter_bootstrap_from_pod"] = late_acoustic_windows["tcenter_bootstrap"] - late_acoustic_windows["t_pod"]
    late_acoustic_windows["twidth"] = (late_acoustic_windows["smax_bootstrap"] - late_acoustic_windows["smin_bootstrap"]) / epoch_sfreq

    late_acoustic_windows["t_early_offset"] = late_acoustic_windows["s_early_offset"] / epoch_sfreq + epoch_tmin
    late_acoustic_windows["tcenter_from_early_offset"] = late_acoustic_windows["tcenter_bootstrap"] - late_acoustic_windows["t_early_offset"]

    late_acoustic_windows["tmin_bootstrap"] = late_acoustic_windows["smin_bootstrap"] / epoch_sfreq + epoch_tmin
    late_acoustic_windows["tmin_bootstrap_from_pod"] = late_acoustic_windows["tmin_bootstrap"] - late_acoustic_windows["t_pod"]
    late_acoustic_windows["tmin_from_early_offset"] = late_acoustic_windows["tmin_bootstrap"] - late_acoustic_windows["t_early_offset"]

    late_acoustic_windows["lexical_evidence"] = (late_acoustic_windows.word_end.str[0] != late_acoustic_windows.phoneme_pair.str[0]).astype(int)
    late_acoustic_windows["late_acoustic_tuning_dummy"] = (late_acoustic_windows.mean_diff_raw_med > 0).astype(int)
    late_acoustic_windows["late_acoustic_tuning"] = late_acoustic_windows.apply(
        lambda xs: xs.phoneme_pair[xs.late_acoustic_tuning_dummy], axis=1
    )

    late_acoustic_windows["late_acoustic_tuning_matches_we"] = late_acoustic_windows["late_acoustic_tuning"] == late_acoustic_windows["word_end"].str[0]

    return late_sig_df, late_acoustic_windows


def _sum_window_effects(
    cell_row,
    b4_per_window,
    a_per_window_by_word_end,
):
    """
    Sum the ambiguous (perceptual) and endpoint (acoustic)
    contrasts over [smin, smax] for one cell
    """
    ambig = b4_per_window.filter(
        pl.col("subject") == cell_row.subject,
        pl.col("electrode_idx") == cell_row.electrode_idx,
        pl.col("phoneme_pair") == cell_row.phoneme_pair,
        pl.col("word_end") == cell_row.word_end,
        pl.col("smin") >= cell_row.smin,
        pl.col("smax") <= cell_row.smax,
    )
    ambig_other = b4_per_window.filter(
        pl.col("subject") == cell_row.subject,
        pl.col("electrode_idx") == cell_row.electrode_idx,
        pl.col("phoneme_pair") == cell_row.phoneme_pair,
        pl.col("word_end") != cell_row.word_end,
        pl.col("smin") >= cell_row.smin,
        pl.col("smax") <= cell_row.smax,
    )
    unambig_matched = a_per_window_by_word_end.filter(
        pl.col("subject") == cell_row.subject,
        pl.col("electrode_idx") == cell_row.electrode_idx,
        pl.col("phoneme_pair") == cell_row.phoneme_pair,
        pl.col("word_end") == cell_row.word_end,
        pl.col("smin") >= cell_row.smin,
        pl.col("smax") <= cell_row.smax,
    )
    unambig_mismatched = a_per_window_by_word_end.filter(
        pl.col("subject") == cell_row.subject,
        pl.col("electrode_idx") == cell_row.electrode_idx,
        pl.col("phoneme_pair") == cell_row.phoneme_pair,
        pl.col("word_end") != cell_row.word_end,
        pl.col("smin") >= cell_row.smin,
        pl.col("smax") <= cell_row.smax,
    )

    scalar_trials = pl.concat([
        ambig.select(pl.col("mean_diff_raw_med")),
        ambig_other.select(pl.col("mean_diff_raw_med")),
        unambig_matched.select(pl.col("mean_diff_raw_med")),
        unambig_mismatched.select(pl.col("mean_diff_raw_med")),
    ])

    return {
        "sum_ambig_effect": ambig.select(pl.col("mean_diff_raw_med")).mean().item(),
        "sum_ambig_other_effect": ambig_other.select(pl.col("mean_diff_raw_med")).mean().item(),
        "sum_unambig_matched_effect": unambig_matched.select(pl.col("mean_diff_raw_med")).mean().item(),
        "sum_unambig_mismatched_effect": unambig_mismatched.select(pl.col("mean_diff_raw_med")).mean().item(),
        "scale": scalar_trials.select(pl.col("mean_diff_raw_med").abs().max()).item(),
    }


def prepare_lpp_tuning_df(lpp, early_acoustic_windows,
                          b4_per_window, a_per_window_by_word_end):
    lpp_specific_results = []
    for _, site_row in lpp.query("projection_significant_uncorrected").iterrows():
        lpp_specific_results.append({
            **site_row.to_dict(),
            **_sum_window_effects(site_row, b4_per_window, a_per_window_by_word_end)
        })

    lpp_tuning_df = pd.DataFrame(lpp_specific_results)
    lpp_tuning_df["perceptual_tuning"] = (np.sign(lpp_tuning_df.sum_ambig_effect) > 0).astype(int)

    # merge in early acoustic information
    lpp_tuning_df = pd.merge(
        lpp_tuning_df,
        (
            early_acoustic_windows[["subject", "electrode_idx", "phoneme_pair", "word_end", "mean_diff_raw_med"]]
            .rename(columns={"mean_diff_raw_med": "early_acoustic_mean_diff_raw_med"})
            .assign(early_acoustic_tuning=lambda df: (np.sign(df.early_acoustic_mean_diff_raw_med) > 0).astype(int))
        ),
        on=["subject", "electrode_idx", "phoneme_pair", "word_end"],
    )

    return lpp_tuning_df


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
    assert len(x) == len(y) == len(dummy_variable), "All inputs must have the same length."
    if z is not None:
        assert len(z) == len(x), "All inputs must have the same length."
    dummies = pd.get_dummies(dummy_variable.astype("category"), drop_first=True, dtype=float)
    Z = np.column_stack([sm.add_constant(dummies.to_numpy())] + ([z] if z is not None else []))
    x_resid = sm.OLS(x, Z).fit().resid
    y_resid = sm.OLS(y, Z).fit().resid
    return stats.pearsonr(x_resid, y_resid)


def _resid(y, Z):
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ beta


def _resid_with_dummies(y, z, dummy_variable):
    dummies = pd.get_dummies(dummy_variable.astype("category"), drop_first=True, dtype=float)
    Z = np.column_stack([sm.add_constant(dummies.to_numpy())] + ([z] if z is not None else []))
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