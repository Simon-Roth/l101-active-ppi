"""Blind human check of what the generic predictor picks on the held-out pairs (Section 5; Appendix; notebook 05).

    blind_sample          draw k segments from the highest and k from the lowest tenth of sampling scores, pair
                          each source with two shuffled translations (no scores, no tenths, no system names)
    evaluate_human_check  compare the native speaker's labels between the two tenths (exact Fisher test,
                          equal-length Mantel-Haenszel test, and agreement with MQM major errors)
    agreement             percent agreement and Scott's pi between two binary label vectors, with bootstrap CIs
    bins                  length bin of each segment
    at_equal_length       difference of a label's rate between two groups at equal length
"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

from ppi_mt import predictor
from ppi_mt.data import Campaign


def agreement(a, b, reps: int = 2000, seed: int = 0) -> dict:
    """Observed agreement and Scott's pi (Scott, 1955) between two 0/1 label vectors over the same n items."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    assert a.shape == b.shape and a.ndim == 1 and len(a) > 0, "two label vectors of the same length"
    assert np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all(), "labels must be 0 or 1"

    def both(x, y):
        p_o = (x == y).mean(-1)
        q = (x.mean(-1) + y.mean(-1)) / 2
        p_e = q ** 2 + (1 - q) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            pi = np.where(p_e < 1, (p_o - p_e) / (1 - p_e), np.nan)
        return p_o, pi

    p_o, pi = both(a, b)
    idx = np.random.default_rng(seed).integers(0, len(a), (reps, len(a)))
    boot_o, boot_pi = both(a[idx], b[idx])
    boot_pi = boot_pi[np.isfinite(boot_pi)]
    lo_pi, hi_pi = np.percentile(boot_pi, [2.5, 97.5]) if len(boot_pi) else (np.nan, np.nan)
    lo_o, hi_o = np.percentile(boot_o, [2.5, 97.5])
    return {"n": len(a), "positive a": int(a.sum()), "positive b": int(b.sum()),
            "agreement": float(p_o), "agreement lo": float(lo_o), "agreement hi": float(hi_o),
            "pi": float(pi), "pi lo": float(lo_pi), "pi hi": float(hi_pi)}


def bins(length, width: int) -> np.ndarray:
    """Length bin of each segment: bin k holds (k - 1) * width < length <= k * width."""
    return np.ceil(np.asarray(length, dtype=float) / width).astype(int)


def at_equal_length(y, group, length, width: int, n_perm: int = 20_000, seed: int = 0) -> dict:
    """Mantel-Haenszel within-bin permutation and exact hypergeometric test comparing binary label `y`
    between group A (`group` True) and group B (`group` False) at equal length."""
    y, group = np.asarray(y, dtype=int), np.asarray(group, dtype=bool)
    assert np.isin(y, (0, 1)).all(), "labels must be 0 or 1"
    b = bins(length, width)
    shared = [k for k in np.unique(b) if group[b == k].any() and (~group[b == k]).any()]
    if not shared:
        return {"rate a": np.nan, "rate b": np.nan, "n a": 0, "n b": 0, "within": np.nan, "p": np.nan,
                "p exact": np.nan}
    rng = np.random.default_rng(seed)
    x_obs, x_mean, x_perm, x_dist = 0, 0.0, np.zeros(n_perm), np.array([1.0])
    n_a = n_b = V = 0
    weights, differences = [], []
    for k in shared:
        yk, gk = y[b == k], group[b == k]
        nk, nak, vk = len(yk), int(gk.sum()), int(yk.sum())
        x_obs += int(yk[gk].sum())
        x_mean += nak * vk / nk
        order = np.argsort(rng.random((n_perm, nk)), axis=1)
        x_perm += yk[order[:, :nak]].sum(1)
        x_dist = np.convolve(x_dist, hypergeom(nk, vk, nak).pmf(np.arange(nak + 1)))
        n_a, n_b, V = n_a + nak, n_b + nk - nak, V + vk
        weights.append(nak * (nk - nak) / nk)
        differences.append(yk[gk].mean() - yk[~gk].mean())
    far = np.abs(x_obs - x_mean) - 1e-9
    p = (1 + np.sum(np.abs(x_perm - x_mean) >= far)) / (n_perm + 1)
    p_exact = x_dist[np.abs(np.arange(len(x_dist)) - x_mean) >= far].sum()
    return {"rate a": x_obs / n_a, "rate b": (V - x_obs) / n_b, "n a": n_a, "n b": n_b,
            "within": float(np.dot(weights, differences) / np.sum(weights)), "p": float(p),
            "p exact": float(min(p_exact, 1.0))}


def blind_sample(c: Campaign, u: np.ndarray, k: int = 15, share: float = 0.1, seed: int = 0, shown_ok=None):
    """Build a blind evaluation worksheet for a native speaker of `c.lp`: `k` segments drawn at random from the
    top `share` of `u` and `k` from the bottom `share`, shuffled with `seed`.

    Each row shows the source segment and two MT outputs chosen label-free (the systems with the highest
    and lowest metric score on that segment, COMET-22 on WMT22, randomly ordered as translation_a and translation_b). Returns (blind_df, key_df):
    `blind_df` contains no scores, groups or system names; `key_df` maps each `id` back to `segment`, `group`,
    `length`, `sys_a`, `sys_b`. If `shown_ok` (N, S) is given, the two outputs are the highest- and lowest-scoring
    among the systems marked True on that segment (used on WMT24++ en-el, where a few outputs are not Greek
    translations at all; `data.output_ok`).
    """
    high, low = predictor.extremes(u, k=k, share=share, seed=seed)
    rng = np.random.default_rng(seed + 100)
    rows = []
    for group, indices in (("highest", high), ("lowest", low)):
        for i in indices:
            ok = np.ones(len(c.systems), dtype=bool) if shown_ok is None else np.asarray(shown_ok[i], dtype=bool)
            assert ok.sum() >= 2, f"segment {i}: fewer than two outputs can be shown"
            scores = np.where(ok, c.m[i], np.nan)
            s_hi, s_lo = int(np.nanargmax(scores)), int(np.nanargmin(scores))
            if s_hi == s_lo:                              # all shown candidates score the same
                s_lo = next(j for j in np.r_[s_hi + 1:len(ok), 0:s_hi] if ok[j])
            if rng.random() < 0.5:
                s_a, s_b = s_hi, s_lo
            else:
                s_a, s_b = s_lo, s_hi
            rows.append({
                "segment": int(i),
                "group": group,
                "length": float(c.words[i]),
                "source": c.source[i],
                "translation_a": str(c.outputs[i, s_a]),
                "translation_b": str(c.outputs[i, s_b]),
                "sys_a": c.systems[s_a],
                "sys_b": c.systems[s_b],
            })
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "id", np.arange(1, len(df) + 1))
    blind_df = df[["id", "source", "translation_a", "translation_b"]].copy()
    key_df = df[["id", "segment", "group", "length", "sys_a", "sys_b"]].copy()
    return blind_df, key_df


def evaluate_human_check(key_df: pd.DataFrame, labels_df: pd.DataFrame, label_cols=("hard_source", "major_error"),
                         width: int = 5, mqm_major: np.ndarray = None, seed: int = 0) -> pd.DataFrame:
    """Compare the native speaker's blind labels between the highest and lowest tenths of sampling scores.

    For each binary column in `label_cols`, computes rate in the highest and lowest tenths, their difference,
    two-sided Fisher exact p-value, Mantel-Haenszel equal-length within-bin difference and exact p-value, and
    (when `mqm_major` is given for `major_error`) observed agreement with MQM major errors on the two shown
    translations.
    """
    merged = key_df.merge(labels_df, on="id", validate="one_to_one")
    is_high = (merged["group"] == "highest").to_numpy()
    length = merged["length"].to_numpy()
    out = []
    for col in label_cols:
        y = merged[col].to_numpy(dtype=int)
        assert np.isin(y, (0, 1)).all(), f"{col} must be 0 or 1"
        n_hi, n_lo = int(is_high.sum()), int((~is_high).sum())
        k_hi, k_lo = int(y[is_high].sum()), int(y[~is_high].sum())
        _, p_fisher = fisher_exact([[k_hi, n_hi - k_hi], [k_lo, n_lo - k_lo]])
        eq = at_equal_length(y, is_high, length, width=width, n_perm=10_000, seed=seed)
        row = {
            "label": col,
            "n_high": n_hi, "n_low": n_lo,
            "rate_high": k_hi / n_hi, "rate_low": k_lo / n_lo,
            "diff": k_hi / n_hi - k_lo / n_lo,
            "p_fisher": float(p_fisher),
            "within_eq": eq["within"], "p_eq": eq["p exact"],
            "n_eq_high": eq["n a"], "n_eq_low": eq["n b"],
            "mqm_agreement": np.nan,
            "mqm_pi": np.nan,
        }
        if mqm_major is not None and col == "major_error":
            agr = agreement(y, mqm_major, seed=seed)
            row["mqm_agreement"] = agr["agreement"]
            row["mqm_pi"] = agr["pi"]
        out.append(row)
    return pd.DataFrame(out).set_index("label")
