import numpy as np
import scipy.stats as stats

# ============================================================
# Helper to compute p-values with different tests
# ============================================================

def compute_p_value(group1, group2,
                    test_type='ranksums',
                    n_perm=10000,
                    random_state=None,
                    return_effect_size=False):
    """
    Compute a p-value between two 1D samples according to 'test_type'.

    test_type in:
      - 'ranksums'      : scipy.stats.ranksums (independent, non-parametric)
      - 'mannwhitney'   : scipy.stats.mannwhitneyu (independent, non-parametric)
      - 'ttest_ind'     : Welch t-test (independent, parametric)
      - 'ttest_rel'     : paired t-test (parametric)
      - 'wilcoxon'      : Wilcoxon signed-rank (paired, non-parametric)
      - 'perm_ind'      : independent permutation test on mean difference
      - 'perm_paired'   : paired permutation test on mean difference (sign-flipping)
      - 'perm_paired_t' : paired permutation t-test (sign-flipping on t-statistic)

    return_effect_size : bool
        If False (default), return p (float) — backward-compatible.
        If True, return (p, effect_size) tuple.
        Effect size measures:
          wilcoxon    -> rank-biserial r = |1 - 2W / (n*(n+1)/2)|, range [0,1]
          ttest_rel   -> Cohen's d = |mean(d) / std(d, ddof=1)|
          ranksums    -> r = |z| / sqrt(n1+n2)
          mannwhitney -> rank-biserial r = |1 - 2U / (n1*n2)|, range [0,1]
          ttest_ind   -> Cohen's d pooled = |mean1-mean2| / sqrt((var1+var2)/2)
          perm tests  -> |mean_diff| / pooled_sd
        NaN inputs -> (nan, nan) when return_effect_size=True, nan otherwise.
    """

    g1 = np.asarray(group1, dtype=float)
    g2 = np.asarray(group2, dtype=float)

    PAIRED_TESTS = {'ttest_rel', 'wilcoxon', 'perm_paired', 'perm_paired_t'}

    if test_type in PAIRED_TESTS:
        # Paired tests rely on positional correspondence (g1[k] <-> g2[k]),
        # so group1/group2 must already be the same length, and any NaN
        # must drop BOTH elements of a pair to keep them aligned. Removing
        # NaNs independently (as for unpaired tests) would silently
        # desynchronize the pairing if g1 and g2 have NaNs at different
        # positions.
        if g1.size != g2.size:
            raise ValueError(
                f"Paired test '{test_type}' requires group1 and group2 of "
                f"equal length (positional correspondence), got "
                f"{g1.size} and {g2.size}."
            )
        pair_mask = np.isfinite(g1) & np.isfinite(g2)
        g1 = g1[pair_mask]
        g2 = g2[pair_mask]
    else:
        # Independent tests: NaNs may be removed independently per group.
        g1 = g1[np.isfinite(g1)]
        g2 = g2[np.isfinite(g2)]

    if g1.size == 0 or g2.size == 0:
        return (np.nan, np.nan) if return_effect_size else np.nan

    # ------------------------------------------------------------------
    # Independent non-parametric (default)
    # ------------------------------------------------------------------
    if test_type == 'ranksums':
        stat, p = stats.ranksums(g1, g2)
        if return_effect_size:
            es = abs(stat) / np.sqrt(len(g1) + len(g2))
            return p, es
        return p

    elif test_type == 'mannwhitney':
        U, p = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        if return_effect_size:
            n1, n2 = len(g1), len(g2)
            es = abs(1 - 2 * U / (n1 * n2))
            return p, es
        return p

    # ------------------------------------------------------------------
    # Independent parametric
    # ------------------------------------------------------------------
    elif test_type == 'ttest_ind':
        stat, p = stats.ttest_ind(g1, g2, equal_var=False)  # Welch
        if return_effect_size:
            es = abs(np.mean(g1) - np.mean(g2)) / np.sqrt((np.var(g1, ddof=1) + np.var(g2, ddof=1)) / 2)
            return p, es
        return p

    # ------------------------------------------------------------------
    # Paired parametric
    # ------------------------------------------------------------------
    elif test_type == 'ttest_rel':
        # g1, g2 already equal length and pair-aligned (see NaN handling above).
        stat, p = stats.ttest_rel(g1, g2)
        if return_effect_size:
            d = g1 - g2
            es = abs(np.mean(d) / np.std(d, ddof=1))
            return p, es
        return p

    # ------------------------------------------------------------------
    # Paired non-parametric
    # ------------------------------------------------------------------
    elif test_type == 'wilcoxon':
        # W = min of the two rank sums (two-sided default)
        W, p = stats.wilcoxon(g1, g2)
        if return_effect_size:
            n = len(g1)
            es = abs(1 - 2 * float(W) / (n * (n + 1) / 2))
            return p, es
        return p

    # ------------------------------------------------------------------
    # Permutation tests
    # ------------------------------------------------------------------
    if random_state is None:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(random_state)

    if test_type == 'perm_ind':
        x = g1
        y = g2
        obs = np.mean(x) - np.mean(y)
        pooled = np.concatenate([x, y])
        n1 = len(x)

        count = 0
        for _ in range(n_perm):
            perm = rng.permutation(pooled)
            x_perm = perm[:n1]
            y_perm = perm[n1:]
            diff = np.mean(x_perm) - np.mean(y_perm)
            if abs(diff) >= abs(obs):
                count += 1
        p = (count + 1) / (n_perm + 1)
        if return_effect_size:
            pooled_sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
            es = abs(obs) / pooled_sd if pooled_sd > 0 else np.nan
            return p, es
        return p

    elif test_type == 'perm_paired':
        # g1, g2 already equal length and pair-aligned (see NaN handling above).
        n = g1.size
        if n == 0:
            return (np.nan, np.nan) if return_effect_size else np.nan

        d = g1 - g2
        obs = np.mean(d)

        count = 0
        for _ in range(n_perm):
            signs = rng.choice([-1, 1], size=n)
            d_perm = d * signs
            diff = np.mean(d_perm)
            if abs(diff) >= abs(obs):
                count += 1
        p = (count + 1) / (n_perm + 1)
        if return_effect_size:
            sd = np.std(d, ddof=1)
            es = abs(obs) / sd if sd > 0 else np.nan
            return p, es
        return p

    elif test_type == 'perm_paired_t':
        # Paired permutation t-test using sign-flipping on t-statistic.
        # g1, g2 already equal length and pair-aligned (see NaN handling above).
        n = g1.size
        if n == 0:
            return (np.nan, np.nan) if return_effect_size else np.nan
        if n < 2:
            return (np.nan, np.nan) if return_effect_size else np.nan

        d = g1 - g2
        d_bar = np.mean(d)
        s_d = np.std(d, ddof=1)
        if s_d == 0:
            p = 1.0 if d_bar == 0 else np.nan
            return (p, np.nan) if return_effect_size else p
        obs_t = d_bar / (s_d / np.sqrt(n))

        count = 0
        for _ in range(n_perm):
            signs = rng.choice([-1, 1], size=n)
            d_perm = d * signs
            d_bar_perm = np.mean(d_perm)
            s_d_perm = np.std(d_perm, ddof=1)
            if s_d_perm > 0:
                t_perm = d_bar_perm / (s_d_perm / np.sqrt(n))
                if abs(t_perm) >= abs(obs_t):
                    count += 1
        p = (count + 1) / (n_perm + 1)
        if return_effect_size:
            es = abs(d_bar) / s_d  # Cohen's d for paired
            return p, es
        return p

    else:
        raise ValueError(f"Unknown test_type: {test_type}")
