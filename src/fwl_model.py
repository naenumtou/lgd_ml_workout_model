
import pandas as pd
import numpy as np
import warnings

import statsmodels.api as sm

from scipy import stats
from lifelines import WeibullAFTFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# Column names of processed/default_transaction and processed/default_recovery
ACC_ID_COL = "first_contract_id" #Primary key
STATUS_COL = "account_status" #Account status at default
DATE_COL = "as_of_month" #Monthly date column
AMOUNT_COL = "amount_adj" #Recovery cashflow amount

# Helper function
def _mapping_mev(
    df_ori: pd.DataFrame,
    df_mev: pd.DataFrame,
    key_map: str
) -> pd.DataFrame:

    """
    Data mapping with MEV(s).

    Description:
        Mapping MEV(s) to the default account and cashflow data.

    Args:
        df_ori (pd.DataFrame)     : Input default data or cashflow data.
        df_mev (pd.DataFrame)     : Input MEV(s) data.
        key_map (str)             : Date key for mapping.
                                  If data is default date, key mapping is "default_date".
                                  If data is cashflow date, key mapping is DATE_COL ("as_of_month").

    Returns:
        pd.DataFrame: Data with mapped MEV(s).

    Notes:
        - N/A.
    """

    df = (
        df_ori
        .set_index(key_map)
        .join(df_mev, how = "left")
    )

    return df

# Run a test on MEV(s) in column chunks (memory)
def _by_mev_chunks(
    func,
    df_mev: pd.DataFrame,
    chunk_size: int,
    **kwargs
) -> pd.DataFrame:

    """
    Run a correlation test on groups of MEV(s) columns and combine the results.

    Description:
        Mapping all MEV(s) to every cashflow row at once needs rows x MEV(s)
        memory (e.g. 525k x 840 = 3.5 GB). Each MEV(s) is tested separately,
        so running the test on column chunks gives the same result.

    Args:
        func (callable)             : Test function taking df_mev as keyword.
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        chunk_size (int)            : Number of MEV(s) columns per chunk.
        **kwargs                    : Other arguments of func.

    Returns:
        pd.DataFrame: Combined test result, 1 row per MEV(s).
    """

    cols = df_mev.columns
    return pd.concat(
        [func(df_mev = df_mev[cols[i:i + chunk_size]], **kwargs) for i in range(0, len(cols), chunk_size)]
    )

# Spearman rank correlation
def spearman_rank_corr(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str,
    chunk_size: int = 50
) -> pd.DataFrame:

    """
    Spearman rank correlation of each MEV(s), computed in chunks of MEV(s) columns.

    Description:
        See _spearman_rank_corr(). chunk_size limits memory (Default: 50).
    """

    return _by_mev_chunks(
        _spearman_rank_corr, df_mev, chunk_size,
        df_accounts = df_accounts, df_cashflow = df_cashflow, target_col = target_col
    )

def _spearman_rank_corr(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str
) -> pd.DataFrame:
    
    """
    Calculates a Spearman rank-order correlation coefficient and p-value.

    Description:
        Spearman's correlation assesses monotonic relationships (whether
        linear or not). It operates on the ranks of the data rather than raw
        values, making it robust to outliers and suitable for non-normally
        distributed or ordinal data.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        target_col (str)            : Target for calculation.

    Returns:
        pd.DataFrame: Spearman rank-order correlation coefficient and p-value.

    Notes:
        - If target_col is "time_to_resolution" default account level is calculated.
        - If target_col is "log_amount_rate" cashflow account level is calculated.
    """

    if target_col == "time_to_resolution":
        df = _mapping_mev(df_accounts, df_mev, "default_date")
        y = df[target_col].astype(float)
        n = y.shape[0]
        
    else:
        # Cashflow data preparation
        completed_ids = df_accounts.loc[df_accounts["resolved"] == 1, ACC_ID_COL]
        account_feats = df_accounts[[ACC_ID_COL, "ead"]].set_index(ACC_ID_COL)
    
        df = _mapping_mev(df_cashflow, df_mev, DATE_COL)
        df = df[df[ACC_ID_COL].isin(completed_ids)]
        df = df.join(account_feats, on = ACC_ID_COL)
        df = df[df[AMOUNT_COL] > 0]  #Only cashflow recieve
        df[target_col] = np.log(df[AMOUNT_COL] / df["ead"] + 1e-6) #Fit model on log scale
        y = df[target_col].astype(float)
        n = y.shape[0]
    
    X = df.loc[:, df.columns.isin(df_mev.columns)]

    # Average rank
    yr = stats.rankdata(y)
    Xr = np.apply_along_axis(stats.rankdata, 0, X)

    # Center ranks
    y0 = yr - yr.mean()
    X0 = Xr - Xr.mean(axis = 0)

    # Spearman rank correlation
    r = (y0 @ X0) / np.sqrt((y0 @ y0) * (X0 ** 2).sum(axis = 0))

    # p-values
    df = n - 2
    tstat = r * np.sqrt(df / (1 - r**2))
    p = 2 * stats.t.sf(np.abs(tstat), df)
    spre_rnk_output = pd.DataFrame(
        {
            f"{target_col}_stat": r,
            f"{target_col}_p_value": p 
        },
        index = df_mev.columns
    )

    return spre_rnk_output

# Point-biserial correlation
def point_biserial_corr(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str,
    chunk_size: int = 50
) -> pd.DataFrame:

    """
    Point-biserial correlation of each MEV(s), computed in chunks of MEV(s) columns.

    Description:
        See _point_biserial_corr(). chunk_size limits memory (Default: 50).
    """

    return _by_mev_chunks(
        _point_biserial_corr, df_mev, chunk_size,
        df_accounts = df_accounts, df_cashflow = df_cashflow, target_col = target_col
    )

def _point_biserial_corr(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str
) -> pd.DataFrame:
    

    """
    Calculates a point-biserial correlation coefficient and p-value.

    Description:
        This is used to measure the relationship between a binary (dichotomous)
        variable and a continuous variable. It is mathematically equivalent to
        Pearson's correlation where one variable is coded as 0 or 1.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        target_col (str)            : Target for calculation.

    Returns:
        pd.DataFrame: Point-biserial correlation coefficient and p-value.

    Notes:
        - N/A.
    """

    # Cashflow data preparation
    completed_ids = df_accounts.loc[df_accounts["resolved"] == 1, ACC_ID_COL]

    df = _mapping_mev(df_cashflow, df_mev, DATE_COL)
    df = df[df[ACC_ID_COL].isin(completed_ids)]
    df[target_col] = (df[AMOUNT_COL] != 0).astype(int) #Cashflow >, < 0 --> 1, Cashflow = 0 --> 0
    y = df[target_col].astype(float)
    n = y.shape[0]
    X = df.loc[:, df.columns.isin(df_mev.columns)]

    # Center
    y0 = y - y.mean()
    X0 = X - X.mean(axis = 0)

    # Point-biserial correlation
    r = (y0 @ X0) / np.sqrt((y0 @ y0) * (X0 ** 2).sum(axis = 0))

    # p-values
    df = n - 2
    t = r * np.sqrt(df / (1 - r**2))
    p = 2 * stats.t.sf(np.abs(t), df)
    point_biserial_output = pd.DataFrame(
        {
            f"{target_col}_stat": r,
            f"{target_col}_p_value": p 
        },
        index = df_mev.columns
    )

    return point_biserial_output

# Kruskal
def kruskal_algor(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str,
    chunk_size: int = 50
) -> pd.DataFrame:

    """
    Kruskal-Wallis H-test of each MEV(s), computed in chunks of MEV(s) columns.

    Description:
        See _kruskal_algor(). chunk_size limits memory (Default: 50).
    """

    return _by_mev_chunks(
        _kruskal_algor, df_mev, chunk_size,
        df_accounts = df_accounts, target_col = target_col
    )

def _kruskal_algor(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame,
    target_col: str
) -> pd.DataFrame:
    
    """
    Performs the Kruskal-Wallis H-test for independent samples.

    Description:
        This non-parametric method tests whether the median of two or more
        groups are significantly different. It is an alternative to One-Way
        ANOVA used when the data does not follow a normal distribution or
        is ordinal in nature.

    Args:
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        target_col (str)            : Target for calculation.

    Returns:
        pd.DataFrame: Kruskal-Wallis H-test for independent samples.

    Notes:
        - N/A.
    """
    
    df = _mapping_mev(df_accounts, df_mev, "default_date")
    df = df[df["resolved"] == 1] #Resolved only

    g = np.asarray(df[target_col]) #g --> (n,) group labels
    X = np.asarray(df.loc[:, df.columns.isin(df_mev.columns)]) #X --> (n, p) features
    n, p = X.shape

    # Encode groups
    groups, g_idx = np.unique(g, return_inverse = True)
    k = len(groups)


    Xr = np.apply_along_axis(stats.rankdata, 0, X) #Rank X in column wise
    n_g = np.bincount(g_idx) #Group sizes

    # Sum of ranks per group (k × p)
    rank_sum = np.zeros((k, p))
    for i in range(k):
        rank_sum[i] = Xr[g_idx == i].sum(axis = 0)

    # Kruskal–Wallis H (vectorized)
    H = (
        12 / (n * (n + 1))
        * np.sum((rank_sum ** 2) / n_g[:, None], axis = 0)
        - 3 * (n + 1)
    )

    # Tie correction
    def _tie_sum(v):
        _, t = np.unique(v, return_counts = True)
        return np.sum(t.astype(float) ** 3 - t)

    ties = np.apply_along_axis(_tie_sum, 0, X)

    C = 1 - ties / (n ** 3 - n)
    H_corrected = H / C
    eta2 = (H_corrected - k + 1) / (n - k)

    # p-values
    p = stats.chi2.sf(H_corrected, df = k - 1) #Tie corrected, same as scipy.stats.kruskal
    kruskal_output = pd.DataFrame(
        {
            f"{target_col}_stat": eta2,
            f"{target_col}_p_value": p 
        },
        index = df_mev.columns
    )

    return kruskal_output

# Model-based tests (one MEV at a time, cluster-robust by month)
def _zscore(s: pd.Series) -> pd.Series:

    """
    Standardize a series to mean 0 and standard deviation 1.

    Args:
        s (pd.Series): Input values.

    Returns:
        pd.Series: Standardized values. All NaN if the values are constant.
    """

    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else s * np.nan

def _month_key(d: pd.Series) -> np.ndarray:

    """
    Month key (YYYYMM) used as cluster group.

    Args:
        d (pd.Series): Date values.

    Returns:
        np.ndarray: Integer month keys.
    """

    return (d.dt.year * 100 + d.dt.month).to_numpy()

class _MevByRow:

    """
    MEV(s) values looked up for each row, one MEV(s) at a time.

    Description:
        Rows only differ by month, so the row --> month position is computed
        once and each MEV(s) column is taken by position. This avoids building
        a rows x MEV(s) table (e.g. 400k x 840 = 2.7 GB).

    Args:
        df_mev (pd.DataFrame)   : Input MEV(s) data (index = month-end date).
        dates (pd.Series)       : Date of each row.
    """

    def __init__(self, df_mev: pd.DataFrame, dates: pd.Series):
        self.df_mev = df_mev
        self.pos = df_mev.index.get_indexer(pd.DatetimeIndex(dates))

    def __getitem__(self, m: str) -> pd.Series:
        v = self.df_mev[m].to_numpy(dtype = float)
        out = np.where(self.pos >= 0, v[np.clip(self.pos, 0, None)], np.nan)
        return pd.Series(out)

def _run_per_mev(
    fit_one,
    df_mev: pd.DataFrame,
    target_col: str
) -> pd.DataFrame:

    """
    Run a one-MEV test for every MEV(s) column.

    Args:
        fit_one (callable)      : Function of one MEV(s) name returning (stat, p_value).
        df_mev (pd.DataFrame)   : Input MEV(s) data.
        target_col (str)        : Target name for output columns.

    Returns:
        pd.DataFrame: {target_col}_stat and {target_col}_p_value, 1 row per MEV(s).

    Notes:
        - If a fit fails (e.g. MEV(s) constant in the sample), stat and p-value are NaN.
    """

    out = []
    for m in df_mev.columns:
        try:
            out.append(fit_one(m))
        except Exception:
            out.append((np.nan, np.nan))

    return pd.DataFrame(out, index = df_mev.columns, columns = [f"{target_col}_stat", f"{target_col}_p_value"])

def _cluster_cov(
    H: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray
) -> np.ndarray:

    """
    Cluster-robust (sandwich) covariance of an M-estimator.

    Args:
        H (np.ndarray)          : Hessian of the log-likelihood (k x k).
        scores (np.ndarray)     : Score contribution of each row (n x k).
        groups (np.ndarray)     : Cluster key of each row (n,).

    Returns:
        np.ndarray: Covariance matrix (k x k), with small-sample factor G / (G - 1).
    """

    _, g_idx = np.unique(groups, return_inverse = True)
    S = np.zeros((g_idx.max() + 1, scores.shape[1]))
    np.add.at(S, g_idx, scores)
    G = S.shape[0]
    H_inv = np.linalg.inv(-H)

    return G / (G - 1) * H_inv @ (S.T @ S) @ H_inv

def _weibull_aft_fit(
    X: np.ndarray,
    log_t: np.ndarray,
    event: np.ndarray,
    max_iter: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    """
    Weibull AFT maximum likelihood by Newton-Raphson.

    Description:
        log T = X b + sigma W, W standard minimum extreme value (same model as
        lifelines WeibullAFTFitter). Censored rows contribute the survival
        function. Parameters are (b, log sigma).

    Args:
        X (np.ndarray)          : Design matrix with constant (n x k).
        log_t (np.ndarray)      : Log duration (n,).
        event (np.ndarray)      : 1 = resolved, 0 = censored (n,).
        max_iter (int)          : Maximum Newton iterations.

    Returns:
        tuple: (parameters (k + 1,), Hessian (k + 1 x k + 1), score of each row (n x k + 1)).
    """

    b = np.linalg.lstsq(X, log_t, rcond = None)[0]
    theta = np.append(b, np.log(np.std(log_t - X @ b)))

    def parts(theta):
        b, s = theta[:-1], theta[-1]
        z = np.clip((log_t - X @ b) * np.exp(-s), -50, 50)
        ez = np.exp(z)
        ll = np.sum(event * (z - s) - ez)
        lz = event - ez
        dz_db = -X * np.exp(-s)
        dz_ds = -z
        scores = np.column_stack([lz[:, None] * dz_db, lz * dz_ds - event])
        w = -ez
        H_bb = (dz_db * w[:, None]).T @ dz_db
        H_bs = (dz_db * (w * dz_ds)[:, None]).sum(axis = 0) + (X * (lz * np.exp(-s))[:, None]).sum(axis = 0)
        H_ss = np.sum(w * dz_ds ** 2 + lz * z)
        H = np.block([[H_bb, H_bs[:, None]], [H_bs[None, :], np.array([[H_ss]])]])
        return ll, scores, H

    ll, scores, H = parts(theta)
    for _ in range(max_iter):
        step = np.linalg.solve(-H, scores.sum(axis = 0))
        t = 1.0
        while True:
            new = theta + t * step
            ll_new, scores_new, H_new = parts(new)
            if ll_new >= ll - 1e-10 or t < 1e-8:
                break
            t /= 2
        done = abs(ll_new - ll) < 1e-9 * (1 + abs(ll))
        theta, ll, scores, H = new, ll_new, scores_new, H_new
        if done:
            break

    return theta, H, scores

def aft_cluster_test(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame,
    base_features: list = ["eir", "ead"]
) -> pd.DataFrame:

    """
    Time to resolution: Weibull AFT test of each MEV(s) with censoring.

    Description:
        Same model as the time to resolution model (Weibull AFT). Uses resolved
        and unsolved accounts; unsolved accounts are censored, so accounts that
        defaulted late (short follow-up) do not bias the result. Each MEV(s) at
        default date (standardized) is added to the base features. Standard
        errors are cluster-robust by default month, because MEV(s) only vary by month.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        base_features (list)        : Control features (Default: eir, ead).

    Returns:
        pd.DataFrame: time_to_resolution_stat and time_to_resolution_p_value, 1 row per MEV(s).

    Notes:
        - stat = coefficient on log time per 1 SD of MEV(s). Positive means higher MEV(s)
          --> longer time to resolution, same direction as Spearman correlation with time.
        - ead is scaled to millions for numerical stability (does not change the MEV(s) test).
        - Own Newton-Raphson fit (matches lifelines WeibullAFTFitter), about 100x faster.
    """

    base = df_accounts[base_features].copy()
    if "ead" in base:
        base["ead"] = base["ead"] / 1e6
    X0 = np.column_stack([np.ones(len(base)), base.to_numpy(dtype = float)])
    log_t = np.log(df_accounts["time_to_resolution"].to_numpy(dtype = float))
    event = df_accounts["resolved"].to_numpy(dtype = float)
    groups = _month_key(df_accounts["default_date"])
    mev_at_default = _MevByRow(df_mev, df_accounts["default_date"])

    def fit_one(m):
        z = _zscore(mev_at_default[m]).to_numpy()
        ok = ~np.isnan(z)
        X = np.column_stack([X0[ok], z[ok]])
        theta, H, scores = _weibull_aft_fit(X, log_t[ok], event[ok])
        V = _cluster_cov(H, scores, groups[ok])
        k = X.shape[1] - 1 #MEV(s) position
        se = np.sqrt(V[k, k])
        return theta[k], 2 * stats.norm.sf(abs(theta[k] / se))

    return _run_per_mev(fit_one, df_mev, "time_to_resolution")

def _resolved_panel(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame
) -> pd.DataFrame:

    """
    Cashflow panel of resolved accounts with account features.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.

    Returns:
        pd.DataFrame: Cashflow rows of resolved accounts with eir, ead.
    """

    acc = df_accounts.loc[df_accounts["resolved"] == 1, [ACC_ID_COL, "eir", "ead"]]
    return df_cashflow.merge(acc, on = ACC_ID_COL, how = "inner")

def logit_cluster_test(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame
) -> pd.DataFrame:

    """
    Cashflow occurrence: logistic test of each MEV(s), cluster-robust by month.

    Description:
        Target has_cf = 1 if cashflow is not zero in the month. Uses resolved
        accounts, same as the cashflow hazard model. Base features: eir, ead,
        month since default and resolution type dummies. Each MEV(s) at the
        cashflow month (standardized) is added.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.

    Returns:
        pd.DataFrame: has_cf_stat (coefficient per 1 SD) and has_cf_p_value, 1 row per MEV(s).

    Notes:
        - Own Newton-Raphson fit (same result as statsmodels Logit with cluster covariance), faster.
    """

    d = _resolved_panel(df_accounts, df_cashflow)
    y = (d[AMOUNT_COL] != 0).astype(int).to_numpy()
    X = pd.concat(
        [
            d[["eir", "month_since_default"]],
            (d["ead"] / 1e6).rename("ead"),
            pd.get_dummies(d["resolution_type"].astype(str), prefix = "rtype", drop_first = True).astype(float)
        ],
        axis = 1
    )
    X = sm.add_constant(X)
    groups = _month_key(d[DATE_COL])
    mev_at_month = _MevByRow(df_mev, d[DATE_COL])

    X0 = X.to_numpy(dtype = float)
    b0 = sm.Logit(y, X0).fit(disp = 0).params #Start values from base model

    def fit_one(m):
        z = _zscore(mev_at_month[m]).to_numpy()
        ok = ~np.isnan(z)
        Xm, yy = np.column_stack([X0[ok], z[ok]]), y[ok]
        b = np.append(b0, 0.0)
        for _ in range(50): #Newton-Raphson
            p = 1 / (1 + np.exp(-(Xm @ b)))
            H = -(Xm * (p * (1 - p))[:, None]).T @ Xm
            step = np.linalg.solve(-H, Xm.T @ (yy - p))
            b = b + step
            if np.max(np.abs(step)) < 1e-10:
                break
        p = 1 / (1 + np.exp(-(Xm @ b)))
        H = -(Xm * (p * (1 - p))[:, None]).T @ Xm
        V = _cluster_cov(H, Xm * (yy - p)[:, None], groups[ok])
        return b[-1], 2 * stats.norm.sf(abs(b[-1] / np.sqrt(V[-1, -1])))

    return _run_per_mev(fit_one, df_mev, "has_cf")

def ols_cluster_test(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame
) -> pd.DataFrame:

    """
    Cashflow amount: OLS test of each MEV(s), cluster-robust by month.

    Description:
        Target log_amount_rate = log(amount / EAD) for positive cashflows of
        resolved accounts after the default month, same as the cashflow amount
        model. Base features: log month since default and resolution type dummies.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.

    Returns:
        pd.DataFrame: log_amount_rate_stat (coefficient per 1 SD) and log_amount_rate_p_value, 1 row per MEV(s).
    """

    d = _resolved_panel(df_accounts, df_cashflow)
    d = d[(d[AMOUNT_COL] > 0) & (d["month_since_default"] > 0)].reset_index(drop = True)
    y = np.log(d[AMOUNT_COL] / d["ead"] + 1e-6).to_numpy()
    X = pd.concat(
        [
            np.log(d["month_since_default"]).rename("log_month_since_default"),
            pd.get_dummies(d["resolution_type"].astype(str), prefix = "rtype", drop_first = True).astype(float)
        ],
        axis = 1
    )
    X = sm.add_constant(X)
    groups = _month_key(d[DATE_COL])
    mev_at_month = _MevByRow(df_mev, d[DATE_COL])

    def fit_one(m):
        Xm = X.assign(mev = _zscore(mev_at_month[m]).to_numpy())
        r = sm.OLS(y, Xm).fit(cov_type = "cluster", cov_kwds = {"groups": groups})
        return r.params["mev"], r.pvalues["mev"]

    return _run_per_mev(fit_one, df_mev, "log_amount_rate")

def mnlogit_cluster_test(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame
) -> pd.DataFrame:

    """
    Resolution type: multinomial logistic test of each MEV(s), cluster-robust by default month.

    Description:
        Uses resolved accounts with status 100 at default, same as the resolution
        type model. Base features: eir, ead, time to resolution. Each MEV(s) at default date (standardized)
        is added. The MEV(s) has one coefficient per type (vs type 0); they are
        tested together with a Wald test.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.

    Returns:
        pd.DataFrame: resolution_type_stat (Wald chi-square) and resolution_type_p_value, 1 row per MEV(s).
    """

    d = df_accounts[(df_accounts["resolved"] == 1) & (df_accounts[STATUS_COL] == 100)].reset_index(drop = True)
    y = pd.Categorical(d["resolution_type"]).codes
    X = sm.add_constant(d[["eir", "time_to_resolution"]].assign(ead = d["ead"] / 1e6))
    groups = _month_key(d["default_date"])
    mev_at_default = _MevByRow(df_mev, d["default_date"])

    def fit_one(m):
        Xm = X.assign(mev = _zscore(mev_at_default[m]).to_numpy())
        r = sm.MNLogit(y, Xm).fit(disp = 0, maxiter = 200, cov_type = "cluster", cov_kwds = {"groups": groups})
        k = len(Xm.columns)
        pos = [eq * k + Xm.columns.get_loc("mev") for eq in range(r.params.shape[1])]
        b = r.params.to_numpy().T.ravel()[pos]
        V = np.asarray(r.cov_params())[np.ix_(pos, pos)]
        chi2 = float(b @ np.linalg.solve(V, b))
        return chi2, stats.chi2.sf(chi2, df = len(pos))

    return _run_per_mev(fit_one, df_mev, "resolution_type")

# Composit score
def composite_score(
    test_result: pd.DataFrame,
    weights: dict = None,
    p_threshold: float = 0.05,
    n_select: int = 10,
    n_print: int = None
) -> pd.DataFrame:
    
    """
    Composit score on each MEV(s) Feature.

    Description:
        All the tests are combined into one dataframe. The composit scores are
        computed by t-statistic from each that having statistical significant of
        p-value. The top-n MEV(s) is selected as the forward-looking model.

    Args:
        test_result (pd.DataFrame)  : Input combined tests table results.
        weights (dict, optional)    : Dictionary of weights for each test.
                                    Keys are test key. Values are weight of the test.
                                    {keys: values} --> {name (str): weight (float)}
                                    If None, the equal weights are considered.
        p_threshold (float)         : The threshold of p-value. Default is 0.05.
        n_select (int)              : Top-n MEV(s) of highest composit scores.
        n_print (int, optional)     : Number of MEV(s) to print. If None, n_select.

    Returns:
        pd.DataFrame: Top-n MEV(s) in rank order (also printed).

    Notes:
        - N/A.
    """
    
    # Drop select only correct sign or either sign
    df = test_result[((test_result["time_to_resolution_stat"] / test_result["sign"]) > 0) | (test_result["sign"] == 0)]

    # Weights per test
    if weights is None:
        weights = {"m1": 1.0, "m2": 1.0, "m3": 1.0, "m4": 1.0} #Equal important
    
    # Penalty mask --> if p > threshold --> ignore
    df["resolution_type_r"] = np.where(df["resolution_type_p_value"] < p_threshold, df["resolution_type_stat"], 0) #No abs, already scaled
    df["time_to_resolution_r"] = np.where(df["time_to_resolution_p_value"] < p_threshold, df["time_to_resolution_stat"].abs(), 0)
    df["log_amount_rate_r"] = np.where(df["log_amount_rate_p_value"] < p_threshold, df["log_amount_rate_stat"].abs(), 0)
    df["has_cf_r"] = np.where(df["has_cf_p_value"] < p_threshold, df["has_cf_stat"].abs(), 0)
   
    # Rank on each metric (higher = better)
    for col in ["resolution_type_r", "time_to_resolution_r", "log_amount_rate_r", "has_cf_r"]:
        df[f"r_{col}"] = stats.rankdata(df[col]) / len(df)  #Normalize 0–1
    
    # Weighted composite score
    df["composite_score"] = (
        weights["m1"] * df["r_resolution_type_r"] +
        weights["m2"] * df["r_time_to_resolution_r"]  +
        weights["m3"] * df["r_log_amount_rate_r"]  +
        weights["m4"] * df["r_has_cf_r"]
    ) / sum(weights.values())
    
    # Count significant on each model
    df["n_significant"] = (
        (df["resolution_type_p_value"] < p_threshold).astype(int) +
        (df["time_to_resolution_p_value"] < p_threshold).astype(int) +
        (df["log_amount_rate_p_value"] < p_threshold).astype(int) +
        (df["has_cf_p_value"] < p_threshold).astype(int)
    )

    # Sort
    df = df.sort_values(
        ['n_significant', 'composite_score'],
        ascending = [False, False]
    ).head(n_select) #Select top n

    # Print summary
    lines = 40
    print("\n" + "=" * lines)
    print("MEV(s) Significant Score")
    print("=" * lines)
    for _, row in df.head(n_print or n_select).iterrows():
        print(f"{row['mev']:<20}: {row['composite_score'] * 100:.2f}")
    
    return df.reset_index(drop = True)

# Out-of-time validation
def oot_validation(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame,
    candidates: list,
    split_date: str = "2017-12-31"
) -> pd.DataFrame:

    """
    Out-of-time check: does each MEV(s) improve prediction of later defaults?

    Description:
        Train on accounts defaulted up to split_date, test on accounts defaulted
        after it. For each of the 4 model components, a base model and the base
        model plus one MEV(s) are fitted on train and scored on test:
            - Time to resolution: Weibull AFT (eir, ead), test log-likelihood per account and concordance.
            - Resolution type: multinomial logistic (eir, ead, time to resolution), resolved status 100, test log-loss.
            - Cashflow occurrence: logistic (eir, ead, month since default, type dummies), test log-loss.
            - Cashflow amount: OLS on log(amount / EAD) (log month since default, type dummies), test RMSE.
        MEV(s) is standardized with the train mean and standard deviation.

    Args:
        df_accounts (pd.DataFrame)  : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        df_mev (pd.DataFrame)       : Input MEV(s) data.
        candidates (list)           : MEV(s) names to check.
        split_date (str)            : Last default date of train (Default: "2017-12-31").

    Returns:
        pd.DataFrame: 1 row per model (base + each MEV(s)), test metrics and improvement vs base.

    Notes:
        - Improvement columns are positive when the MEV(s) model is better than base.
        - ead is scaled to millions for numerical stability.
    """

    split = pd.Timestamp(split_date)
    acc = df_accounts.copy()
    acc["ead_m"] = acc["ead"] / 1e6
    is_train = acc["default_date"] <= split
    train_ids = set(acc.loc[is_train, ACC_ID_COL])

    # Account level data (MEV at default date)
    mev_default = _MevByRow(df_mev, acc["default_date"])
    acc = acc.reset_index(drop = True)

    # Cashflow level data of resolved accounts (MEV at cashflow month)
    panel = _resolved_panel(df_accounts, df_cashflow)
    panel["ead_m"] = panel["ead"] / 1e6
    panel["has_cf"] = (panel[AMOUNT_COL] != 0).astype(int)
    dummies = pd.get_dummies(panel["resolution_type"].astype(str), prefix = "rtype", drop_first = True).astype(float)
    panel = pd.concat([panel, dummies], axis = 1)
    rtype = list(dummies.columns)
    panel_train = panel[ACC_ID_COL].isin(train_ids).to_numpy()
    mev_month = _MevByRow(df_mev, panel[DATE_COL])

    amt = panel[(panel[AMOUNT_COL] > 0) & (panel["month_since_default"] > 0)].copy()
    amt["log_month"] = np.log(amt["month_since_default"])
    amt["y"] = np.log(amt[AMOUNT_COL] / amt["ead"] + 1e-6)
    amt_idx = amt.index.to_numpy()

    def zs(values, train_mask):
        mu, sd = values[train_mask].mean(), values[train_mask].std()
        return (values - mu) / sd

    def score(mev_name):
        out = {"mev": mev_name or "base"}
        extra = [] if mev_name is None else ["mev"]

        # Time to resolution
        d = acc[["eir", "ead_m", "time_to_resolution", "resolved"]].copy()
        if mev_name:
            d["mev"] = zs(mev_default[mev_name], is_train.to_numpy())
        aft = WeibullAFTFitter().fit(d[is_train.to_numpy()], "time_to_resolution", "resolved")
        test = d[~is_train.to_numpy()]
        out["ttr_loglik"] = aft.score(test, scoring_method = "log_likelihood")
        out["ttr_cindex"] = aft.score(test, scoring_method = "concordance_index")

        # Resolution type (resolved with status 100 at default, same as the model)
        r = ((acc["resolved"] == 1) & (acc[STATUS_COL] == 100)).to_numpy()
        Xr = d[["eir", "ead_m", "time_to_resolution"] + extra]
        y = acc["resolution_type"]
        tr, te = r & is_train.to_numpy(), r & ~is_train.to_numpy()
        clf = LogisticRegression(max_iter = 1000).fit(Xr[tr], y[tr])
        out["type_logloss"] = log_loss(y[te], clf.predict_proba(Xr[te]), labels = clf.classes_)

        # Cashflow occurrence
        Xc = panel[["eir", "ead_m", "month_since_default"] + rtype].copy()
        if mev_name:
            Xc["mev"] = zs(mev_month[mev_name], panel_train).to_numpy()
        clf = LogisticRegression(max_iter = 1000).fit(Xc[panel_train], panel.loc[panel_train, "has_cf"])
        out["cf_logloss"] = log_loss(panel.loc[~panel_train, "has_cf"], clf.predict_proba(Xc[~panel_train])[:, 1])

        # Cashflow amount
        Xa = sm.add_constant(amt[["log_month"] + rtype])
        if mev_name:
            Xa["mev"] = zs(mev_month[mev_name], panel_train).to_numpy()[amt_idx]
        a_train = panel_train[amt_idx]
        ols = sm.OLS(amt.loc[a_train, "y"], Xa[a_train]).fit()
        out["amt_rmse"] = float(np.sqrt(np.mean((amt.loc[~a_train, "y"] - ols.predict(Xa[~a_train])) ** 2)))

        return out

    res = pd.DataFrame([score(None)] + [score(m) for m in candidates]).set_index("mev")
    base = res.loc["base"]
    res["ttr_loglik_gain"] = res["ttr_loglik"] - base["ttr_loglik"]
    res["ttr_cindex_gain"] = res["ttr_cindex"] - base["ttr_cindex"]
    res["type_logloss_gain"] = base["type_logloss"] - res["type_logloss"]
    res["cf_logloss_gain"] = base["cf_logloss"] - res["cf_logloss"]
    res["amt_rmse_gain"] = base["amt_rmse"] - res["amt_rmse"]
    res["n_improved"] = (res[[c for c in res.columns if c.endswith("_gain") and c != "ttr_cindex_gain"]] > 0).sum(axis = 1)

    return res

# VIF screening in rank order
def vif_screen(
    df_mev: pd.DataFrame,
    ranked: list,
    start: str,
    end: str,
    max_vif: float = 5.0
) -> list:

    """
    Keep MEV(s) in rank order while the selected set has low multicollinearity.

    Description:
        Goes down the ranked list (best first). An MEV(s) is added only if every
        MEV(s) in the new set has VIF <= max_vif over the modeling period.

    Args:
        df_mev (pd.DataFrame)   : Input MEV(s) data.
        ranked (list)           : MEV(s) names, best first (e.g. from composite_score).
        start (str)             : First month of the modeling period.
        end (str)               : Last month of the modeling period.
        max_vif (float)         : VIF limit (Default: 5).

    Returns:
        list: Kept MEV(s) in rank order.
    """

    kept = []
    for m in ranked:
        trial = kept + [m]
        if len(trial) == 1:
            kept = trial
            continue
        X = sm.add_constant(df_mev.loc[start:end, trial].dropna()).to_numpy()
        vifs = [variance_inflation_factor(X, i + 1) for i in range(len(trial))]
        if max(vifs) <= max_vif:
            kept = trial

    return kept

# Variance inflation factor
def vif_table(
    df_mev: pd.DataFrame,
    features: list,
    start: str,
    end: str
) -> pd.DataFrame:

    """
    VIF and correlation of selected MEV(s) over the modeling period.

    Description:
        Measures multicollinearity between the selected MEV(s) using their
        monthly values between start and end. VIF above 5 (or 10) means the
        MEV(s) is largely explained by the others.

    Args:
        df_mev (pd.DataFrame)   : Input MEV(s) data.
        features (list)         : Selected MEV(s).
        start (str)             : First month of the modeling period.
        end (str)               : Last month of the modeling period.

    Returns:
        pd.DataFrame: VIF per MEV(s) and the correlation matrix.
    """

    X = df_mev.loc[start:end, features].dropna()
    Xc = sm.add_constant(X)
    vif = pd.Series(
        [variance_inflation_factor(Xc.to_numpy(), i + 1) for i in range(len(features))],
        index = features, name = "vif"
    )

    return pd.concat([vif, X.corr().round(3)], axis = 1)

