
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# Column names of processed/default_transaction and processed/default_recovery
ACC_ID_COL = "first_contract_id" #Primary key
AMOUNT_COL = "amount_adj" #Recovery cashflow amount
STATUS_COL = "account_status" #Account status at default

# Residual cashflow
def residual_cashflow(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_cf_incomplete: pd.DataFrame,
    type_proba_df: pd.DataFrame
) -> pd.DataFrame:

    """
    Compute residual cashflow.

    Description:
        Compute residual cashflow combine both of solved and unsolved cases.
        For solved cases, using the same logic calculation from compute_actual_lgd()
        and for unsolved cases, using the same logic calculation from
        build_unsolved_default_fwl_data(). These are because it needs to minimise
        the difference between unbias/FWL LGD and residual LGD.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_cashflow (pd.DataFrame)          : Input actual cashflow data.
        df_cf_incomplete (pd.DataFrame)     : Input estimated cashflow data.
        type_proba_df (pd.DataFrame)        : Input probability of resolution types.

    Returns:
        pd.DataFrame: Data with final cashflow combined both of actual from resolved and estimated from unsolved.

    Notes:
        - Observed months (default to censor date) use actual cashflow, including months with zero
          recovery. The model estimate is used only for months after the censor date.
        - The estimated cashflow is weighted by the probability of resolution types.
        - The estimated resolution type is using the highest probability from resolution types model.
        - Unsolved accounts with net negative recovery (net_negative = 1) get no estimated recovery
          (LGD = 100%), the same as compute_est_lgd().
    """

    # Incompleted cashflow calculation
    df = df_cf_incomplete.copy()
    incomplete_ids = df[ACC_ID_COL].unique().tolist()
    resolved_type = type_proba_df.columns[1:]

    # PV of actual recovery
    # Actual recovery where Month since default at 0 is already flagged as 0 cashflow
    actual_cashflow = df_cashflow[df_cashflow[ACC_ID_COL].isin(incomplete_ids)]
    eir = df_accounts.set_index(ACC_ID_COL)["eir"].to_dict()
    actual_cashflow["eir"] = actual_cashflow[ACC_ID_COL].map(eir)
    actual_cashflow["pv"] = actual_cashflow[AMOUNT_COL] / (1 + actual_cashflow["eir"] / 12) ** actual_cashflow["month_since_default"]

    # PV of estimate recovery
    # Month since default at 0 --> do not calculate recovery since it is default date
    for tpy in resolved_type:
        p_cf = np.where(df["month_since_default"] == 0, 0, df[f"{tpy}_p_cf"])
        df[f"pv_{tpy}"] = (p_cf * df["ead"] * df[f"{tpy}_cf_rate"]) / (1 + df["eir"] / 12) ** df["month_since_default"]

    # Using actual recovery with model to avoid underestimate LGD
    df = pd.merge(
        df,
        actual_cashflow[[ACC_ID_COL, "month_since_default", "pv"]],
        how = "left",
        left_on = [ACC_ID_COL, "month_since_default"],
        right_on = [ACC_ID_COL, "month_since_default"]
    )
    
    # Observed month (in actual panel, even zero) --> actual recovery. After censor date --> estimate recovery
    mask = df["pv"].notna()
    for tpy in resolved_type:
        df[f"pv_{tpy}"] = np.where(
            mask,
            df["pv"],
            df[f"pv_{tpy}"]
        )

    # Probability of cashflow weighted
    # Mapping resolution type
    df = pd.merge(
        df,
        type_proba_df,
        how = "left",
        left_on = [ACC_ID_COL],
        right_on = [ACC_ID_COL]
    )
    df['pv_amount'] = sum(df[f'pv_{c}'] * df[c] for c in resolved_type)

    # Net negative recovery --> no recovery (LGD = 100%)
    net_neg = df[ACC_ID_COL].map(df_accounts.set_index(ACC_ID_COL)["net_negative"]).eq(1)
    df.loc[net_neg, "pv_amount"] = 0.0

    # Find resolution type for unsolved cases
    unsolved_type = type_proba_df.copy()
    unsolved_type["est_res_type"] = (
        unsolved_type[resolved_type].idxmax(axis = 1)
    )
    unsolved_type = unsolved_type.set_index(ACC_ID_COL)["est_res_type"]
    df["res_type_final"] = df[ACC_ID_COL].map(unsolved_type)

    # Completed cashflow calculation
    completed_ids = df_accounts.loc[df_accounts["resolved"] == 1, ACC_ID_COL].tolist() #Only resolved cases
    panel = df_cashflow.loc[df_cashflow[ACC_ID_COL].isin(completed_ids), [ACC_ID_COL, "month_since_default", AMOUNT_COL]]
    account_feats = df_accounts[[ACC_ID_COL, "eir", "ead", "resolution_type"]].set_index(ACC_ID_COL)
    panel = panel.join(account_feats, on = ACC_ID_COL).rename(
        columns = {
            "resolution_type": "res_type_final"
        }
    )

    # Discount cashflow
    panel["pv_amount"] = panel[AMOUNT_COL] / (1 + panel["eir"] / 12) ** panel["month_since_default"]

    # Combine table
    keep_cols = [ACC_ID_COL, "month_since_default", "ead", "eir", "pv_amount", "res_type_final"]
    df_comb = pd.concat(
        [df[keep_cols], panel[keep_cols]],
        axis = 0,
        ignore_index = True
    )

    # Mapping default status
    acc_status = df_accounts.set_index(ACC_ID_COL)[STATUS_COL].to_dict()
    df_comb[STATUS_COL] = df_comb[ACC_ID_COL].map(acc_status)
    df_comb["res_type_final"] = df_comb["res_type_final"].astype(int)

    return df_comb

# Residual LGD
def residual_lgd(
    df_res_cashflow: pd.DataFrame,
) -> pd.DataFrame:
    
    """
    Compute residual LGD.

    Description:
        Residual LGD refers to the expected loss for customers who are already classified in Stage 3.
        The main distinction between LGD for Stage 1 and Stage 2 and Residual LGD for Stage 3 is as follows:
            - LGD for Stage 1 and Stage 2 applies to performing customers and estimates losses based on
              the total expected recovery after a potential default.
            - Residual LGD for Stage 3 focuses only on the remaining recoverable amount. It is influenced
              by how long a customer has been in Stage 3. The longer the customer stays in Stage 3,
              the lower the expected future recovery, resulting in a higher LGD.
        
    Args:
        df_res_cashflow (pd.DataFrame)  : Input final cashflow combined both of actual from resolved
                                          and estimated from unsolved.

    Returns:
        pd.DataFrame: Residual LGD table by default status and resolution type.

    Notes:
        - The input final cashflow is re-built by the equal range of month since default.
        - Cumulative recovery of each account is capped at its EAD, so month 0 residual LGD equals
          the EAD-weighted LGD by default status and resolution type from compute_est_lgd().
        - Saving the result is done by the caller.
    """

    # Create equal range before aggregate to avoid negatively increase
    # Create all possible cashflow ranges
    months = pd.DataFrame(
        {
            "month_since_default": range(
                df_res_cashflow["month_since_default"].min(),
                df_res_cashflow["month_since_default"].max() + 1
       
            )
        }
    )
    
    # Prepare account for mapping
    account_map = df_res_cashflow.drop(["pv_amount", "month_since_default"], axis = 1).drop_duplicates()
    panel = account_map.merge(months, how = "cross")

    # Map fully cashflow
    cashflow = (
        panel
        .merge(
            df_res_cashflow[[ACC_ID_COL, "month_since_default", "pv_amount"]],
            how = "left",
            on = [ACC_ID_COL, "month_since_default"]
        )
        .sort_values(by = [ACC_ID_COL, "month_since_default"])
    )
    cashflow["pv_amount"] = cashflow["pv_amount"].mask(cashflow["pv_amount"] < 0) #Negative will replace with NaN
    cashflow["cum_pv_amount"] = (
        cashflow["pv_amount"]
        .fillna(0)
        .groupby(cashflow[ACC_ID_COL])
        .cumsum()
    )

    # Percent recovery to EAD, capped at 100% per account
    # (same as LGD clipped to 0% in compute_actual_lgd() and compute_est_lgd())
    cashflow["recovery_to_ead"] = (cashflow["cum_pv_amount"] / cashflow["ead"]).clip(upper = 1.0)
    
    # Aggregated by default status, resolution type and month since default
    df = (
        cashflow
        .assign(w = cashflow["recovery_to_ead"] * cashflow["ead"])
        .groupby([STATUS_COL, "res_type_final", "month_since_default"], as_index = False)
        .agg(
            ead = ("ead", "sum"),
            w = ("w", "sum")
        )
    ).sort_values([STATUS_COL, "res_type_final", "month_since_default"])

    # Average of %recovery
    df["recovery_to_ead"] = df["w"] / df["ead"]

    # Enforce monotonic
    df["recovery_to_ead"] = (
        df.groupby([STATUS_COL, "res_type_final"])["recovery_to_ead"]
        .cummax()
    )

    # Remaining EAD
    df["remaining_ead"] = 1 - df["recovery_to_ead"]

    # Ultimate recovery
    df["ultimate_recovery"] = (
        df
        .groupby([STATUS_COL, "res_type_final"])["recovery_to_ead"]
        .transform("max")
    )

    # Expected recovery
    df["expected_recovery"] = df["ultimate_recovery"] - df["recovery_to_ead"]

    # Residual LGD
    df["residual_lgd"] = 1 - df["expected_recovery"] / df["remaining_ead"]
    
    return df
