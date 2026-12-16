
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

TERMINAL_STATUS = [202, 204, 205] #Repossession, Loss, Damage

# Input preparation
def prepare_inputs(
    df_loan: pd.DataFrame,
    df_recovery: pd.DataFrame,
    acc_id_col: str,
    contract_col: str,
    date_col: str,
    status_col: str,
    amount_col: str,
    last_period: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Prepare loan and recovery transactions for default identification.

    Description:
        Keeps the column names of the source data and adds the fields needed
        downstream. All calculations are by acc_id_col (first_contract_id), so
        a rewritten contract and its successor are one account. The resolution
        date is taken from the last row of the account and moved to month end
        to match the monthly snapshots. Recovery is summed per account and month.

    Args:
        df_loan (pd.DataFrame)      : Loan transaction (1 row per contract per month).
        df_recovery (pd.DataFrame)  : Recovery transaction (1 row per contract per month).
        acc_id_col (str)            : Account key (first_contract_id).
        contract_col (str)          : Contract key (contract_id).
        date_col (str)              : Snapshot month column.
        status_col (str)            : Account status column.
        amount_col (str)            : Recovery amount column.
        last_period (pd.Timestamp)  : The latest snapshot month.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - Loan data: acc_id_col, date_col, status_col, aging, ead, eir (decimal), resolution_date, censor_date.
            - Recovery data: acc_id_col, date_col, amount_col (1 row per account per month).

    Notes:
        - eir is converted from percent to decimal (annual basis).
        - ead is outstanding, except on terminal rows (202, 204, 205) where
          outstanding is 0 and the balance is in terminated_amount.
        - resolution_date: status 0 --> date_closed_adj; status 202, 204, 205
          --> latest of date_terminated_adj and date_closed_adj. Month end.
        - censor_date is the last month the account is observed. It equals
          last_period for open accounts, and is earlier for accounts that
          leave the data while still active (100) with no closing or
          terminal row; those are censored at that month.
    """

    print("=== Processing ===\n[INFO]: Prepare input data")

    df = df_loan.sort_values([acc_id_col, date_col, contract_col]).reset_index(drop = True)

    # Exposure: terminal rows carry the balance in terminated_amount
    is_terminal = df[status_col].isin(TERMINAL_STATUS)
    df["ead"] = np.where(is_terminal, df["terminated_amount"], df["outstanding"])

    # EIR in decimal; fill missing months from the same contract
    df["eir"] = df.groupby(contract_col)["eir"].ffill()
    df["eir"] = df.groupby(contract_col)["eir"].bfill() / 100

    # Resolution date from the last row of each account
    last = df.groupby(acc_id_col).tail(1).set_index(acc_id_col)
    is_closed = last[status_col].eq(0)
    is_term = last[status_col].isin(TERMINAL_STATUS)
    res_date = pd.Series(pd.NaT, index = last.index, dtype = "datetime64[ns]")
    res_date[is_closed] = last.loc[is_closed, "date_closed_adj"]
    res_date[is_term] = last.loc[is_term, ["date_terminated_adj", "date_closed_adj"]].max(axis = 1)
    df["resolution_date"] = df[acc_id_col].map(res_date + pd.offsets.MonthEnd(0))

    # Censor date: last observed month (earlier than last_period if the account leaves the data while active)
    df["censor_date"] = df[acc_id_col].map(last[date_col])
    lost = last[status_col].eq(100) & (last[date_col] < last_period)
    print(f"[INFO]: {lost.sum()} accounts leave the data while still active --> censored at last observed month")

    # Keep only columns used downstream (memory)
    df = df[[acc_id_col, date_col, status_col, "aging", "ead", "eir", "resolution_date", "censor_date"]]

    # Recovery per account per month (an account can have 2 contracts in one month)
    recovery = (
        df_recovery
        .groupby([acc_id_col, date_col], as_index = False)[amount_col].sum()
    )

    return df.reset_index(drop = True), recovery

# Default account preparation
def prepare_default_accounts(
    df_raw: pd.DataFrame,
    df_cashflows: pd.DataFrame,
    acc_id_col: str,
    default_col: str,
    default_flag: int,
    date_col: str,
    resolution_col: str,
    resolution_date: str,
    amount_col: str,
    eir_col: str,
    censor_date: str,
    last_period: pd.Timestamp
) -> pd.DataFrame:

    """
    Define default population from dataset.

    Description:
        Finding the first default event of population. The resolution types are
        mapped from the latest information available from default population.
        The time to resolution for resolution cases is computed by the different
        between default date and resolution date. However, for censoring cases,
        the time to resolution is computed by the different between default date
        and censor date (last observed month). The time to resolution is in a monthly basis.

    Args:
        df_raw (pd.DataFrame)       : Input transaction data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        acc_id_col (str)            : Primary key.
        default_col (str)           : Default column for modeling.
        default_flag (int)          : Default value for event default identify.
        date_col (str)              : Date column in data.
        resolution_col (str)        : Account status for identify resolution types.
        resolution_date (str)       : Resolution date column in data.
        amount_col (str)            : Cashflow amount column.
        eir_col (str)               : EIR column (decimal).
        censor_date (str)           : Last observed month column, used for censored cases.
        last_period (pd.Timestamp)  : The latest date in data for modeling.

    Returns:
        pd.DataFrame: DataFrame of default population. 1 row per 1 default account.

    Notes:
        - For on-going collection activities, the resolution date will be based on maximum date found of collection process.
        - For the time to resolution equal to 0, it is capped to 1 since it is better for modeling.
        - Missing or zero EIR is replaced by the average EIR of the default population.
        - Collection cases (202, 204, 205) whose last non-zero cashflow is in
          last_period are still collecting: they are unsolved (resolved = 0),
          censored at last_period, and keep their resolution type.
    """

    print("=== Processing ===\n[INFO]: Identify default population")

    df = df_raw.sort_values(by = [acc_id_col, date_col]) #Returns a copy

    # Excluded account that defaulted at the first observation date
    # Cannot ensure was it actually defaulted or the data can observe only that date
    # Drop the whole account: dropping only the first row would move its default date
    mask = (
        df.groupby(acc_id_col).cumcount().eq(0)
        & df[default_col].eq(default_flag)
    )
    left_truncated = df.loc[mask, acc_id_col].unique()
    df = df[~df[acc_id_col].isin(left_truncated)]
    print(f"[INFO]: Excluded {len(left_truncated)} accounts in default at first observation")

    # Find first default per account
    df["default_date"] = df[acc_id_col].map(
        df.loc[df[default_col] == default_flag]
        .groupby(acc_id_col)[date_col]
        .min()
    )
    df = df[df["default_date"].notnull()] #Only default rows

    # Find resolution types
    print("[INFO]: Identify resolution types")

    last_status_map = (
        df.groupby(acc_id_col)[resolution_col]
        .last()
    )
    df["resolution_type"] = df[acc_id_col].map(last_status_map)
    df = df[df["default_date"] == df[date_col]].reset_index(drop = True) #Only first default rows

    # Missing or zero EIR --> average EIR of default population as proxy
    no_eir = df[eir_col].isna() | df[eir_col].le(0)
    eir_proxy = df.loc[~no_eir, eir_col].mean()
    df.loc[no_eir, eir_col] = eir_proxy
    print(f"[INFO]: Replaced {no_eir.sum()} missing or zero EIR with average EIR {eir_proxy:.4f}")

    # Time to resolution
    # If resolution normal cases --> find delta month between resolution_date and default_date
    # If resolution loss cases --> find delta month from maximum of active and collection resolution_date and default_date
    # If censoring cases --> find delta month between latest period and default_date
    print("[INFO]: Compute time to resolution")

    # Last non-zero cashflow: recovery data keeps zero rows after the last receipt
    last_cf = (
        df_cashflows[df_cashflows[amount_col].ne(0)]
        .groupby(acc_id_col)[date_col].max().rename("last_cf_date")
    )
    df = df.join(last_cf, on = acc_id_col)
 
    is_continue = df["resolution_type"].isin(TERMINAL_STATUS)
    df[resolution_date] = np.where(
        is_continue,
        df[[resolution_date, "last_cf_date"]].max(axis = 1), #Find maximum period
        df[resolution_date]
    )

    # Collection still receiving cash in the last period --> unsolved, censored at last period
    is_ongoing = is_continue & df["last_cf_date"].eq(last_period)
    df.loc[is_ongoing, resolution_date] = pd.NaT
    df.loc[is_ongoing, censor_date] = last_period
    print(f"[INFO]: {is_ongoing.sum()} collection cases still receiving cash in last period --> unsolved")

    # Resolution cases
    df["resolved"] = df[resolution_date].notna().astype(int)

    df["time_to_resolution"] = np.where(
        df["resolved"] == 1,
        (
            (df[resolution_date].dt.year - df["default_date"].dt.year) * 12 +
            (df[resolution_date].dt.month - df["default_date"].dt.month)
        ),
        (
            (df[censor_date].dt.year - df[date_col].dt.year) * 12 +
            (df[censor_date].dt.month - df[date_col].dt.month)
        )
    )

    # Resolved and censored in the same date
    df["time_to_resolution"] = df["time_to_resolution"].astype(int).clip(lower = 1)

    print(f"[INFO]: Number of defualt: {df.shape[0]}")

    return df

# Building monthly panel
def build_monthly_panel(
    df_accounts: pd.DataFrame,
    df_cashflows: pd.DataFrame,
    acc_id_col: str,
    date_col: str,
    default_date: str,
    resolution_col: str,
    resolution_date: str,
    resolution_type: str,
    amount_col: str,
    censor_date: str
) -> pd.DataFrame:
    
    """
    Building monthly cashflow panel.

    Description:
        To create monthly cashflow of recovery post default event.
        The cashflow data is not consecutively months. By running this
        function, the monthly panel is created for each default account.
        
    Args:
        df_raw (pd.DataFrame)       : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        acc_id_col (str)            : Primary key.
        date_col (str)              : Date column in data.
        default_date (str)          : Default date column in data.
        resolution_col (str)        : Account status for identify resolution types.
        resolution_date (str)       : Resolution date column in data.
        resolution_type (str)       : Resolution type column in data.
        amount_col (str)            : Cashflow amount column.
        censor_date (str)           : Last observed month column, used for censored cases.

    Returns:
        pd.DataFrame: DataFrame of default cashflow. 1 row per 1 month per 1 default account.

    Notes:
        - For at the date of default event, the cashflow is forced to zero.
        - Negative cashflows of an account are deducted equally from its
          positive months. A month that would turn negative is set to 0 and
          its shortfall is deducted equally from the remaining positive months.
        - If an account's total cashflow is negative, all its cashflows are set
          to 0 (LGD = 100%) and the account is flagged in net_negative.
    """

    print("=== Processing ===\n[INFO]: Panel monthly cashflow for default population")

    # Create all possible cashflow ranges
    months = pd.date_range(
            start = df_cashflows[date_col].min(),
            end = df_cashflows[date_col].max() + pd.offsets.MonthEnd(0),
            freq = "ME",
        )
    months = pd.DataFrame(months, columns = [date_col])
    
    # Prepare account for mapping
    # Use default accounts, so accounts without any cashflow keep zero-recovery months
    account_map = df_accounts[[acc_id_col]].drop_duplicates()
    panel = account_map.merge(months, how = "cross")
    
    # Map fully cashflow
    cashflow = (
        panel
        .merge(
            df_cashflows[[acc_id_col, date_col, amount_col]],
            how = "left",
            on = [acc_id_col, date_col]
        )
        .sort_values(by = [acc_id_col, date_col])
    )

    # Map default cashflow
    default_cashflow = pd.merge(
        cashflow,
        df_accounts[[acc_id_col, default_date, resolution_date, resolution_type, resolution_col, censor_date]],
        how = "left",
        left_on = [acc_id_col],
        right_on = [acc_id_col]
    )
    
    # Select only valid cashflow
    default_cashflow = default_cashflow[
        (
            (default_cashflow[date_col] >= default_cashflow[default_date]) &
            (default_cashflow[date_col] <= default_cashflow[resolution_date])
        )
        |
        (
            (default_cashflow[resolution_col] == 0) & #Unsolved (censored)
            (default_cashflow[date_col] >= default_cashflow[default_date]) &
            (default_cashflow[date_col] <= default_cashflow[censor_date])
        )
    ]

    default_cashflow[[resolution_type, resolution_col]] = default_cashflow[[resolution_type, resolution_col]].astype(int)

    # Month since default (After default)
    default_cashflow["month_since_default"] = (
        (default_cashflow[date_col].dt.year - default_cashflow[default_date].dt.year) * 12 +
        (default_cashflow[date_col].dt.month - default_cashflow[default_date].dt.month)
    )
    
    # Clean recovery amount that first month of default should not have recovery
    default_cashflow[amount_col] = default_cashflow[amount_col].fillna(0) #For month does not have recovery
    default_cashflow[amount_col] = np.where(
        default_cashflow["month_since_default"] == 0,
        0,
        default_cashflow[amount_col]
    )

    # Spread negative cashflows equally over the positive months of the same account
    acc = default_cashflow[acc_id_col]
    amt = default_cashflow[amount_col]
    has_neg = amt.lt(0).groupby(acc).transform("any")
    net_neg = amt.groupby(acc).transform("sum").lt(0)
    work = amt.where(~net_neg, 0) #Net negative account --> no recovery (LGD = 100%)
    deficit = (-work.clip(upper = 0)).groupby(acc).transform("sum")
    work = work.clip(lower = 0)
    for _ in range(100): #Converges in a few rounds
        if not deficit.gt(1e-6).any():
            break
        is_pos = work.gt(0)
        n_pos = is_pos.groupby(acc).transform("sum")
        new = work - np.where(is_pos & deficit.gt(0), deficit / n_pos.where(n_pos > 0, 1), 0)
        deficit = (-new.clip(upper = 0)).groupby(acc).transform("sum")
        work = new.clip(lower = 0)
    default_cashflow[amount_col] = work
    default_cashflow["net_negative"] = net_neg.astype(int)
    print(f"[INFO]: Spread negative cashflows of {acc[has_neg].nunique()} accounts "
          f"({acc[net_neg].nunique()} net negative --> cashflow 0, LGD 100%)")

    # Resolution month flag only for resolved cases
    default_cashflow["is_resolution_month"] = np.where(
        (default_cashflow[resolution_col] == 1) &
        (default_cashflow[date_col] == default_cashflow[resolution_date]),
        1, 0
    )

    default_cashflow = default_cashflow[
        [
            date_col, acc_id_col, "month_since_default",
            amount_col, resolution_type, "is_resolution_month",
            resolution_col, "net_negative"
        ]
    ]

    return default_cashflow.reset_index(drop = True)
