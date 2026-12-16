
import numpy as np
import pandas as pd
import warnings

import statsmodels.formula.api as smf

from lifelines import WeibullAFTFitter
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

from src.plot_function import plot_time_resolved, plot_pred_res_type, plot_pred_cash_recieve, plot_pred_cash_amount

warnings.filterwarnings("ignore")

# Column names of processed/default_transaction and processed/default_recovery
ACC_ID_COL = "first_contract_id" #Primary key
DATE_COL = "as_of_month" #Monthly date column
AMOUNT_COL = "amount_adj" #Recovery cashflow amount
STATUS_COL = "account_status" #Account status at default
KNOWN_TYPES = [202, 204, 205] #Collection types: known resolution type even when unsolved

# Helper function
# Training data for default account with FWL
def _build_default_fwl_data(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame,
    fwl_features: list
) -> pd.DataFrame:
    
    """
    Create training set for default account with MEV(s) Data.

    Description:
        Mapping MEV(s) Data at the date of default for FWL Consideration.

    Args:
        df_accounts (pd.DataFrame)   : Input default data.
        df_mev (pd.DataFrame)        : Input MEV(s) data.
        fwl_features (list)          : List of MEV(s) that incorrporating into the model. 

    Returns:
        pd.DataFrame: Data default account with MEV(s) mapped.

    Notes:
        - N/A.
    """
    
    mev_data = df_mev[fwl_features].reset_index(names = "default_date")
    df_train = pd.merge(
        df_accounts,
        mev_data[["default_date"] + fwl_features],
        how = "left",
        left_on = ["default_date"],
        right_on = ["default_date"]
        )
    
    return df_train
   
# Training data for cashflow with FWL
def _build_cashflow_fwl_data(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None
) -> pd.DataFrame:
    
    """
    Create training set for cashflow hazard model and cashflow amount model.

    Description:
        Using only resolved cases (0, 202, 204, 205) for fitting the models.
        The event target is binary (0, 1). The 0 means the zero that no cashflow
        receive in that months while 1 is means there are some cashflow in that
        month even it is negative due to the cost expense. The base features are
        only EIR and EAD while the FWL Features are using MEV(s) but it is an optional.

    Args:
        df_account (pd.DataFrame)           : Input default data.
        df_cashflow (pd.DataFrame)          : Input cashflow data.
        df_mev (pd.DataFrame, optional)     : Input MEV(s) data.
                                            If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)       : List of MEV(s) that incorrporating into the model.
                                            If None, FWL MEV(s) is not considered.

    Returns:
        pd.DataFrame: Data monthly panel 1 row per month per account.

    Notes:
        - The negative cashflow is referred to cost amount that target 'has_cf' == 1.
    """

    completed_ids = df_accounts.loc[df_accounts["resolved"] == 1, ACC_ID_COL]
    account_feats = df_accounts[[ACC_ID_COL, "eir", "ead"]].set_index(ACC_ID_COL)
    panel = df_cashflow[df_cashflow[ACC_ID_COL].isin(completed_ids)].copy()
    panel["has_cf"] = (panel[AMOUNT_COL] != 0).astype(int) #Cashflow >, < 0 --> 1, Cashflow = 0 --> 0  
    df_train = panel.join(account_feats, on = ACC_ID_COL)

    if fwl_features is None:
        return df_train
    
    else:
        mev_data = df_mev[fwl_features].reset_index(names = DATE_COL)
        df_train = pd.merge(
            df_train,
            mev_data[[DATE_COL] + fwl_features],
            how = "left",
            left_on = [DATE_COL],
            right_on = [DATE_COL]
            )

        return df_train
       
# Expected total time to resolution for unsolved cases
def _expected_total_time(
    aft: WeibullAFTFitter,
    X: pd.DataFrame,
    elapsed: pd.Series
) -> np.ndarray:

    """
    Expected total time to resolution conditional on time already in default.

    Description:
        An unsolved account has already survived `elapsed` months without
        resolution. The median remaining time is predicted given that survival
        (lifelines conditional_after returns the remaining time), and added to
        the elapsed time.

    Args:
        aft (WeibullAFTFitter)  : Time to resolved pre-trained model.
        X (pd.DataFrame)        : Model features of unsolved accounts.
        elapsed (pd.Series)     : Months already in default (time_to_resolution of unsolved).

    Returns:
        np.ndarray: Expected total months to resolution (integer, >= elapsed).

    Notes:
        - If the remaining time cannot be predicted (inf or NaN), the elapsed time is used.
    """

    remaining = np.asarray(aft.predict_median(X, conditional_after = elapsed), dtype = float).ravel()
    remaining = np.where(np.isfinite(remaining), remaining, 0.0)

    return (elapsed.to_numpy() + remaining).astype(int)

# Actual LGD (Resolved cases)
def compute_actual_lgd(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    acc_id_col: str,
    resolution_col: str,
    eir_col: str,
    amount_col: str,
    month_s_col: str,
    ead_col: str
) -> pd.DataFrame:

    """
    Compute actual LGD for resolved cases.

    Description:
        The resolved cases can be computed the actual since the recovery process is done.
        The IFRS 9 is required to deduct to direct cost out from the actual recovery amount
        and the net recovery cashflow is discounted to present value (PV) by EIR.

        The LGD is computed by 1 - summation of PV(Recovery) divided EAD.
        PV = Σ CF_t / (1 + EIR/12)^t
        LGD = 1 - PV / EAD

    Args:
        df_account (pd.DataFrame)   : Input default data.
        df_cashflow (pd.DataFrame)  : Input cashflow data.
        acc_id_col (str)            : Primary key.
        resolution_col (str)        : Account status for identify resolution types.
        eir_col (str)               : EIR column for discount factor. (Decimal value in annual basis)
        amount_col (str)            : Cashflow amount column
        month_s_col (str)           : Month since default column for discount times
        ead_col (str)               : Exposure at default

    Returns:
        pd.DataFrame: DataFrame of default population. 1 row per 1 default account.

    Notes:
        - For resolved accounts that have no recovery, the 100% LGD will be assigned.
    """

    print("=== Processing ===\n[INFO]: Actual LGD for resolved cases")

    completed_ids = df_accounts.loc[df_accounts[resolution_col] == 1, acc_id_col].tolist() #Only resolved cases
    panel = df_cashflow[df_cashflow[acc_id_col].isin(completed_ids)]
    eir = df_accounts.set_index(acc_id_col)[eir_col].to_dict()
    panel[eir_col] = panel[acc_id_col].map(eir)
    
    # PV of recovery
    # Amount already deduct direct cost
    panel["pv"] = panel[amount_col] / (1 + panel[eir_col] / 12) ** panel[month_s_col]
    pv_cashflow = panel.groupby(acc_id_col)["pv"].sum()

    # Mapping back to default account
    df = df_accounts.copy()
    df["pv"] = df[acc_id_col].map(pv_cashflow)

    # Compute actual LGD by discounting cashflow
    df["lgd_actual"] = np.clip(
        1 - df["pv"] / df[ead_col],
        0.0, 1.0
    )

    # For resolved accounts but do not have cashflow --> LGD = 100%
    df["lgd_actual"] = np.where(
        (df[resolution_col] == 1) & (df["lgd_actual"].isnull()),
        1.0,
        df["lgd_actual"]
    )

    # Average (Show result)
    df_avg = df[df[resolution_col] == 1].groupby(
    "resolution_type", as_index = False
    ).apply(
        lambda x: np.average(
            x["lgd_actual"], weights = x[ead_col]
        )
    ).rename(columns = {None: 'lgd'})
    
    print("=== Result ===")
    for _, row in df_avg.iterrows():
        print(f"Resolution type {int(row['resolution_type']):>3} - LGD: {row['lgd'] * 100:.2f}%")

    return df.drop("pv", axis = 1)

# Survival model for time to resolution
def fit_survival_model(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None,
    outplot: bool = True
) -> tuple[WeibullAFTFitter, None]:
    
    """
    Fitting the Accelerated Failure Time (AFT) Model for time to resolution.

    Description:
        Using both of resolved cases and unsolved cases for fitting the model.
        The event target is used resolved (0, 1) and duration is time to resolution.
        The base features are only EAD and EIR while the FWL Features are using MEV(s)
        but it is an optional.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_mev (pd.DataFrame, optional)     : Input MEV(s) data.
                                            If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)       : List of MEV(s) that incorrporating into the model.
                                            If None, FWL MEV(s) is not considered.
        outplot (bool)                      : Option for output plotting.

    Returns:
        callable   : Model callable object from WeibullAFTFitter().
        Figure     : Showing figure from matplotlib.

    Notes:
        - time_to_resolution for non-resolved cases are until latest data period.
        - If outplot = True --> output parameters will be 2.
        - If outplot = False --> output parameters will be 1.
    """
    
    df_tmp = df_accounts.copy()
    base_features = ["eir", "ead", "time_to_resolution", "resolved"]
    if fwl_features is None:
        df_train = df_tmp[base_features]
    else:
        df_tmp = _build_default_fwl_data(df_accounts, df_mev, fwl_features)
        df_train = df_tmp[base_features + fwl_features]
    
    # AFT Model
    aft = WeibullAFTFitter()
    aft.fit(
        df_train,
        duration_col = "time_to_resolution",
        event_col = "resolved",
    )
   
    if outplot is False:
       return aft
    else:
       unsolved = df_train.loc[df_train["resolved"] == 0, "time_to_resolution"]
       pred = _expected_total_time(aft, df_train[df_train["resolved"] == 0], unsolved)
       fig = plot_time_resolved(unsolved, pred, "Median time to resolved for unsolved case")
       return aft, fig

# Classification model for resoluation type
def fit_resolution_type_model(
    df_accounts: pd.DataFrame,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None,
    outplot: bool = True,
    aft: WeibullAFTFitter = None
) -> tuple[LogisticRegression, LabelEncoder, None]:
    
    """
    Fitting the multinomial logistic model resolution type.

    Description:
        Using only resolved cases with account status 100 at default for fitting the
        multinomial logistic model, the same group as the unsolved cases it predicts.
        The event target is used resolution type (0, 202, 204, 205). The base
        features are only time to resolution, EIR and EAD while the FWL Features
        are using MEV(s) but it is an optional.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_mev (pd.DataFrame, optional)     : Input MEV(s) data.
                                            If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)       : List of MEV(s) that incorrporating into the model.
                                            If None, FWL MEV(s) is not considered.
        outplot (bool)                      : Option for output plotting.
        aft (WeibullAFTFitter, optional)    : Time to resolved model. If given, the plot predicts unsolved
                                            cases with expected total time (elapsed + predicted remaining).

    Returns:
        callable    : Model callable object from LogisticRegression().
        callable    : Encoder callable object from LabelEncoder().
        Figure      : Showing figure from matplotlib.

    Notes:
        - If there are additional base features, the values of thoes cannot missing.
        - No class weighting: predicted probabilities follow the observed type frequencies, because they
          are used directly as weights of the LGD by type (class_weight = "balanced" over-weighted rare types).
        - Trained on actual total time_to_resolution of resolved cases. For unsolved cases, the
          feature is the expected total time (elapsed + AFT predicted remaining), so it has the same meaning.
        - If outplot = True --> output parameters will be 3.
        - If outplot = False --> output parameters will be 2.
    """

    # Base features
    base_features = ["eir", "ead", "time_to_resolution"]
    
    # Resolved cases with status 100 at default: the model only predicts unsolved status 100 cases
    # (202, 204, 205 keep their type), and their type mix differs from accounts defaulted at termination
    df_completed = df_accounts[(df_accounts["resolved"] == 1) & (df_accounts[STATUS_COL] == 100)]
    df_incompleted = df_accounts[
        (df_accounts["resolved"] == 0) & ~df_accounts["resolution_type"].isin(KNOWN_TYPES)
    ] #Unsolved cases with unknown type (100) --> the only cases predicted by this model

    # Get label encoder
    le_type = LabelEncoder()
    y = le_type.fit_transform(df_completed["resolution_type"])
    
    if fwl_features is None:
        df_train = df_completed[base_features]
        df_test = df_incompleted[base_features].copy()
    else:
        df_tmp_completed = _build_default_fwl_data(df_completed, df_mev, fwl_features)
        df_tmp_incompleted = _build_default_fwl_data(df_incompleted, df_mev, fwl_features)
        df_train = df_tmp_completed[base_features + fwl_features]
        df_test = df_tmp_incompleted[base_features + fwl_features]
        
    # Classification model
    clf = LogisticRegression(
        solver = "lbfgs",
        max_iter = 1000
    )
    clf.fit(df_train, y)
    
    if outplot is False:
        return clf, le_type
    else:
        if aft is not None:
            aft_X = df_incompleted if fwl_features is None else df_tmp_incompleted
            df_test = df_test.copy()
            df_test["time_to_resolution"] = _expected_total_time(
                aft, aft_X, df_incompleted["time_to_resolution"]
            )
        proba = clf.predict_proba(df_test)
        type = le_type.classes_
        fig = plot_pred_res_type(proba, type, "Predict resolution types for unsolved case")
        return clf, le_type, fig

# Classification model for cashflow recieve
def fit_cf_hazard_model(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None,
    outplot: bool = True
) -> tuple[LogisticRegression, None]:

    """
    Fitting the classification model for cashflow recieve.

    Description:
        Using only resolved cases for fitting the classification logistic model.
        The event target is used cashflow recieve (0, 1). The base features are
        month since default (after default), EIR and EAD. For the resolution type,
        the one-hot encoding is used to transform categorical to column based.     
        The FWL Features are using MEV(s) but it is an optional.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_cashflow (pd.DataFrame)          : Input cashflow data.
        df_mev (pd.DataFrame, optional)     : Input MEV(s) data.
                                            If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)       : List of MEV(s) that incorrporating into the model.
                                            If None, FWL MEV(s) is not considered.
        outplot (bool)                      : Option for output plotting.
        
    Returns:
        callable    : Model callable object from LogisticRegression().
        Figure      : Showing figure from matplotlib.
        
    Notes:
        - If outplot = True --> output parameters will be 2.
        - If outplot = False --> output parameters will be 1.
    """
    
    # Base features
    base_features = ["eir", "ead", "month_since_default"]

    if fwl_features is None:
        df_train = _build_cashflow_fwl_data(df_accounts, df_cashflow)
        X = df_train[base_features]
        y_train = df_train["has_cf"]
    else:
        df_train = _build_cashflow_fwl_data(df_accounts, df_cashflow, df_mev, fwl_features)
        X = df_train[base_features + fwl_features]
        y_train = df_train["has_cf"]

    # For resolution type features
    dummies = pd.get_dummies(
        df_train["resolution_type"].astype(str),
        prefix = "rtype",
        drop_first = True
    )

    X_train = pd.concat([X, dummies], axis = 1).fillna(0)
    clf = LogisticRegression(max_iter = 1000)
    clf.fit(X_train, y_train)
    clf.feature_names_ = X_train.columns.tolist() #Add features of training set
    
    if outplot is False:
        return clf
    else:
        df_plot = pd.DataFrame(
            {
                "month_since_default": X_train["month_since_default"],
                "actual": y_train,
                "proba": clf.predict_proba(X_train)[:, 1]
            }
        )

        df_plot["month_bin"] = pd.cut(df_plot["month_since_default"], bins = 20)
        summary = (
            df_plot
            .groupby("month_bin", observed = True)
            .agg(
                month_mid = ("month_since_default", "mean"),
                count = ("month_since_default", "size"),
                mean_proba = ("proba", "mean")
            )
            .reset_index(drop = True)
        )
        fig = plot_pred_cash_recieve(summary, "Mean predicted probability cashflow recieve")
        
        return clf, fig

# Regression model for cashflow amount recieve
def fit_cf_amount_models(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None,
    outplot: bool = True
) -> dict:
    
    """
    Fitting the regression model for cashflow amount recieve.

    Description:
        Using only resolved cases for fitting the linear regression model.
        The event target is used cashflow amount by EAD (Cashflow rate).
        The base feature is only month since default (after default).
        For the model fitting, it fits as overall pool level and it has been
        seperated by resolution type. The FWL Features are using MEV(s) but
        it is an optional.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_cashflow (pd.DataFrame)          : Input cashflow data.
        df_mev (pd.DataFrame, optional)     : Input MEV(s) data.
                                            If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)       : List of MEV(s) that incorrporating into the model.
                                            If None, FWL MEV(s) is not considered.
        outplot (bool)                      : Option for output plotting.
        
    Returns:
        Dictionary    : Keys are resolution type. Values are model callable object from smf.ols().
                        {keys: values} --> {resolution type (str): smf.ols() (callable)}
        Figure        : Showing figure from matplotlib.
        
    Notes:
        - If number of sample in particular resolution type less than 30, the model will be fitted (Skip).
        - If outplot = True --> output parameters will be 2.
        - If outplot = False --> output parameters will be 1.
    """

    if fwl_features is None:
        data = _build_cashflow_fwl_data(df_accounts, df_cashflow)
        formula = f"log_amount_rate ~ log_month_since_default"
    else:
        data = _build_cashflow_fwl_data(df_accounts, df_cashflow, df_mev, fwl_features)
        formula = f"log_amount_rate ~ log_month_since_default + " + " + ".join(fwl_features)

    # Training data
    data = data[data["has_cf"] == 1] #Only cashflow recieve
    data = data[data["month_since_default"] > 0] #Using log transform --> 0 cannot use
    data["log_amount_rate"] = np.log(data[AMOUNT_COL] / data["ead"] + 1e-6) #Fit model on log scale
    data["log_month_since_default"] = np.log(data["month_since_default"]) #Fit model on log scale

    models = {}

    for rtype in data["resolution_type"].unique():
        mask = data["resolution_type"] == rtype
        if mask.sum() < 30: #Minimum sample
            continue
        models[rtype] = smf.ols(formula, data = data[mask]).fit()
    
    if outplot is False:
        return models
    else:
        results = []
        for key, model in models.items():
            msd = np.exp(model.model.exog[:, 1])
            pred = np.exp(model.predict())
            df_tmp = pd.DataFrame(
                {
                    "model": key,
                    "month_since_default": msd,
                    "pred": pred
                }
            )
            results.append(df_tmp)

        df_plot = pd.concat(results, ignore_index = True)
        fig = plot_pred_cash_amount(df_plot, "Predicted cashflow recieve amount rate")

        return models, fig

# Data for default unsolved account with FWL
def build_unsolved_default_fwl_data(
    df_accounts: pd.DataFrame,
    aft: WeibullAFTFitter,
    clf_type: LogisticRegression,
    le_type: LabelEncoder,
    cf_hazard_model: LogisticRegression,
    cf_amount_models: dict,
    df_mev: pd.DataFrame = None,
    fwl_features: list = None
) -> pd.DataFrame:
    
    """
    Building the data for unsolved cases.

    Description:
        Features preparation for unsolved cases to fit the pre-trained model.
        The data table contains model features that co-responding to the model.

    Args:
        df_accounts (pd.DataFrame)              : Input default data.
        aft (WeibullAFTFitter)                  : Time to resolved pre-trained model.
        clf_type (LogisticRegression)           : Resolution type pre-trained model.
        le_type (LabelEncoder)                  : Label encoder for target in resolution type pre-trained model.
        cf_hazard_model (LogisticRegression)    : Cashflow recieve pre-trained model.
        cf_amount_models (dict)                 : Dictionary cashflow amount model. Keys are resolution type.
                                                Values are model callable object from smf.ols().
                                                {keys: values} --> {resolution type (str): smf.ols() (callable)}
        df_mev (pd.DataFrame, optional)         : Input MEV(s) data.
                                                If None, FWL MEV(s) is not considered.
        fwl_features (list, optional)           : List of MEV(s) that incorrporating into the model.
                                                If None, FWL MEV(s) is not considered.

    Returns:
        pd.DataFrame: Data cashflow table of unsolved cases. The table contains expect time to resolved,
                    probability of cashflow recieve and predicted cashflow amount rate per resolution type.

    Notes:
        - Expected time to resolution is conditional on the time already in default.
        - Probability of cashflow recieve is predicted for each resolution type
          ({type}_p_cf) and paired with the cashflow rate of the same type.
    """
    
    # Features of pre-trained model for prediction
    aft_idx = ["eir", "ead", "time_to_resolution", "resolved"] #AFT Model features
    clf_idx = ["eir", "ead", "time_to_resolution"] #CLF Model features 
    cf_haz_idx = ["eir", "ead", "month_since_default"] #Cashflow hazard model features
    rtype_cols = [c for c in cf_hazard_model.feature_names_ if c.startswith("rtype")] #Cashflow hazard model resolution features
    cf_amt_idx = ["log_month_since_default"] #Cashflow amount model features

    # Unsolved cases (Account level)
    df_unsolved = df_accounts[df_accounts["resolved"] == 0]
    
    if fwl_features is None:
        # Predict time to resolution
        df_unsolved["exp_time_to_resolution"] = _expected_total_time(
            aft, df_unsolved[aft_idx], df_unsolved["time_to_resolution"]
        ) #Conditional on time already in default

        # Predict type of resolution (prob)
        type_proba_df = pd.DataFrame(
            clf_type.predict_proba(
                df_unsolved[clf_idx].assign(time_to_resolution = df_unsolved["exp_time_to_resolution"])
            ), #Expected total time, same meaning as training
            columns = le_type.classes_,
            index = df_unsolved[ACC_ID_COL]
        ).reset_index()

    else:
        # Mapping with MEV(s)
        df_unsolved = _build_default_fwl_data(df_unsolved, df_mev, fwl_features)
        
        # Predict time to resolution
        df_unsolved["exp_time_to_resolution"] = _expected_total_time(
            aft, df_unsolved[aft_idx + fwl_features], df_unsolved["time_to_resolution"]
        ) #Conditional on time already in default
        
        # Predict type of resolution (prob)
        type_proba_df = pd.DataFrame(
            clf_type.predict_proba(
                df_unsolved[clf_idx + fwl_features].assign(time_to_resolution = df_unsolved["exp_time_to_resolution"])
            ), #Expected total time, same meaning as training
            columns = le_type.classes_,
            index = df_unsolved[ACC_ID_COL]
        ).reset_index()
        
    # Unsolved collection cases (202, 204, 205) already know their type --> probability 1
    # The resolution type model is used only for unsolved cases with status 100
    known_type = df_unsolved.set_index(ACC_ID_COL)["resolution_type"]
    known_type = known_type[known_type.isin(KNOWN_TYPES)]
    type_proba_df = type_proba_df.set_index(ACC_ID_COL)
    type_cols = type_proba_df.columns
    type_proba_df.loc[known_type.index, type_cols] = (
        known_type.to_numpy()[:, None] == type_cols.to_numpy()[None, :]
    ).astype(float)
    type_proba_df = type_proba_df.reset_index()

    # Create unsolved cases cashflow based on expected time to resolve (Monthly level)
    n_rep = df_unsolved["exp_time_to_resolution"] + 1 #For repeat rows
       
    if fwl_features is None:
        df_cf_haz = df_unsolved.loc[
            df_unsolved.index.repeat(n_rep)
        ].copy()
        df_cf_haz["month_since_default"] = df_cf_haz.groupby(level = 0).cumcount() #Start at 0

        # Create datetime range equal to "month_since_default"
        df_cf_haz[DATE_COL] = (
            pd.to_datetime(df_cf_haz["default_date"])
            + df_cf_haz["month_since_default"].apply(lambda x: pd.DateOffset(months = x))
            + pd.offsets.MonthEnd(0)
        )
        df_cf_haz[DATE_COL] = pd.to_datetime(df_cf_haz[DATE_COL])

        df_cf_haz = df_cf_haz.reset_index(drop = True)
        # Predict probability of cashflow recieve for each resolution type
        for tpy in le_type.classes_:
            df_cf_haz[rtype_cols] = False
            if f"rtype_{tpy}" in rtype_cols:
                df_cf_haz[f"rtype_{tpy}"] = True
            df_cf_haz[f"{tpy}_p_cf"] = cf_hazard_model.predict_proba(df_cf_haz[cf_haz_idx + rtype_cols])[:, 1]
        df_cf_haz = df_cf_haz.drop(columns = rtype_cols)
        
        # Create log of month since default
        df_cf_haz["log_month_since_default"] = np.where(
            df_cf_haz["month_since_default"] == 0,
            np.log(df_cf_haz["month_since_default"] + 1e-6),
            np.log(df_cf_haz["month_since_default"])
        )
        
        # Predict cashflow amount recieve rate by resolution type model
        for tpy, model in cf_amount_models.items():
            df_cf_haz[f"{tpy}_cf_rate"] = np.exp(model.predict(df_cf_haz[cf_amt_idx]))
            df_cf_haz[f"{tpy}_cf_rate"] = np.where(
                df_cf_haz["month_since_default"] == 0,
                0,
                df_cf_haz[f"{tpy}_cf_rate"]
            ) #Month since default at 0 --> do not calculate recovery since it is default date
            
    else:
        # Drop mapped MEV(s)
        df_cf_haz = df_unsolved.drop(fwl_features, axis = 1).loc[
            df_unsolved.index.repeat(n_rep)
        ].copy()
        df_cf_haz["month_since_default"] = df_cf_haz.groupby(level = 0).cumcount() #Start at 0 

        # Create datetime range equal to "month_since_default" for MEV(s) mapping
        df_cf_haz[DATE_COL] = (
            pd.to_datetime(df_cf_haz["default_date"])
            + df_cf_haz["month_since_default"].apply(lambda x: pd.DateOffset(months = x))
            + pd.offsets.MonthEnd(0)
        )
        df_cf_haz[DATE_COL] = pd.to_datetime(df_cf_haz[DATE_COL])
           
        # Mapping with MEV(s)
        mev_data = df_mev[fwl_features].reset_index(names = DATE_COL)
        df_cf_haz = pd.merge(
            df_cf_haz,
            mev_data[[DATE_COL] + fwl_features],
            how = "left",
            left_on = [DATE_COL],
            right_on = [DATE_COL]
            ).reset_index(drop = True)
        # Predict probability of cashflow recieve for each resolution type
        for tpy in le_type.classes_:
            df_cf_haz[rtype_cols] = False
            if f"rtype_{tpy}" in rtype_cols:
                df_cf_haz[f"rtype_{tpy}"] = True
            df_cf_haz[f"{tpy}_p_cf"] = cf_hazard_model.predict_proba(df_cf_haz[cf_haz_idx + fwl_features + rtype_cols])[:, 1]
        df_cf_haz = df_cf_haz.drop(columns = rtype_cols)
        
        # Create log of month since default
        df_cf_haz["log_month_since_default"] = np.where(
            df_cf_haz["month_since_default"] == 0,
            np.log(df_cf_haz["month_since_default"] + 1e-6),
            np.log(df_cf_haz["month_since_default"])
        )
        
        # Predict cashflow amount recieve rate by resolution type model
        for tpy, model in cf_amount_models.items():
            df_cf_haz[f"{tpy}_cf_rate"] = np.exp(model.predict(df_cf_haz[cf_amt_idx + fwl_features]))
            df_cf_haz[f"{tpy}_cf_rate"] = np.where(
                df_cf_haz["month_since_default"] == 0,
                0,
                df_cf_haz[f"{tpy}_cf_rate"]
            ) #Month since default at 0 --> do not calculate recovery since it is default date
            
    return df_cf_haz, type_proba_df

# Estimate unsolved LGD
def compute_est_lgd(
    df_accounts: pd.DataFrame,
    df_cashflow: pd.DataFrame,
    df_cf_incomplete: pd.DataFrame,
    type_proba_df: pd.DataFrame,
    file_name: str = "unbias_lgd"
) -> pd.DataFrame:
    
    """
    Compute unbias LGD.

    Description:
        The estimated cashflow recieve rate of unsolved cases have been created.
        The estimated cashflow is compuated by probability of cashflow recieve multiply by EAD
        and multiply probability of cashflow rate. Then, the estimated is discounted to
        present value (PV) by EIR.

        The LGD is computed by 1 - summation of PV(Recovery) divided EAD.
        PV = Σ CF_t / (1 + EIR/12)^t
        LGD = 1 - PV / EAD

        The LGD is weighted by probability of resolution types model to get weighted average LGD.

    Args:
        df_accounts (pd.DataFrame)          : Input default data.
        df_cashflow (pd.DataFrame)          : Input actual cashflow data.
        df_cf_incomplete (pd.DataFrame)     : Input estimated cashflow data.
        type_proba_df (pd.DataFrame)        : Input probability of resolution types.
        file_name (str)                     : Model name for the summary title ("unbias_lgd" or other for FWL).

    Returns:
        pd.DataFrame: Data with final LGD combined both of actual LGD from resolved and estimated LGD from unsolved.

    Notes:
        - Observed months (default to censor date) use actual cashflow, including months with zero
          recovery. The model estimate is used only for months after the censor date.
        - The estimated resolution type is using the highest probability from resolution types model.
        - Unsolved accounts with net negative recovery (net_negative = 1) get LGD = 100%.
        - Saving the result is done by the caller with save_data().
    """
    
    # Cashflow calculation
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
 
    # Total estimate PV of recovery
    pv_cols = [f"pv_{tpy}" for tpy in resolved_type]
    pv_cashflow = (
        df.groupby([ACC_ID_COL, "ead"], as_index = False)[pv_cols]
        .sum()
    )

    # Compute estimate LGD by discounting cashflow
    for tpy in resolved_type:
        pv_cashflow[f"lgd_{tpy}"] = np.clip(
            1 - pv_cashflow[f"pv_{tpy}"] / pv_cashflow["ead"],
            0.0, 1.0
        )
    
    # Probability resolution type weighted (aligned by account id, not by row order)
    lgd_cols  = [f"lgd_{c}" for c in resolved_type]
    proba = type_proba_df.set_index(ACC_ID_COL).loc[pv_cashflow[ACC_ID_COL], resolved_type].to_numpy()
    pv_cashflow[[f"{c}_w" for c in lgd_cols]] = pv_cashflow[lgd_cols].to_numpy() * proba
    pv_cashflow["lgd_expected"] = pv_cashflow[[f"{c}_w" for c in lgd_cols]].sum(axis = 1)

    # Net negative recovery --> LGD = 100%
    net_neg = pv_cashflow[ACC_ID_COL].map(df_accounts.set_index(ACC_ID_COL)["net_negative"]).eq(1)
    pv_cashflow.loc[net_neg, "lgd_expected"] = 1.0

    # Find resolution type for unsolved cases
    unsolved_type = type_proba_df.copy()
    unsolved_type["est_res_type"] = (
        unsolved_type[resolved_type].idxmax(axis = 1)
    )
    unsolved_type = unsolved_type.set_index(ACC_ID_COL)["est_res_type"]
    pv_cashflow["est_res_type"] = pv_cashflow[ACC_ID_COL].map(unsolved_type)

    # LGD Final data
    lgd_final_df = df_accounts.copy()

    lgd_final_df = (
        lgd_final_df.merge(pv_cashflow[[ACC_ID_COL, "est_res_type", "lgd_expected"]], on = ACC_ID_COL, how = "left")
        .assign(
            resolution_type_final = lambda x: x["est_res_type"].combine_first(x["resolution_type"]),
            lgd_final = lambda x: x["lgd_expected"].combine_first(x["lgd_actual"]),
        )
    )

    # Summary
    # Resolved
    mask = lgd_final_df["lgd_actual"].notna()
    actual_port_lgd = np.average(
        lgd_final_df.loc[mask, "lgd_actual"],
        weights = lgd_final_df.loc[mask, "ead"]
    )
    actual_res_lgd = lgd_final_df[lgd_final_df["resolved"] == 1].groupby(
    "resolution_type", as_index = False
    ).apply(
        lambda x: np.average(
            x["lgd_actual"], weights = x["ead"]
        )
    ).rename(columns = {None: "lgd"})
    
    # Unsolved
    mask = lgd_final_df["lgd_expected"].notna()
    est_port_lgd = np.average(
        lgd_final_df.loc[mask, "lgd_expected"],
        weights = lgd_final_df.loc[mask, "ead"]
    )
    est_res_lgd = lgd_final_df[lgd_final_df["resolved"] == 0].groupby(
    "est_res_type", as_index = False
    ).apply(
        lambda x: np.average(
            x["lgd_expected"], weights = x["ead"]
        )
    ).rename(columns = {None: "lgd"})

    # Combine
    unbias_port_lgd = np.average(
        lgd_final_df["lgd_final"],
        weights = lgd_final_df["ead"]
    )
    unbias_res_lgd = lgd_final_df.groupby(
    [STATUS_COL, "resolution_type_final"], as_index = False
    ).apply(
        lambda x: np.average(
            x["lgd_final"], weights = x["ead"]
        )
    ).rename(columns = {None: 'lgd'})
    
    # Print summary
    lines = 70
    print("\n" + "=" * lines)
    if file_name == "unbias_lgd":
        print("Unbias LGD Model")
    else:
        print("FWL LGD Model")
    print("=" * lines)
    print(f"{'Total default accounts':<{30}}: {len(lgd_final_df):,}")
    print(f"    {'Resolved cases':<{26}}: {sum(lgd_final_df["resolved"]):,}")
    print(f"    {'Unsolved cases':<{26}}: {len(lgd_final_df) - sum(lgd_final_df["resolved"]):,}")
    
    print("=" * lines)
    print(f"{'Resolved portfolio LGD':<{30}}: {actual_port_lgd * 100:.2f}%")
    for _, row in actual_res_lgd.iterrows():
        print(f"    Resolution type {int(row['resolution_type']):<{10}}: {row['lgd'] * 100:.2f}%")
    
    print("=" * lines)
    print(f"{'Unsolved portfolio LGD':<{30}}: {est_port_lgd * 100:.2f}%")
    for _, row in est_res_lgd.iterrows():
        print(f"    Resolution type {int(row['est_res_type']):<{10}}: {row['lgd'] * 100:.2f}%")

    print("=" * lines)
    print(f"{('Unbias' if file_name == 'unbias_lgd' else 'FWL') + ' portfolio LGD':<{30}}: {unbias_port_lgd * 100:.2f}%")
    for _, row in unbias_res_lgd.iterrows():
        print(f"    Default status {int(row[STATUS_COL]):<{10}} Resolution type {int(row['resolution_type_final']):<{10}} : {row['lgd'] * 100:.2f}%")

    return lgd_final_df
