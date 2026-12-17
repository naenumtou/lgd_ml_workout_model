
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

# Plot resolution type
def plot_res_type(
    data: pd.DataFrame
) -> None:
    
    """
    Plot resolution type.

    Description:
        Plot resolution type distribution.

    Args:
        data (pd.DataFrame): DataFrame of default population. 1 row per 1 default account.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    counts = data["resolution_type"].value_counts(dropna = False)
    labels = counts.index.fillna("Missing")

    plt.figure(figsize = (6, 6))
    plt.pie(
    counts.values,
    labels = labels,
    autopct = "%1.2f%%",
    pctdistance = 0.8,
    labeldistance = 1.1,
    colors = plt.cm.Dark2.colors,
    startangle = 90,
    wedgeprops = {"edgecolor": "white"}
    )
    plt.title("Resolution type distribution")

    return plt.show()

# Plot recovery by resolution type
def plot_recov_type(
    data: pd.DataFrame,
    amount_col: str = "amount_adj"
) -> None:
    
    """
    Plot recovery by resolution type.

    Description:
        Plot recovery by resolution type by month since default.

    Args:
        data (pd.DataFrame): DataFrame of default cashflow. 1 row per 1 month per 1 default account.
        amount_col (str): Cashflow amount column (Default: "amount_adj").

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    plot_df = (
        data.groupby(
            ["month_since_default", "resolution_type"],
            as_index = False
        ).agg(amount = (amount_col, "mean"))
    )

    plt.figure(figsize = (10, 6))
    for res_type, g in plot_df.groupby("resolution_type"):
        plt.plot(
            g["month_since_default"],
            g["amount"],
            label = f"resolution_type: {res_type}"
        )
    plt.gca().set_yticklabels([f'{i:,.0f}' for i in plt.gca().get_yticks()])
    plt.xlabel("Month since default")
    plt.ylabel("Amount")
    plt.title("Recovery cashflow by resolution type")
    plt.legend()
    plt.tight_layout()

    return plt.show()

# Plot time to resolved
def plot_time_resolved(
    actual: pd.Series,
    predict: pd.Series,
    title: str
) -> None:
    
    """
    Plot time to resolved.

    Description:
        Plot time to resolved for unsolved case.

    Args:
        actual (pd.Series)   : DataFrame of actual time to resolution of unsolved case.
        predict (pd.Series)  : DataFrame of predict time to resolution of unsolved case.
        title (str)          : Name of the plot.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    fig, ax = plt.subplots(figsize = (10, 6))
    ax.hist(actual, bins = 50, alpha = 0.5, label = "Unsolved", density = True)
    ax.hist(predict, bins = 50, alpha = 0.5, label = "Prediction", density = True)
    ax.set_yticklabels([f"{y * 100:.2f}%" for y in ax.get_yticks()])
    ax.set_xlabel("Time to resolution")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(frameon = True, facecolor = 'white', loc = "upper right")
    plt.tight_layout()

    return fig

# Plot resolution type prediction
def plot_pred_res_type(
    predict: np.ndarray,
    type: np.ndarray,
    title: str
) -> None:
    
    """
    Plot predict resolution type.

    Description:
        Plot predict resolution type for unsolved case.

    Args:
        predict (np.ndarray) : Predict probability of each resolution case.
        type (np.ndarray)    : Type of resolution case label.
        title (str)          : Name of the plot.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - Bins are fixed from 0% to 100% for every type.
    """

    # Same bins for every type: with own bins and density, a type with almost
    # constant probability (e.g. 205 near 0%) gets a huge density and hides the others
    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize = (10, 6))
    for i, typ in enumerate(type):
        ax.hist(
            predict[:, i], bins = bins, alpha = 0.5,
            label = f"Resolved type {typ} (mean {predict[:, i].mean() * 100:.1f}%)"
        )
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Number of accounts")
    ax.set_title(title)
    ax.legend(frameon = True, facecolor = 'white', loc = "upper right")
    plt.tight_layout()

    return fig

# Plot probability of cashflow recieve
def plot_pred_cash_recieve(
    predict: pd.DataFrame,
    title: str
) -> None:
    
    """
    Plot probability of cashflow recieve.

    Description:
        Plot probability of cashflow recieve on training set.

    Args:
        predict (pd.DataFrame)  : DataFrame of summary of mean probability.
        title (str)             : Name of the plot.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    fig, ax = plt.subplots(figsize = (10, 6))
    ax.plot(
        predict["month_mid"],
        predict["mean_proba"],
        marker = "o",
        color = "tab:blue",
    )
    ax.set_yticklabels([f"{y * 100:.2f}%" for y in ax.get_yticks()])
    ax.set_xlabel("Month since default")
    ax.set_ylabel("Mean predicted probability")
    fig.suptitle(title)
    fig.tight_layout()

    return fig

# Plot prediction cashflow recieve amount
def plot_pred_cash_amount(
    predict: pd.DataFrame,
    title: str
) -> None:
    
    """
    Plot prediction cashflow recieve amount.

    Description:
        Plot prediction cashflow recieve amount on training set.

    Args:
        predict (pd.DataFrame)  : DataFrame of summary of mean cashflow recieve amount.
        title (str)             : Name of the plot.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    fig, ax = plt.subplots(figsize = (10, 6))
    for k, g in predict.groupby("model"):
        g_mean = g.groupby(
            "month_since_default",
            as_index = False
        )["pred"].mean()
        ax.plot(g_mean["month_since_default"], g_mean["pred"], label = f" Resolution type {k}",)
    ax.set_yticklabels([f"{y * 100:.2f}%" for y in ax.get_yticks()])
    ax.set_xlabel("Month since default")
    ax.set_ylabel("Cashflow amount rate")
    ax.set_title(title)
    ax.legend(frameon = True, facecolor = 'white', loc = "upper right")
    plt.tight_layout()

    return fig

# Plot residual LGD
def plot_residual_lgd(
    df: pd.DataFrame
) -> None:
    
    """
    Plot residual LGD.

    Description:
        Plot residual LGD by default status and resolution type.

    Args:
        df (pd.DataFrame): DataFrame of summary of residual LGD.

    Returns:
        Figure: Showing figure from matplotlib.

    Notes:
        - N/A.
    """

    df_plot = df.copy()
    df_plot["segment"] = (
    "Default status " + df_plot["account_status"].astype(str) +
    " Resolution type " + df_plot["res_type_final"].astype(str)
    )

    # Plot
    plt.figure(figsize = (10, 6))
    sns.lineplot(
        data = df_plot,
        x = "month_since_default",
        y = "residual_lgd",
        hue = "segment"
    )
    plt.gca().set_yticklabels([f'{i * 100:.2f}%' for i in plt.gca().get_yticks()])
    plt.title("Residual LGD by default status and resolution type")
    plt.xlabel("Month since default")
    plt.ylabel("Residual LGD")
    plt.legend(frameon = True, facecolor = 'white', loc = "lower right")
    plt.tight_layout()
    
    return plt.show()
