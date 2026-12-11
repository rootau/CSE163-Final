import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
# from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr, pointbiserialr
# from sklearn.metrics import r2_score
from tabulate import tabulate
# print statements are used to represent tests


def make_congress(senate: pd.DataFrame, house: pd.DataFrame) -> pd.DataFrame:
    """
    Combines the Senate and House dataframes into a single dataframe
    Creates a new column called "Matching Congress" that indicates whether the
    party in control of the Senate and House is the same.
    """
    # Merge the two dataframes on the 'Start Date' and 'End Date' columns
    congress = pd.merge(
        senate[['Start Date', 'End Date', 'Democrats', 'Republicans',
                                                       'Party']],
        house[['Number', 'Start Date', 'End Date', 'Democrats', 'Republicans',
                                                                'Majority']],
        on=['Start Date', 'End Date'],
        suffixes=('_Senate', '_House')
    )
    # Rename columns for clarity
    congress.rename(columns={'Democrats_Senate': 'Senate Democrats',
                             'Republicans_Senate': 'Senate Republicans',
                             'Democrats_House': 'House Democrats',
                             'Republicans_House': 'House Republicans'},
                    inplace=True)
    congress['Matching Congress'] = congress['Party'] == congress['Majority']
    return congress


def make_ordersvscongress(orders: pd.DataFrame,
                          congress: pd.DataFrame) -> pd.DataFrame:
    """
    Combines the Executive Orders dataframe with the Congress dataframe
    """
    counts = []

    for _, row in congress.iterrows():
        count = (
            (orders["signing_date"] >= row["Start Date"]) &
            (orders["signing_date"] <= row["End Date"])
        ).sum()

        counts.append(count)

    orders_vs_congress = congress.copy()
    orders_vs_congress["Orders"] = counts
    return orders_vs_congress


def add_divided(ordersvscongress: pd.DataFrame,
                president_parties: np.ndarray) -> pd.DataFrame:
    """
    Adds a column to the orders_vs_congress dataframe that indicates whether
    the Congress was with the president
    """
    president = pd.Series(president_parties)
    ordersvscongress['President'] = president
    ordersvscongress['Divided_House'] = ordersvscongress[
        'Majority'] != president
    ordersvscongress['Divided_Senate'] = ordersvscongress['Party'] != president
    return ordersvscongress


def make_ordersvsapprovalavg(orders: pd.DataFrame,
                             approval: pd.DataFrame) -> pd.DataFrame:
    """
    Combine the Executive Orders dataframe with the Approval Ratings dataframe
    by how many orders were signed during each president's term and the average
    approval ratings.
    """

    counts = []
    president_approval = approval.groupby("President").agg(
        **{
            "Start Date": ("Start Date", "min"),
            "End Date": ("End Date", "max"),
            "Average Approval": ("Approving", "mean"),
            "Average Disapproval": ("Disapproving", "mean"),
            "Average Unsure": ("Unsure/NoData", "mean"),
            "Democrats Approving": ("Democrats Approving", "mean"),
            "Independents Approving": ("Independents Approving", "mean"),
            "Republicans Approving": ("Republicans Approving", "mean")
        }
    ).sort_values(by="Start Date", ascending=False).reset_index()
    for _, row in president_approval.iterrows():
        count = (
            (orders["signing_date"] >= row["Start Date"]) &
            (orders["signing_date"] <= row["End Date"])
        ).sum()

        counts.append(count)

    orders_vs_approval = president_approval.copy()
    orders_vs_approval["Orders"] = counts
    return orders_vs_approval


def make_ordersvsapprovalmonthly(orders: pd.DataFrame,
                                 approval: pd.DataFrame) -> pd.DataFrame:
    """
    Combine the Executive Orders dataframe with the Approval Ratings dataframe
    by the average ratings per month and how many orders were signed
    """
    monthly = approval.copy()
    monthly = monthly.reset_index(drop=True)
    monthly["Year-Month"] = monthly["Start Date"].dt.to_period("M")
    monthly = monthly.groupby(["Year-Month", "President"]).agg(
        **{

            "Start Date": ("Start Date", "min"),
            "End Date": ("End Date", "max"),
            "Average Approval": ("Approving", "mean"),
            "Average Disapproval": ("Disapproving", "mean"),
            "Average Unsure": ("Unsure/NoData", "mean"),
            "Democrats Approving": ("Democrats Approving", "mean"),
            "Independents Approving": ("Independents Approving", "mean"),
            "Republicans Approving": ("Republicans Approving", "mean")
        }
    ).sort_values(by="Start Date", ascending=False).reset_index()
    monthly["Start Date"] = monthly["Year-Month"].dt.to_timestamp()

    monthly["End Date"] = (
        monthly["Year-Month"].dt.to_timestamp(how="end").dt.normalize()
    )
    counts = []

    for _, row in monthly.iterrows():
        count = (
            (orders["signing_date"] >= row["Start Date"]) &
            (orders["signing_date"] <= row["End Date"])
        ).sum()

        counts.append(count)

    orders_vs_approval = monthly.copy()
    orders_vs_approval["Orders"] = counts
    return orders_vs_approval


def make_ordersperiods(monthordersvsapproval: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a new dataframe that contains the number of executive orders
    signed during each period of their term
    """
    periods = monthordersvsapproval.copy()

    periods["President Total"] = (
            periods.groupby("President")["Orders"].transform("sum")
    )
    periods["Order Percentage"] = (
            periods["Orders"] / periods["President Total"]
    )
    periods["Presidency Start"] = (
        periods.groupby("President")["Start Date"]
        .transform("min")
    )
    month_difference = (
        (periods["Start Date"].dt.year -
            periods["Presidency Start"].dt.year) * 12 +
        (periods["Start Date"].dt.month -
            periods["Presidency Start"].dt.month)
    )
    periods["Months Since Start"] = month_difference
    periods = periods.groupby("Months Since Start")[
        "Order Percentage"].mean().reset_index()
    return periods


def make_orderscongressgraph(orders_vs_congress: pd.DataFrame) -> plt.figure:
    """
    Creates a bar graph of the number of executive orders signed
    during each Congress
    """
    sns.set_theme()
    fig, ax = plt.subplots(2, 3, figsize=(24, 16))
    sns.barplot(x="Number", y="Orders", hue="Senate Democrats",
                data=orders_vs_congress, ax=ax[0][0])
    sns.barplot(x="Number", y="Orders", hue="House Democrats",
                data=orders_vs_congress, ax=ax[0][1])
    sns.barplot(x="Number", y="Orders", hue="President",
                data=orders_vs_congress, ax=ax[0][2])
    sns.barplot(x="Number", y="Orders", hue="Matching Congress",
                data=orders_vs_congress, ax=ax[1][0])
    sns.barplot(x="Number", y="Orders", hue="Divided_Senate",
                data=orders_vs_congress, ax=ax[1][1])
    sns.barplot(x="Number", y="Orders", hue="Divided_House",
                data=orders_vs_congress, ax=ax[1][2])
    ax[0][0].set_title("Executive Orders Signed in Congress, hued by Senate")
    ax[0][1].set_title("Executive Orders Signed in Congress, hued by House")
    ax[0][2].set_title("Executive Orders Signed in Congress, " +
                       "hued by President party affiliation")
    ax[0][0].tick_params(axis="x", labelrotation=90)
    ax[0][1].tick_params(axis="x", labelrotation=90)
    ax[0][2].tick_params(axis="x", labelrotation=90)
    ax[1][0].set_title("Executive Orders Signed, split by Matching Congress")
    ax[1][1].set_title("Executive Orders Signed, if Senate with President")
    ax[1][2].set_title("Executive Orders Signed, if House with President")
    ax[1][0].tick_params(axis="x", labelrotation=90)
    ax[1][1].tick_params(axis="x", labelrotation=90)
    ax[1][2].tick_params(axis="x", labelrotation=90)
    fig.subplots_adjust(hspace=0.5)
    return fig


def make_orderspresapprovalgraph(orders_vs_approval:
                                 pd.DataFrame) -> plt.figure:
    """
    Creates a bar graph of the number of executive orders signed during
    each president's term
    """
    sns.set_theme()
    fig, ax = plt.subplots(3, 1, figsize=(12, 12))
    sns.barplot(x="President", y="Orders", hue="Average Approval",
                data=orders_vs_approval, ax=ax[0], legend=False)
    sns.barplot(x="President", y="Orders", hue="Average Approval",
                data=orders_vs_approval, ax=ax[1], legend=False)
    ax1 = ax[1].twinx()
    sns.scatterplot(x="President", y="Average Approval",
                    data=orders_vs_approval, ax=ax1)
    sns.scatterplot(x="Orders", y="Average Approval",
                    data=orders_vs_approval, ax=ax[2])
    ax[0].set_title(
        "Executive Orders Signed by President, hued by Average Approval")
    ax[1].set_title(
        "Executive Orders Signed by President, " +
        "with Average Approval as a scatter plot")
    ax[2].set_title(
        "Executive Orders per President vs their Average Approval")
    ax[0].tick_params(axis="x", labelrotation=90)
    ax[1].tick_params(axis="x", labelrotation=90)
    ax[2].tick_params(axis="x", labelrotation=90)
    fig.subplots_adjust(hspace=1)
    return fig


def make_ordersapprovalmonthlygraph(orders_vs_approval:
                                    pd.DataFrame) -> plt.figure:
    """
    Creates a bar graph of the number of executive orders
    signed during each month
    """
    sns.set_theme()
    fig, ax = plt.subplots(3, 1, figsize=(12, 12))
    orders_vs_approval["Year-Month"] = orders_vs_approval[
        "Year-Month"].astype(str)
    sns.lineplot(x="Year-Month", y="Orders",
                 data=orders_vs_approval, ax=ax[0])
    sns.barplot(x="Year-Month", y="Orders", data=orders_vs_approval, ax=ax[1])
    ax1 = ax[1].twinx()
    sns.lineplot(x="Year-Month", y="Average Approval",
                 data=orders_vs_approval, ax=ax1)
    sns.scatterplot(x="Orders", y="Average Approval",
                    data=orders_vs_approval, ax=ax[2])
    ax[0].set_title("Executive Orders Signed by Month")
    ax[1].set_title("Average Approval by Month")
    ax[2].set_title("Executive Orders per Month vs Average Approval")
    ax[0].tick_params(axis="x", labelrotation=90)
    ax[1].tick_params(axis="x", labelrotation=90)
    ax[2].tick_params(axis="x", labelrotation=90)
    fig.subplots_adjust(hspace=0.5)
    ax[0].set_xticks(ax[0].get_xticks()[::12])
    ax[1].set_xticks(ax[1].get_xticks()[::12])
    return fig


def make_ordersperiodsgraph(orders_periods: pd.DataFrame) -> plt.figure:
    """
    Creates a bar graph of the number of executive orders signed
    during each period of their term
    """
    sns.set_theme()
    fig, ax = plt.subplots(2, 1, figsize=(16, 12))
    sns.barplot(x="Months Since Start", y="Order Percentage",
                data=orders_periods, ax=ax[0])
    ax[0].set_title("Executive Orders Signed by Month of Presidency")
    ax[0].set_xlabel("Months Since Start of Presidency")
    ax[0].set_ylabel("Percentage of Total Orders Signed")
    ax[0].tick_params(axis="x", labelrotation=90)
    single_term = orders_periods.copy()
    single_term["Months Since Start"] = single_term["Months Since Start"] % 48
    sns.barplot(x="Months Since Start", y="Order Percentage",
                data=single_term, ax=ax[1], errorbar=None)
    ax[1].set_title("Executive Orders Signed by Month of Presidential Term")
    ax[1].set_xlabel("Months Since Start of Presidential Term")
    ax[1].set_ylabel("Percentage of Total Orders Signed")
    ax[1].tick_params(axis="x", labelrotation=90)
    return fig


def orders_congress_correlation(orders_vs_congress: pd.DataFrame) -> dict:
    """
    Calculates the correlation between executive orders and congress.
    Uses Pearson and Spearman correlation for continuous variables
    and Point-Biserial correlation for binary variables.
    Returns a dictionary for each correlation
    Contains the correlation coefficient and p-value for each correlation
    """
    orders = orders_vs_congress["Orders"].to_numpy()
    senate_democrats = orders_vs_congress["Senate Democrats"].to_numpy()
    house_democrats = orders_vs_congress["House Democrats"].to_numpy()
    senate_republicans = orders_vs_congress["Senate Republicans"].to_numpy()
    house_republicans = orders_vs_congress["House Republicans"].to_numpy()
    president_affiliations = orders_vs_congress["President"] == "Democrats"
    president = president_affiliations.astype(int).to_numpy()
    matching_congress = orders_vs_congress[
        "Matching Congress"].astype(int).to_numpy()
    with_president_senate = orders_vs_congress[
        "Divided_Senate"].astype(int).to_numpy()
    with_president_house = orders_vs_congress[
        "Divided_House"].astype(int).to_numpy()

    correlations = {}
    correlations["Senate Democrats"] = {
        "Pearson": pearsonr(orders, senate_democrats),
        "Spearman": spearmanr(orders, senate_democrats)
    }
    correlations["House Democrats"] = {
        "Pearson": pearsonr(orders, house_democrats),
        "Spearman": spearmanr(orders, house_democrats)
    }
    correlations["Senate Republicans"] = {
        "Pearson": pearsonr(orders, senate_republicans),
        "Spearman": spearmanr(orders, senate_republicans)
    }
    correlations["House Republicans"] = {
        "Pearson": pearsonr(orders, house_republicans),
        "Spearman": spearmanr(orders, house_republicans)
    }
    correlations["President Affiliation"] = {
        "Point-Biserial": pointbiserialr(orders, president)
    }
    correlations["Matching Congress"] = {
        "Point-Biserial": pointbiserialr(orders, matching_congress)
    }
    correlations["Divided_Senate"] = {
        "Point-Biserial": pointbiserialr(orders, with_president_senate)
    }
    correlations["Divided_House"] = {
        "Point-Biserial": pointbiserialr(orders, with_president_house)
    }

    return correlations


def orders_approval_correlation(pres_orders_vs_approval: pd.DataFrame,
                                month_orders_vs_approval: pd.DataFrame
                                ) -> dict:
    """
    Calculates the correlation between executive orders and approval ratings.
    Uses Pearson and Spearman correlation for continuous variables
    Returns a dictionary for each correlation
    Contains the correlation coefficient and p-value for each correlation
    """
    pres_orders = pres_orders_vs_approval["Orders"].to_numpy()
    pres_average_approval = pres_orders_vs_approval[
        "Average Approval"].to_numpy()
    month_orders = month_orders_vs_approval["Orders"].to_numpy()
    month_average_approval = month_orders_vs_approval[
        "Average Approval"].to_numpy()

    correlations = {}
    correlations["President Orders vs Average Approval"] = {
        "Pearson": pearsonr(pres_orders, pres_average_approval),
        "Spearman": spearmanr(pres_orders, pres_average_approval)
    }
    correlations["Monthly Orders vs Average Approval"] = {
        "Pearson": pearsonr(month_orders, month_average_approval),
        "Spearman": spearmanr(month_orders, month_average_approval)
    }
    return correlations


def orders_periods_correlation(orders_periods: pd.DataFrame) -> dict:
    """
    Calculates the correlation between executive orders and months
    since start of presidency.
    Uses Pearson and Spearman correlation for continuous variables
    Returns a dictionary for each correlation
    Contains the correlation coefficient and p-value for each correlation
    """
    months_since_start = orders_periods["Months Since Start"].to_numpy()
    order_percentage = orders_periods["Order Percentage"].to_numpy()

    correlations = {}
    correlations["Months Since Start vs Order Percentage"] = {
        "Pearson": pearsonr(months_since_start, order_percentage),
        "Spearman": spearmanr(months_since_start, order_percentage)
    }
    correlations["Months Since Start (Single Term) vs Order Percentage"] = {
        "Pearson": pearsonr(months_since_start % 48, order_percentage),
        "Spearman": spearmanr(months_since_start % 48, order_percentage)
    }
    return correlations


def main():
    # Points directly to the folder where THIS .py script is saved
    script_dir = Path(__file__).resolve().parent
    senate_path = script_dir / "Cleaned_Senate.csv"
    house_path = script_dir / "Cleaned_House.csv"
    approval_path = script_dir / "Cleaned_Approval_Rating.csv"
    orders_path = script_dir / "Cleaned_Executive_Orders.csv"
    senate = pd.read_csv(senate_path, parse_dates=["Start Date", "End Date"])
    house = pd.read_csv(house_path, parse_dates=["Start Date", "End Date"])
    approval = pd.read_csv(approval_path, parse_dates=["Start Date",
                                                       "End Date"])
    orders = pd.read_csv(orders_path, parse_dates=["signing_date"])

    president_affiliation = np.array(["Democrats", "Democrats", "Democrats",
                                      "Democrats", "Democrats", "Democrats",
                                      "Democrats", "Democrats", "Democrats",
                                      "Republicans", "Republicans",
                                      "Republicans", "Republicans",
                                      "Democrats", "Democrats", "Democrats",
                                      "Democrats", "Republicans",
                                      "Republicans", "Republicans",
                                      "Republicans",
                                      "Democrats", "Democrats", "Republicans",
                                      "Republicans", "Republicans",
                                      "Republicans", "Republicans",
                                      "Republicans", "Democrats", "Democrats",
                                      "Democrats", "Democrats", "Republicans",
                                      "Republicans", "Republicans",
                                      "Republicans", "Democrats", "Democrats",
                                      "Democrats", "Democrats", "Republicans",
                                      "Republicans", "Democrats", "Democrats",
                                      "Republicans"])

    congress = make_congress(senate, house)
    # print(congress.head())

    orders_vs_congress = make_ordersvscongress(orders, congress)
    orders_vs_congress = add_divided(orders_vs_congress, president_affiliation)
    # print(orders_vs_congress.head())
    president_orders_vs_approval = make_ordersvsapprovalavg(orders, approval)
    # print(president_orders_vs_approval.head())
    monthly_orders_vs_approval = make_ordersvsapprovalmonthly(orders, approval)
    # print(monthly_orders_vs_approval.head())
    orders_periods = make_ordersperiods(monthly_orders_vs_approval)
    # print(orders_periods.head())

    orders_congress_graph = make_orderscongressgraph(orders_vs_congress)
    orders_congress_graph.savefig(script_dir / "orders_congress_graph.png")

    orders_pres_approval_graph = make_orderspresapprovalgraph(
        president_orders_vs_approval)
    orders_pres_approval_graph.savefig(
        script_dir / "orders_pres_approval_graph.png")

    orders_monthly_approval_graph = make_ordersapprovalmonthlygraph(
        monthly_orders_vs_approval)
    orders_monthly_approval_graph.savefig(
        script_dir / "orders_monthly_approval_graph.png")

    orders_periods_graph = make_ordersperiodsgraph(orders_periods)
    orders_periods_graph.savefig(script_dir / "orders_periods_graph.png")

    congress_correlations = orders_congress_correlation(orders_vs_congress)
    for category, stats in congress_correlations.items():
        for name, corr in stats.items():
            congress_correlations[category][name] = "(Correlation: " \
                f"{float(corr[0]):.3f}, p-value: {float(corr[1]):.3f})"

    approval_correlations = orders_approval_correlation(
        president_orders_vs_approval, monthly_orders_vs_approval)
    for category, stats in approval_correlations.items():
        for name, corr in stats.items():
            approval_correlations[category][name] = "(Correlation: " \
                f"{float(corr[0]):.3f}, p-value: {float(corr[1]):.3f})"

    periods_correlations = orders_periods_correlation(orders_periods)
    for category, stats in periods_correlations.items():
        for name, corr in stats.items():
            periods_correlations[category][name] = "(Correlation: " \
                f"{float(corr[0]):.3f}, p-value: {float(corr[1]):.3f})"

    correlations = congress_correlations | approval_correlations
    correlations = correlations | periods_correlations
    table = tabulate(correlations.items(),
                     headers=["Category", "Correlation"], tablefmt="grid")
    with open(script_dir / "correlations.txt", "w") as f:
        f.write(table)
    # correlations_df = pd.DataFrame.from_dict(correlations, orient='index')
    # correlations_df.to_csv(script_dir / "correlations.csv", index=False)


if __name__ == "__main__":
    main()
