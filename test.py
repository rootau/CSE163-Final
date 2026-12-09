import pandas as pd
import numpy as np
from pathlib import Path
import scipy
import data_clean as dc
import visualizations as viz


def test_clean_senate(senate_path: str) -> None:
    """
    Tests the clean_senate function by checking if the cleaned data
    has the expected columns and data types.
    """
    senate = dc.clean_senate(senate_path)
    assert (46, 12) == senate.shape, \
        "Senate DataFrame shape is incorrect."
    assert pd.api.types.is_datetime64_any_dtype(senate['Start Date']), \
        "Start Date column is not datetime."
    assert pd.api.types.is_datetime64_any_dtype(senate['End Date']), \
        "End Date column is not datetime."
    assert pd.Timestamp(1935, 1, 3) == senate["Start Date"].min(), \
        "Start Date min is incorrect."
    assert pd.Timestamp(2027, 1, 3) == senate["End Date"].max(), \
        "End Date max is incorrect."
    assert "Democrats" == senate["Party"].iloc[0], \
        "First row Party is incorrect."
    assert 68 == senate["Democrats"].iloc[0], \
        "First row Democrats is incorrect."
    assert 25 == senate["Republicans"].iloc[0], \
        "First row Republicans is incorrect."
    print("Senate is cleaned correctly.")


def test_clean_house(house_path: str, senate: pd.DataFrame) -> None:
    """
    Tests the clean_house function by checking if the cleaned data
    has the expected columns and data types.
    """
    house = dc.clean_house(house_path, senate)
    assert (46, 11) == house.shape, \
        "House DataFrame shape is incorrect."
    assert '74th' == house["Number"].iloc[0], \
        "First row congress Number is incorrect."
    assert '1935Ð1937' == house["Year Range"].iloc[0], \
        "First row congress Year Range is incorrect."
    assert pd.api.types.is_datetime64_any_dtype(house['Start Date']), \
        "Start Date column is not datetime."
    assert pd.api.types.is_datetime64_any_dtype(house['End Date']), \
        "End Date column is not datetime."
    assert pd.Timestamp(1935, 1, 3) == house["Start Date"].min(), \
        "Start Date min is incorrect."
    assert pd.Timestamp(2027, 1, 3) == house["End Date"].max(), \
        "End Date max is incorrect."
    assert "Democrats" == house["Majority"].iloc[0], \
        "First row Majority is incorrect."
    print("House is cleaned correctly.")


def test_clean_approval(approval_path: str) -> None:
    """
    Tests the clean_approval function by checking if the cleaned data
    has the expected columns and data types.
    """
    approval = dc.clean_approval(approval_path)
    assert (1816, 9) == approval.shape, \
        "Approval DataFrame shape is incorrect."
    assert pd.api.types.is_datetime64_any_dtype(approval['Start Date']), \
        "Start Date column is not datetime."
    assert pd.api.types.is_datetime64_any_dtype(approval['End Date']), \
        "End Date column is not datetime."
    assert pd.Timestamp(1946, 6, 14) == approval["Start Date"].min(), \
        "Start Date min is incorrect."
    assert pd.Timestamp(2026, 10, 20) == approval["End Date"].max(), \
        "End Date max is incorrect."
    assert 86 == approval["Republicans Approving"].iloc[91], \
        "First row of Trump (1st)'s Republicans Approving is incorrect."
    print("Approval is cleaned correctly.")


def test_clean_orders(orders_path: str) -> None:
    """
    Tests the clean_orders function by checking if the cleaned data
    has the expected columns and data types.
    """
    orders = dc.clean_orders(orders_path)
    assert (6942, 14) == orders.shape, \
        "Orders DataFrame shape is incorrect."
    assert pd.api.types.is_datetime64_any_dtype(orders['signing_date']), \
        "signing_date column is not datetime."
    assert pd.Timestamp(1937, 1, 8) == orders["signing_date"].min(), \
        "signing_date min is incorrect."
    assert pd.Timestamp(2026, 10, 22) == orders["signing_date"].max(), \
        "signing_date max is incorrect."
    print("Orders is cleaned correctly.")


def test_make_congress(senate: pd.DataFrame, house: pd.DataFrame) -> None:
    """
    Tests the make_congress function by checking if the cleaned data
    has the expected columns and data types.
    """
    congress = viz.make_congress(senate, house)
    assert (46, 10) == congress.shape, \
        "Congress DataFrame shape is incorrect."
    assert 1 == congress["Matching Congress"].iloc[0], \
        "First row Matching Congress is incorrect."
    print("Congress is made correctly.")


def test_make_ordersvscongress(orders: pd.DataFrame,
                               congress: pd.DataFrame) -> None:
    """
    Tests the make_ordersvscongress function by checking if the cleaned data
    has the expected columns and data types.
    """
    orders_vs_congress = viz.make_ordersvscongress(orders, congress)
    assert (46, 11) == orders_vs_congress.shape, \
        "Orders vs Congress DataFrame shape is incorrect."
    assert 505 == orders_vs_congress["Orders"].iloc[1], \
        "Second row Orders is incorrect."
    print("Orders vs Congress is made correctly.")


def test_add_divided(orders_vs_congress: pd.DataFrame,
                     president_affiliation: np.ndarray) -> None:
    """
    Tests the add_divided function by checking if the cleaned data
    has the expected columns and data types.
    """
    orders_vs_congress = viz.add_divided(orders_vs_congress,
                                         president_affiliation)
    assert (46, 14) == orders_vs_congress.shape, \
        "Orders vs Congress DataFrame shape is incorrect after adding divided"
    assert 0 == orders_vs_congress["Divided_House"].iloc[0], \
        "First row Divided_House is incorrect."
    assert 0 == orders_vs_congress["Divided_Senate"].iloc[0], \
        "First row Divided_Senate is incorrect."
    print("Divided column is added correctly.")


def test_make_ordersvsapprovalavg(orders: pd.DataFrame,
                                  approval: pd.DataFrame) -> None:
    """
    Tests the make_ordersvsapprovalavg function by checking if the cleaned data
    has the expected columns and data types.
    """
    president_orders_vs_approval = viz.make_ordersvsapprovalavg(orders,
                                                                approval)
    assert (15, 10) == president_orders_vs_approval.shape, \
        "President Orders vs Approval DataFrame shape is incorrect."
    assert 265 == president_orders_vs_approval["Orders"].iloc[0], \
        "First row Orders is incorrect."
    print("President Orders vs Approval is made correctly.")


def test_make_ordersvsapprovalmonthly(orders: pd.DataFrame,
                                      approval: pd.DataFrame) -> None:
    """
    Tests the make_ordersvsapprovalmonthly function by checking if the
    cleaned data has the expected columns and data types.
    """
    monthly_orders_vs_approval = viz.make_ordersvsapprovalmonthly(orders,
                                                                  approval)
    assert (893, 11) == monthly_orders_vs_approval.shape, \
        "Monthly Orders vs Approval DataFrame shape is incorrect."
    assert 4 == monthly_orders_vs_approval["Orders"].iloc[0], \
        "First row Orders is incorrect."
    print("Monthly Orders vs Approval is made correctly.")


def test_make_ordersperiods(monthly_orders_vs_approval: pd.DataFrame) -> None:
    """
    Tests the make_ordersperiods function by checking if the cleaned data
    has the expected columns and data types.
    """
    orders_periods = viz.make_ordersperiods(monthly_orders_vs_approval)
    assert (97, 2) == orders_periods.shape, \
        "Orders Periods DataFrame shape is incorrect."
    assert 0.05341265644870803 == orders_periods["Order Percentage"
                                                 ].iloc[0], \
        "First row Order Percentage is incorrect."
    print("Orders Periods is made correctly.")


def test_all_correlations(correlations: dict) -> None:
    """
    Tests the correlations dictionary by checking if it contains the
    expected keys and values.
    """
    assert isinstance(correlations, dict), \
        "Correlations must be a dictionary."
    correlations_df = pd.DataFrame.from_dict(correlations, orient='index')
    assert (12, 3) == correlations_df.shape
    assert (0, 3) == correlations_df.dropna().shape
    assert (8, 3) == correlations_df.dropna(subset=["Pearson"]).shape
    assert (4, 3) == correlations_df.dropna(subset=["Point-Biserial"]).shape
    for category, stats in correlations.items():
        assert isinstance(stats, dict), \
            f"Stats for category '{category}' must be a dictionary."
        for name, corr in stats.items():
            assert isinstance(corr, (scipy.stats._stats_py.PearsonRResult,
                                     scipy.stats._stats_py.SignificanceResult
                                     )), \
                f"Correlation for {name} must be a correlation result."
            assert -1 <= corr[0] <= 1, \
                f"Correlation for {name} must be between -1 and 1."
            assert 0 <= corr[1] <= 1, \
                f"p-value for {name} must be between 0 and 1."
    print("Correlations made correctly")


def main():
    script_dir = Path(__file__).resolve().parent
    senate_path = script_dir / "Senate.csv"
    house_path = script_dir / "House.csv"
    approval_path = script_dir / "Approval_Rating.csv"
    orders_path = script_dir / "Executive_Orders.csv"

    test_clean_senate(senate_path)
    senate = dc.clean_senate(senate_path)

    test_clean_house(house_path, senate)
    house = dc.clean_house(house_path, senate)

    test_clean_approval(approval_path)
    approval = dc.clean_approval(approval_path)

    test_clean_orders(orders_path)
    orders = dc.clean_orders(orders_path)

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
    test_make_congress(senate, house)
    congress = viz.make_congress(senate, house)

    test_make_ordersvscongress(orders, congress)
    orders_vs_congress = viz.make_ordersvscongress(orders, congress)
    test_add_divided(orders_vs_congress, president_affiliation)
    orders_vs_congress = viz.add_divided(orders_vs_congress,
                                         president_affiliation)

    test_make_ordersvsapprovalavg(orders, approval)
    president_orders_vs_approval = viz.make_ordersvsapprovalavg(orders,
                                                                approval)

    test_make_ordersvsapprovalmonthly(orders, approval)
    monthly_orders_vs_approval = viz.make_ordersvsapprovalmonthly(orders,
                                                                  approval)

    test_make_ordersperiods(monthly_orders_vs_approval)
    orders_periods = viz.make_ordersperiods(monthly_orders_vs_approval)

    congress_correlations = viz.orders_congress_correlation(orders_vs_congress)
    approval_correlations = viz.orders_approval_correlation(
        president_orders_vs_approval, monthly_orders_vs_approval)
    periods_correlations = viz.orders_periods_correlation(orders_periods)
    correlations = congress_correlations | approval_correlations
    correlations = correlations | periods_correlations
    test_all_correlations(correlations)


if __name__ == "__main__":
    main()
