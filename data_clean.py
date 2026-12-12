import pandas as pd
import re
import numpy as np
from pathlib import Path


def clean_senate(senate_path: str) -> pd.DataFrame:
    """
    Cleans the Senate data by extracting relevant information and
    converting data types.
    """
    senate = pd.read_csv(senate_path, encoding="latin1",
                         skiprows=range(1, 147))
    senate["Range"] = senate["Congress"].shift(-1)
    senate = senate.dropna()
    dates = senate["Range"].str.strip("()").str.split(" to ", expand=True)
    senate["Start Date"] = pd.to_datetime(dates[0], format="%m/%d/%Y")
    senate["End Date"] = pd.to_datetime(dates[1], format="%m/%d/%Y")
    majority = senate["Majority"].str.split(" ", n=1, expand=True)
    minority = senate["Minority"].str.split(" ", n=1, expand=True)
    senate["Party"] = majority[1]
    senate["Democrats"] = (
        majority[0].where(majority[1] == "Democrats",
                          minority[0])
    )
    senate["Republicans"] = (
        majority[0].where(majority[1] == "Republicans",
                          minority[0])
    )
    senate[["Democrats", "Republicans"]] = (
        senate[["Democrats", "Republicans"]].apply(pd.to_numeric)
    )
    return senate


def clean_house(house_path: str, senate: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the House data by extracting relevant information and
    converting data types.
    """
    house = pd.read_csv(house_path, encoding="latin1", skiprows=158)
    house[["Number", "Year Range"]] = house["Congress (Years)"].str.extract(
        r"(.+?)\s*\((.*?)\)"
    )
    dates = house["Year Range"].str.split(r"[-Ð]", expand=True)
    house["Start Date"] = pd.to_numeric(dates[0], errors="coerce")
    house["End Date"] = pd.to_numeric(dates[1], errors="coerce")
    senate["Start Years"] = senate["Start Date"].dt.year
    senate["End Years"] = senate["End Date"].dt.year
    year_to_date = senate.set_index("Start Years")["Start Date"]
    house["Start Date"] = house["Start Date"].map(year_to_date)
    years_to_date = senate.set_index("End Years")["End Date"]
    house["End Date"] = house["End Date"].map(years_to_date)
    house["Democrats"] = pd.to_numeric(house["Democrats"], errors="coerce")
    house["Republicans"] = pd.to_numeric(house["Republicans"], errors="coerce")
    house["Majority"] = np.where(
        house["Democrats"] > house["Republicans"],
        "Democrats",
        "Republicans"
    )
    house = house.dropna()
    return house


def normalize_header(value):
    """
    Normalizes the header value to a standard format.
    """
    value = str(value).strip().lower().replace("�", "")
    value = re.sub(r"\s+", " ", value)

    if value == "president":
        return "President"
    if value.startswith("start date"):
        return "Start Date"
    if value.startswith("end date"):
        return "End Date"
    if value.startswith("approving"):
        return "Approving"
    if value.startswith("disapproving"):
        return "Disapproving"
    if value.startswith("unsure"):
        return "Unsure/NoData"
    if "democrat" in value:
        return "Democrats Approving"
    if "independent" in value:
        return "Independents Approving"
    if "republican" in value:
        return "Republicans Approving"

    return None


def clean_approval(approval_path: str) -> pd.DataFrame:
    """
    Cleans the Approval Rating data by extracting relevant information and
    converting data types.
    """
    approval = pd.read_csv(approval_path, encoding="latin1", header=None,
                           keep_default_na=False)

    columns = [
        "President", "Start Date", "End Date",
        "Approving", "Disapproving", "Unsure/NoData",
        "Democrats Approving", "Independents Approving",
        "Republicans Approving"
    ]

    result = []
    current_columns = {}

    for _, row in approval.iterrows():

        # Detect a repeated header row
        if normalize_header(row.iloc[1]) == "Start Date":

            # Reset the column mapping for this section
            current_columns = {0: "President"}

            for i, value in enumerate(row):
                name = normalize_header(value)

                if name is not None:
                    current_columns[i] = name

            continue

        if row.eq("").all():
            continue

        new_row = {}

        for i, column in current_columns.items():
            if row.iloc[i] != "":
                new_row[column] = row.iloc[i]

        if new_row.get("President") and new_row.get("Start Date"):
            result.append(new_row)

    approval = pd.DataFrame(result, columns=columns)
    approval["Start Date"] = pd.to_datetime(approval["Start Date"],
                                            format="%m/%d/%y")
    approval["End Date"] = pd.to_datetime(approval["End Date"],
                                          format="%m/%d/%y")

    approval["Start Date"] = approval["Start Date"].where(
        approval["Start Date"].dt.year <= 2026,
        approval["Start Date"] - pd.DateOffset(years=100)
    )

    approval["End Date"] = approval["End Date"].where(
        approval["End Date"].dt.year <= 2026,
        approval["End Date"] - pd.DateOffset(years=100)
    )

    insert_position = approval.index[
        approval["President"] == "Trump (1st)"
    ].min()

    trump1 = approval[approval["President"] == "Trump (1st)"].copy()

    trump1 = (
        trump1.groupby(["President", "End Date"], as_index=False)
        .first()
    )

    approval = approval[approval["President"] != "Trump (1st)"]

    before = approval[approval.index < insert_position]
    after = approval[approval.index > insert_position]

    approval = pd.concat(
        [before, trump1, after],
        ignore_index=True
    )

    approval_cols = ["Approving", "Disapproving", "Unsure/NoData"]

    party_cols = [
        "Democrats Approving",
        "Independents Approving",
        "Republicans Approving"
    ]

    has_approval = approval[approval_cols].notna().any(axis=1)

    has_party = approval[party_cols].notna().any(axis=1)

    approval = approval[has_approval & has_party].copy()

    approval["Approving"] = pd.to_numeric(approval["Approving"],
                                          errors="coerce")
    approval["Disapproving"] = pd.to_numeric(approval["Disapproving"],
                                             errors="coerce")
    approval["Unsure/NoData"] = pd.to_numeric(approval["Unsure/NoData"],
                                              errors="coerce")
    approval["Democrats Approving"] = pd.to_numeric(approval["Democrats Approving"],
                                                    errors="coerce")
    approval["Independents Approving"] = pd.to_numeric(approval["Independents Approving"],
                                                       errors="coerce")
    approval["Republicans Approving"] = pd.to_numeric(approval["Republicans Approving"], errors="coerce")

    return approval


def clean_orders(orders_path: str) -> pd.DataFrame:
    """
    Cleans the Executive Orders data by extracting relevant information and
    converting data types.
    """
    orders = pd.read_csv(orders_path, encoding="latin1")
    orders["signing_date"] = pd.to_datetime(orders["signing_date"],
                                            format="%m/%d/%y", errors="coerce")
    orders["signing_date"] = orders["signing_date"].where(
        orders["signing_date"].dt.year <= 2026,
        orders["signing_date"] - pd.DateOffset(years=100)
    )
    return orders


def main():
    script_dir = Path(__file__).resolve().parent
    senate_path = script_dir / "Senate.csv"
    house_path = script_dir / "House.csv"
    orders_path = script_dir / "Executive_Orders.csv"
    approval_path = script_dir / "Approval_Rating.csv"

    senate = clean_senate(senate_path)
    senate.to_csv(script_dir / "Cleaned_Senate.csv", index=False)
    house = clean_house(house_path, senate)
    house.to_csv(script_dir / "Cleaned_House.csv", index=False)
    approval = clean_approval(approval_path)
    approval.to_csv(script_dir / "Cleaned_Approval_Rating.csv", index=False)
    orders = clean_orders(orders_path)
    orders.to_csv(script_dir / "Cleaned_Executive_Orders.csv", index=False)


if __name__ == "__main__":
    main()
