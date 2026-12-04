import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns

pd.set_option("display.width", 200)        
pd.set_option("display.max_columns", 30)

trai = pd.read_csv("trai_penetration.csv")
raw = pd.read_csv("telecom_churn.csv")
df = raw.copy()

NUM_COLS = ["age", "estimated_salary", "calls_made", "sms_sent", "data_used"]
CAT_COLS = ["gender", "state", "city", "telecom_partner"]


# SLIDE 6 : INITIAL EXPLORATION
def initial_exploration(df, trai):
    print("Telecom shape:", df.shape, "| TRAI shape:", trai.shape)

    # one small table instead of head() + info(): column, type, non-null count, first value
    print(pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.count(), "first_row": df.iloc[0]}))

    print("\nProviders:", df["telecom_partner"].value_counts().to_dict())
    print("Churn split:", df["churn"].value_counts(normalize=True).round(3).to_dict())


# SLIDE 8 (part 1) : MISSING VALUES
def handle_missing(df, trai):
    print("MISSING VALUES - BEFORE")
    print("Telecom total missing:", int(df.isnull().sum().sum()))
    trai_missing = trai.isnull().sum()
    print("TRAI missing (columns with nulls):\n", trai_missing[trai_missing > 0])

    for c in NUM_COLS + ["num_dependents"]:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())
    for c in CAT_COLS:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].mode()[0])
    for c in trai.columns[2:]:
        if trai[c].isnull().any():
            trai[c] = trai[c].fillna(trai[c].median())

    print("\nMISSING VALUES - AFTER")
    print("Telecom total missing:", int(df.isnull().sum().sum()))
    print("TRAI total missing   :", int(trai.isnull().sum().sum()))
    return df, trai


# SLIDE 8 (part 2) : INVALID VALUES
def handle_invalid(df):
    bad_data = df["data_used"] < 0
    bad_age = (df["age"] < 10) | (df["age"] > 100)
    bad_salary = df["estimated_salary"] <= 0

    print("INVALID VALUES - BEFORE")
    print("Negative data_used :", bad_data.sum())
    print("Impossible age     :", bad_age.sum())
    print("Salary <= 0        :", bad_salary.sum())

    
    df.loc[bad_data, "data_used"] = int(df.loc[~bad_data, "data_used"].median())
    df.loc[bad_age, "age"] = int(df.loc[~bad_age, "age"].median())
    df.loc[bad_salary, "estimated_salary"] = int(df.loc[~bad_salary, "estimated_salary"].median())

    print("\nINVALID VALUES - AFTER")
    print("Negative data_used :", (df["data_used"] < 0).sum())
    print("Impossible age     :", ((df["age"] < 10) | (df["age"] > 100)).sum())
    print("Salary <= 0        :", (df["estimated_salary"] <= 0).sum())
    return df


# SLIDE 9 : DUPLICATES + DATA TYPE CORRECTION
def handle_duplicates_and_data_correction(df):
    print("DUPLICATES")
    print("Duplicate customer_id values:", df.duplicated(subset="customer_id").sum())
    print("Rows before:", len(df))
    df = df.drop_duplicates(subset="customer_id", keep="first").reset_index(drop=True)
    print("Rows after :", len(df))

    before = df.dtypes.astype(str)

    df["date_of_registration"] = pd.to_datetime(df["date_of_registration"], errors="coerce")
    if df["date_of_registration"].isnull().any():
        df["date_of_registration"] = df["date_of_registration"].fillna(df["date_of_registration"].dropna().median())
    df["pincode"] = df["pincode"].astype(str)
    df["customer_id"] = df["customer_id"].astype(str)
    for c in ["gender", "state", "city", "telecom_partner"]:
        df[c] = df[c].astype("category")
    df["churn"] = df["churn"].astype("category")
    df["registration_year"] = df["date_of_registration"].dt.year

    after = df.dtypes.astype(str)
    print("\nDATA TYPES - BEFORE vs AFTER")
    print(pd.concat([before, after], axis=1, keys=["before", "after"]).fillna("(new)"))
    return df


# SLIDE 10 : OUTLIERS (IQR rule) - detection + treatment
def handle_outliers(df):
    counts_before, counts_after = {}, {}
    fig, axes = plt.subplots(2, 5, figsize=(15, 7))

    for i, c in enumerate(NUM_COLS):
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts_before[c] = int(((df[c] < low) | (df[c] > high)).sum())
        sns.boxplot(y=df[c], ax=axes[0, i], color="#4FC3A1")
        axes[0, i].set_title(c + " (before)")

        if c != "age":                      
            df[c] = df[c].clip(lower=low, upper=high)

        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        counts_after[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
        sns.boxplot(y=df[c], ax=axes[1, i], color="#0000FF")
        axes[1, i].set_title(c + " (after)")

    print("OUTLIERS (IQR rule)")
    print(pd.DataFrame({"before": counts_before, "after": counts_after}))
    plt.tight_layout()
    plt.show()
    return df


# SLIDE 11 : DESCRIPTIVE STATISTICS
def descriptive_stats(df, trai):
    print("TELECOM - NUMERIC SUMMARY")
    print(df[NUM_COLS].describe().T[["mean", "std", "min", "50%", "max"]].round(1))
    print("\nSkewness:\n", df[NUM_COLS].skew().round(2))

    churn = df["churn"].astype(int)
    by_provider = df.groupby("telecom_partner", observed=True)[["data_used", "estimated_salary"]].mean().round(0)
    by_provider["churn_%"] = (churn.groupby(df["telecom_partner"], observed=True).mean() * 100).round(1)
    print("\nBY PROVIDER (averages)\n", by_provider)

    by_state = (churn.groupby(df["state"], observed=True).mean() * 100).round(1).sort_values()
    print("\nChurn % - lowest 3 states:\n", by_state.head(3))
    print("Churn % - highest 3 states:\n", by_state.tail(3))

    state_col, total_col = trai.columns[1], trai.columns[-1]
    print("\nTRAI teledensity (total) - lowest 3:\n", trai.nsmallest(3, total_col)[[state_col, total_col]].to_string(index=False))
    print("TRAI teledensity (total) - highest 3:\n", trai.nlargest(3, total_col)[[state_col, total_col]].to_string(index=False))



#initial_exploration(df, trai)
#df, trai = handle_missing(df, trai)
#df = handle_invalid(df)
#df = handle_duplicates_and_data_correction(df)
df = handle_outliers(df)
#descriptive_stats(df, trai)






# =====================================================================
# VISUALISATION FUNCTIONS  
# =====================================================================
from pathlib import Path
CHARTS = Path(__file__).parent / "charts"      
CHARTS.mkdir(exist_ok=True)
NAVY, TEAL = "#16213A", "#4FC3A1"


# OBJECTIVE 1 : market share of each provider (univariate)
def obj1_provider_share(df):
    counts = df["telecom_partner"].value_counts()
    plt.figure(figsize=(7, 4.5))
    counts.plot(kind="bar", color=TEAL)
    plt.title("Customers by provider")
    plt.xlabel("")
    plt.ylabel("Number of customers")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS / "obj1_provider_share.png", dpi=150)
    plt.show()
    print((counts / len(df) * 100).round(1))


# OBJECTIVE 2 : age distribution (univariate)
def obj2_age_distribution(df):
    plt.figure(figsize=(7, 4.5))
    sns.histplot(df["age"], bins=20, color=TEAL)
    plt.axvline(df["age"].median(), color=NAVY, linestyle="--", label="median")
    plt.title("Age distribution of customers")
    plt.xlabel("Age")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "obj2_age_distribution.png", dpi=150)
    plt.show()
    print("Mean age:", round(df["age"].mean(), 1), "| Median age:", df["age"].median())


# OBJECTIVE 3 : churn balance (univariate)
def obj3_churn_balance(df):
    pct = df["churn"].astype(int).value_counts(normalize=True).sort_index() * 100
    pct.index = ["Stayed (0)", "Churned (1)"]
    plt.figure(figsize=(7, 4.5))
    pct.plot(kind="bar", color=[TEAL, NAVY])
    for i, v in enumerate(pct.values):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.title("Churn balance")
    plt.ylabel("% of customers")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS / "obj3_churn_balance.png", dpi=150)
    plt.show()
    print(pct.round(1))


# OBJECTIVE 4 : data usage by gender (bivariate)
def obj4_gender_data_usage(df):
    plt.figure(figsize=(7, 4.5))
    sns.boxplot(x="gender", y="data_used", hue="gender", data=df, palette=[TEAL, NAVY], legend=False)
    plt.title("Data usage by gender")
    plt.tight_layout()
    plt.savefig(CHARTS / "obj4_gender_data_usage.png", dpi=150)
    plt.show()
    print(df.groupby("gender", observed=True)["data_used"].agg(["mean", "median"]).round(0))


# OBJECTIVE 5 : churn rate by provider (bivariate)
def obj5_churn_by_provider(df):
    rate = (df["churn"].astype(int).groupby(df["telecom_partner"], observed=True).mean() * 100).round(1)
    plt.figure(figsize=(7, 4.5))
    rate.plot(kind="bar", color=TEAL)
    for i, v in enumerate(rate.values):
        plt.text(i, v + 0.3, f"{v}%", ha="center")
    plt.title("Churn rate by provider")
    plt.ylabel("Churn (%)")
    plt.xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS / "obj5_churn_by_provider.png", dpi=150)
    plt.show()
    print(rate)


# OBJECTIVE 6 : churn and data usage by state (bivariate)
def obj6_state_analysis(df):
    churn = df["churn"].astype(int)
    churn_state = (churn.groupby(df["state"], observed=True).mean() * 100).sort_values()
    data_state = df.groupby("state", observed=True)["data_used"].mean().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    churn_state.plot(kind="barh", ax=axes[0], color=TEAL)
    axes[0].set_title("Churn rate by state (%)")
    axes[0].set_ylabel("")
    data_state.plot(kind="barh", ax=axes[1], color=NAVY)
    axes[1].set_title("Average data used by state")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(CHARTS / "obj6_state_analysis.png", dpi=150)
    plt.show()
    print("Churn %  : lowest", churn_state.idxmin(), round(churn_state.min(), 1),
          "| highest", churn_state.idxmax(), round(churn_state.max(), 1))
    print("Data used: lowest", data_state.idxmin(), round(data_state.min()),
          "| highest", data_state.idxmax(), round(data_state.max()))


# OBJECTIVE 7 : rural vs urban teledensity by state (bivariate) - the divide chart
def obj7_rural_urban_gap(trai):
    state_col, rural_col, urban_col, total_col = trai.columns[1], trai.columns[5], trai.columns[6], trai.columns[7]
    t = trai.sort_values(total_col)
    x = np.arange(len(t))
    plt.figure(figsize=(15, 6))
    plt.bar(x - 0.2, t[rural_col], 0.4, label="Rural", color=TEAL)
    plt.bar(x + 0.2, t[urban_col], 0.4, label="Urban", color=NAVY)
    plt.xticks(x, t[state_col], rotation=90)
    plt.ylabel("Teledensity (%)")
    plt.title("Rural vs urban teledensity by state / UT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "obj7_rural_urban_gap.png", dpi=150)
    plt.show()
    gap = t[urban_col] - t[rural_col]
    print("Average urban minus rural gap:", round(gap.mean(), 1))
    print("Largest gap:", t.loc[gap.idxmax(), state_col], round(gap.max(), 1))


# OBJECTIVE 8 : 5 least-connected states (bivariate)
def obj8_least_connected(trai):
    state_col, total_col = trai.columns[1], trai.columns[7]
    low = trai.nsmallest(5, total_col)
    plt.figure(figsize=(7, 4.5))
    plt.barh(low[state_col], low[total_col], color=NAVY)
    for i, v in enumerate(low[total_col].values):
        plt.text(v + 0.5, i, f"{v:.1f}", va="center")
    plt.gca().invert_yaxis()
    plt.title("5 lowest total teledensity (%)")
    plt.tight_layout()
    plt.savefig(CHARTS / "obj8_least_connected.png", dpi=150)
    plt.show()
    print(low[[state_col, total_col]].to_string(index=False))


# OBJECTIVE 9 : teledensity vs average data usage per state (multivariate, uses BOTH datasets)
def obj9_teledensity_vs_usage(df, trai):
    state_col, total_col = trai.columns[1], trai.columns[7]
    usage = df.groupby("state", observed=True)["data_used"].mean().reset_index()
    usage["state"] = usage["state"].astype(str).str.strip().str.title().str.replace("&", "And")
    tele = trai[[state_col, total_col]].copy()
    tele.columns = ["state", "teledensity"]
    tele["state"] = tele["state"].astype(str).str.strip().str.title().str.replace("&", "And")

    merged = usage.merge(tele, on="state")
    print("States matched:", len(merged), "| not matched:", sorted(set(usage["state"]) - set(tele["state"])))

    plt.figure(figsize=(7, 4.5))
    sns.regplot(data=merged, x="teledensity", y="data_used", color=TEAL, line_kws={"color": NAVY})
    plt.title("Teledensity vs average data used (per state)")
    plt.xlabel("Total teledensity (%)")
    plt.ylabel("Average data used")
    plt.tight_layout()
    plt.savefig(CHARTS / "obj9_teledensity_vs_usage.png", dpi=150)
    plt.show()
    print("Correlation (r):", round(merged["teledensity"].corr(merged["data_used"]), 2))


# OBJECTIVE 10 : correlation heatmap (multivariate)
def obj10_correlation_heatmap(df):
    cols = ["age", "num_dependents", "estimated_salary", "calls_made", "sms_sent", "data_used"]
    corr = df[cols].assign(churn=df["churn"].astype(int)).corr().round(2)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation between numeric variables")
    plt.tight_layout()
    plt.savefig(CHARTS / "obj10_correlation_heatmap.png", dpi=150)
    plt.show()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    best = pairs.abs().idxmax()
    print("Strongest relationship:", best, pairs[best])



#obj1_provider_share(df)
#obj2_age_distribution(df)
#obj3_churn_balance(df)
#obj4_gender_data_usage(df)
#obj5_churn_by_provider(df)
#obj6_state_analysis(df)
#obj7_rural_urban_gap(trai)
#obj8_least_connected(trai)
#obj9_teledensity_vs_usage(df, trai)
#obj10_correlation_heatmap(df)