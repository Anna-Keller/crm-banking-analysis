# analysis.py
# --------------------------------------------
# CRM Analysis – Customer Segmentation & Engagement
# Author: Anna Keller
# --------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

sns.set(style="whitegrid")

# -------------------------------------------------
# 1. Load & inspect data
# -------------------------------------------------
df = pd.read_csv("banking_crm_customers.csv")

print("Basic info:")
print(df.info(), "\n")

print("Preview:")
print(df.head(), "\n")

print("Missing values:")
print(df.isnull().sum(), "\n")

# -------------------------------------------------
# 2. Cleaning
# -------------------------------------------------
# -------------------------------------------------
# 2) Cleaning (numbers, dates, text)  — must run BEFORE any features
# -------------------------------------------------
import unicodedata, re

def to_number(x):
    """Parse '12.345,67', '12,345.67', '3.903.52', '$ 1 234', '(1.234,56)' -> float or NaN."""
    if pd.isna(x):
        return np.nan
    s = unicodedata.normalize("NFKC", str(x)).replace("\xa0", " ").strip()

    # negatives like (1.234,56)
    neg = s.startswith("(") and s.endswith(")")
    if neg:
        s = s[1:-1]

    # keep digits + separators + sign
    s = re.sub(r"[^\d,.\-]", "", s)

    if "," in s and "." in s:
        # decide by the last separator: it's the decimal, others are thousands
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        # only commas: if last group has 2 digits, treat as decimal
        last = s.split(",")[-1]
        s = s.replace(",", ".") if len(last) == 2 else s.replace(",", "")
    elif s.count(".") > 1:
        # multiple dots: keep last as decimal
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]

    try:
        val = float(s)
        return -val if neg else val
    except ValueError:
        return np.nan

# keep raw for audit, then parse
df["account_balance_raw"] = df["account_balance"]
df["account_balance"] = df["account_balance"].apply(to_number).round(2)
assert pd.api.types.is_numeric_dtype(df["account_balance"])

# dedupe and realistic ages
df = df.drop_duplicates(subset=["customer_id"])
df = df[df["age"].between(18, 100, inclusive="both")]

# normalize simple text fields
for col in ["segment", "region"]:
    df[col] = df[col].astype(str).str.strip().str.capitalize()

# Dates: convert BEFORE computing snapshot/recency
df["last_transaction_date"] = pd.to_datetime(
    df["last_transaction_date"].astype(str).str.strip(),
    errors="coerce"
)
assert np.issubdtype(df["last_transaction_date"].dtype, np.datetime64)


# -------------------------------------------------
# Data Quality Check – verify no NaNs remain after cleaning
# -------------------------------------------------
print("\n--- Data Quality Check ---")

nan_summary = df.isna().sum()
total_nan = nan_summary.sum()

print("NaN values per column:")
print(nan_summary)

if total_nan == 0:
    print("\n Data quality OK: No NaN values found after cleaning.")
else:
    print(f"\n Warning: {total_nan} NaN values found after cleaning!")
    print("Columns with NaNs:")
    print(nan_summary[nan_summary > 0])

# hard stop if NaNs exist
assert total_nan == 0, "NaN values found after cleaning!"
print(" Assertion passed: dataset contains no missing values.\n")

# -------------------------------------------------
# 3) Feature Engineering (runs AFTER cleaning)
# -------------------------------------------------
snapshot_date = df["last_transaction_date"].max(skipna=True)
df["recency_days"] = (snapshot_date - df["last_transaction_date"]).dt.days.astype("Int64")
df["active_30d"] = df["recency_days"] <= 30
df["active_90d"] = df["recency_days"] <= 90

# # -------------------------------------------------
# # 3. Feature Engineering
# # -------------------------------------------------
# snapshot_date = df["last_transaction_date"].max()
# df["recency_days"] = (snapshot_date - df["last_transaction_date"]).dt.days

# df["active_30d"] = df["recency_days"] <= 30
# df["active_90d"] = df["recency_days"] <= 90

age_bins = [18, 25, 35, 45, 55, 65, 200]
age_labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
df["age_band"] = pd.cut(df["age"], bins=age_bins, labels=age_labels, right=True)

# -------------------------------------------------
# 4. Engagement & KPIs
# -------------------------------------------------
activity_30 = df["active_30d"].mean()
activity_90 = df["active_90d"].mean()
median_recency = df["recency_days"].median()
active_180 = (df["recency_days"] <= 180).mean()
active_360 = (df["recency_days"] <= 360).mean()

print(f"Median recency: {median_recency:.0f} days")
print(f"Active ≤90d: {activity_90:.1%} | ≤180d: {active_180:.1%} | ≤360d: {active_360:.1%}\n")

# Segment-level KPIs
kpi_by_segment = (
    df.groupby("segment")
    .agg(
        customers=("customer_id", "nunique"),
        avg_balance=("account_balance", "mean"),
        median_balance=("account_balance", "median"),
        avg_products=("product_count", "mean"),
        active_90_rate=("active_90d", "mean"),
    )
    .reset_index()
    .sort_values("avg_balance", ascending=False)
)

# -------------------------------------------------
# Cross-sell potential (segment-normalized, median-based)
# High value = top 20% balance *within segment*
# Low products = product_count < segment median
# -------------------------------------------------

# --- Segment thresholds: p80 (balance) + median (products) ---
seg_stats = (
    df.groupby("segment", observed=False)
      .agg(
          balance_p80=("account_balance", lambda s: s.quantile(0.80)),
          prod_median=("product_count", "median"),   
          customers=("customer_id", "nunique"),
      )
      .reset_index()
)
# Attach thresholds to each customer
df = df.merge(seg_stats, on="segment", how="left")

# classification flags
df["cs_high_value"]   = df["account_balance"] >= df["balance_p80"]
df["cs_low_products"] = df["product_count"] < df["prod_median"] 
# full cross-sell pool
cs_pool = df[df["cs_high_value"] & df["cs_low_products"]]

# summary by segment
cross_sell_by_segment = (
    cs_pool.groupby("segment", observed=False)
           .agg(
               candidates=("customer_id", "nunique"),
               avg_balance_cs=("account_balance", "mean"),
               products_median=("product_count", "median"),
               avg_products=("product_count", "mean"),
           )
           .reset_index()
           .sort_values("candidates", ascending=False)
)
# total candidates count
total_cs = cs_pool["customer_id"].nunique()

# optionally restrict to active customers
cs_pool_active = cs_pool[cs_pool["cs_active_90d"]]
total_cs_active = cs_pool_active["customer_id"].nunique()


# Region × Segment
region_segment = df.pivot_table(
    index="region", columns="segment", values="customer_id",
    aggfunc="nunique", fill_value=0
)

# Age-band KPIs
ageband_kpi = (
    df.groupby("age_band")
    .agg(
        customers=("customer_id", "nunique"),
        avg_balance=("account_balance", "mean"),
        avg_products=("product_count", "mean"),
        active_90_rate=("active_90d", "mean"),
    )
    .reset_index()
)

# -------------------------------------------------
# 5. Print summary
# -------------------------------------------------
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

print(f"Activity 30d: {activity_30:.1%} | 90d: {activity_90:.1%}")
print("KPIs by segment:\n", kpi_by_segment, "\n")
print("Region x Segment:\n", region_segment, "\n")
print("Age-band KPIs:\n", ageband_kpi, "\n")

print("Segment thresholds (p80 balance + product median):")
print(seg_stats, "\n")

print("Cross-sell pool (median-based, segment-normalized):", total_cs)
print("  of which active in 90d:", total_cs_active, "\n")
print("Cross-sell breakdown by segment:\n", cross_sell_by_segment, "\n")

# -------------------------------------------------
# 6. Visuals
# -------------------------------------------------

# (a) Average Balance per Segment
plt.figure(figsize=(6, 4))
sns.barplot(x="segment", y="avg_balance", data=kpi_by_segment, color="skyblue")
plt.title("Average Balance per Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Balance (€)")
plt.tight_layout()
plt.savefig("avg_balance_segment.png", dpi=300)
plt.show()

# (b) Region × Segment heatmap
plt.figure(figsize=(5, 4))
sns.heatmap(region_segment, annot=True, fmt="d", cmap="Blues")
plt.title("Customer Distribution by Region and Segment")
plt.xlabel("Segment")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("region_segment_heatmap.png", dpi=300)
plt.show()

# (c) Balance & Activity per Age Band
fig, ax1 = plt.subplots(figsize=(6.5, 4))

d = ageband_kpi.copy()
d["age_band"] = pd.Categorical(d["age_band"], age_labels, ordered=True)
d = d.sort_values("age_band")

# bars: average balance
sns.barplot(x="age_band", y="avg_balance", data=d, color="#b7e3a1",
            width=0.6, ax=ax1)

# second axis: activity rate
ax2 = ax1.twinx()
sns.lineplot(x="age_band", y="active_90_rate", data=d,
             marker="o", linewidth=2, color="#c62828", ax=ax2)

# axis labels
ax1.set_xlabel("Age Group")      # cleaner x-axis name
ax1.set_ylabel("Average Balance (€)")
ax2.set_ylabel("Active Customers (90d, %)")

# format axes
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}".replace(",", " ")))
ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
ax2.set_ylim(0, max(0.15, float(d["active_90_rate"].max()) * 1.15))

# show sample size under each band (if available)
ax1.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(d["age_band"], d["customers"])])

# styling
ax1.grid(axis="y", alpha=0.3)
ax2.grid(False)
ax2.tick_params(colors="#c62828")
ax2.spines["right"].set_color("#c62828")

plt.title("Balance and Activity by Age Band")
plt.tight_layout()
plt.savefig("balance_activity_ageband.png", dpi=300)
plt.show()

# (d) Customer Share by Segment
plt.figure(figsize=(4, 4))
df["segment"].value_counts().plot.pie(
    autopct="%1.0f%%",
    colors=["#66c2a5", "#fc8d62", "#8da0cb"],
    ylabel=""
)
plt.title("Customer Share by Segment")
plt.tight_layout()
plt.savefig("segment_share_pie.png", dpi=300)
plt.show()

# (e) Recency Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df["recency_days"], bins=20, color="skyblue", kde=True)
plt.axvline(median_recency, color="red", linestyle="--",
            label=f"Median = {median_recency:.0f} days")
plt.xlabel("Days since last transaction")
plt.ylabel("Number of customers")
plt.title("Customer Recency Distribution")
ymax = plt.gca().get_ylim()[1]
plt.yticks(np.arange(0, int(ymax) + 1, 2))
plt.legend()
plt.tight_layout()
plt.savefig("recency_distribution.png", dpi=300)
plt.show()

# (f) Engagement decay curve (90 / 180 / 360 days)
plt.figure(figsize=(5, 3))
x_labels = ["≤90d", "≤180d", "≤360d"]
y_values = [activity_90, active_180, active_360]
sns.lineplot(x=x_labels, y=y_values, marker="o", color="steelblue")
plt.ylabel("Share of Active Customers")
plt.title("Engagement Decay over Time")
plt.tight_layout()
plt.savefig("engagement_decay.png", dpi=300)
plt.show()

# Inspect Basic segment flags row-by-row
basic = (
    df.query("segment=='Basic'")
      [["customer_id","account_balance","balance_p80",
        "product_count","prod_median","cs_high_value","cs_low_products"]]
      .assign(eligible=lambda x: x.cs_high_value & x.cs_low_products)
      .sort_values("account_balance", ascending=False)
)
print(basic.to_string(index=False))

print("Counts -> expected:", basic.shape[0],
      "| eligible:", int(basic["eligible"].sum()))