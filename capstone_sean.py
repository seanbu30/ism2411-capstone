"""
ISM2411 Capstone - Marketing Campaign Results Analysis
Author: Sean Buchanan
Date:   December 5 2026

Business Questions:
  1. Which channels return more than they cost (revenue / spend)?
  2. Which campaign type turns clicks into purchases best (conversions / clicks)?
  3. How much do November and December change spending and results compared
     with the rest of the year?

AI Disclosure: I used Claude to help me plan for this project.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -- 1. LOAD ------------------------------------------------------------
DATA_FILE = "data/capstone_marketing.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# -- 2. CLEAN -----------------------------------------------------------
# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse dates. format="mixed" lets pandas read dates typed different ways
# (for example 03/01/2025 or September 1 2025). Pointless info like TBD, pending, and
# 00/00/0000 becomes NaT.
df["date"] = pd.to_datetime(df["date"], format="mixed", errors="coerce")
print("Dates that could not be read:", df["date"].isna().sum())

# Drop rows with no usable date
# Reason: the seasonal question needs a month, and a result with no date
# cannot be placed in time.
df = df.dropna(subset=["date"])

# Fix spend and revenue: strip "$" and ",", then convert to float
# Negative revenue ("-$45.00") is kept on purpose. It means refunds beat new
# sales that day, which is real money going back out.
for col in ["spend", "revenue"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Fix channel typos: case and spaces first, then the misspellings that
# value_counts() shows
df["channel"] = df["channel"].str.strip().str.title()
print(df["channel"].value_counts())
df["channel"] = df["channel"].replace(
    {"Paid Serch": "Paid Search", "Socail Media": "Social Media"}
)

# Remove impossible values
# Reason: 9999 conversions is a placeholder someone typed, not a real result
df = df[df["conversions"] != 9999]

# Fill missing region with "Unknown"
# Reason: the spend and revenue on those rows are still real, so dropping
# them would understate channel totals. They just cannot be assigned to a
# region.
df["region"] = df["region"].fillna("Unknown")

# Fill missing conversions with the median
# Reason: only about 2% are missing, so the effect on totals is small
df["conversions"] = df["conversions"].fillna(df["conversions"].median())

# Remove duplicates
# Reason: an identical row is the same result entered twice
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# -- 3. DERIVED COLUMNS -------------------------------------------------
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter

# -- 4. DESCRIPTIVE SUMMARY ---------------------------------------------
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by channel:")
print(df.groupby("channel")["revenue"].sum().sort_values(ascending=False))

# -- 5. BUSINESS QUESTION 1 ---------------------------------------------
# Question: Which channels return more than they cost (revenue / spend)?
channel_stats = df.groupby("channel").agg(
    total_spend=("spend", "sum"),
    total_revenue=("revenue", "sum")
).reset_index()
channel_stats["return_per_dollar"] = (
    channel_stats["total_revenue"] / channel_stats["total_spend"]
)
channel_stats = channel_stats.sort_values("return_per_dollar", ascending=False)
print("\nReturn per ad dollar by channel:")
print(channel_stats)

plt.figure(figsize=(9, 5))
sns.barplot(data=channel_stats, x="channel", y="return_per_dollar",
            hue="channel", legend=False)
plt.axhline(1, color="red", linestyle="--", label="Break-even ($1 back per $1 spent)")
plt.title("Revenue Returned per Ad Dollar by Channel")
plt.xlabel("Channel")
plt.ylabel("Revenue per $1 of Ad Spend ($)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q1_return_by_channel.png", dpi=150, bbox_inches="tight")
plt.close()

best = channel_stats.iloc[0]
worst = channel_stats.iloc[-1]
print(f"Best: {best['channel']} returned ${best['return_per_dollar']:.2f} per $1")
print(f"Worst: {worst['channel']} returned ${worst['return_per_dollar']:.2f} per $1")

# Finding: Email returned $10.05 in revenue per $1 of ad spend and Paid Search
# returned $4.13, while Television returned only $0.54 per $1. Display ($0.97)
# and Influencer ($0.60) also fell below break-even. Television took about 54%
# of all ad spend ($12.58M of $23.31M) and brought back $6.78M, a loss of
# about $5.80M.

# -- 6. BUSINESS QUESTION 2 ---------------------------------------------
# Question: Which campaign type turns clicks into purchases best
# (conversions / clicks)?
campaign_stats = df.groupby("campaign_type").agg(
    total_clicks=("clicks", "sum"),
    total_conversions=("conversions", "sum")
).reset_index()
campaign_stats["conversion_rate"] = (
    campaign_stats["total_conversions"] / campaign_stats["total_clicks"] * 100
)
campaign_stats = campaign_stats.sort_values("conversion_rate", ascending=False)
print("\nConversion rate by campaign type:")
print(campaign_stats)

plt.figure(figsize=(8, 5))
sns.barplot(data=campaign_stats, x="campaign_type", y="conversion_rate",
            hue="campaign_type", legend=False)
plt.title("Click-to-Purchase Conversion Rate by Campaign Type")
plt.xlabel("Campaign Type")
plt.ylabel("Conversions per 100 Clicks (%)")
plt.tight_layout()
plt.savefig("charts/q2_conversion_by_campaign.png", dpi=150, bbox_inches="tight")
plt.close()

top = campaign_stats.iloc[0]
bottom = campaign_stats.iloc[-1]
avg_rate = df["conversions"].sum() / df["clicks"].sum() * 100
print(f"Top: {top['campaign_type']} at {top['conversion_rate']:.2f}%")
print(f"Bottom: {bottom['campaign_type']} at {bottom['conversion_rate']:.2f}%")
print(f"Overall rate: {avg_rate:.2f}%")
print(f"Top vs overall: {(top['conversion_rate'] - avg_rate) / avg_rate * 100:.1f}% above")

# Finding: Retargeting converted 5.84% of clicks into purchases, which is 65.6%
# above the overall rate of 3.52% and about 3.8 times the rate of Awareness
# campaigns (1.52%), the lowest. Promotion (4.18%) was second and Product
# Launch (3.01%) was third.

# -- 7. BUSINESS QUESTION 3 ---------------------------------------------
# Question: How much do November and December change spending and results
# compared with the rest of the year?
monthly = df.groupby("month").agg(
    total_spend=("spend", "sum"),
    total_revenue=("revenue", "sum")
).reset_index()
monthly["return_per_dollar"] = monthly["total_revenue"] / monthly["total_spend"]
print("\nMonthly spend and revenue:")
print(monthly)

plt.figure(figsize=(10, 5))
plt.plot(monthly["month"], monthly["total_spend"], marker="o", label="Ad spend")
plt.plot(monthly["month"], monthly["total_revenue"], marker="o", label="Revenue")
plt.axvspan(10.5, 12.5, color="gray", alpha=0.15, label="Nov and Dec")
plt.title("Monthly Ad Spend and Revenue")
plt.xlabel("Month (1 = January)")
plt.ylabel("Dollars ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_monthly_spend_revenue.png", dpi=150, bbox_inches="tight")
plt.close()

holiday = monthly[monthly["month"].isin([11, 12])]
rest = monthly[~monthly["month"].isin([11, 12])]
spend_change = (holiday["total_spend"].mean() - rest["total_spend"].mean()) / rest["total_spend"].mean() * 100
rev_change = (holiday["total_revenue"].mean() - rest["total_revenue"].mean()) / rest["total_revenue"].mean() * 100
print(f"Nov/Dec avg spend: ${holiday['total_spend'].mean():,.0f} vs ${rest['total_spend'].mean():,.0f} (Jan-Oct), {spend_change:.1f}% change")
print(f"Nov/Dec avg revenue: ${holiday['total_revenue'].mean():,.0f} vs ${rest['total_revenue'].mean():,.0f} (Jan-Oct), {rev_change:.1f}% change")
print(f"Return per $1: Nov/Dec {holiday['total_revenue'].sum() / holiday['total_spend'].sum():.2f} vs Jan-Oct {rest['total_revenue'].sum() / rest['total_spend'].sum():.2f}")

# Finding: November and December averaged $3.49M in monthly ad spend, 113.5%
# above the $1.63M average for January through October. Revenue rose even more,
# to $5.07M a month versus $2.31M, a 119.7% increase. Each ad dollar returned
# $1.45 in Nov and Dec compared with $1.41 the rest of the year, so the extra
# spending paid off, but only slightly better per dollar.

# -- 8. SAVE CLEAN DATA -------------------------------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")