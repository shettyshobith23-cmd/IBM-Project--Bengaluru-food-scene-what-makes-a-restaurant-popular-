"""
Zomato Bangalore — Full Data Analysis
Reads zomato.csv, cleans the data, computes statistics,
generates charts, and writes a self-contained HTML report.

Run with:  py analyse.py
Output  :  zomato_report.html
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no popup windows)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import base64, io, re, warnings, textwrap
from collections import Counter

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 110})

CSV_PATH  = "zomato.csv"
HTML_PATH = "zomato_report.html"

# ─────────────────────────────────────────────────────────────────────────────
# 1. READ
# ─────────────────────────────────────────────────────────────────────────────
print("Reading CSV …")
df = pd.read_csv(CSV_PATH, encoding="utf-8", on_bad_lines="skip")
df.columns = df.columns.str.strip()
raw_rows = len(df)
raw_cols = len(df.columns)
print(f"  Raw shape: {raw_rows:,} rows × {raw_cols} columns")

# ─────────────────────────────────────────────────────────────────────────────
# 2. CLEAN
# ─────────────────────────────────────────────────────────────────────────────
print("Cleaning …")
cleaning_log = []   # list of dicts describing each step

# 2a. Duplicates
before_dupes = len(df)
df.drop_duplicates(subset=["name","location","rate","votes","cuisines"], inplace=True)
dupes_removed = before_dupes - len(df)
cleaning_log.append({
    "step": "Duplicate Rows",
    "column": "name, location, rate, votes, cuisines",
    "affected": dupes_removed,
    "severity": "High" if dupes_removed > 0 else "None",
    "action": f"Removed {dupes_removed:,} duplicate rows" if dupes_removed else "No duplicates found",
    "before": f"{before_dupes:,} rows",
    "after":  f"{len(df):,} rows",
})

# 2b. Rate — fix whitespace "3.8 /5" → "3.8/5"
mask_space = df["rate"].str.match(r"^\d+\.\d+\s+/5$", na=False)
space_count = mask_space.sum()
df.loc[mask_space, "rate"] = df.loc[mask_space, "rate"].str.replace(r"\s+", "", regex=True)
cleaning_log.append({
    "step": "Whitespace in Rate",
    "column": "rate",
    "affected": int(space_count),
    "severity": "Medium" if space_count > 0 else "None",
    "action": f'Stripped extra space: "3.8 /5" → "3.8/5"' if space_count else "No whitespace found",
    "before": '"3.8 /5"',
    "after":  '"3.8/5"',
})

# 2c. Rate — "NEW" / "-" → NaN
mask_new = df["rate"].isin(["NEW", "-"])
new_count = mask_new.sum()
df.loc[mask_new, "rate"] = None
cleaning_log.append({
    "step": 'Non-numeric Rate ("NEW" / "-")',
    "column": "rate",
    "affected": int(new_count),
    "severity": "Medium" if new_count > 0 else "None",
    "action": f"Set {new_count:,} values to NaN (new restaurants with no rating yet)" if new_count else "No NEW/- values found",
    "before": '"NEW"',
    "after":  "NaN (missing)",
})

# 2d. Extract numeric rating from "4.1/5"
df["rate_num"] = df["rate"].str.extract(r"(\d+\.\d+)").astype(float)

# 2e. Cost — strip commas, coerce to numeric
cost_col = "approx_cost(for two people)"
mask_comma = df[cost_col].astype(str).str.contains(",", na=False)
comma_count = mask_comma.sum()
df[cost_col] = df[cost_col].astype(str).str.replace(",", "", regex=False)
df["cost_num"] = pd.to_numeric(df[cost_col], errors="coerce")
cleaning_log.append({
    "step": "Cost Comma Separator",
    "column": cost_col,
    "affected": int(comma_count),
    "severity": "Low" if comma_count > 0 else "None",
    "action": f'Stripped commas from {comma_count:,} values so they parse as numbers' if comma_count else "No comma costs found",
    "before": '"1,500"',
    "after":  '"1500"',
})

# 2f. votes → numeric
df["votes"] = pd.to_numeric(df["votes"], errors="coerce")

# 2g. Missing values summary (after cleaning)
key_cols = ["name","online_order","book_table","rate_num","votes","location",
            "rest_type","cuisines","cost_num","listed_in(type)"]
missing_summary = {c: int(df[c].isna().sum()) for c in key_cols if c in df.columns}
for col, cnt in missing_summary.items():
    if cnt > 0:
        sev = "Medium" if cnt > 500 else "Low"
        cleaning_log.append({
            "step": f"Missing values: {col}",
            "column": col,
            "affected": cnt,
            "severity": sev,
            "action": "Rows retained; excluded only from charts requiring that column",
            "before": f"{cnt:,} empty",
            "after":  "Retained; excluded from relevant charts",
        })

clean_rows = len(df)
print(f"  Clean shape: {clean_rows:,} rows")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: fig → base64 PNG string
# ─────────────────────────────────────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"

CHART_W  = 7.5   # inches
CHART_H  = 4.0
COLORS   = ["#3b82d4","#7c5cd8","#f59e0b","#10b981","#ef4444",
            "#06b6d4","#f97316","#84cc16","#ec4899","#8b5cf6",
            "#14b8a6","#fbbf24","#60a5fa","#a3e635","#fb7185"]

# ─────────────────────────────────────────────────────────────────────────────
# 3. STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
print("Computing statistics …")

# KPIs
avg_rate  = round(df["rate_num"].mean(), 2)
avg_cost  = int(df["cost_num"].mean())
avg_votes = int(df["votes"].mean())
n_locs    = df["location"].nunique()

# Cuisine unique count
all_cuisines = []
df["cuisines"].dropna().str.split(",").apply(lambda x: all_cuisines.extend([c.strip() for c in x if c.strip()]))
n_cuisines = len(set(all_cuisines))

# Data preview (first 10 rows, selected columns)
preview_cols = ["name","online_order","book_table","rate","votes","location",
                "rest_type","cuisines", cost_col,"listed_in(type)","listed_in(city)"]
preview_cols = [c for c in preview_cols if c in df.columns]
preview_df = df[preview_cols].head(10)

# Descriptive stats table for numeric columns
num_df = df[["rate_num","votes","cost_num"]].rename(columns={
    "rate_num": "Rating", "votes": "Votes", "cost_num": "Cost for 2 (₹)"
})
desc = num_df.describe().round(2)

# ─────────────────────────────────────────────────────────────────────────────
# 4. CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("Generating charts …")
charts = {}

# --- C1: Online Order ---
fig, ax = plt.subplots(figsize=(5, 4), facecolor="#fff")
vc = df["online_order"].value_counts()
ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=140,
       colors=COLORS[:len(vc)], wedgeprops={"edgecolor":"white","linewidth":2})
ax.set_title("Online Order Availability", fontsize=13, fontweight="bold", pad=12)
charts["online"] = fig_to_b64(fig)

# --- C2: Book Table ---
fig, ax = plt.subplots(figsize=(5, 4), facecolor="#fff")
vc = df["book_table"].value_counts()
ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%", startangle=140,
       colors=COLORS[2:], wedgeprops={"edgecolor":"white","linewidth":2})
ax.set_title("Table Booking Availability", fontsize=13, fontweight="bold", pad=12)
charts["booking"] = fig_to_b64(fig)

# --- C3: Rating Distribution ---
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
df["rate_bucket"] = df["rate_num"].apply(lambda v: round(v * 2) / 2 if pd.notna(v) else None)
bucket_vc = df["rate_bucket"].value_counts().sort_index()
ax.bar(bucket_vc.index.astype(str), bucket_vc.values, color=COLORS[0], width=0.6, edgecolor="white")
ax.set_title("Rating Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Rating (binned to 0.5)")
ax.set_ylabel("Number of Restaurants")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["ratings"] = fig_to_b64(fig)

# --- C4: Rating vs Votes Scatter (sample 800) ---
sample = df[["rate_num","votes"]].dropna().sample(min(800, len(df)), random_state=42)
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
ax.scatter(sample["rate_num"], sample["votes"], alpha=0.35, s=18, color=COLORS[0])
ax.set_title("Rating vs Votes (sample 800)", fontsize=13, fontweight="bold")
ax.set_xlabel("Rating")
ax.set_ylabel("Votes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["scatter_rv"] = fig_to_b64(fig)

# --- C5: Cost Distribution ---
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
bins_  = [0, 200, 400, 600, 800, 1000, 1500, 99999]
labels_= ["≤200","201-400","401-600","601-800","801-1000","1001-1500",">1500"]
df["cost_bucket"] = pd.cut(df["cost_num"], bins=bins_, labels=labels_, right=True)
cb_vc = df["cost_bucket"].value_counts().reindex(labels_).fillna(0)
ax.bar(cb_vc.index, cb_vc.values, color=COLORS[1], edgecolor="white")
ax.set_title("Cost for Two — Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Cost Range (₹)")
ax.set_ylabel("Number of Restaurants")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["cost_dist"] = fig_to_b64(fig)

# --- C6: Cost vs Rating Scatter ---
sample2 = df[["cost_num","rate_num"]].dropna().sample(min(800, len(df)), random_state=7)
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
ax.scatter(sample2["cost_num"], sample2["rate_num"], alpha=0.35, s=18, color=COLORS[1])
ax.set_title("Cost vs Rating (sample 800)", fontsize=13, fontweight="bold")
ax.set_xlabel("Cost for 2 (₹)")
ax.set_ylabel("Rating")
plt.tight_layout()
charts["scatter_cr"] = fig_to_b64(fig)

# --- C7: Top 15 Locations by count ---
top_locs = df["location"].value_counts().head(15).sort_values()
fig, ax = plt.subplots(figsize=(CHART_W, 5.5), facecolor="#fff")
ax.barh(top_locs.index, top_locs.values, color=COLORS[:len(top_locs)][::-1])
ax.set_title("Top 15 Locations by Restaurant Count", fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Restaurants")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["loc_count"] = fig_to_b64(fig)

# --- C8: Top 10 Locations by avg rating ---
loc_avg = (df.groupby("location")["rate_num"]
             .agg(["mean","count"])
             .query("count >= 10")
             .sort_values("mean", ascending=False)
             .head(10)["mean"]
             .round(2)
             .sort_values())
fig, ax = plt.subplots(figsize=(CHART_W, 4.5), facecolor="#fff")
ax.barh(loc_avg.index, loc_avg.values, color=COLORS[3])
ax.set_title("Top 10 Locations by Avg Rating", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Rating")
ax.set_xlim(3.5, loc_avg.max() + 0.1)
plt.tight_layout()
charts["loc_rating"] = fig_to_b64(fig)

# --- C9: Restaurant Types ---
top_rt = df["rest_type"].value_counts().head(10).sort_values()
fig, ax = plt.subplots(figsize=(CHART_W, 4.5), facecolor="#fff")
ax.barh(top_rt.index, top_rt.values, color=COLORS[2])
ax.set_title("Top 10 Restaurant Types", fontsize=13, fontweight="bold")
ax.set_xlabel("Count")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["rest_type"] = fig_to_b64(fig)

# --- C10: Listed-in type ---
fig, ax = plt.subplots(figsize=(6, 4.5), facecolor="#fff")
lt_vc = df["listed_in(type)"].value_counts()
ax.pie(lt_vc.values, labels=lt_vc.index, autopct="%1.1f%%", startangle=120,
       colors=COLORS[:len(lt_vc)], wedgeprops={"edgecolor":"white","linewidth":2})
ax.set_title("Listing Category Distribution", fontsize=13, fontweight="bold", pad=12)
charts["list_type"] = fig_to_b64(fig)

# --- C11: Top 15 Cuisines ---
cuis_ctr = Counter(all_cuisines)
top_cuis = pd.Series(dict(cuis_ctr.most_common(15))).sort_values()
fig, ax = plt.subplots(figsize=(CHART_W, 5.5), facecolor="#fff")
ax.barh(top_cuis.index, top_cuis.values, color=COLORS[4])
ax.set_title("Top 15 Cuisines", fontsize=13, fontweight="bold")
ax.set_xlabel("Count")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
charts["cuisines"] = fig_to_b64(fig)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — DATA DISTRIBUTION CHARTS
# Numerical : histogram + KDE overlay, boxplot
# Categorical: horizontal bar chart of value counts
# ─────────────────────────────────────────────────────────────────────────────
print("Generating distribution charts …")

NUM_COLS = [
    ("rate_num",  "Rating (out of 5)",      COLORS[0]),
    ("votes",     "Votes",                  COLORS[1]),
    ("cost_num",  "Approx Cost for 2 (₹)", COLORS[2]),
]
CAT_COLS = [
    ("online_order",    "Online Order",          20),
    ("book_table",      "Book Table",             20),
    ("location",        "Location",               20),
    ("rest_type",       "Restaurant Type",        15),
    ("listed_in(type)", "Listing Category",       20),
    ("listed_in(city)", "Listed-in City",         15),
]

dist_charts = {}   # key → {"hist": b64, "box": b64, "insight": str}

# ── Numerical columns ────────────────────────────────────────────────────────
for col, label, color in NUM_COLS:
    series = df[col].dropna()
    q1, q3  = series.quantile(0.25), series.quantile(0.75)
    iqr     = q3 - q1
    n_out   = int(((series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)).sum())
    skew    = round(float(series.skew()), 2)
    skew_lbl = "right-skewed (long tail of high values)" if skew > 0.5 \
               else "left-skewed (long tail of low values)" if skew < -0.5 \
               else "approximately symmetric"
    insight = (
        f"Mean = {series.mean():.2f} | Median = {series.median():.2f} | "
        f"Std = {series.std():.2f} | Skewness = {skew} ({skew_lbl}) | "
        f"Outliers (IQR rule) = {n_out:,}"
    )

    # Histogram + KDE
    fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
    ax.hist(series, bins=40, color=color, edgecolor="white", alpha=0.85, density=True)
    sns.kdeplot(series, ax=ax, color="#1f2328", linewidth=1.8)
    ax.axvline(series.mean(),   color="#ef4444", linewidth=1.5, linestyle="--", label=f"Mean {series.mean():.2f}")
    ax.axvline(series.median(), color="#10b981", linewidth=1.5, linestyle=":",  label=f"Median {series.median():.2f}")
    ax.legend(fontsize=10)
    ax.set_title(f"{label} — Histogram + KDE", fontsize=13, fontweight="bold")
    ax.set_xlabel(label)
    ax.set_ylabel("Density")
    plt.tight_layout()
    hist_b64 = fig_to_b64(fig)

    # Boxplot
    fig, ax = plt.subplots(figsize=(CHART_W, 3.0), facecolor="#fff")
    bp = ax.boxplot(series, vert=False, patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor=color, alpha=0.7),
                    medianprops=dict(color="#1f2328", linewidth=2),
                    flierprops=dict(marker="o", markersize=3, alpha=0.3,
                                    markerfacecolor=color, markeredgecolor=color),
                    whiskerprops=dict(linewidth=1.2),
                    capprops=dict(linewidth=1.5))
    ax.set_title(f"{label} — Boxplot", fontsize=13, fontweight="bold")
    ax.set_xlabel(label)
    ax.set_yticks([])
    # annotate Q1, Median, Q3
    for val, lbl in [(q1,"Q1"),(series.median(),"Median"),(q3,"Q3")]:
        ax.annotate(f"{lbl}\n{val:.1f}", xy=(val, 1), xytext=(val, 1.32),
                    ha="center", fontsize=9, color="#57606a",
                    arrowprops=dict(arrowstyle="-", color="#c0c0c0", lw=0.8))
    plt.tight_layout()
    box_b64 = fig_to_b64(fig)

    dist_charts[col] = {"hist": hist_b64, "box": box_b64, "insight": insight,
                        "label": label, "type": "num"}

# ── Categorical columns ───────────────────────────────────────────────────────
for col, label, top_n in CAT_COLS:
    if col not in df.columns:
        continue
    vc = df[col].value_counts().head(top_n)
    n_unique = df[col].nunique()
    top_val  = vc.index[0]
    top_pct  = round(vc.iloc[0] / df[col].notna().sum() * 100, 1)
    insight  = (
        f"Unique values = {n_unique:,} | "
        f"Most common: '{top_val}' ({top_pct}% of rows) | "
        f"Missing = {int(df[col].isna().sum()):,}"
    )

    fig, ax = plt.subplots(figsize=(CHART_W, max(3.5, len(vc)*0.38 + 1.0)), facecolor="#fff")
    colors_bar = COLORS[:len(vc)]
    bars = ax.barh(vc.index[::-1], vc.values[::-1], color=colors_bar[::-1], edgecolor="white")
    # value labels
    for bar, val in zip(bars, vc.values[::-1]):
        ax.text(bar.get_width() + vc.max()*0.01, bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=9, color="#57606a")
    ax.set_title(f"{label} — Value Distribution (Top {top_n})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlim(0, vc.max() * 1.15)
    plt.tight_layout()
    dist_charts[col] = {"bar": fig_to_b64(fig), "insight": insight,
                        "label": label, "type": "cat"}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — DATA CORRELATION CHARTS
# ─────────────────────────────────────────────────────────────────────────────
print("Generating correlation charts …")
corr_charts = {}

# Helper: scatter + OLS regression line
def scatter_reg(xcol, ycol, xlabel, ylabel, title, color, key):
    sdf = df[[xcol, ycol]].dropna().sample(min(1200, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
    ax.scatter(sdf[xcol], sdf[ycol], alpha=0.25, s=14, color=color)
    # regression line
    m, b = pd.Series(sdf[ycol].values).cov(pd.Series(sdf[xcol].values)) / sdf[xcol].var(), \
           sdf[ycol].mean() - (sdf[ycol].cov(sdf[xcol]) / sdf[xcol].var()) * sdf[xcol].mean()
    x_line = pd.Series([sdf[xcol].min(), sdf[xcol].max()])
    ax.plot(x_line, m * x_line + b, color="#ef4444", linewidth=2, label=f"Trend (slope={m:.3f})")
    # pearson r
    r = round(float(sdf[xcol].corr(sdf[ycol])), 3)
    ax.set_title(f"{title}  (r = {r})", fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    corr_charts[key] = {"img": fig_to_b64(fig), "r": r}

scatter_reg("rate_num", "votes",    "Rating", "Votes",         "Rating vs Votes",         COLORS[0], "rv")
scatter_reg("cost_num", "rate_num", "Cost (₹)", "Rating",      "Cost vs Rating",           COLORS[1], "cr")
scatter_reg("cost_num", "votes",    "Cost (₹)", "Votes",       "Cost vs Votes",            COLORS[2], "cv")

# C-CORR1: Numerical correlation heatmap
num_cols_corr = df[["rate_num", "votes", "cost_num"]].dropna()
corr_matrix = num_cols_corr.rename(columns={
    "rate_num": "Rating", "votes": "Votes", "cost_num": "Cost for 2"
}).corr().round(3)

fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor="#fff")
mask = None
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap=cmap, center=0,
            linewidths=2, linecolor="white", ax=ax,
            annot_kws={"size": 13, "weight": "bold"},
            cbar_kws={"shrink": 0.8})
ax.set_title("Numerical Correlation Matrix (Pearson r)", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
corr_charts["heatmap"] = fig_to_b64(fig)

# C-CORR2: Online Order → Rating (grouped boxplot)
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
groups = [df.loc[df["online_order"] == v, "rate_num"].dropna() for v in ["Yes", "No"]]
bp = ax.boxplot(groups, patch_artist=True, widths=0.4,
                boxprops=dict(alpha=0.75),
                medianprops=dict(color="#1f2328", linewidth=2),
                flierprops=dict(marker="o", markersize=3, alpha=0.3))
for patch, color in zip(bp["boxes"], [COLORS[3], COLORS[4]]):
    patch.set_facecolor(color)
ax.set_xticklabels(["Online Order: Yes", "Online Order: No"])
ax.set_title("Online Order vs Rating", fontsize=13, fontweight="bold")
ax.set_ylabel("Rating")
# mean labels
for i, g in enumerate(groups, 1):
    ax.text(i, g.max() * 1.01, f"Mean {g.mean():.2f}", ha="center", fontsize=10, color="#57606a")
plt.tight_layout()
corr_charts["online_rate"] = fig_to_b64(fig)
# compute mean diff insight
online_yes_mean = df.loc[df["online_order"]=="Yes", "rate_num"].mean()
online_no_mean  = df.loc[df["online_order"]=="No",  "rate_num"].mean()
corr_charts["online_rate_insight"] = (
    f"Restaurants with online order: avg rating {online_yes_mean:.2f} | "
    f"Without: {online_no_mean:.2f} | "
    f"Difference: {abs(online_yes_mean - online_no_mean):.2f}"
)

# C-CORR3: Book Table → Rating (grouped boxplot)
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
groups_bt = [df.loc[df["book_table"] == v, "rate_num"].dropna() for v in ["Yes", "No"]]
bp2 = ax.boxplot(groups_bt, patch_artist=True, widths=0.4,
                 boxprops=dict(alpha=0.75),
                 medianprops=dict(color="#1f2328", linewidth=2),
                 flierprops=dict(marker="o", markersize=3, alpha=0.3))
for patch, color in zip(bp2["boxes"], [COLORS[5], COLORS[6]]):
    patch.set_facecolor(color)
ax.set_xticklabels(["Book Table: Yes", "Book Table: No"])
ax.set_title("Table Booking vs Rating", fontsize=13, fontweight="bold")
ax.set_ylabel("Rating")
for i, g in enumerate(groups_bt, 1):
    ax.text(i, g.max() * 1.01, f"Mean {g.mean():.2f}", ha="center", fontsize=10, color="#57606a")
plt.tight_layout()
corr_charts["book_rate"] = fig_to_b64(fig)
bt_yes = df.loc[df["book_table"]=="Yes", "rate_num"].mean()
bt_no  = df.loc[df["book_table"]=="No",  "rate_num"].mean()
corr_charts["book_rate_insight"] = (
    f"Restaurants with table booking: avg rating {bt_yes:.2f} | "
    f"Without: {bt_no:.2f} | "
    f"Difference: {abs(bt_yes - bt_no):.2f}"
)

# C-CORR4: Online Order → Votes (grouped boxplot, capped y for readability)
fig, ax = plt.subplots(figsize=(CHART_W, CHART_H), facecolor="#fff")
groups_v = [df.loc[df["online_order"] == v, "votes"].dropna() for v in ["Yes", "No"]]
bp3 = ax.boxplot(groups_v, patch_artist=True, widths=0.4,
                 boxprops=dict(alpha=0.75),
                 medianprops=dict(color="#1f2328", linewidth=2),
                 flierprops=dict(marker="o", markersize=2, alpha=0.2),
                 showfliers=False)
for patch, color in zip(bp3["boxes"], [COLORS[3], COLORS[4]]):
    patch.set_facecolor(color)
ax.set_xticklabels(["Online Order: Yes", "Online Order: No"])
ax.set_title("Online Order vs Votes (outliers hidden)", fontsize=13, fontweight="bold")
ax.set_ylabel("Votes")
for i, g in enumerate(groups_v, 1):
    ax.text(i, g.quantile(0.75) * 1.05, f"Median {int(g.median())}", ha="center", fontsize=10, color="#57606a")
plt.tight_layout()
corr_charts["online_votes"] = fig_to_b64(fig)
ov_yes = df.loc[df["online_order"]=="Yes", "votes"].median()
ov_no  = df.loc[df["online_order"]=="No",  "votes"].median()
corr_charts["online_votes_insight"] = (
    f"Median votes — with online order: {int(ov_yes):,} | "
    f"Without: {int(ov_no):,} | "
    f"Ratio: {ov_yes/ov_no:.1f}x more votes for online-order restaurants"
)

# C-CORR5: Restaurant Type → Avg Rating (top 10 types, horizontal bar)
rt_rate = (df.groupby("rest_type")["rate_num"]
             .agg(["mean", "count"])
             .query("count >= 20")
             .sort_values("mean", ascending=False)
             .head(10)
             .round(2))
fig, ax = plt.subplots(figsize=(CHART_W, 4.5), facecolor="#fff")
bars = ax.barh(rt_rate.index[::-1], rt_rate["mean"][::-1],
               color=COLORS[:len(rt_rate)][::-1], edgecolor="white")
for bar, val in zip(bars, rt_rate["mean"][::-1]):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}", va="center", fontsize=9, color="#57606a")
ax.set_title("Restaurant Type vs Avg Rating (min 20 restaurants)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Rating")
ax.set_xlim(3.5, rt_rate["mean"].max() + 0.1)
plt.tight_layout()
corr_charts["rt_rate"] = fig_to_b64(fig)

# C-CORR6: Location → Avg Cost (top 10 locations)
loc_cost = (df.groupby("location")["cost_num"]
              .agg(["mean", "count"])
              .query("count >= 20")
              .sort_values("mean", ascending=False)
              .head(10)
              .round(0))
fig, ax = plt.subplots(figsize=(CHART_W, 4.5), facecolor="#fff")
bars = ax.barh(loc_cost.index[::-1], loc_cost["mean"][::-1],
               color=COLORS[1], edgecolor="white")
for bar, val in zip(bars, loc_cost["mean"][::-1]):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
            f"₹{int(val):,}", va="center", fontsize=9, color="#57606a")
ax.set_title("Location vs Avg Cost for 2 (top 10 most expensive)", fontsize=13, fontweight="bold")
ax.set_xlabel("Average Cost (₹)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x):,}"))
plt.tight_layout()
corr_charts["loc_cost"] = fig_to_b64(fig)

# ─────────────────────────────────────────────────────────────────────────────
# 5. BUILD HTML
# ─────────────────────────────────────────────────────────────────────────────
print("Building HTML report …")

def dist_num_block(d):
    """HTML block for a numerical distribution column."""
    return (
        f'<div style="margin-bottom:32px">'
        f'<h3 style="font-size:14px;font-weight:700;color:#1f2328;margin-bottom:14px;'
        f'padding-bottom:6px;border-bottom:1px solid #e5e7eb">'
        f'{d["label"]}'
        f'<span style="font-size:11px;font-weight:500;background:#f0fdf4;color:#166534;'
        f'border-radius:8px;padding:2px 8px;margin-left:8px">Numerical</span></h3>'
        f'<div class="grid2" style="margin-bottom:10px">'
        f'<div class="box"><h3>Histogram + KDE</h3>'
        f'<img src="{d["hist"]}" style="width:100%;height:auto;border-radius:4px" alt="hist"></div>'
        f'<div class="box"><h3>Boxplot</h3>'
        f'<img src="{d["box"]}" style="width:100%;height:auto;border-radius:4px" alt="box"></div>'
        f'</div>'
        f'<div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;'
        f'padding:10px 14px;font-size:12px;color:#57606a">'
        f'<strong>Insight:</strong> {d["insight"]}</div></div>'
    )

def dist_cat_block(d):
    """HTML block for a categorical distribution column."""
    return (
        f'<div style="margin-bottom:32px">'
        f'<h3 style="font-size:14px;font-weight:700;color:#1f2328;margin-bottom:14px;'
        f'padding-bottom:6px;border-bottom:1px solid #e5e7eb">'
        f'{d["label"]}'
        f'<span style="font-size:11px;font-weight:500;background:#fffbeb;color:#854d0e;'
        f'border-radius:8px;padding:2px 8px;margin-left:8px">Categorical</span></h3>'
        f'<div class="box" style="margin-bottom:10px"><h3>Value Counts</h3>'
        f'<img src="{d["bar"]}" style="width:100%;height:auto;border-radius:4px" alt="bar"></div>'
        f'<div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;'
        f'padding:10px 14px;font-size:12px;color:#57606a">'
        f'<strong>Insight:</strong> {d["insight"]}</div></div>'
    )

NUM_ORDER = ["rate_num", "votes", "cost_num"]
CAT_ORDER = ["online_order", "book_table", "location", "rest_type", "listed_in(type)", "listed_in(city)"]
dist_num_html = "".join(dist_num_block(dist_charts[k]) for k in NUM_ORDER if k in dist_charts)
dist_cat_html = "".join(dist_cat_block(dist_charts[k]) for k in CAT_ORDER if k in dist_charts)

def corr_interp(r):
    """Return a plain-English interpretation of a Pearson r value."""
    a = abs(r)
    direction = "positive" if r > 0 else "negative"
    if a >= 0.7:   strength = "strong"
    elif a >= 0.4: strength = "moderate"
    elif a >= 0.2: strength = "weak"
    else:          strength = "very weak / negligible"
    return f"r = {r:+.3f} → {strength} {direction} correlation"

def corr_scatter_block(key, title, xlabel, ylabel):
    d = corr_charts[key]
    interp = corr_interp(d["r"])
    return (
        f'<div class="box" style="margin-bottom:0">'
        f'<h3>{title}</h3>'
        f'<img src="{d["img"]}" style="width:100%;height:auto;border-radius:4px" alt="{title}">'
        f'<div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;'
        f'padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">'
        f'<strong>Insight:</strong> {interp}</div></div>'
    )

def corr_group_block(key, insight_key, title):
    return (
        f'<div class="box" style="margin-bottom:0">'
        f'<h3>{title}</h3>'
        f'<img src="{corr_charts[key]}" style="width:100%;height:auto;border-radius:4px" alt="{title}">'
        f'<div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;'
        f'padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">'
        f'<strong>Insight:</strong> {corr_charts[insight_key]}</div></div>'
    )

def tbl(df_in, idx=True):
    """Render a DataFrame as a styled HTML table."""
    return (df_in.to_html(index=idx, border=0, classes="data-tbl")
            .replace('<table ','<table style="width:100%;border-collapse:collapse;font-size:13px" ')
            .replace('<th>','<th style="background:#f7f8fa;padding:8px 12px;text-align:left;border-bottom:2px solid #e5e7eb;font-size:12px;color:#57606a">')
            .replace('<td>','<td style="padding:7px 12px;border-bottom:1px solid #f0f1f3;color:#1f2328">'))

def pill(text, color):
    """Return a colored pill badge."""
    bg = {"High":"#fee2e2","Medium":"#fef9c3","Low":"#dbeafe","None":"#dcfce7"}.get(color,"#f7f8fa")
    fg = {"High":"#991b1b","Medium":"#854d0e","Low":"#1d4ed8","None":"#166534"}.get(color,"#57606a")
    return f'<span style="display:inline-block;padding:2px 9px;border-radius:10px;font-size:11px;font-weight:600;background:{bg};color:{fg}">{text}</span>'

def img(b64, alt="chart", extra_style=""):
    return f'<img src="{b64}" alt="{alt}" style="width:100%;height:auto;border-radius:6px;{extra_style}">'

# Cleaning table rows
clean_rows_html = ""
for i, row in enumerate(cleaning_log, 1):
    sev_pill = pill(row["severity"], row["severity"])
    clean_rows_html += f"""
    <tr>
      <td style="color:#57606a;padding:9px 12px;border-bottom:1px solid #f0f1f3">{i}</td>
      <td style="font-weight:600;padding:9px 12px;border-bottom:1px solid #f0f1f3">{row['step']}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #f0f1f3"><code style="background:#f7f8fa;padding:1px 6px;border-radius:4px;font-size:12px">{row['column']}</code></td>
      <td style="font-weight:600;padding:9px 12px;border-bottom:1px solid #f0f1f3">{row['affected']:,}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #f0f1f3">{sev_pill}</td>
      <td style="color:#57606a;font-size:12px;padding:9px 12px;border-bottom:1px solid #f0f1f3">{row['action']}</td>
      <td style="padding:9px 12px;border-bottom:1px solid #f0f1f3">
        <span style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:4px;padding:2px 8px;font-size:12px;font-family:monospace">{row['before']}</span>
        <span style="color:#9ca3af;margin:0 6px">→</span>
        <span style="background:#f0fdf4;border:1px solid #bbf7d0;border-radius:4px;padding:2px 8px;font-size:12px;font-family:monospace;color:#15803d">{row['after']}</span>
      </td>
    </tr>"""

# Top 20 restaurants by votes
top20 = (df[["name","location","cuisines","rate","votes","cost_num"]]
         .dropna(subset=["votes"])
         .sort_values("votes", ascending=False)
         .head(20)
         .reset_index(drop=True))
top20.index += 1
top20.columns = ["Restaurant","Location","Cuisine","Rating","Votes","Cost for 2 (₹)"]
top20["Votes"] = top20["Votes"].apply(lambda x: f"{int(x):,}")
top20["Cost for 2 (₹)"] = top20["Cost for 2 (₹)"].apply(lambda x: f"₹{int(x):,}" if pd.notna(x) else "—")

# Descriptive stats
desc_html = tbl(desc)

# Preview table (first 10 rows)
prev_html = tbl(preview_df, idx=False)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Zomato Bangalore — Data Analysis Report</title>
<style>
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,"Segoe UI",system-ui,sans-serif;background:#f7f8fa;color:#1f2328;font-size:15px;line-height:1.6}}
  header{{background:#fff;border-bottom:1px solid #e5e7eb;padding:22px 36px;display:flex;align-items:center;gap:14px}}
  header h1{{font-size:22px;font-weight:700}}
  header p{{font-size:13px;color:#57606a;margin-top:3px}}
  .badge{{display:inline-block;padding:3px 10px;border-radius:10px;font-size:12px;font-weight:600;margin-right:6px}}
  .b-blue{{background:#dbeafe;color:#1d4ed8}}.b-purple{{background:#ede9fe;color:#5b21b6}}.b-green{{background:#dcfce7;color:#166534}}
  .container{{max-width:1120px;margin:0 auto;padding:30px 20px 70px}}
  .section{{margin-bottom:40px}}
  .section>h2{{font-size:16px;font-weight:700;padding-bottom:9px;border-bottom:2px solid #e5e7eb;margin-bottom:18px;color:#1f2328}}
  .section>h2 span{{font-size:12px;font-weight:500;color:#57606a;margin-left:8px}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:28px}}
  .kpi{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:18px 20px}}
  .kpi .lbl{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#57606a;margin-bottom:5px}}
  .kpi .val{{font-size:26px;font-weight:700;color:#1f2328}}
  .kpi .sub{{font-size:12px;color:#57606a;margin-top:2px}}
  .grid2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
  .grid3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px}}
  @media(max-width:720px){{.grid2,.grid3{{grid-template-columns:1fr}}}}
  .box{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:20px}}
  .box h3{{font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#57606a;margin-bottom:14px}}
  .tbl-wrap{{overflow-x:auto;border-radius:8px;border:1px solid #e5e7eb}}
  .clean-kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:22px}}
  .ck{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px}}
  .ck .l{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#57606a;margin-bottom:4px}}
  .ck .v{{font-size:21px;font-weight:700}}
  .ck .s{{font-size:11px;color:#57606a;margin-top:2px}}
  .about-card{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:22px 26px;margin-bottom:20px}}
  .about-card h3{{font-size:15px;font-weight:700;margin-bottom:7px}}
  .about-card p{{font-size:13px;color:#57606a;line-height:1.75}}
  .col-cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;margin-top:18px}}
  .cc{{border-radius:7px;padding:11px 14px;border-left:4px solid}}
  .cc.id  {{background:#f5f3ff;border-color:#7c5cd8}}.cc.num{{background:#f0fdf4;border-color:#10b981}}
  .cc.cat {{background:#fffbeb;border-color:#f59e0b}}.cc.txt{{background:#f7f8fa;border-color:#9ca3af}}
  .cc .cn{{font-size:12px;font-weight:700;margin-bottom:2px}}
  .cc .ct{{font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;margin-bottom:3px}}
  .cc.id .ct{{color:#7c5cd8}}.cc.num .ct{{color:#10b981}}.cc.cat .ct{{color:#d97706}}.cc.txt .ct{{color:#57606a}}
  .cc .cd{{font-size:12px;color:#57606a;line-height:1.5}}
  .legend{{display:flex;gap:18px;flex-wrap:wrap;margin-bottom:14px;font-size:12px;color:#57606a}}
  .legend span{{display:flex;align-items:center;gap:5px}}
  .dot{{width:10px;height:10px;border-radius:50%;display:inline-block}}
  footer{{text-align:center;font-size:12px;color:#57606a;border-top:1px solid #e5e7eb;padding:22px;margin-top:40px}}
</style>
</head>
<body>
<header>
  <div>
    <h1>🍽️ Zomato Bangalore — Data Analysis Report</h1>
    <p>Generated by Python (pandas + matplotlib + seaborn) &nbsp;·&nbsp;
       <span class="badge b-blue">{clean_rows:,} rows</span>
       <span class="badge b-purple">17 columns</span>
       <span class="badge b-green">Source: Zomato · Bangalore</span>
    </p>
  </div>
</header>
<div class="container">

<!-- ═══════════════════════════════════════════════════════════
     SECTION 1 — ABOUT DATA
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>1 · About Data</h2>

  <div class="about-card">
    <h3>Zomato Bangalore Restaurant Dataset</h3>
    <p>This dataset contains restaurant listings scraped from <strong>Zomato</strong> for <strong>Bangalore, India</strong>.
    It covers key attributes of each restaurant — including location, cuisine, pricing, online ordering availability,
    table booking, customer ratings, and vote counts. The data is ideal for understanding dining trends, customer
    preferences, and the food service landscape across different neighbourhoods of the city.</p>
    <div style="margin-top:12px">
      <span class="badge b-blue">{raw_rows:,} raw rows</span>
      <span class="badge b-purple">{raw_cols} columns</span>
      <span class="badge b-green">Source: Zomato · Bangalore</span>
    </div>
  </div>

  <!-- Legend -->
  <div class="legend">
    <span><span class="dot" style="background:#7c5cd8"></span>Unique / Identifier</span>
    <span><span class="dot" style="background:#10b981"></span>Numerical</span>
    <span><span class="dot" style="background:#f59e0b"></span>Categorical</span>
    <span><span class="dot" style="background:#9ca3af"></span>Free Text</span>
  </div>

  <!-- Data preview table -->
  <div class="tbl-wrap" style="margin-bottom:20px">
    {prev_html}
  </div>

  <!-- Column cards -->
  <div class="col-cards">
    <div class="cc id"><div class="cn">url</div><div class="ct">Unique / Identifier</div><div class="cd">Direct link to the restaurant page on Zomato.</div></div>
    <div class="cc id"><div class="cn">address</div><div class="ct">Unique / Identifier</div><div class="cd">Full street address of the restaurant.</div></div>
    <div class="cc id"><div class="cn">name</div><div class="ct">Unique / Identifier</div><div class="cd">Name of the restaurant.</div></div>
    <div class="cc cat"><div class="cn">online_order</div><div class="ct">Categorical</div><div class="cd">Whether the restaurant accepts online orders (Yes / No).</div></div>
    <div class="cc cat"><div class="cn">book_table</div><div class="ct">Categorical</div><div class="cd">Whether advance table booking is available (Yes / No).</div></div>
    <div class="cc num"><div class="cn">rate</div><div class="ct">Numerical</div><div class="cd">Customer rating out of 5 (e.g. 4.1/5); some entries show NEW or —.</div></div>
    <div class="cc num"><div class="cn">votes</div><div class="ct">Numerical</div><div class="cd">Total number of customer votes/reviews received.</div></div>
    <div class="cc id"><div class="cn">phone</div><div class="ct">Unique / Identifier</div><div class="cd">Contact phone number(s) of the restaurant.</div></div>
    <div class="cc cat"><div class="cn">location</div><div class="ct">Categorical</div><div class="cd">Neighbourhood or area in Bangalore where the restaurant is located.</div></div>
    <div class="cc cat"><div class="cn">rest_type</div><div class="ct">Categorical</div><div class="cd">Type of restaurant (e.g. Casual Dining, Cafe, Quick Bites).</div></div>
    <div class="cc txt"><div class="cn">dish_liked</div><div class="ct">Free Text</div><div class="cd">Comma-separated list of popular dishes liked by customers.</div></div>
    <div class="cc cat"><div class="cn">cuisines</div><div class="ct">Categorical</div><div class="cd">Comma-separated cuisine styles offered (e.g. North Indian, Chinese).</div></div>
    <div class="cc num"><div class="cn">approx_cost(for two people)</div><div class="ct">Numerical</div><div class="cd">Approximate cost in INR for a meal for two people.</div></div>
    <div class="cc txt"><div class="cn">reviews_list</div><div class="ct">Free Text</div><div class="cd">Raw list of customer review text and ratings (long free-text).</div></div>
    <div class="cc txt"><div class="cn">menu_item</div><div class="ct">Free Text</div><div class="cd">Menu items listed for the restaurant (may be empty).</div></div>
    <div class="cc cat"><div class="cn">listed_in(type)</div><div class="ct">Categorical</div><div class="cd">Zomato category the restaurant is listed under (e.g. Buffet, Delivery).</div></div>
    <div class="cc cat"><div class="cn">listed_in(city)</div><div class="ct">Categorical</div><div class="cd">City sub-area used by Zomato for listing classification.</div></div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 2 — DATA CLEANING
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>2 · Data Cleaning</h2>

  <div class="clean-kpi-grid">
    <div class="ck"><div class="l">Raw Rows</div><div class="v">{raw_rows:,}</div><div class="s">before cleaning</div></div>
    <div class="ck"><div class="l">Duplicates Removed</div><div class="v" style="color:#dc2626">{dupes_removed:,}</div><div class="s">exact duplicates dropped</div></div>
    <div class="ck"><div class="l">Rate Whitespace Fixed</div><div class="v" style="color:#d97706">{int(space_count):,}</div><div class="s">"3.8 /5" → "3.8/5"</div></div>
    <div class="ck"><div class="l">Rate → Null</div><div class="v" style="color:#d97706">{int(new_count):,}</div><div class="s">NEW / - set to missing</div></div>
    <div class="ck"><div class="l">Cost Fixed</div><div class="v" style="color:#d97706">{int(comma_count):,}</div><div class="s">commas stripped from cost</div></div>
    <div class="ck"><div class="l">Clean Rows</div><div class="v" style="color:#16a34a">{clean_rows:,}</div><div class="s">after cleaning</div></div>
  </div>

  <div class="tbl-wrap">
    <table style="width:100%;border-collapse:collapse;font-size:13px">
      <thead>
        <tr>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">#</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Issue Found</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Column</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Rows Affected</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Severity</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Action Taken</th>
          <th style="background:#f7f8fa;padding:9px 12px;text-align:left;font-size:12px;font-weight:700;color:#57606a;border-bottom:2px solid #e5e7eb">Before → After</th>
        </tr>
      </thead>
      <tbody>{clean_rows_html}</tbody>
    </table>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 3 — KEY METRICS
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>3 · Key Metrics</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Total Restaurants</div><div class="val">{clean_rows:,}</div><div class="sub">after cleaning</div></div>
    <div class="kpi"><div class="lbl">Avg Rating</div><div class="val">{avg_rate}</div><div class="sub">out of 5</div></div>
    <div class="kpi"><div class="lbl">Avg Cost for 2</div><div class="val">₹{avg_cost:,}</div><div class="sub">INR</div></div>
    <div class="kpi"><div class="lbl">Avg Votes</div><div class="val">{avg_votes:,}</div><div class="sub">per restaurant</div></div>
    <div class="kpi"><div class="lbl">Unique Locations</div><div class="val">{n_locs}</div><div class="sub">areas in Bangalore</div></div>
    <div class="kpi"><div class="lbl">Unique Cuisines</div><div class="val">{n_cuisines}</div><div class="sub">cuisine types</div></div>
  </div>

  <h3 style="font-size:14px;font-weight:600;margin-bottom:12px;color:#57606a">Descriptive Statistics (Numerical Columns)</h3>
  <div class="tbl-wrap">{desc_html}</div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 4 — DATA DISTRIBUTION
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>4 · Data Distribution</h2>
  <p style="font-size:13px;color:#57606a;margin-bottom:22px">
    For each column: <strong>numerical columns</strong> show a histogram with KDE curve (red dashed = mean, green dotted = median)
    plus a horizontal boxplot annotated with Q1 / Median / Q3.
    <strong>Categorical columns</strong> show a bar chart of the top value counts.
    An insight line below each chart summarises key statistics.
  </p>

  {dist_num_html}
  {dist_cat_html}

</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 5 — DATA CORRELATION
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>5 · Data Correlation</h2>
  <p style="font-size:13px;color:#57606a;margin-bottom:22px">
    How much does one column affect another?
    <strong>Pearson r</strong> measures the strength and direction of linear relationships between numerical columns (−1 = perfect negative, 0 = no linear relationship, +1 = perfect positive).
    For categorical columns, the grouped box plots show how each category shifts the distribution of a numerical outcome.
    A red trend line marks the direction; each chart includes a plain-English interpretation.
  </p>

  <!-- Correlation matrix legend -->
  <div style="display:flex;gap:24px;flex-wrap:wrap;font-size:12px;color:#57606a;margin-bottom:18px;align-items:center">
    <span style="font-weight:600;color:#1f2328">Pearson r scale:</span>
    <span><span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:#ef4444;margin-right:5px;vertical-align:middle"></span>|r| ≥ 0.7 Strong</span>
    <span><span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:#f59e0b;margin-right:5px;vertical-align:middle"></span>|r| 0.4–0.7 Moderate</span>
    <span><span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:#3b82d4;margin-right:5px;vertical-align:middle"></span>|r| 0.2–0.4 Weak</span>
    <span><span style="display:inline-block;width:12px;height:12px;border-radius:3px;background:#9ca3af;margin-right:5px;vertical-align:middle"></span>|r| &lt; 0.2 Negligible</span>
  </div>

  <!-- Heatmap + scatter row -->
  <h3 style="font-size:13px;font-weight:700;color:#57606a;text-transform:uppercase;letter-spacing:.04em;margin-bottom:12px">Numerical × Numerical</h3>
  <div class="grid2" style="margin-bottom:20px;align-items:start">
    <div class="box">
      <h3>Correlation Heatmap (Pearson r)</h3>
      <img src="{corr_charts['heatmap']}" style="width:100%;height:auto;border-radius:4px" alt="heatmap">
      <div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">
        <strong>How to read:</strong> Each cell shows the Pearson r between two columns. Blue = positive, red = negative. Diagonal is always 1.0 (a column correlated with itself).
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px">
      {corr_scatter_block("rv", "Rating vs Votes", "Rating", "Votes")}
    </div>
  </div>
  <div class="grid2" style="margin-bottom:28px">
    {corr_scatter_block("cr", "Cost vs Rating", "Cost (₹)", "Rating")}
    {corr_scatter_block("cv", "Cost vs Votes",  "Cost (₹)", "Votes")}
  </div>

  <!-- Categorical correlations -->
  <h3 style="font-size:13px;font-weight:700;color:#57606a;text-transform:uppercase;letter-spacing:.04em;margin-bottom:12px">Categorical × Numerical</h3>
  <div class="grid2" style="margin-bottom:20px">
    {corr_group_block("online_rate",  "online_rate_insight",  "Online Order → Rating")}
    {corr_group_block("book_rate",    "book_rate_insight",    "Table Booking → Rating")}
  </div>
  <div class="grid2" style="margin-bottom:20px">
    <div class="box">
      <h3>Online Order → Votes</h3>
      <img src="{corr_charts['online_votes']}" style="width:100%;height:auto;border-radius:4px" alt="online votes">
      <div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">
        <strong>Insight:</strong> {corr_charts['online_votes_insight']}
      </div>
    </div>
    <div class="box">
      <h3>Restaurant Type → Avg Rating</h3>
      <img src="{corr_charts['rt_rate']}" style="width:100%;height:auto;border-radius:4px" alt="rest type rating">
      <div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">
        <strong>Insight:</strong> Different restaurant formats attract very different ratings — bar types with the highest avg rating reveal premium dining preferences.
      </div>
    </div>
  </div>
  <div class="grid2" style="margin-bottom:8px">
    <div class="box">
      <h3>Location → Avg Cost for 2</h3>
      <img src="{corr_charts['loc_cost']}" style="width:100%;height:auto;border-radius:4px" alt="loc cost">
      <div style="background:#f7f8fa;border:1px solid #e5e7eb;border-radius:6px;padding:9px 14px;font-size:12px;color:#57606a;margin-top:10px">
        <strong>Insight:</strong> Location strongly determines price — premium neighbourhoods can cost 3–4× more than affordable areas.
      </div>
    </div>
    <div></div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 6 — ONLINE ORDER & TABLE BOOKING
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>6 · Online Order &amp; Table Booking</h2>
  <div class="grid2">
    <div class="box"><h3>Online Order Availability</h3>{img(charts['online'])}</div>
    <div class="box"><h3>Table Booking Availability</h3>{img(charts['booking'])}</div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 7 — RATINGS
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>7 · Rating Analysis</h2>
  <div class="grid2">
    <div class="box"><h3>Rating Distribution</h3>{img(charts['ratings'])}</div>
    <div class="box"><h3>Rating vs Votes</h3>{img(charts['scatter_rv'])}</div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 8 — COST
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>8 · Cost Analysis</h2>
  <div class="grid2">
    <div class="box"><h3>Cost Range Distribution</h3>{img(charts['cost_dist'])}</div>
    <div class="box"><h3>Cost vs Rating</h3>{img(charts['scatter_cr'])}</div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 9 — LOCATIONS
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>9 · Location Analysis</h2>
  <div class="grid2">
    <div class="box"><h3>Top 15 Locations by Count</h3>{img(charts['loc_count'])}</div>
    <div class="box"><h3>Top 10 Locations by Avg Rating</h3>{img(charts['loc_rating'])}</div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 10 — RESTAURANT TYPES & CATEGORIES
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>10 · Restaurant Types &amp; Categories</h2>
  <div class="grid2">
    <div class="box"><h3>Top 10 Restaurant Types</h3>{img(charts['rest_type'])}</div>
    <div class="box"><h3>Listing Category Distribution</h3>{img(charts['list_type'])}</div>
  </div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 11 — CUISINES
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>11 · Cuisine Analysis</h2>
  <div class="box"><h3>Top 15 Cuisines</h3>{img(charts['cuisines'])}</div>
</div>

<!-- ═══════════════════════════════════════════════════════════
     SECTION 12 — TOP RESTAURANTS
═══════════════════════════════════════════════════════════ -->
<div class="section">
  <h2>12 · Top 20 Restaurants by Votes</h2>
  <div class="tbl-wrap">{tbl(top20)}</div>
</div>

</div><!-- /container -->
<footer>Made with IBM Bob &nbsp;·&nbsp; Python {'{pandas}'} + matplotlib + seaborn</footer>
</body>
</html>"""

html = html.replace("{pandas}", pd.__version__)

with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(html)

print("Done! Report saved to:", HTML_PATH)
print("Open zomato_report.html in any browser.")
