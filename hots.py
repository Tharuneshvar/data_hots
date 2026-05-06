"""
=============================================================================
 DATA HOTSPOT ANALYSIS (hots.py)
=============================================================================
 Identifies spatial and temporal "hotspots" in a dataset using:
   - KDE-based density estimation
   - DBSCAN clustering for spatial hotspot detection
   - Time-series trend analysis (rolling averages)
   - Statistical significance testing (Z-scores)
   - Rich visualisations saved to outputs/

 Usage:
   python hots.py                   # full pipeline on synthetic data
   python hots.py --csv path.csv    # run on your own CSV
=============================================================================
"""

import argparse
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = ["#E63946", "#457B9D", "#1D3557", "#F4A261", "#2A9D8F", "#8338EC"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA GENERATION / LOADING
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic synthetic event data with embedded spatial hotspots
    and temporal spikes to make the analysis interesting.
    """
    rng = np.random.default_rng(seed)

    # Three hotspot clusters + background noise
    clusters = [
        {"centre": (12.97, 77.59), "n": 600, "label": "Urban Core"},   # Bangalore-ish
        {"centre": (19.08, 72.88), "n": 500, "label": "Coastal Belt"},  # Mumbai-ish
        {"centre": (28.70, 77.10), "n": 400, "label": "Metro North"},   # Delhi-ish
    ]
    noise_n = n - sum(c["n"] for c in clusters)

    rows = []
    for c in clusters:
        lats = rng.normal(c["centre"][0], 0.8, c["n"])
        lons = rng.normal(c["centre"][1], 0.8, c["n"])
        region = [c["label"]] * c["n"]
        rows.append(pd.DataFrame({"lat": lats, "lon": lons, "region": region}))

    # Background scatter
    noise_df = pd.DataFrame(
        {
            "lat": rng.uniform(8, 35, noise_n),
            "lon": rng.uniform(68, 97, noise_n),
            "region": ["Other"] * noise_n,
        }
    )
    rows.append(noise_df)
    df = pd.concat(rows, ignore_index=True)

    # Temporal attributes
    start = pd.Timestamp("2020-01-01")
    end   = pd.Timestamp("2024-12-31")
    date_range = (end - start).days
    df["date"] = start + pd.to_timedelta(rng.integers(0, date_range, len(df)), unit="D")
    df["date"] = pd.to_datetime(df["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.to_period("Q").astype(str)

    # Severity score (hotspot regions skew higher)
    base_severity = rng.exponential(3, len(df))
    hotspot_boost = np.where(df["region"] != "Other", rng.uniform(1.5, 4, len(df)), 1.0)
    df["severity"] = np.clip(base_severity * hotspot_boost, 0.1, 50)

    # Category
    categories = ["Fire", "Flood", "Accident", "Infrastructure", "Health"]
    df["category"] = rng.choice(categories, len(df), p=[0.20, 0.25, 0.30, 0.15, 0.10])

    return df.sort_values("date").reset_index(drop=True)


def load_data(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        print(f"[INFO] Loading data from: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["date"] if "date" in pd.read_csv(csv_path, nrows=0).columns else None)
    else:
        print("[INFO] No CSV provided — generating synthetic dataset (n=2000)")
        df = generate_synthetic_data()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. SPATIAL HOTSPOT DETECTION (DBSCAN)
# ─────────────────────────────────────────────────────────────────────────────

def detect_spatial_hotspots(df: pd.DataFrame, eps: float = 0.5, min_samples: int = 20) -> pd.DataFrame:
    """
    Applies DBSCAN on (lat, lon) to label spatial clusters (hotspots).
    Returns df with 'hotspot_id' column; -1 = noise.
    """
    coords = df[["lat", "lon"]].values
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)

    db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
    df = df.copy()
    df["hotspot_id"] = db.fit_predict(coords_scaled)
    df["is_hotspot"] = df["hotspot_id"] >= 0

    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise    = list(db.labels_).count(-1)
    print(f"[DBSCAN] Clusters found: {n_clusters} | Noise points: {n_noise}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. STATISTICAL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def compute_zscore_anomalies(df: pd.DataFrame, col: str = "severity", threshold: float = 2.5) -> pd.DataFrame:
    """Flags rows whose `col` Z-score exceeds `threshold`."""
    df = df.copy()
    df["zscore"] = stats.zscore(df[col].fillna(df[col].median()))
    df["is_anomaly"] = df["zscore"].abs() > threshold
    n_anom = df["is_anomaly"].sum()
    print(f"[Z-Score] Anomalies (|z|>{threshold}): {n_anom} ({100*n_anom/len(df):.1f}%)")
    return df


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates events by month and computes rolling 3-month average."""
    monthly = (
        df.groupby(df["date"].dt.to_period("M"))
        .agg(event_count=("severity", "count"), avg_severity=("severity", "mean"))
        .reset_index()
    )
    monthly["date"] = monthly["date"].dt.to_timestamp()
    monthly["rolling_count"] = monthly["event_count"].rolling(3, min_periods=1).mean()
    return monthly


# ─────────────────────────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_spatial_hotspots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Spatial Hotspot Analysis", fontsize=16, fontweight="bold", y=1.01)

    # Left: scatter coloured by hotspot_id
    ax = axes[0]
    noise  = df[~df["is_hotspot"]]
    hot    = df[df["is_hotspot"]]
    ax.scatter(noise["lon"], noise["lat"], c="#CCCCCC", s=4, alpha=0.4, label="Noise")
    scatter = ax.scatter(
        hot["lon"], hot["lat"],
        c=hot["hotspot_id"], cmap="tab10", s=12, alpha=0.7, label="Hotspot"
    )
    plt.colorbar(scatter, ax=ax, label="Cluster ID")
    ax.set_title("DBSCAN Spatial Clusters", fontsize=13)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(markerscale=2)

    # Right: KDE density plot
    ax2 = axes[1]
    x = df["lon"].values
    y = df["lat"].values
    xmin, xmax = x.min() - 1, x.max() + 1
    ymin, ymax = y.min() - 1, y.max() + 1
    xx, yy = np.mgrid[xmin:xmax:200j, ymin:ymax:200j]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    kernel = stats.gaussian_kde(np.vstack([x, y]))
    z = np.reshape(kernel(positions).T, xx.shape)
    ax2.imshow(
        np.rot90(z), cmap="YlOrRd",
        extent=[xmin, xmax, ymin, ymax], aspect="auto"
    )
    ax2.scatter(x, y, c="black", s=1, alpha=0.1)
    ax2.set_title("KDE Density Map", fontsize=13)
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")

    fig.tight_layout()
    out = OUTPUT_DIR / "1_spatial_hotspots.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {out}")


def plot_temporal_trends(monthly: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Temporal Trends", fontsize=16, fontweight="bold")

    ax = axes[0]
    ax.bar(monthly["date"], monthly["event_count"], color=PALETTE[0], alpha=0.5, width=20, label="Monthly Count")
    ax.plot(monthly["date"], monthly["rolling_count"], color=PALETTE[2], lw=2.5, label="3-Month Rolling Avg")
    ax.set_ylabel("Event Count")
    ax.set_title("Monthly Event Volume", fontsize=12)
    ax.legend()

    ax2 = axes[1]
    ax2.plot(monthly["date"], monthly["avg_severity"], color=PALETTE[4], lw=2.5, marker="o", ms=4)
    ax2.fill_between(monthly["date"], monthly["avg_severity"], alpha=0.2, color=PALETTE[4])
    ax2.set_ylabel("Avg Severity")
    ax2.set_xlabel("Date")
    ax2.set_title("Monthly Average Severity", fontsize=12)

    fig.tight_layout()
    out = OUTPUT_DIR / "2_temporal_trends.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {out}")


def plot_category_breakdown(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Category Breakdown", fontsize=16, fontweight="bold")

    cat_counts = df["category"].value_counts()
    axes[0].pie(
        cat_counts, labels=cat_counts.index, autopct="%1.1f%%",
        colors=PALETTE, startangle=140, wedgeprops=dict(edgecolor="white", linewidth=1.5)
    )
    axes[0].set_title("Event Distribution by Category")

    cat_sev = df.groupby("category")["severity"].mean().sort_values(ascending=False)
    bars = axes[1].barh(cat_sev.index, cat_sev.values, color=PALETTE[:len(cat_sev)])
    axes[1].set_xlabel("Average Severity")
    axes[1].set_title("Average Severity per Category")
    for bar, val in zip(bars, cat_sev.values):
        axes[1].text(val + 0.1, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center")

    fig.tight_layout()
    out = OUTPUT_DIR / "3_category_breakdown.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {out}")


def plot_anomaly_severity(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Severity Distribution & Anomaly Detection", fontsize=16, fontweight="bold")

    # Histogram
    ax = axes[0]
    sns.histplot(df["severity"], bins=60, kde=True, ax=ax, color=PALETTE[1], edgecolor="white")
    ax.axvline(df["severity"].mean(), color=PALETTE[0], lw=2, linestyle="--", label=f"Mean={df['severity'].mean():.2f}")
    ax.axvline(df["severity"].median(), color=PALETTE[3], lw=2, linestyle=":", label=f"Median={df['severity'].median():.2f}")
    ax.set_xlabel("Severity Score")
    ax.set_ylabel("Count")
    ax.set_title("Severity Distribution")
    ax.legend()

    # Z-score anomaly scatter
    ax2 = axes[1]
    normal  = df[~df["is_anomaly"]]
    anomaly = df[df["is_anomaly"]]
    ax2.scatter(normal["date"], normal["severity"], c="#AAAAAA", s=6, alpha=0.5, label="Normal")
    ax2.scatter(anomaly["date"], anomaly["severity"], c=PALETTE[0], s=20, alpha=0.9, label="Anomaly", zorder=5)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Severity")
    ax2.set_title(f"Anomaly Events (Z-score threshold = 2.5)")
    ax2.legend()

    fig.tight_layout()
    out = OUTPUT_DIR / "4_anomaly_severity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {out}")


def plot_hotspot_heatmap(df: pd.DataFrame) -> None:
    """Pivot heatmap: region vs category — counts."""
    if "region" not in df.columns:
        return
    pivot = pd.crosstab(df["region"], df["category"])
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title("Event Frequency: Region × Category", fontsize=14, fontweight="bold")
    ax.set_xlabel("Category")
    ax.set_ylabel("Region")
    fig.tight_layout()
    out = OUTPUT_DIR / "5_region_category_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, monthly: pd.DataFrame) -> None:
    hotspot_df = df[df["is_hotspot"]]
    anom_df    = df[df["is_anomaly"]]

    print("\n" + "=" * 60)
    print("  DATA HOTSPOT ANALYSIS — SUMMARY REPORT")
    print("=" * 60)
    print(f"  Total records     : {len(df):,}")
    print(f"  Date range        : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Hotspot events    : {len(hotspot_df):,} ({100*len(hotspot_df)/len(df):.1f}%)")
    print(f"  Anomaly events    : {len(anom_df):,} ({100*len(anom_df)/len(df):.1f}%)")
    print(f"  Unique clusters   : {df['hotspot_id'].nunique() - 1}")  # -1 for noise cluster
    print(f"  Avg severity      : {df['severity'].mean():.2f}")
    print(f"  Peak month (count): {monthly.loc[monthly['event_count'].idxmax(), 'date'].strftime('%Y-%m')}")
    print(f"  Outputs saved to  : {OUTPUT_DIR.resolve()}/")
    print("=" * 60)

    # Top hotspot clusters by event count
    cluster_summary = (
        hotspot_df.groupby("hotspot_id")
        .agg(count=("severity", "count"), avg_sev=("severity", "mean"))
        .sort_values("count", ascending=False)
        .head(5)
    )
    print("\n  TOP SPATIAL HOTSPOT CLUSTERS:")
    print(cluster_summary.to_string())
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(csv_path: str | None = None) -> pd.DataFrame:
    print("\n[START] Data Hotspot Analysis Pipeline")
    print("-" * 50)

    # Load / generate data
    df = load_data(csv_path)
    print(f"[INFO] Dataset shape: {df.shape}")

    # Validate required columns
    required = {"lat", "lon", "date", "severity"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Spatial hotspot detection
    df = detect_spatial_hotspots(df)

    # Anomaly detection
    df = compute_zscore_anomalies(df)

    # Temporal aggregation
    monthly = monthly_trend(df)

    # Visualisations
    print("\n[Plots] Generating visualisations...")
    plot_spatial_hotspots(df)
    plot_temporal_trends(monthly)
    plot_category_breakdown(df)
    plot_anomaly_severity(df)
    plot_hotspot_heatmap(df)

    # Summary
    print_summary(df, monthly)

    # Save processed data
    out_csv = OUTPUT_DIR / "processed_data.csv"
    df.to_csv(out_csv, index=False)
    print(f"[INFO] Processed data saved → {out_csv}")

    print("[DONE] Pipeline complete.\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Hotspot Analysis Pipeline")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to a CSV file with columns: lat, lon, date, severity. "
             "If not provided, a synthetic dataset is used.",
    )
    args = parser.parse_args()
    run_pipeline(csv_path=args.csv)