# Data Hotspot Analysis

A Python pipeline for identifying spatial and temporal **hotspots** in event datasets using density estimation, clustering, and anomaly detection.

## Features

- **Spatial Hotspot Detection** — DBSCAN clustering on geographic coordinates
- **KDE Density Maps** — Kernel Density Estimation for visual heat maps
- **Temporal Trend Analysis** — Monthly aggregation + rolling averages
- **Statistical Anomaly Detection** — Z-score based flagging of high-severity events
- **Category Breakdown** — Per-category distribution and severity analysis
- **Rich Visualisations** — 5 publication-quality charts saved to `outputs/`

## Project Structure

```
data_hots/
├── hots.py           # Main pipeline (run this)
├── requirements.txt  # Python dependencies
├── outputs/          # Generated plots & processed CSV (auto-created)
│   ├── 1_spatial_hotspots.png
│   ├── 2_temporal_trends.png
│   ├── 3_category_breakdown.png
│   ├── 4_anomaly_severity.png
│   ├── 5_region_category_heatmap.png
│   └── processed_data.csv
└── README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with built-in synthetic data
python hots.py

# 3. Run on your own CSV
python hots.py --csv path/to/your/data.csv
```

### CSV Format

Your CSV must contain at minimum:

| Column     | Type     | Description                        |
|------------|----------|------------------------------------|
| `lat`      | float    | Latitude of event                  |
| `lon`      | float    | Longitude of event                 |
| `date`     | datetime | Date of event (ISO format)         |
| `severity` | float    | Numeric severity / intensity score |

Optional columns like `category` and `region` enable additional analyses.

## Methodology

| Step | Technique | Library |
|------|-----------|---------|
| Spatial clustering | DBSCAN | scikit-learn |
| Density estimation | Gaussian KDE | scipy |
| Anomaly detection | Z-score (|z| > 2.5) | scipy |
| Trend analysis | Rolling mean | pandas |
| Visualisation | Matplotlib + Seaborn | matplotlib, seaborn |

## Output Sample

After running, the `outputs/` directory will contain:

1. **Spatial Hotspots** — Scatter plot of clusters + KDE density heat map
2. **Temporal Trends** — Monthly event volume and rolling severity
3. **Category Breakdown** — Pie chart and bar chart per category
4. **Anomaly Severity** — Histogram + anomaly scatter over time
5. **Region × Category Heatmap** — Cross-tabulation frequency matrix

## Requirements

- Python 3.9+
- pandas, numpy, matplotlib, seaborn, scikit-learn, scipy

## License

MIT
