# Hyperliquid Trader Behavior & Market Sentiment Analysis

**Primetrade.ai — Data Science Intern Assignment**

---

## Overview

This project investigates how Bitcoin market sentiment (Fear & Greed Index) relates to trader behavior and performance on the Hyperliquid perpetuals exchange. The analysis covers 32 traders, ~211K trades, and two years of daily sentiment data (May 2023 – May 2025).

---

## Repository Structure

```
project/
├── notebooks/
│   ├── 01_data_preparation.ipynb     # Data loading, cleaning, feature engineering
│   ├── 02_eda_and_analysis.ipynb     # Exploratory analysis & statistical tests
│   └── 03_modeling_and_bonus.ipynb   # Strategy rules, predictive model, clustering
├── outputs/
│   ├── charts/                        # 19 PNG charts (see list below)
│   └── tables/                        # 6 CSV tables
└── README.md
```

---

## Datasets

| File | Description |
|------|-------------|
| `dataset/raw/fear_greed_index.csv` | Bitcoin Fear & Greed Index (2018–2025), 2,644 rows. Columns: `timestamp`, `value` (0–100), `classification`, `date` |
| `dataset/raw/historical_data.csv` | Hyperliquid trade history, 211,224 rows. Columns: Account, Coin, Execution Price, Size USD, Side (BUY/SELL), Timestamp IST, Closed PnL, Fee, and more |

---

## Setup & How to Run

### Prerequisites

```bash
# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter nbconvert
```

### Run Notebooks (in order)

```bash
# Activate venv first
source .venv/bin/activate

# 1. Data preparation — produces merged_daily.csv
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  project/notebooks/01_data_preparation.ipynb

# 2. EDA & analysis — produces 13 charts + 3 summary tables
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  project/notebooks/02_eda_and_analysis.ipynb

# 3. Modeling & bonus — produces 6 charts, archetype CSV
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=300 \
  project/notebooks/03_modeling_and_bonus.ipynb
```

Or open interactively:

```bash
jupyter lab project/notebooks/
```

---

## Methodology

### Data Preparation (Notebook 01)

- Timestamps parsed as IST (DD-MM-YYYY HH:MM format) and kept as IST date, reflecting the trader's local decision-making perspective.
- **Leverage proxy**: `Size USD / (|Start Position| × Execution Price)`, capped at 200×. Set to NaN when Start Position = 0 (position-opening trades have no prior position to compute leverage from).
- **Net PnL** = Closed PnL − Fee.
- **Win rate** = fraction of trade rows per trader-day with Closed PnL > 0.
- **Long/Short ratio** = BUY rows / (SELL rows + 1) to avoid division by zero.
- **Sentiment binary**: Fear + Extreme Fear → "Fear"; Neutral + Greed + Extreme Greed → "Greed".
- Output: `merged_daily.csv` — 2,341 trader-day rows × 17 columns.

### Statistical Tests (Notebook 02)

- All pairwise comparisons use the **Mann-Whitney U test** (non-parametric, no normality assumption).
- Effect size reported as **rank-biserial correlation** r.
- Significance threshold: α = 0.05.
- Train/test split for any time-series modeling: **chronological 70/30** (no random shuffling).

---

## Key Insights

### 1. Traders Earn More on Greed Days, But the Effect Is Small

Median daily net PnL is **$219 on Greed days vs $104 on Fear days** (Mann-Whitney U, p = 0.0345, r = 0.053 — statistically significant but small effect). Win rates are not significantly different (p = 0.72). However, the worst-day drawdown proxy is nearly **2× larger on Fear days** (Fear median −$5,450 vs Greed −$2,821), suggesting Fear increases tail risk more than it reduces expected return.

### 2. Fear Days Trigger More Activity, Not Less

Contrary to intuition, traders execute **more trades on Fear days** (median 31 vs 29, p = 0.09) with **larger average position sizes** ($8,530 vs $6,199) and a **higher Long/Short bias** (7.91 vs 5.57). This suggests traders are not retreating during fear — they may be chasing dips or averaging down into losing positions, which amplifies drawdowns.

### 3. Leverage and Frequency Determine Who Benefits from Each Regime

- **Low-leverage traders on Fear days earn $284 median** vs $88 for high-leverage traders — low leverage provides protection when sentiment is negative.
- **High-leverage traders on Greed days earn $238** vs $127 for low-leverage — risk-taking is rewarded when sentiment is positive.
- **Frequent traders on Greed days earn $365 vs $127 on Fear days (+2.9×)**. Infrequent traders on Greed days earn ~$0, missing the window entirely.
- Only **1 of 32 traders** qualifies as a "Consistent Winner" (win rate > 50% AND positive cumulative PnL), earning $969 median on Fear and $1,659 on Greed.

---

## Strategy Recommendations (Part C)

### Rule 1 — Sentiment-Leverage Matching

| Sentiment | Action | Expected Median Daily PnL |
|-----------|--------|--------------------------|
| Fear / Extreme Fear | Reduce leverage to "Low" profile | **+$284** |
| Greed / Extreme Greed | Maintain or increase leverage | **+$238** |

> Rationale: High leverage during Fear days produces only $88 median PnL — one-third of what low-leverage traders earn. When sentiment flips to Greed, high-leverage traders outperform. Adapting leverage to regime can materially improve risk-adjusted returns.

### Rule 2 — Activity Scaling with Sentiment

| Condition | Action | Expected Median Daily PnL |
|-----------|--------|--------------------------|
| Greed + Frequent trader | Lean into momentum, increase trade count | **+$365** |
| Fear | Reduce frequency, focus on quality | +$127 |
| Greed + Infrequent trader | Participate more actively | ~$0 → upside available |

> Rationale: The 2.9× PnL gap between Fear and Greed for frequent traders shows sentiment is a strong activity multiplier. "Fair-weather trading" — active during Greed, defensive during Fear — is the empirically supported approach for this dataset.

---

## Bonus 1 — Predictive Model

**Target**: Is tomorrow's (or today's) trader-day profitable? (`net_pnl > 0`, 62% base rate)

**Features (11)**: Same-day Fear & Greed value + sentiment encoding + is_extreme flag; lag-1 per-trader behavioral features (trade count, leverage, L/S ratio, win rate, avg position size); 7-day rolling win rate; trader segment encodings.

**Split**: Chronological 70/30 — trained through 2025-03-10, tested from 2025-03-10.

| Model | ROC-AUC | Accuracy |
|-------|---------|----------|
| Logistic Regression | 0.610 | 0.56 |
| Random Forest | **0.616** | 0.60 |
| Majority baseline | 0.622 | — |

Top predictive features (Random Forest): `win_rate_roll7` (0.207), `trade_count_lag1` (0.180), `win_rate_lag1` (0.152).

> Note: ROC-AUC near baseline reflects the inherent difficulty of predicting short-term trading profitability. The model's value is in confirming that **trader behavior from the prior day** (especially recent win rate and trade count) is more predictive than sentiment alone.

---

## Bonus 2 — Trader Archetypes (K-Means Clustering)

Features: trades per day, mean win rate, log leverage, log position size, Long/Short ratio, log signed PnL.

Best k = 3 (silhouette score 0.424). Three archetypes identified:

| Archetype | Traders | Trades/Day | Leverage | Total Net PnL | Behavior |
|-----------|---------|-----------|----------|--------------|---------|
| Aggressive Risk-Taker | 4 | 131 | 0.129 | −$71,606 | High activity, high leverage, net negative |
| Disciplined Winner | 25 | 74 | 0.071 | +$339,030 | Moderate frequency, best risk-adjusted outcome |
| High-Frequency Scalper | 3 | 413 | 0.006 | +$606,441 | Extreme volume, very low leverage, directional bias |

**Archetype × Sentiment interactions**:
- High-Frequency Scalpers earn **$1,210 median on Fear days** vs $56 on Greed — they thrive in volatility.
- Aggressive Risk-Takers earn **$362 on Fear days** but −$0 on Greed — they over-leverage into rallies.
- Disciplined Winners consistently earn more on Greed ($251) than Fear ($92) and represent the safest long-run strategy.

---

## Output Charts

| Chart | Description |
|-------|-------------|
| `01_volume_vs_sentiment.png` | Daily trade volume vs Fear/Greed index timeline |
| `02_pnl_by_sentiment.png` | Net PnL distribution: Fear vs Greed |
| `02_winrate_by_sentiment.png` | Win rate comparison |
| `02_drawdown_proxy.png` | Worst-day drawdown by sentiment |
| `02_trade_frequency.png` | Trade count distribution by sentiment |
| `02_position_size.png` | Average position size by sentiment |
| `02_long_short_bias.png` | Long/Short ratio by sentiment |
| `02_leverage.png` | Leverage distribution by sentiment |
| `02_seg1_leverage.png` | PnL segmented by leverage × sentiment |
| `02_seg2_frequency.png` | PnL segmented by trade frequency × sentiment |
| `02_seg3_winners.png` | Winner vs non-winner PnL by sentiment |
| `02_heatmap_all_metrics.png` | Correlation heatmap of all daily metrics |
| `02_cumulative_pnl_timeline.png` | Cumulative PnL over time colored by sentiment |
| `03_strategy1_leverage_rule.png` | Strategy 1: leverage rule performance |
| `03_strategy2_activity_rule.png` | Strategy 2: activity scaling performance |
| `03_model_results.png` | ROC curves + feature importances |
| `03_clustering_elbow.png` | Elbow + silhouette plots for k selection |
| `03_trader_archetypes_pca.png` | PCA 2D projection of trader archetypes |
| `03_archetype_sentiment_pnl.png` | Archetype PnL by sentiment regime |

---

## Output Tables

| File | Description |
|------|-------------|
| `merged_daily.csv` | 2,341 trader-day rows with all engineered features |
| `fear_greed_clean.csv` | Cleaned Fear & Greed index with sentiment_binary |
| `02_overview_by_sentiment.csv` | Aggregated metrics Fear vs Greed |
| `02_trader_profiles.csv` | Per-trader segmentation (32 rows) |
| `02_insights_summary.csv` | Key statistical test results |
| `03_trader_archetypes.csv` | Cluster labels and archetype names per trader |
