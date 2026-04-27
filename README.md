# CTA Momentum & PCA-Based Asset Management

> **Quantitative Portfolio Strategy** | S&P 500 Universe | 2022–2025  
> **NGUYEN Chung** — Portfolio Management & Quantitative Research

---

## 📌 Overview

This project implements a complete **quantitative asset management system** combining:
- A **CTA (Commodity Trading Advisor) momentum strategy** based on moving average crossovers
- **Principal Component Analysis (PCA)** for factor-based portfolio construction
- **Graph-theoretic methods** (correlation networks, Minimum Spanning Tree) for structural analysis

Applied to **10 S&P 500 equities** over **1 003 trading days** (January 2022 – December 2025).

---

## 🏆 Key Results

| Metric | Value |
|--------|-------|
| Universe | NVDA · AAPL · MSFT · AVGO · META · AMZN · TSLA · LLY · JPM · NFLX |
| Trading Period | 2022-01-03 → 2025-12-31 |
| Initial Capital | €100 (€10 per asset, equal-weight) |
| Best CTA Return (MA window) | **+80.05%** at m = 11 days |
| PCA Components retained (80% rule) | **6 PCs** explaining 85.49% of variance |
| Best eigenvector strategy (PC4) | **+574.55%** (Long JPM/NFLX · Short NVDA/AVGO) |

---

## 🗂️ Project Structure

```
project/
├── sp500.csv                          # Raw S&P 500 daily prices (503 cols · 16 112 rows)
└── NGUYEN_Chung_project_data_asset_management.ipynb
    ├── Data Process                   # Cleaning, filtering, date indexing
    ├── Question 1 — Moving Average
    ├── Question 2 — Buy / Sell Signals
    ├── Question 3 — Portfolio Valuation
    ├── Question 4 — Sensitivity Analysis (m ∈ [5, 20])
    ├── Question 5 — PCA
    ├── Question 6 — Eigenvector Simplification
    ├── Question 7 — CTA on Eigenvectors
    ├── Question 8 — Correlation Graph
    └── Question 9 — Minimum Spanning Tree (MST)
```

---

## Part I — CTA Momentum Strategy

### 1.1 Moving Average Signal

For asset $i$ with window $m$, the **simple moving average** is:

$$\text{MA}_i(t,m) = \frac{1}{m} \sum_{k=0}^{m-1} P_i(t-k)$$

The raw directional signal:

$$s_i(t) = \begin{cases} +1 & \text{if } P_i(t) > \text{MA}_i(t,m) \quad \text{(Long)} \\ -1 & \text{if } P_i(t) \leq \text{MA}_i(t,m) \quad \text{(Short)} \end{cases}$$

To avoid **look-ahead bias**, the position activates only after the first price/MA crossover:

$$\text{pos}_i(t) = \begin{cases} 0 & \text{if no crossover yet} \\ s_i(t) & \text{after first crossover} \end{cases}$$

### 1.2 Buy / Sell Signals

A trading order is triggered by a change of sign in the position:

$$\text{signal}_i(t) = \text{pos}_i(t) - \text{pos}_i(t-1) \in \{-2,\ 0,\ +2\}$$

| Signal value | Interpretation |
|:---:|---|
| `+2` | **BUY** — Short → Long transition |
| `−2` | **SELL** — Long → Short transition |
| `0` | Position maintained |

**Results with m = 10 (selected tickers):**

| Ticker | First Signal | Days Long | Days Short | Buy Orders | Sell Orders |
|--------|-------------|-----------|------------|------------|-------------|
| NVDA | 2022-01-14 | 589 | 405 | 72 | 71 |
| AAPL | 2022-01-14 | 553 | 441 | 74 | 74 |
| MSFT | 2022-01-14 | 565 | 429 | 80 | 80 |

### 1.3 Portfolio Valuation

Each stock receives equal capital $c = C_0 / N$. Value evolves as:

$$V_i(t) = V_{i}(t-1) \cdot \left(1 + \text{pos}_i(t-1) \cdot r_i(t)\right)$$

where the daily return is $r_i(t) = \dfrac{P_i(t) - P_i(t-1)}{P_i(t-1)}$

Total portfolio:

$$V_{\text{total}}(t) = \sum_{i=1}^{N} V_i(t)$$

**Final performance at m = 10 (C₀ = €100):**

| Asset | Final Value (€) | Return |
|-------|:--------------:|:------:|
| TSLA | 45.92 | **+359.2%** |
| NVDA | 22.25 | +122.5% |
| AAPL | 14.36 | +43.6% |
| NFLX | 12.98 | +29.8% |
| MSFT | 5.71 | −42.9% |
| AVGO | 5.25 | −47.5% |
| **Portfolio** | **148.25** | **+48.25%** |

### 1.4 Sensitivity Analysis — m ∈ [5, 20]

| m | Final Value (€) | Return | Notes |
|---|:--------------:|:------:|-------|
| 5 | 70.65 | −29.35% | Noise regime — over-trading |
| 8 | 102.59 | +2.59% | Break-even zone |
| **11** | **180.05** | **+80.05%** | ★ **Global optimum** |
| 12 | 173.25 | +73.25% | Near-optimal |
| 19 | 99.58 | −0.42% | Over-smoothing |
| 20 | 111.29 | +11.29% | — |

> **Finding:** Short windows (m ≤ 7) over-trade on noise; long windows (m ≥ 16) miss reversals.  
> Optimal range **m ∈ [9, 13]** consistently produces positive returns over this sample.

---

## Part II — Principal Component Analysis (PCA)

### 2.1 Methodology

Log-returns matrix $\mathbf{R} \in \mathbb{R}^{T \times N}$ with $T = 1002$, $N = 10$:

$$R_{i,t} = \ln\!\left(\frac{P_i(t)}{P_i(t-1)}\right)$$

After standardisation ($\mu = 0$, $\sigma = 1$), PCA decomposes the covariance matrix:

$$\boldsymbol{\Sigma} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^\top \qquad \boldsymbol{\Lambda} = \text{diag}(\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_N)$$

Variance explained by component $k$:

$$\text{VarExp}_k = \frac{\lambda_k}{\sum_j \lambda_j} \times 100\%$$

**Eigenvalue table:**

| PC | Eigenvalue λ | Var. Explained | Cumulative |
|----|:------------:|:--------------:|:----------:|
| PC1 | 4.8236 | 48.19% | 48.19% |
| PC2 | 0.9473 | 9.46% | 57.65% |
| PC3 | 0.8065 | 8.06% | 65.71% |
| PC4 | 0.7309 | 7.30% | 73.01% |
| PC5 | 0.6360 | 6.35% | 79.36% |
| PC6 | 0.6133 | 6.13% | **85.49%** |

> **Retention rule applied:** 80% variance threshold → **6 PCs retained**  
> PC1 alone captures 48.19% — dominant market factor (systematic β).

### 2.2 Eigenvector Simplification

Hard-threshold sparse approximation with $\theta = 0.25$:

$$\hat{v}_j = \begin{cases} 0 & \text{if } |v_j| < \theta \\ \pm\, \dfrac{1}{\sqrt{k}} & \text{otherwise} \end{cases} \qquad k = \#\{j : |v_j| \geq \theta\}$$

This yields **equal-weight long/short factor portfolios**:

| PC | Long Assets | Short Assets |
|----|-------------|--------------|
| PC1 | NVDA AAPL MSFT AVGO META AMZN TSLA JPM NFLX | — (LLY filtered) |
| PC2 | LLY | — |
| PC3 | AVGO · TSLA · JPM | META · NFLX |
| PC4 | JPM · NFLX | NVDA · AVGO |
| PC5 | TSLA · NFLX | AMZN · JPM |
| PC6 | NVDA · MSFT · JPM · NFLX | AAPL · LLY |

### 2.3 CTA on Eigenvector Portfolios

A **synthetic price** is constructed as a weighted combination:

$$S_k(t) = \sum_{j=1}^{N} \hat{v}_{k,j} \cdot P_j(t)$$

The CTA momentum rule (m = 11) is applied to $S_k(t)$. Portfolio value:

$$PV_k(t) = PV_k(t-1) \cdot \left(1 + \text{pos}_k(t-1) \cdot \left|r^{\text{syn}}_k(t)\right|\right)$$

**Strategy comparison:**

| Strategy | Long | Short | Final Value (€) | Return |
|----------|------|-------|:--------------:|:------:|
| CTA PC1 | Market (9 assets) | — | 134.49 | +34.49% |
| CTA PC2 | LLY | — | 111.59 | +11.59% |
| CTA PC3 | AVGO/TSLA/JPM | META/NFLX | 0.11 | −99.89% |
| **CTA PC4** | JPM · NFLX | NVDA · AVGO | **674.55** | **+574.55%** |
| CTA PC5 | TSLA · NFLX | AMZN · JPM | 108.20 | +8.20% |
| CTA PC6 | NVDA/MSFT/JPM/NFLX | AAPL/LLY | 3 516.16 | +3 416.16% |

> **PC4 economic intuition:** captures the Financial vs. Semiconductor divergence post-2024.  
> ⚠️ Out-of-sample performance not guaranteed — results reflect in-sample factor selection.

---

## Part III — Correlation Structure & Graph Theory

### 3.1 Correlation Graph

Empirical correlation matrix $C \in \mathbb{R}^{N \times N}$:

$$C_{ij} = \frac{\text{Cov}(R_i, R_j)}{\sigma_i \cdot \sigma_j}$$

Graph $G = (V, E)$ with threshold $\theta_{\text{corr}} = 0.5$: edge $(i,j) \in E \iff C_{ij} \geq 0.5$  
→ **12 edges** identified. Top pairs:

| Pair | Correlation | Theme |
|------|:-----------:|-------|
| MSFT — AMZN | 0.669 | Big Tech |
| NVDA — AVGO | 0.662 | Semiconductors |
| NVDA — MSFT | 0.639 | AI infrastructure |
| AAPL — MSFT | 0.627 | Mega-cap tech |
| META — AMZN | 0.605 | Digital ads / cloud |

### 3.2 Minimum Spanning Tree (MST)

MST maximises correlation backbone via inverted weights:

$$w_{ij}^{\text{MST}} = 1 - C_{ij} \qquad \text{(minimising } w \iff \text{maximising correlation)}$$

Kruskal's algorithm on the complete graph produces $T = (V, E_T)$ with $|E_T| = N - 1 = 9$ edges.

**Node roles:**

| Node | Degree | Role | Economic Interpretation |
|------|:------:|------|------------------------|
| AAPL | 4 | **HUB** | Central connector across sectors |
| MSFT | 3 | **HUB** | Core tech — bridges AI/cloud cluster |
| AMZN | 3 | **HUB** | E-commerce / cloud bridge |
| NVDA | 2 | BRIDGE | Links semiconductors to tech core |
| AVGO | 1 | LEAF | Peripheral beyond NVDA |
| LLY  | 1 | LEAF | Healthcare — low tech correlation (0.21) |
| JPM  | 1 | LEAF | Financials — structurally isolated |
| NFLX | 1 | LEAF | Streaming — idiosyncratic growth |

> **Diversification insight:** AAPL/MSFT/AMZN hubs create high factor overlap — avoid simultaneous long exposure.  
> LLY, JPM, NFLX (leaves) are optimal diversifiers. This confirms the PC4 strategy design: Long leaves × Short bridges.

---

## ⚙️ Technical Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.x |
| Data manipulation | `pandas` — DataFrame, datetime indexing, `.rolling()` |
| Numerics | `NumPy` — vectorised ops, `np.where`, `np.zeros` |
| Machine Learning | `scikit-learn` — `StandardScaler`, `PCA` |
| Graph theory | `NetworkX` — `Graph`, `minimum_spanning_tree`, degree analysis |
| Visualisation | `matplotlib` — subplots, heatmaps, network graphs, fill_between |
| Platform | DataCamp DataLab (cloud Jupyter) |
| Data | S&P 500 historical prices — 503 columns · 16 112 rows (1962–2025) |

---

## 🧠 Skills Demonstrated

**Quantitative Finance**
- CTA / trend-following strategy with proper crossover activation (no look-ahead bias)
- Long/Short portfolio construction — equal-weight and eigenvector-weighted
- Rigorous backtesting with hyper-parameter sensitivity analysis
- Factor investing via PCA decomposition of return covariance matrix

**Mathematics & Statistics**
- Time-series analysis: rolling statistics, log-return computation
- Spectral analysis: eigenvalue decomposition, scree plot, explained variance
- Sparse approximation: hard-threshold eigenvector simplification
- Graph theory: threshold network construction, Kruskal MST, hub/leaf classification
- Linear algebra: synthetic asset pricing as weighted linear combination

**Software Engineering**
- Modular, reusable Python functions (`cta_portfolio`, `cta_on_eigenvector`, `simplify_eigenvector`)
- Vectorised NumPy operations — O(T·N) time complexity
- Clean visualisation pipeline (dual-panel charts, heatmaps, spring-layout network graphs)

---

*Data: S&P 500 historical prices | Period: 2022–2025 | Platform: DataCamp DataLab*
