# Stripe Subscription Adoption — Merchant Targeting Analysis

**Fintech Case Study | Apr 2026**

## Overview

An end-to-end merchant targeting pipeline built to identify high-potential non-subscribers for Stripe's subscription product. The analysis processes raw payment transaction data, engineers merchant-level features, scores and ranks merchants, and produces a tiered outreach list for campaign targeting.

## Pipeline

```
1. Data Loading & Preparation   — clean payments + merchants datasets
2. Feature Engineering          — 15+ merchant-level features
3. Exploratory Data Analysis    — adoption by industry, size, product mix
4. Scoring & Ranking            — composite targeting score
5. Export Target List           — tiered CSV output
```

## Scoring Model

```
Targeting Score =  0.30 × Volume (log-normalized)
                 + 0.25 × Activity (days active)
                 + 0.20 × Product Engagement (Checkout / Payment Link)
                 + 0.10 × Tenure
                 − 0.15 × Current Subscription Usage
```

## Output Tiers

| Tier   | Count | Description              |
|--------|-------|--------------------------|
| Tier 1 | 500   | Highest-priority targets |
| Tier 2 | 1,500 | Secondary targets        |
| Tier 3 | Rest  | Lower-priority pool      |

## Tech Stack

- **Python** — Pandas, NumPy, Matplotlib, Seaborn
- **Data** — Excel datasets (payments + merchants)
- **Output** — PNG charts, CSV target list

## Usage

```bash
# Update file paths at the top of analysis.py
PAYMENTS_FILE = 'dstakehome_payments.xlsx'
MERCHANTS_FILE = 'dstakehome_merchants.xlsx'

python analysis.py
```

## Author

Junyin Zhang (Alex) · [LinkedIn](https://www.linkedin.com/in/junyin-zhang-444392387/)
