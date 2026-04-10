import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")


# =============================================================================
# FILE PATHS — Update dataset to local file locations
# =============================================================================
PAYMENTS_FILE = 'dstakehome_payments.xlsx'
MERCHANTS_FILE = 'dstakehome_merchants.xlsx'
OUTPUT_DIR = '.'
# =============================================================================


# =============================================================================
# 1. DATA LOADING & PREPARATION
# =============================================================================

def load_and_prepare_data(payments_path, merchants_path):
    """Load and clean the payments and merchants datasets."""

    # Read files — force merchant column to string to prevent Excel auto-parsing
    if payments_path.endswith('.xlsx'):
        payments = pd.read_excel(payments_path, dtype={'merchant': str})
    else:
        payments = pd.read_csv(payments_path, dtype={'merchant': str})

    if merchants_path.endswith('.xlsx'):
        merchants = pd.read_excel(merchants_path, dtype={'merchant': str})
    else:
        merchants = pd.read_csv(merchants_path, dtype={'merchant': str})

    # Ensure merchant IDs are consistently strings
    payments['merchant'] = payments['merchant'].astype(str).str.strip()
    merchants['merchant'] = merchants['merchant'].astype(str).str.strip()

    # Clean invalid entries
    merchants['first_charge_date'] = merchants['first_charge_date'].replace('0', np.nan)
    merchants['first_charge_date'] = pd.to_datetime(
        merchants['first_charge_date'], utc=True, errors='coerce'
    )
    merchants['industry'] = merchants['industry'].replace('0', 'Others')

    # Calculate tenure (days on Stripe before the data period)
    reference_date = pd.Timestamp('2041-01-01', tz='UTC')
    merchants['tenure_days'] = (reference_date - merchants['first_charge_date']).dt.days

    # Convert volume from cents to dollars
    for col in ['subscription_volume', 'checkout_volume', 'payment_link_volume', 'total_volume']:
        payments[f'{col}_dollars'] = payments[col] / 100

    print(f"Payments: {payments.shape[0]:,} rows, "
          f"{payments['merchant'].nunique():,} unique merchants")
    print(f"Merchants: {merchants.shape[0]:,} rows, "
          f"{merchants['merchant'].nunique():,} unique merchants")

    return payments, merchants


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

def create_merchant_features(payments, merchants):
    """Aggregate daily payment data to merchant-level features."""

    merged = payments.merge(merchants, on='merchant', how='inner')
    print(f"Matched merchants after join: {merged['merchant'].nunique():,}")

    # Merchant-level aggregation
    mf = merged.groupby('merchant').agg(
        total_sub_vol=('subscription_volume', 'sum'),
        total_checkout_vol=('checkout_volume', 'sum'),
        total_pl_vol=('payment_link_volume', 'sum'),
        total_vol=('total_volume', 'sum'),
        days_active=('date', 'nunique'),
        avg_daily_vol=('total_volume', 'mean'),
        std_daily_vol=('total_volume', 'std'),
        sub_days=('subscription_volume', lambda x: (x > 0).sum()),
        checkout_days=('checkout_volume', lambda x: (x > 0).sum()),
        pl_days=('payment_link_volume', lambda x: (x > 0).sum()),
    ).reset_index()

    # Binary product flags
    mf['uses_subscriptions'] = (mf['total_sub_vol'] > 0).astype(int)
    mf['uses_checkout'] = (mf['total_checkout_vol'] > 0).astype(int)
    mf['uses_payment_link'] = (mf['total_pl_vol'] > 0).astype(int)
    mf['other_products_used'] = mf['uses_checkout'] + mf['uses_payment_link']

    # Subscription usage intensity
    mf['sub_day_ratio'] = mf['sub_days'] / mf['days_active'].replace(0, 1)
    mf['sub_share'] = mf['total_sub_vol'] / mf['total_vol'].replace(0, np.nan)
    mf['sub_share'] = mf['sub_share'].fillna(0)

    # Volume variability
    mf['vol_cv'] = mf['std_daily_vol'] / mf['avg_daily_vol'].replace(0, np.nan)
    mf['vol_cv'] = mf['vol_cv'].fillna(0)

    # Log-transformed volume
    mf['log_total_vol'] = np.log1p(mf['total_vol'])

    # Merge merchant attributes
    mf = mf.merge(
        merchants[['merchant', 'industry', 'country', 'business_size', 'tenure_days']],
        on='merchant', how='left'
    )
    mf['tenure_days'] = mf['tenure_days'].fillna(0)

    print(f"\nFeature matrix: {mf.shape[0]:,} merchants, {mf.shape[1]} features")
    print(f"Subscription users: {mf['uses_subscriptions'].sum():,} "
          f"({mf['uses_subscriptions'].mean()*100:.1f}%)")

    return mf


# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS
# =============================================================================

def run_eda(mf, output_dir='.'):
    """Generate exploratory analysis charts."""

    overall_rate = mf['uses_subscriptions'].mean()

    # --- Chart 1: Adoption by Industry ---
    fig, ax = plt.subplots(figsize=(10, 7))
    ind = mf.groupby('industry')['uses_subscriptions'].agg(['mean', 'count']).reset_index()
    ind = ind[ind['count'] >= 10].sort_values('mean', ascending=True)
    colors = ['#4C72B0' if x < overall_rate else '#DD8452' for x in ind['mean']]
    ax.barh(ind['industry'], ind['mean'], color=colors)
    ax.axvline(x=overall_rate, color='red', linestyle='--', alpha=0.7,
               label=f'Overall avg ({overall_rate*100:.1f}%)')
    ax.set_xlabel('Subscription Adoption Rate')
    ax.set_title('Subscription Adoption Rate by Industry', fontweight='bold')
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/chart_industry_adoption.png', dpi=150, bbox_inches='tight')
    plt.close()

    # --- Chart 2: Adoption by Business Size ---
    fig, ax = plt.subplots(figsize=(7, 5))
    sz = mf.groupby('business_size')['uses_subscriptions'].agg(['mean', 'count']).reset_index()
    order = {'small': 0, 'medium': 1, 'large': 2}
    sz['o'] = sz['business_size'].map(order)
    sz = sz.sort_values('o')
    bars = ax.bar(sz['business_size'], sz['mean'], color=['#4C72B0', '#DD8452', '#55A868'])
    ax.set_ylabel('Subscription Adoption Rate')
    ax.set_title('Subscription Adoption by Business Size', fontweight='bold')
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    for bar, (_, r) in zip(bars, sz.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f'n={int(r["count"])}', ha='center')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/chart_size_adoption.png', dpi=150, bbox_inches='tight')
    plt.close()

    # --- Chart 3: Multi-Product Effect ---
    fig, ax = plt.subplots(figsize=(7, 5))
    multi_rate = mf[mf['other_products_used'] > 0]['uses_subscriptions'].mean()
    single_rate = mf[mf['other_products_used'] == 0]['uses_subscriptions'].mean()
    multi_n = (mf['other_products_used'] > 0).sum()
    single_n = (mf['other_products_used'] == 0).sum()
    labels = [f'No other products\n(n={single_n:,})',
              f'Uses Checkout or\nPayment Link (n={multi_n:,})']
    vals = [single_rate, multi_rate]
    bars = ax.bar(labels, vals, color=['#4C72B0', '#DD8452'], width=0.5)
    ax.set_ylabel('Subscription Adoption Rate')
    ax.set_title('Multi-Product Users Adopt Subscriptions More Often', fontweight='bold')
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{v*100:.1f}%', ha='center', fontweight='bold', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/chart_multiproduct.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("EDA charts saved.")


# =============================================================================
# 4. SCORING FRAMEWORK
# =============================================================================

def minmax_normalize(series):
    """Min-max normalize a Series to [0, 1]."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.0, index=series.index)
    return (series - mn) / (mx - mn)


def score_and_rank_merchants(mf):
    """
    Scoring logic:
        Targeting Score = 0.30 * Volume (log, normalized)
                        + 0.25 * Activity (days active, normalized)
                        + 0.20 * Product Engagement (0 / 0.5 / 1)
                        + 0.10 * Tenure (normalized)
                        - 0.15 * Current Subscription Usage (normalized)
    """

    # Step 1: Define candidate pool
    candidates = mf[mf['sub_day_ratio'] < 0.05].copy()
    print(f"Candidate pool (sub_day_ratio < 5%): {len(candidates):,}")

    # Step 2: Normalize component scores
    candidates['score_volume'] = minmax_normalize(candidates['log_total_vol'])
    candidates['score_activity'] = minmax_normalize(candidates['days_active'])
    candidates['score_product_engagement'] = candidates['other_products_used'] / 2.0
    candidates['score_tenure'] = minmax_normalize(candidates['tenure_days'])
    candidates['penalty_sub_usage'] = minmax_normalize(candidates['sub_day_ratio'])

    # Step 3: Compute composite targeting score
    candidates['targeting_score'] = (
        0.30 * candidates['score_volume']
        + 0.25 * candidates['score_activity']
        + 0.20 * candidates['score_product_engagement']
        + 0.10 * candidates['score_tenure']
        - 0.15 * candidates['penalty_sub_usage']
    )

    # Rank and assign tiers
    candidates = candidates.sort_values('targeting_score', ascending=False).reset_index(drop=True)
    candidates['tier'] = 'Tier 3'
    candidates.loc[:1999, 'tier'] = 'Tier 2'
    candidates.loc[:499, 'tier'] = 'Tier 1'

    # Print summary
    print(f"\n{'='*60}")
    print("TARGETING TIER SUMMARY")
    print(f"{'='*60}")
    for tier in ['Tier 1', 'Tier 2', 'Tier 3']:
        t = candidates[candidates['tier'] == tier]
        print(f"\n{tier}: {len(t):,} merchants")
        print(f"  Avg targeting score:  {t['targeting_score'].mean():.3f}")
        print(f"  Avg total volume:     ${t['total_vol'].mean()/100:,.0f}")
        print(f"  Avg days active:      {t['days_active'].mean():.0f}")
        print(f"  Uses Checkout:        {t['uses_checkout'].mean()*100:.1f}%")
        print(f"  Uses Payment Link:    {t['uses_payment_link'].mean()*100:.1f}%")
        print(f"  Top industries:       "
              f"{', '.join(t['industry'].value_counts().head(3).index)}")

    return candidates


# =============================================================================
# 5. EXPORT TARGET LIST
# =============================================================================

def export_target_list(candidates, output_path='target_merchants.csv'):
    """Export Tier 1 + Tier 2 merchants as the campaign target list."""

    target = candidates[candidates['tier'].isin(['Tier 1', 'Tier 2'])].copy()
    target['total_vol_dollars'] = target['total_vol'] / 100

    output_cols = [
        'merchant', 'targeting_score', 'tier',
        'score_volume', 'score_activity', 'score_product_engagement', 'score_tenure',
        'industry', 'country', 'business_size',
        'total_vol_dollars', 'days_active',
        'uses_checkout', 'uses_payment_link',
        'uses_subscriptions', 'sub_share',
    ]
    target[output_cols].to_csv(output_path, index=False)
    print(f"\nTarget merchant list exported: {len(target):,} merchants -> {output_path}")

    return target


# =============================================================================
# 6. MAIN
# =============================================================================

if __name__ == '__main__':

    # Check files exist
    for f in [PAYMENTS_FILE, MERCHANTS_FILE]:
        if not os.path.exists(f):
            print(f"ERROR: File not found: '{f}'")
            print(f"  Current working directory: {os.getcwd()}")
            print(f"  Please update PAYMENTS_FILE / MERCHANTS_FILE at the top of this script,")
            print(f"  or copy the data files into the directory above.")
            exit(1)

    # Step 1
    print("=" * 60)
    print("STEP 1: DATA LOADING & PREPARATION")
    print("=" * 60)
    payments, merchants = load_and_prepare_data(PAYMENTS_FILE, MERCHANTS_FILE)

    # Step 2
    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)
    mf = create_merchant_features(payments, merchants)

    # Step 3
    print("\n" + "=" * 60)
    print("STEP 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    run_eda(mf, OUTPUT_DIR)

    # Step 4
    print("\n" + "=" * 60)
    print("STEP 4: SCORING & RANKING")
    print("=" * 60)
    candidates = score_and_rank_merchants(mf)

    # Step 5
    print("\n" + "=" * 60)
    print("STEP 5: EXPORT TARGET LIST")
    print("=" * 60)
    export_target_list(candidates, f'{OUTPUT_DIR}/target_merchants.csv')

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
