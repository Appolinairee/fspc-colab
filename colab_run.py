# Colab runner — FSPC v10 (union FE winner+henry + isotonic par-fold + spw)
import os, subprocess, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable,'-m','pip','install','-q','catboost','lightgbm','xgboost','optuna'],check=False)


# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # import os, sys, json, math, random, warnings, time
import numpy as np
import pandas as pd
import pathlib
warnings.filterwarnings('ignore')

SEED=42; N_FOLDS=5
DATA_DIR, OUT_DIR = './data', './output'
if os.path.isdir('/kaggle/input'):
    OUT_DIR='/kaggle/working/output'
    inp=pathlib.Path('/kaggle/input')
    for _ in range(60):
        hits=list(inp.rglob('Train.csv'))
        if hits: DATA_DIR=str(hits[0].parent); break
        time.sleep(5)
os.makedirs(OUT_DIR,exist_ok=True)
random.seed(SEED); np.random.seed(SEED)
TARGET='liquidity_stress_next_30d'; ID_COL='ID'
print('Python',sys.version.split()[0])

train_df=pd.read_csv(f'{DATA_DIR}/Train.csv')
test_df=pd.read_csv(f'{DATA_DIR}/Test.csv')
print('train',train_df.shape,'| test',test_df.shape)

import re, json, warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
def month_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    pattern = re.compile(r"^m([1-6])_(.+)$")
    groups: Dict[str, List[str]] = {}
    for col in df.columns:
        match = pattern.match(col)
        if not match:
            continue
        suffix = match.group(2)
        groups.setdefault(suffix, []).append(col)
    for suffix, cols in groups.items():
        groups[suffix] = sorted(cols, key=lambda c: int(pattern.match(c).group(1)), reverse=True)
    return groups


def add_monthly_summary_features(df: pd.DataFrame, monthly_groups: Dict[str, List[str]]) -> pd.DataFrame:
    feature_data: Dict[str, np.ndarray] = {}
    for suffix, cols in monthly_groups.items():
        values = df[cols].to_numpy(dtype=float)
        oldest = values[:, 0]
        newest = values[:, -1]
        mean = values.mean(axis=1)
        std = values.std(axis=1)
        min_ = values.min(axis=1)
        max_ = values.max(axis=1)
        median = np.median(values, axis=1)
        slope = np.polyfit(np.arange(values.shape[1]), values.T, deg=1)[0]
        recent_3 = values[:, -3:].mean(axis=1)
        old_3 = values[:, :3].mean(axis=1)
        non_zero = (values > 0).sum(axis=1)
        last_positive_month = np.where(
            (values > 0).any(axis=1),
            values.shape[1] - np.argmax(values[:, ::-1] > 0, axis=1),
            0,
        )
        zero_share = (values == 0).mean(axis=1)

        prefix = f"agg_{suffix}"
        feature_data[f"{prefix}_mean"] = mean
        feature_data[f"{prefix}_std"] = std
        feature_data[f"{prefix}_cv"] = std / (np.abs(mean) + EPS)
        feature_data[f"{prefix}_min"] = min_
        feature_data[f"{prefix}_max"] = max_
        feature_data[f"{prefix}_median"] = median
        feature_data[f"{prefix}_range"] = max_ - min_
        feature_data[f"{prefix}_newest"] = newest
        feature_data[f"{prefix}_oldest"] = oldest
        feature_data[f"{prefix}_newest_to_oldest_ratio"] = newest / (oldest + EPS)
        feature_data[f"{prefix}_recent3_to_old3_ratio"] = recent_3 / (old_3 + EPS)
        feature_data[f"{prefix}_recent3_minus_old3"] = recent_3 - old_3
        feature_data[f"{prefix}_slope"] = slope
        feature_data[f"{prefix}_non_zero_months"] = non_zero
        feature_data[f"{prefix}_zero_share"] = zero_share
        feature_data[f"{prefix}_last_positive_month_index"] = last_positive_month
    return pd.concat([df, pd.DataFrame(feature_data, index=df.index)], axis=1)


def add_cross_feature_ratios(df: pd.DataFrame) -> pd.DataFrame:
    feature_data: Dict[str, np.ndarray] = {}
    month_idx = range(1, 7)
    for i in month_idx:
        inflow = (
            df[f"m{i}_received_total_value"]
            + df[f"m{i}_deposit_total_value"]
            + df[f"m{i}_transfer_from_bank_total_value"]
        )
        outflow = (
            df[f"m{i}_withdraw_total_value"]
            + df[f"m{i}_mm_send_total_value"]
            + df[f"m{i}_paybill_total_value"]
            + df[f"m{i}_merchantpay_total_value"]
        )
        feature_data[f"m{i}_inflow_total"] = inflow
        feature_data[f"m{i}_outflow_total"] = outflow
        feature_data[f"m{i}_net_cashflow"] = inflow - outflow
        feature_data[f"m{i}_inflow_to_outflow_ratio"] = inflow / (outflow + EPS)
        feature_data[f"m{i}_withdraw_to_balance_ratio"] = df[f"m{i}_withdraw_total_value"] / (
            df[f"m{i}_daily_avg_bal"] + EPS
        )
        feature_data[f"m{i}_deposit_to_withdraw_ratio"] = df[f"m{i}_deposit_total_value"] / (
            df[f"m{i}_withdraw_total_value"] + EPS
        )
        feature_data[f"m{i}_received_to_send_ratio"] = df[f"m{i}_received_total_value"] / (
            df[f"m{i}_mm_send_total_value"] + EPS
        )
        feature_data[f"m{i}_merchantpay_to_paybill_ratio"] = df[f"m{i}_merchantpay_total_value"] / (
            df[f"m{i}_paybill_total_value"] + EPS
        )
        feature_data[f"m{i}_avg_withdraw_amt"] = df[f"m{i}_withdraw_total_value"] / (df[f"m{i}_withdraw_volume"] + EPS)
        feature_data[f"m{i}_avg_deposit_amt"] = df[f"m{i}_deposit_total_value"] / (df[f"m{i}_deposit_volume"] + EPS)
        feature_data[f"m{i}_avg_received_amt"] = df[f"m{i}_received_total_value"] / (df[f"m{i}_received_volume"] + EPS)
        feature_data[f"m{i}_avg_send_amt"] = df[f"m{i}_mm_send_total_value"] / (df[f"m{i}_mm_send_volume"] + EPS)
        feature_data[f"m{i}_activity_intensity"] = (
            df[f"m{i}_paybill_volume"]
            + df[f"m{i}_merchantpay_volume"]
            + df[f"m{i}_transfer_from_bank_volume"]
            + df[f"m{i}_mm_send_volume"]
            + df[f"m{i}_received_volume"]
            + df[f"m{i}_deposit_volume"]
            + df[f"m{i}_withdraw_volume"]
        )

    temp = pd.DataFrame(feature_data, index=df.index)
    feature_data["agg_total_inflow_6m"] = temp[[f"m{i}_inflow_total" for i in month_idx]].sum(axis=1)
    feature_data["agg_total_outflow_6m"] = temp[[f"m{i}_outflow_total" for i in month_idx]].sum(axis=1)
    feature_data["agg_total_net_cashflow_6m"] = temp[[f"m{i}_net_cashflow" for i in month_idx]].sum(axis=1)
    feature_data["agg_inflow_to_outflow_6m"] = feature_data["agg_total_inflow_6m"] / (
        feature_data["agg_total_outflow_6m"] + EPS
    )
    feature_data["agg_activity_6m"] = temp[[f"m{i}_activity_intensity" for i in month_idx]].sum(axis=1)
    feature_data["agg_activity_recent3_to_old3"] = temp[[f"m{i}_activity_intensity" for i in [1, 2, 3]]].sum(axis=1) / (
        temp[[f"m{i}_activity_intensity" for i in [4, 5, 6]]].sum(axis=1) + EPS
    )
    feature_data["agg_balance_recent3_to_old3"] = df[[f"m{i}_daily_avg_bal" for i in [1, 2, 3]]].mean(axis=1) / (
        df[[f"m{i}_daily_avg_bal" for i in [4, 5, 6]]].mean(axis=1) + EPS
    )
    feature_data["agg_withdraw_recent3_to_old3"] = df[[f"m{i}_withdraw_total_value" for i in [1, 2, 3]]].sum(axis=1) / (
        df[[f"m{i}_withdraw_total_value" for i in [4, 5, 6]]].sum(axis=1) + EPS
    )
    feature_data["agg_deposit_recent3_to_old3"] = df[[f"m{i}_deposit_total_value" for i in [1, 2, 3]]].sum(axis=1) / (
        df[[f"m{i}_deposit_total_value" for i in [4, 5, 6]]].sum(axis=1) + EPS
    )
    feature_data["agg_received_recent3_to_old3"] = df[[f"m{i}_received_total_value" for i in [1, 2, 3]]].sum(axis=1) / (
        df[[f"m{i}_received_total_value" for i in [4, 5, 6]]].sum(axis=1) + EPS
    )
    feature_data["agg_send_recent3_to_old3"] = df[[f"m{i}_mm_send_total_value" for i in [1, 2, 3]]].sum(axis=1) / (
        df[[f"m{i}_mm_send_total_value" for i in [4, 5, 6]]].sum(axis=1) + EPS
    )
    feature_data["agg_paycheck_to_pressure_ratio"] = (
        feature_data["agg_total_inflow_6m"] + df["arpu"] * 6
    ) / (feature_data["agg_total_outflow_6m"] + EPS)
    return pd.concat([df, pd.DataFrame(feature_data, index=df.index)], axis=1)


def add_entropy_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_data: Dict[str, np.ndarray] = {}
    tx_types = ["paybill", "merchantpay", "transfer_from_bank", "mm_send", "received", "deposit", "withdraw"]
    for i in range(1, 7):
        values = df[[f"m{i}_{tx}_volume" for tx in tx_types]].to_numpy(dtype=float)
        probs = values / (values.sum(axis=1, keepdims=True) + EPS)
        feature_data[f"m{i}_tx_entropy"] = -(probs * np.log(probs + EPS)).sum(axis=1)
        feature_data[f"m{i}_tx_diversity"] = (values > 0).sum(axis=1)

    temp = pd.DataFrame(feature_data, index=df.index)
    entropy_cols = [f"m{i}_tx_entropy" for i in range(1, 7)]
    diversity_cols = [f"m{i}_tx_diversity" for i in range(1, 7)]
    feature_data["agg_tx_entropy_mean"] = temp[entropy_cols].mean(axis=1)
    feature_data["agg_tx_entropy_slope"] = np.polyfit(np.arange(6), temp[entropy_cols].to_numpy(dtype=float).T, deg=1)[0]
    feature_data["agg_tx_diversity_mean"] = temp[diversity_cols].mean(axis=1)
    feature_data["agg_tx_diversity_recent3_to_old3"] = temp[[f"m{i}_tx_diversity" for i in [1, 2, 3]]].mean(axis=1) / (
        temp[[f"m{i}_tx_diversity" for i in [4, 5, 6]]].mean(axis=1) + EPS
    )
    return pd.concat([df, pd.DataFrame(feature_data, index=df.index)], axis=1)


def add_behavioral_shift_features(df: pd.DataFrame, monthly_groups: Dict[str, List[str]]) -> pd.DataFrame:
    feature_data: Dict[str, np.ndarray] = {}
    focus_suffixes = [
        "daily_avg_bal",
        "deposit_total_value",
        "withdraw_total_value",
        "received_total_value",
        "mm_send_total_value",
        "paybill_total_value",
        "merchantpay_total_value",
        "activity_intensity",
        "net_cashflow",
        "inflow_total",
        "outflow_total",
        "tx_entropy",
        "tx_diversity",
    ]
    for suffix in focus_suffixes:
        if suffix not in monthly_groups:
            continue
        values = df[monthly_groups[suffix]].to_numpy(dtype=float)
        deltas = np.diff(values, axis=1)
        prefix = f"shift_{suffix}"
        feature_data[f"{prefix}_max_drop"] = deltas.min(axis=1)
        feature_data[f"{prefix}_max_jump"] = deltas.max(axis=1)
        feature_data[f"{prefix}_drop_count"] = (deltas < 0).sum(axis=1)
        feature_data[f"{prefix}_jump_count"] = (deltas > 0).sum(axis=1)
        feature_data[f"{prefix}_sign_changes"] = np.sum(np.sign(deltas[:, 1:]) != np.sign(deltas[:, :-1]), axis=1)
        feature_data[f"{prefix}_recent_volatility"] = values[:, -3:].std(axis=1)
        feature_data[f"{prefix}_old_volatility"] = values[:, :3].std(axis=1)
        feature_data[f"{prefix}_recent_to_old_volatility"] = feature_data[f"{prefix}_recent_volatility"] / (
            feature_data[f"{prefix}_old_volatility"] + EPS
        )
        feature_data[f"{prefix}_latest_gap_from_mean"] = values[:, -1] - values.mean(axis=1)
        feature_data[f"{prefix}_drawdown_from_peak"] = values[:, -1] - values.max(axis=1)
        feature_data[f"{prefix}_distance_from_floor"] = values[:, -1] - values.min(axis=1)

    recent_balance = df["m1_daily_avg_bal"].to_numpy(dtype=float)
    recent_outflow = df["m1_outflow_total"].to_numpy(dtype=float)
    recent_inflow = df["m1_inflow_total"].to_numpy(dtype=float)
    recent_net = df[[f"m{i}_net_cashflow" for i in range(1, 7)]].to_numpy(dtype=float)
    recent_balances = df[[f"m{i}_daily_avg_bal" for i in range(1, 7)]].to_numpy(dtype=float)
    zero_balance = (recent_balances <= 0).astype(int)
    pressure_flag = (recent_outflow > recent_inflow).astype(int)
    negative_cashflow = (recent_net < 0).astype(int)

    feature_data["agg_negative_cashflow_months"] = negative_cashflow.sum(axis=1)
    feature_data["agg_recent_negative_cashflow_months"] = negative_cashflow[:, :3].sum(axis=1)
    feature_data["agg_balance_pressure_months"] = (
        df[[f"m{i}_withdraw_to_balance_ratio" for i in range(1, 7)]].to_numpy(dtype=float) > 1
    ).sum(axis=1)
    feature_data["agg_zero_balance_months"] = zero_balance.sum(axis=1)
    feature_data["agg_recent_pressure_flag"] = pressure_flag
    feature_data["agg_recent_balance_buffer"] = recent_balance / (recent_outflow + EPS)
    feature_data["agg_recent_net_to_balance"] = df["m1_net_cashflow"].to_numpy(dtype=float) / (recent_balance + EPS)
    feature_data["agg_recent_inflow_minus_outflow"] = recent_inflow - recent_outflow
    return pd.concat([df, pd.DataFrame(feature_data, index=df.index)], axis=1)


def add_v3_features(df: pd.DataFrame) -> pd.DataFrame:
    feature_data: Dict[str, np.ndarray] = {}
    balance = df[[f"m{i}_daily_avg_bal" for i in range(1, 7)]].to_numpy(dtype=float)
    inflow = df[[f"m{i}_inflow_total" for i in range(1, 7)]].to_numpy(dtype=float)
    outflow = df[[f"m{i}_outflow_total" for i in range(1, 7)]].to_numpy(dtype=float)
    net = df[[f"m{i}_net_cashflow" for i in range(1, 7)]].to_numpy(dtype=float)
    withdraw_ratio = df[[f"m{i}_withdraw_to_balance_ratio" for i in range(1, 7)]].to_numpy(dtype=float)
    activity = df[[f"m{i}_activity_intensity" for i in range(1, 7)]].to_numpy(dtype=float)

    feature_data["v3_balance_drawdown_pct"] = (balance[:, -1] - balance.max(axis=1)) / (np.abs(balance.max(axis=1)) + EPS)
    feature_data["v3_balance_floor_to_peak_ratio"] = balance.min(axis=1) / (balance.max(axis=1) + EPS)
    feature_data["v3_recent3_balance_min"] = balance[:, -3:].min(axis=1)
    feature_data["v3_recent3_balance_mean"] = balance[:, -3:].mean(axis=1)
    feature_data["v3_recent3_balance_std"] = balance[:, -3:].std(axis=1)
    feature_data["v3_recent3_cashflow_sum"] = net[:, -3:].sum(axis=1)
    feature_data["v3_recent3_cashflow_mean"] = net[:, -3:].mean(axis=1)
    feature_data["v3_recent3_negative_cashflow_streak"] = (net[:, -3:] < 0).sum(axis=1)
    feature_data["v3_recent3_inflow_to_outflow"] = inflow[:, -3:].sum(axis=1) / (outflow[:, -3:].sum(axis=1) + EPS)
    feature_data["v3_recent3_balance_to_outflow"] = balance[:, -3:].mean(axis=1) / (outflow[:, -3:].mean(axis=1) + EPS)
    feature_data["v3_recent3_pressure_share"] = (withdraw_ratio[:, -3:] > 1).mean(axis=1)
    feature_data["v3_pressure_acceleration"] = withdraw_ratio[:, -3:].mean(axis=1) - withdraw_ratio[:, :3].mean(axis=1)
    feature_data["v3_activity_drop_pct"] = (
        activity[:, -3:].mean(axis=1) - activity[:, :3].mean(axis=1)
    ) / (activity[:, :3].mean(axis=1) + EPS)
    feature_data["v3_inflow_drop_pct"] = (
        inflow[:, -3:].mean(axis=1) - inflow[:, :3].mean(axis=1)
    ) / (inflow[:, :3].mean(axis=1) + EPS)
    feature_data["v3_outflow_rise_pct"] = (
        outflow[:, -3:].mean(axis=1) - outflow[:, :3].mean(axis=1)
    ) / (outflow[:, :3].mean(axis=1) + EPS)
    feature_data["v3_latest_balance_vs_arpu"] = df["m1_daily_avg_bal"].to_numpy(dtype=float) / (
        df["arpu"].to_numpy(dtype=float) + EPS
    )
    feature_data["v3_latest_outflow_vs_arpu"] = df["m1_outflow_total"].to_numpy(dtype=float) / (
        df["arpu"].to_numpy(dtype=float) + EPS
    )
    feature_data["v3_latest_inflow_vs_arpu"] = df["m1_inflow_total"].to_numpy(dtype=float) / (
        df["arpu"].to_numpy(dtype=float) + EPS
    )
    feature_data["v3_recent_bill_stop_flag"] = (
        (df["m1_paybill_volume"].to_numpy(dtype=float) == 0)
        & (df[[f"m{i}_paybill_volume" for i in [4, 5, 6]]].sum(axis=1).to_numpy(dtype=float) > 0)
    ).astype(int)
    feature_data["v3_recent_merchant_stop_flag"] = (
        (df["m1_merchantpay_volume"].to_numpy(dtype=float) == 0)
        & (df[[f"m{i}_merchantpay_volume" for i in [4, 5, 6]]].sum(axis=1).to_numpy(dtype=float) > 0)
    ).astype(int)
    feature_data["v3_recent_deposit_stop_flag"] = (
        (df["m1_deposit_volume"].to_numpy(dtype=float) == 0)
        & (df[[f"m{i}_deposit_volume" for i in [4, 5, 6]]].sum(axis=1).to_numpy(dtype=float) > 0)
    ).astype(int)
    feature_data["v3_recent_received_stop_flag"] = (
        (df["m1_received_volume"].to_numpy(dtype=float) == 0)
        & (df[[f"m{i}_received_volume" for i in [4, 5, 6]]].sum(axis=1).to_numpy(dtype=float) > 0)
    ).astype(int)
    feature_data["v3_paycheck_pressure_combo"] = df["agg_paycheck_to_pressure_ratio"].to_numpy(dtype=float) * (
        1.0 / (df["agg_recent_balance_buffer"].to_numpy(dtype=float) + EPS)
    )
    return pd.concat([df, pd.DataFrame(feature_data, index=df.index)], axis=1)


def engineer_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    combined = pd.concat(
        [train_df.assign(_dataset="train"), test_df.assign(_dataset="test")],
        axis=0,
        ignore_index=True,
    )
    monthly_groups = month_columns(combined)
    combined = add_monthly_summary_features(combined, monthly_groups)
    combined = add_cross_feature_ratios(combined)
    monthly_groups = month_columns(combined)
    combined = add_entropy_features(combined)
    monthly_groups = month_columns(combined)
    combined = add_behavioral_shift_features(combined, monthly_groups)
    combined = add_v3_features(combined)

    categorical_cols = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    for col in categorical_cols:
        combined[col] = combined[col].astype("category")

    train_fe = combined.loc[combined["_dataset"] == "train"].drop(columns=["_dataset"]).reset_index(drop=True)
    test_fe = combined.loc[combined["_dataset"] == "test"].drop(columns=["_dataset"]).reset_index(drop=True)

    feature_cols = [c for c in train_fe.columns if c not in {TARGET, ID_COL}]
    numeric_cols = train_fe[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return train_fe, test_fe, numeric_cols, categorical_cols

# === adaptation : engineer_features du winner ===
EPS=1e-6
train_fe,test_fe,numeric_cols,categorical_cols=engineer_features(train_df,test_df)
print('engineered:',train_fe.shape,test_fe.shape)
print('numeric:',len(numeric_cols),'cat:',categorical_cols)
feature_cols=[c for c in train_fe.columns if c not in {TARGET,ID_COL}]
X_train=train_fe[feature_cols]; X_test=test_fe[feature_cols]
y=train_df[TARGET].values.astype(int)
cat_cols=[c for c in categorical_cols if c in X_train.columns]
print('X_train',X_train.shape,'| X_test',X_test.shape,'| cat_cols',cat_cols)

# ================= HENRY FE (union) =================
"""
Feature Engineering Module — v2.2 (Production Grade)
======================================================

Project     : AI4EAC Liquidity Stress Early Warning Prediction
Task        : Binary classification — predict P(liquidity stress within 30 days)
Metrics     : Log Loss (60%) + ROC-AUC (40%)
Data        : 6-month mobile money panel — 40,000 customers × 226 raw columns
              226 raw columns → ~620+ engineered features

Changelog v2.2
--------------
FEATURE EXPANSION 1 — Volume & Highest-Amount Cache
  _build_cache() previously only built temporal arrays on total_value columns.
  The dataset has four suffixes per group per month: total_value, volume
  (transaction count), highest_amount, and unique-entity count. Trend,
  recency, momentum, volatility, and acceleration features were only computed
  on monetary value — missing the frequency dimension entirely.
  Fix: _build_cache() now builds three parallel caches per group:
    - {g}        : total_value (monetary, existing)
    - {g}_vol    : volume (transaction count, NEW)
    - {g}_hi     : highest_amount (transaction size extremes, NEW)
  All existing feature blocks (_temporal_aggregations, _trend_features,
  _recency_features, _momentum_features, _volatility_features,
  _acceleration_features, _consistency_features, _activity_features,
  _peak_intensity_features) automatically pick up the new cache entries
  because they iterate over cache.items(). No changes needed in those
  functions — the architecture was already modular enough.
  Expected feature count increase: +180 to +220 features.

FEATURE EXPANSION 2 — Value-Volume Ratio Features (NEW Block 21)
  _value_volume_ratio_features(): computes value-per-transaction (avg txn size)
  and its 6-month trend for each transaction group.
  Financial rationale: a customer whose deposit value stays constant but
  deposit volume drops is making fewer, larger deposits — a behavioural shift
  that signals income irregularity or cash-out pressure. This signal is
  orthogonal to both pure value and pure volume features.
  Adds ~14 features (2 per group × 7 groups).

FEATURE EXPANSION 3 — Unique Entity Features (NEW Block 22)
  _unique_entity_features(): tracks unique agents, merchants, recipients,
  senders, companies, banks per group across M1–M6.
  Financial rationale: network contraction (fewer unique counterparties)
  precedes financial stress. A customer who previously used 5 agents for
  cash deposits but is now using 1 has reduced their financial mobility.
  The declining unique-entity trend is a leading indicator.
  Adds ~21 features (3 per group × 7 groups).

FEATURE EXPANSION 4 — Volume-Based Cashflow Features (NEW Block 23)
  _volume_cashflow_features(): aggregates transaction counts across inflow
  and outflow groups monthly to compute volume-slope, volume-momentum,
  and inflow/outflow volume divergence.
  Financial rationale: customers often reduce transaction frequency before
  reducing transaction value — frequency decline is an earlier warning signal
  than value decline.
  Adds ~6 features.

FEATURE EXPANSION 5 — Extended Winsorisation
  Added new volume-ratio features to WINSORISE_FEATURES list:
    - deposit_vol_recency_ratio: extreme values when deposit count spikes
    - withdraw_vol_recency_ratio: extreme values when withdrawal count spikes
    - avg_txn_size_withdraw: can reach extreme values for large infrequent ATM
  These were identified as likely outlier-prone by domain analysis of the
  volume-to-value ratio distributions on sparse binary transaction data.

FEATURE EXPANSION 6 — Extended Log-Transformed Layer
  Added volume cache to log-transformed layer (_temporal_aggregations,
  _trend_features, _recency_features on log1p(volume)).
  Rationale: transaction counts are right-skewed (most customers have
  zero or 1–2 transactions per month; a few have 30+). Log-transforming
  count data improves split quality in tree models and linear separability
  for LogisticRegression.

ARCHITECTURE NOTE — Why existing blocks required no changes
  The cache-driven architecture means _temporal_aggregations(cache) iterates
  over ALL cache keys. Adding 'deposit_vol' and 'deposit_hi' to the cache
  automatically produces deposit_vol_mean, deposit_vol_std, deposit_hi_mean,
  etc. — without touching those functions. This is the payoff of the modular
  design. Any future feature type (e.g. unique-entity counts) follows the
  same pattern: add to _build_cache(), everything else is automatic.

Changelog v2.1
--------------
BUG 1 — CRITICAL: Duplicate 'age' column
  Fix: removed age re-creation from _categorical_features().

BUG 2 — CRITICAL: activity_rate duplicates x_90_d_activity_rate
  Fix: removed activity_rate from _categorical_features().

BUG 3 — MODERATE: _recency_features log suffix creates duplicate keys
  Fix: log-of-ratio only computed when suffix == "".

BUG 4 — MODERATE: _zero_indicators must run on raw df before concat
  Confirmed: called on raw df. Added docstring note to prevent regression.

BUG 5 — MINOR: earning_pattern_encoded non-deterministic ordering
  Fix: sorted() applied before enumeration.

Design Principles
-----------------
1.  CV-SAFE — zero leakage. Every feature derived exclusively from historical
    columns (M1–M6). Target never touches feature computation.
2.  NULL = ZERO — per competition spec, null means no activity. All nulls
    filled with 0 before feature computation.
3.  M1 IS GROUND TRUTH — most recent month is the primary anchor.
4.  WINSORISATION — 99th-pct clip on known outlier-prone features.
5.  TREE-FRIENDLY & LINEAR-FRIENDLY — log transforms applied on skewed
    monetary and count distributions. StandardScaler applied downstream
    in PreprocessingPipeline for LogReg/TabNet (not here).
6.  SHAP-EVIDENCED — every feature block justified by SHAP or domain logic.
7.  DETERMINISTIC — no random operations. Same input → identical output.
8.  MODULAR — each feature family is isolated. Adding a feature block
    requires one line in build_features(). Removing requires one line.

Feature Families (23 blocks)
------------------------------
RAW SIGNAL LAYER (value-based, existing)
  Block 01  _temporal_aggregations     — mean/std/min/max per group (value + vol + hi)
  Block 02  _trend_features            — OLS slope + simple trend (value + vol + hi)
  Block 03  _momentum_features         — 1-month delta (value + vol + hi)
  Block 04  _acceleration_features     — change-of-momentum (value + vol + hi)
  Block 05  _volatility_features       — CV + recent/past std ratio (value + vol + hi)
  Block 06  _consistency_features      — inverse-CV stability (value + vol + hi)
  Block 07  _activity_features         — months active, zero-streak, switch rate
  Block 08  _recency_features          — M1–M3 / M4–M6 ratio (value + vol + hi)
  Block 09  _peak_intensity_features   — max/mean ratio (value + vol + hi)

BALANCE INTELLIGENCE LAYER
  Block 10  _balance_features          — trend, slope, CV, range, recovery
  Block 11  _drawdown_features         — peak-to-trough drawdown
  Block 12  _balance_pressure_features — balance vs spending obligations

CASHFLOW INTELLIGENCE LAYER
  Block 13  _cashflow_features         — net flow, ratios, cumulative 6m
  Block 14  _cashflow_slope_features   — monthly net cashflow OLS slope
  Block 15  _cashflow_volatility       — std of monthly net cashflow
  Block 23  _volume_cashflow_features  — frequency-based cashflow trends (NEW)

P2P & BANKING LAYER
  Block 16  _p2p_features              — send/receive ratio, net P2P
  Block 17  _banking_features          — bank transfer trend, ARPU-relative

INTERACTION LAYER (SHAP-evidenced)
  Block 18  _interaction_features      — balance_trend×balance_level,
                                         deposit_recency×balance,
                                         withdraw_recency×spend_ratio

ENCODING & INDICATOR LAYER
  Block 19  _categorical_features      — ordinal encode segment/earning_pattern
  Block 20  _zero_indicators           — binary sparsity flags

VALUE-VOLUME INTELLIGENCE LAYER (NEW)
  Block 21  _value_volume_ratio_features — avg txn size + size trend per group
  Block 22  _unique_entity_features      — unique agents/merchants/recipients

LOG-TRANSFORMED LAYER
  Blocks 01,02,05,03,08 on log1p(total_value) + log1p(volume)
"""



import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

TARGET   : str       = "liquidity_stress_next_30d"
ID_COL   : str       = "ID"
EPS      : float     = 1e-6

MONTHS   : List[str] = ["m1", "m2", "m3", "m4", "m5", "m6"]

# 7 transaction categories — direction annotated for cashflow logic
INFLOW_GROUPS  : List[str] = ["deposit", "received", "transfer_from_bank"]
OUTFLOW_GROUPS : List[str] = ["withdraw", "merchantpay", "paybill", "mm_send"]
ALL_GROUPS     : List[str] = INFLOW_GROUPS + OUTFLOW_GROUPS

# Column suffixes present in the raw dataset
VALUE_SUFFIX      : str = "total_value"
VOLUME_SUFFIX     : str = "volume"
HIGHEST_AMT_SUFFIX: str = "highest_amount"

# Unique-entity column suffix per group (from data dictionary)
ENTITY_SUFFIX_MAP : Dict[str, str] = {
    "deposit"            : "agents",
    "withdraw"           : "agents",
    "mm_send"            : "recipients",
    "received"           : "senders",
    "merchantpay"        : "merchants",
    "paybill"            : "companies",
    "transfer_from_bank" : "banks",
}

# Features known to produce extreme outliers → winsorise at 99th pct
# Extended in v2.2 to include volume-ratio features
WINSORISE_FEATURES : List[str] = [
    # v2.1 originals (monetary ratios)
    "withdraw_recency_ratio",
    "withdraw_recency_ratio_log",
    "net_flow_ratio",
    "balance_to_spend_pressure",
    # v2.2 additions (volume ratios and size features)
    "deposit_vol_recency_ratio",
    "withdraw_vol_recency_ratio",
    "mm_send_vol_recency_ratio",
    "avg_txn_size_withdraw",
    "avg_txn_size_withdraw_trend",
    "avg_txn_size_mm_send",
]

WINSORISE_PERCENTILE : float = 99.0

# Segment value tier — ordered for ordinal encoding
SEGMENT_ORDER : Dict[str, int] = {"LVC": 0, "MVC": 1, "HVC": 2}

# Raw columns that already exist in df — never re-create in feature blocks
_RAW_PASSTHROUGH_COLS = {
    "age",
    "x_90_d_activity_rate",
    "arpu",
}


# ─────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master feature engineering pipeline — v2.2.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input dataframe — train or test. Must contain the M1–M6 columns
        defined in the competition data dictionary. Target column
        (liquidity_stress_next_30d) is preserved if present; never used
        in feature computation.

    Returns
    -------
    pd.DataFrame
        Original columns + all engineered features (~620+ columns).
        Ready for split_features_target() → preprocessing → model training.

    Notes
    -----
    - Call on train and test separately. Fully stateless — no fitting.
    - Winsorisation uses percentiles computed on the passed DataFrame.
      In production, fit percentiles on train only. For competition, per-
      split clipping is acceptable (applied inside CV folds).
    - _zero_indicators() MUST be called on raw df BEFORE concat. Do not move.
    - Cache keys follow naming convention:
        {group}      → total_value cache  (e.g. "deposit")
        {group}_vol  → volume cache       (e.g. "deposit_vol")
        {group}_hi   → highest_amt cache  (e.g. "deposit_hi")
    """
    df = df.copy()

    # ── Step 1: Fill nulls — null = zero activity per competition spec ───
    df = _fill_nulls(df)

    # ── Step 2: Build raw and log-transformed caches ─────────────────────
    # v2.2: _build_cache() now returns value + volume + highest_amount caches
    raw_cache = _build_cache(df)

    log_df    = _apply_log_transform(df.copy())
    log_cache = _build_cache(log_df)
    # Note: log_cache will have _vol entries from log1p(volume) — intentional.
    # log1p(volume) is interpretable: log-counts are standard in econometrics.

    # ── Step 3: Compute all feature blocks ───────────────────────────────
    feature_blocks: Dict[str, np.ndarray | pd.Series] = {}

    # RAW SIGNAL LAYER
    # All blocks automatically process value + volume + highest_amt caches
    # because they iterate over cache.items() — no per-block changes needed.
    feature_blocks.update(_temporal_aggregations(raw_cache))
    feature_blocks.update(_trend_features(raw_cache))
    feature_blocks.update(_momentum_features(raw_cache))
    feature_blocks.update(_acceleration_features(raw_cache))
    feature_blocks.update(_volatility_features(raw_cache))
    feature_blocks.update(_consistency_features(raw_cache))
    feature_blocks.update(_activity_features(raw_cache))
    feature_blocks.update(_recency_features(raw_cache))
    feature_blocks.update(_peak_intensity_features(raw_cache))

    # BALANCE INTELLIGENCE LAYER
    feature_blocks.update(_balance_features(df))
    feature_blocks.update(_drawdown_features(df))
    feature_blocks.update(_balance_pressure_features(df, raw_cache))

    # CASHFLOW INTELLIGENCE LAYER
    feature_blocks.update(_cashflow_features(raw_cache))
    feature_blocks.update(_cashflow_slope_features(df, raw_cache))
    feature_blocks.update(_cashflow_volatility(df, raw_cache))
    feature_blocks.update(_volume_cashflow_features(df))      # NEW Block 23

    # P2P & BANKING LAYER
    feature_blocks.update(_p2p_features(raw_cache))
    feature_blocks.update(_banking_features(df, raw_cache))

    # INTERACTION LAYER (SHAP-evidenced)
    feature_blocks.update(_interaction_features(df, raw_cache, feature_blocks))

    # ENCODING LAYER
    feature_blocks.update(_categorical_features(df))

    # ZERO INDICATOR LAYER
    # CRITICAL: called on raw df BEFORE concat — flags raw column sparsity only
    feature_blocks.update(_zero_indicators(df))

    # VALUE-VOLUME INTELLIGENCE LAYER (NEW v2.2)
    feature_blocks.update(_value_volume_ratio_features(raw_cache))   # Block 21
    feature_blocks.update(_unique_entity_features(df))               # Block 22

    # LOG-TRANSFORMED LAYER
    # v2.2: log_cache now includes _vol entries → log-volume features auto-generated
    feature_blocks.update(_temporal_aggregations(log_cache, suffix="_log"))
    feature_blocks.update(_trend_features(log_cache,        suffix="_log"))
    feature_blocks.update(_volatility_features(log_cache,   suffix="_log"))
    feature_blocks.update(_momentum_features(log_cache,     suffix="_log"))
    feature_blocks.update(_recency_features(log_cache,      suffix="_log"))

    # ── Step 4: Assemble, validate, clean ────────────────────────────────
    feature_df = pd.DataFrame(feature_blocks, index=df.index)
    _validate_no_leakage(feature_df)
    feature_df = _clean_features(feature_df)

    # ── Step 5: Winsorise extreme features ───────────────────────────────
    feature_df = _winsorise(feature_df, WINSORISE_FEATURES, WINSORISE_PERCENTILE)

    # ── Step 6: Concat and deduplicate ───────────────────────────────────
    result = pd.concat([df, feature_df], axis=1)

    # Safety net: duplicate columns must never appear in production.
    # If this warning fires, a feature block is re-creating a raw column.
    n_before = result.shape[1]
    result = result.loc[:, ~result.columns.duplicated(keep="first")]
    n_after = result.shape[1]

    if n_before != n_after:
        import warnings
        warnings.warn(
            f"[feature_engineering] WARNING: {n_before - n_after} duplicate "
            f"column(s) dropped after concat. Check feature blocks for "
            f"raw column re-creation.",
            stacklevel=2,
        )

    print(f"[feature_engineering] Raw columns   : {df.shape[1]}")
    print(f"[feature_engineering] Features built: {feature_df.shape[1]}")
    print(f"[feature_engineering] Total columns : {result.shape[1]}")

    return result


def split_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Separate feature matrix from target vector.

    Returns (X, y). y is None if target column is absent (test set).
    """
    drop_cols = [c for c in [TARGET, ID_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET].astype(int) if TARGET in df.columns else None
    return X, y


def get_feature_names(df: pd.DataFrame) -> List[str]:
    """Return list of feature column names (excludes ID and target)."""
    return [c for c in df.columns if c not in (TARGET, ID_COL)]


# ─────────────────────────────────────────────────────────────
# PREPROCESSING UTILITIES
# ─────────────────────────────────────────────────────────────

def _fill_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill nulls per competition spec: null = zero activity.
    Only fills numeric columns that are not the target or ID.
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    fill_cols    = [c for c in numeric_cols if c not in (TARGET, ID_COL)]
    df[fill_cols] = df[fill_cols].fillna(0)
    return df


def _apply_log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p to monetary and count columns.

    v2.2 extension: volume columns are now also log-transformed.
    Transaction counts are right-skewed (most=0, few=30+). Log1p(count)
    improves split quality in trees and linear separability for LogReg.

    Monetary columns: total_value, highest_amount
    Count columns: volume (NEW in v2.2)
    """
    for col in df.columns:
        if any(s in col for s in (VALUE_SUFFIX, "highest_amount", VOLUME_SUFFIX)):
            df[col] = np.log1p(df[col].clip(lower=0))
    return df


def _build_cache(df: pd.DataFrame) -> Dict:
    """
    Pre-compute per-group temporal arrays to avoid redundant column lookups.

    v2.2 CHANGE: builds three parallel caches per transaction group:

    Cache key convention:
      {group}      → total_value array  (e.g. cache["deposit"])
      {group}_vol  → volume array       (e.g. cache["deposit_vol"])
      {group}_hi   → highest_amt array  (e.g. cache["deposit_hi"])

    Each cache entry stores:
        data   : (n_rows × n_months) array of monthly values
        cols   : column names (for debugging)
        sum    : 6-month total
        mean   : 6-month mean
        std    : 6-month std
        min    : 6-month min
        max    : 6-month max
        recent : M1 value (most recent, primary signal)
        old    : M6 value (oldest, baseline)

    Design decision: all feature blocks iterate over cache.items(), so
    adding new cache entries automatically propagates new features through
    all existing feature blocks. No per-block changes needed.

    Naming safety: the _vol and _hi suffixes on cache keys produce feature
    names like 'deposit_vol_mean', 'deposit_hi_trend_slope' — these do not
    collide with any existing feature names or raw column names.
    """
    cache = {}

    for g in ALL_GROUPS:

        # ── total_value cache (monetary, existing) ────────────────────
        val_cols = [
            f"{m}_{g}_{VALUE_SUFFIX}"
            for m in MONTHS
            if f"{m}_{g}_{VALUE_SUFFIX}" in df.columns
        ]
        if val_cols:
            data = df[val_cols].values.astype(float)
            cache[g] = {
                "data"   : data,
                "cols"   : val_cols,
                "sum"    : data.sum(axis=1),
                "mean"   : data.mean(axis=1),
                "std"    : data.std(axis=1),
                "min"    : data.min(axis=1),
                "max"    : data.max(axis=1),
                "recent" : data[:, 0],
                "old"    : data[:, -1],
            }

        # ── volume cache (transaction count, NEW in v2.2) ─────────────
        vol_cols = [
            f"{m}_{g}_{VOLUME_SUFFIX}"
            for m in MONTHS
            if f"{m}_{g}_{VOLUME_SUFFIX}" in df.columns
        ]
        if vol_cols:
            vdata = df[vol_cols].values.astype(float)
            cache[f"{g}_vol"] = {
                "data"   : vdata,
                "cols"   : vol_cols,
                "sum"    : vdata.sum(axis=1),
                "mean"   : vdata.mean(axis=1),
                "std"    : vdata.std(axis=1),
                "min"    : vdata.min(axis=1),
                "max"    : vdata.max(axis=1),
                "recent" : vdata[:, 0],
                "old"    : vdata[:, -1],
            }

        # ── highest_amount cache (transaction size extremes, NEW v2.2) ─
        hi_cols = [
            f"{m}_{g}_{HIGHEST_AMT_SUFFIX}"
            for m in MONTHS
            if f"{m}_{g}_{HIGHEST_AMT_SUFFIX}" in df.columns
        ]
        if hi_cols:
            hdata = df[hi_cols].values.astype(float)
            cache[f"{g}_hi"] = {
                "data"   : hdata,
                "cols"   : hi_cols,
                "sum"    : hdata.sum(axis=1),
                "mean"   : hdata.mean(axis=1),
                "std"    : hdata.std(axis=1),
                "min"    : hdata.min(axis=1),
                "max"    : hdata.max(axis=1),
                "recent" : hdata[:, 0],
                "old"    : hdata[:, -1],
            }

    return cache


# ─────────────────────────────────────────────────────────────
# VALIDATION & CLEANING
# ─────────────────────────────────────────────────────────────

def _validate_no_leakage(df: pd.DataFrame) -> None:
    """Raise immediately if target column appears in feature set."""
    leaked = [c for c in df.columns if TARGET in c]
    if leaked:
        raise ValueError(f"TARGET LEAKAGE DETECTED: {leaked}")


def _clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-processing cleanup for the engineered feature DataFrame.
 
    Steps (unchanged from v2.2.1 except the constant-column guard):
      1. Replace inf/−inf with NaN, then fill NaN with 0.
      2. Clip ratio columns at the 99th percentile (global explosion guard).
      3. Drop constant columns (zero variance across the dataset).
 
    SINGLE-ROW GUARD (new):
      When df has only 1 row, nunique() == 1 for every column by definition
      — there is only one value to be unique.  Dropping "constant" columns
      on a single row would remove all 643 engineered features, reducing the
      output to only the 183 original raw columns and breaking inference.
 
      Fix: skip the constant-column drop entirely when len(df) == 1.
      Rationale: constant-column detection is a training-time optimisation
      (removes columns with zero information for the model).  At inference
      time on a single customer the PreprocessingPipeline already carries
      the list of constant columns learned from training (constant_cols_)
      and drops them in its own transform() call.  The _clean_features()
      drop is therefore redundant at inference time and harmful on 1-row inputs.
 
    Parameters
    ----------
    df : pd.DataFrame — engineered feature matrix, any number of rows.
 
    Returns
    -------
    pd.DataFrame — same rows, constant columns removed (unless len==1).
    """
    # ── Step 1: Replace inf → NaN → 0 ────────────────────────────────────
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
 
    # ── Step 2: Global ratio explosion guard ─────────────────────────────
    # Clips ALL ratio columns at 99th percentile automatically.
    # Handles division-by-near-zero on sparse columns (60–98% zero rate).
    ratio_cols = [c for c in df.columns if "ratio" in c]
    for col in ratio_cols:
        vals = df[col].values
        finite_vals = vals[np.isfinite(vals)]
        if len(finite_vals) == 0:
            continue
        upper = np.percentile(finite_vals, 99.0)
        if upper > 0:
            df[col] = df[col].clip(upper=upper)
 
    # ── Step 3: Constant column removal ──────────────────────────────────
    # GUARD: skip for single-row DataFrames.
    #
    # On a 1-row input, nunique() == 1 for every column — not because the
    # feature has zero variance in the population, but because there is only
    # one sample to measure variance over.  Dropping these would remove all
    # engineered features and break inference.
    #
    # At inference time the PreprocessingPipeline.transform() call
    # (Layer 2 in predictor.py) handles constant-column removal using the
    # list learned from training (preprocessor.constant_cols_), so skipping
    # this step here causes no information leakage.
    if len(df) <= 1:
        # Single-row: constant-column detection is meaningless — skip.
        # Still safe: downstream preprocessor.transform() drops training-time
        # constants using constant_cols_ learned on the full training set.
        return df
 
    # Batch path (training / bulk inference): drop columns with zero variance.
    non_constant = df.nunique() > 1
    dropped = int((~non_constant).sum())
    if dropped > 0:
        print(f"[feature_engineering] Dropped {dropped} constant columns")
    return df.loc[:, non_constant]


def _winsorise(
    df: pd.DataFrame,
    feature_names: List[str],
    percentile: float = 99.0,
) -> pd.DataFrame:
    """
    Clip extreme values at the given upper percentile for named features.
    Lower bound is always 0 (all features are non-negative financial values).

    v2.2: Extended to include volume-ratio and avg-txn-size features.
    Motivation: SHAP v2.1 showed withdraw_recency_ratio reaching 5.5;
    volume ratios are expected to show similar extreme behaviour on sparse
    binary transaction data (many months with 0 transactions → ratio → ∞).
    """
    for feat in feature_names:
        if feat in df.columns:
            upper = np.percentile(df[feat].values, percentile)
            df[feat] = df[feat].clip(upper=upper)
    return df


# ─────────────────────────────────────────────────────────────
# SHARED COMPUTATION
# ─────────────────────────────────────────────────────────────

def _compute_ols_slope(data: np.ndarray) -> np.ndarray:
    """
    Vectorised OLS slope over time axis (months).

    Time encoded as [5,4,3,2,1,0]: index 0 = M1 (most recent).
    Positive slope = increasing toward the present (improving trend).
    Negative slope = declining toward the present (deteriorating trend).

    Parameters
    ----------
    data : np.ndarray of shape (n_samples, n_months)

    Returns
    -------
    np.ndarray of shape (n_samples,) — OLS slope per customer
    """
    n     = data.shape[1]
    x     = np.arange(n - 1, -1, -1, dtype=float)   # [5,4,3,2,1,0]
    x_bar = x.mean()
    ss_x  = ((x - x_bar) ** 2).sum()

    y_bar = data.mean(axis=1, keepdims=True)
    slope = ((data - y_bar) * (x - x_bar)).sum(axis=1) / (ss_x + EPS)
    return slope


def _get_balance_array(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Return (n × n_available_months) balance array, or None if < 2 columns."""
    cols = [f"{m}_daily_avg_bal" for m in MONTHS]
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 2:
        return None
    return df[cols].values.astype(float)


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 01 — TEMPORAL AGGREGATIONS
# Applies to: value, volume, highest_amount (via cache keys)
# ─────────────────────────────────────────────────────────────

def _temporal_aggregations(cache: Dict, suffix: str = "") -> Dict:
    feats = {}
    for g, v in cache.items():
        feats[f"{g}_mean{suffix}"]  = v["mean"]
        feats[f"{g}_std{suffix}"]   = v["std"]
        feats[f"{g}_min{suffix}"]   = v["min"]
        feats[f"{g}_max{suffix}"]   = v["max"]
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 02 — TREND FEATURES
# Applies to: value, volume, highest_amount
# ─────────────────────────────────────────────────────────────

def _trend_features(cache: Dict, suffix: str = "") -> Dict:
    feats = {}
    for g, v in cache.items():
        data = v["data"]
        feats[f"{g}_trend{suffix}"]       = v["recent"] - v["old"]
        feats[f"{g}_trend_slope{suffix}"] = _compute_ols_slope(data)
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 03 — MOMENTUM FEATURES
# Applies to: value, volume, highest_amount
# Momentum = M1 − M2 (most recent single-month change)
# ─────────────────────────────────────────────────────────────

def _momentum_features(cache: Dict, suffix: str = "") -> Dict:
    feats = {}
    for g, v in cache.items():
        data = v["data"]
        if data.shape[1] >= 2:
            feats[f"{g}_momentum{suffix}"] = data[:, 0] - data[:, 1]
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 04 — ACCELERATION FEATURES
# Applies to: value, volume, highest_amount
# Acceleration = (M1−M2) − (M2−M3): is momentum itself accelerating?
# ─────────────────────────────────────────────────────────────

def _acceleration_features(cache: Dict) -> Dict:
    feats = {}
    for g, v in cache.items():
        data = v["data"]
        if data.shape[1] >= 3:
            mom_recent = data[:, 0] - data[:, 1]  # M1 − M2
            mom_past   = data[:, 1] - data[:, 2]  # M2 − M3
            feats[f"{g}_acceleration"] = mom_recent - mom_past
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 05 — VOLATILITY FEATURES
# Applies to: value, volume, highest_amount
# ─────────────────────────────────────────────────────────────

def _volatility_features(cache: Dict, suffix: str = "") -> Dict:
    feats = {}
    for g, v in cache.items():
        data = v["data"]
        feats[f"{g}_cv{suffix}"] = v["std"] / (v["mean"] + EPS)

        if data.shape[1] >= 4:
            recent_std = data[:, :3].std(axis=1)
            past_std   = data[:, 3:].std(axis=1)
            feats[f"{g}_volatility_ratio{suffix}"] = (
                recent_std / (past_std + EPS)
            )
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 06 — CONSISTENCY FEATURES
# Applies to: value, volume, highest_amount
# Consistency = mean / std (inverse CV). High = stable behaviour.
# ─────────────────────────────────────────────────────────────

def _consistency_features(cache: Dict) -> Dict:
    feats = {}
    for g, v in cache.items():
        feats[f"{g}_consistency"] = v["mean"] / (v["std"] + EPS)
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 07 — ACTIVITY FEATURES
# Applies to: value cache only (activity = any non-zero transaction value)
# Volume cache not used here — volume IS the activity count.
# ─────────────────────────────────────────────────────────────

def _activity_features(cache: Dict) -> Dict:
    feats = {}
    # Restrict to value-only cache entries (exclude _vol and _hi suffixed keys)
    # to avoid double-counting: activity from value vs activity from volume
    # are the same underlying signal.
    value_cache = {g: v for g, v in cache.items()
                   if not g.endswith("_vol") and not g.endswith("_hi")}
    for g, v in value_cache.items():
        activity = (v["data"] > 0).astype(int)
        feats[f"{g}_active_months"]   = activity.sum(axis=1)
        feats[f"{g}_activity_switch"] = np.abs(np.diff(activity, axis=1)).sum(axis=1)
        feats[f"{g}_zero_streak"]     = _compute_zero_streak(activity)
    return feats


def _compute_zero_streak(activity: np.ndarray) -> np.ndarray:
    """
    Count consecutive inactive months starting from M1 (column 0).
    Stops at first active month.
    A streak of 3 means M1, M2, M3 all had zero activity — strong stress signal.
    """
    n_rows, n_cols = activity.shape
    streak = np.zeros(n_rows, dtype=int)
    for col in range(n_cols):
        still_zero = (activity[:, col] == 0) & (streak == col)
        streak[still_zero] += 1
    return streak


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 08 — RECENCY FEATURES
# Applies to: value, volume, highest_amount (via cache keys)
#
# Rationale: deposit_recency_ratio was the #1 SHAP feature in v2.1.
# Extended to volume dimension: are customers transacting LESS FREQUENTLY
# in M1–M3 vs M4–M6? This is a leading indicator before value declines.
# ─────────────────────────────────────────────────────────────

def _recency_features(cache: Dict, suffix: str = "") -> Dict:
    feats = {}
    for g, v in cache.items():
        data = v["data"]
        if data.shape[1] >= 6:
            recent_avg = data[:, :3].mean(axis=1)   # M1–M3
            past_avg   = data[:, 3:].mean(axis=1)   # M4–M6
            ratio      = recent_avg / (past_avg + EPS)

            feats[f"{g}_recency_ratio{suffix}"] = ratio

            # Log of recency ratio — only on raw call (suffix == "")
            # When suffix="_log", inputs are already log-transformed.
            # Adding another log creates an uninterpretable double-log feature.
            if suffix == "":
                feats[f"{g}_recency_ratio_log"] = np.log1p(ratio)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 09 — PEAK INTENSITY FEATURES
# Applies to: value, volume, highest_amount
# Peak-to-mean ratio captures burst behaviour vs steady usage.
# ─────────────────────────────────────────────────────────────

def _peak_intensity_features(cache: Dict) -> Dict:
    feats = {}
    for g, v in cache.items():
        feats[f"{g}_peak_to_mean"] = v["max"] / (v["mean"] + EPS)
    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 10 — BALANCE FEATURES
# ─────────────────────────────────────────────────────────────

def _balance_features(df: pd.DataFrame) -> Dict:
    feats = {}
    data = _get_balance_array(df)
    if data is None:
        return feats

    current = data[:, 0]
    oldest  = data[:, -1]

    feats["balance_trend"]      = current - oldest
    feats["balance_slope"]      = _compute_ols_slope(data)
    feats["balance_volatility"] = data.std(axis=1)
    feats["balance_cv"]         = data.std(axis=1) / (data.mean(axis=1) + EPS)
    feats["balance_range"]      = data.max(axis=1) - data.min(axis=1)
    feats["balance_min"]        = data.min(axis=1)
    feats["balance_max"]        = data.max(axis=1)
    feats["balance_m1"]         = current

    past_min = data[:, 1:].min(axis=1)
    feats["balance_recovery"]   = current - past_min
    feats["balance_trend_3m"]   = current - data[:, 2]

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 11 — DRAWDOWN FEATURES
# ─────────────────────────────────────────────────────────────

def _drawdown_features(df: pd.DataFrame) -> Dict:
    feats = {}
    data = _get_balance_array(df)
    if data is None:
        return feats

    peak    = data.max(axis=1)
    current = data[:, 0]

    feats["balance_drawdown"]     = (peak - current) / (peak + EPS)
    feats["balance_drawdown_abs"] = peak - current

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 12 — BALANCE PRESSURE FEATURES
# ─────────────────────────────────────────────────────────────

def _balance_pressure_features(df: pd.DataFrame, cache: Dict) -> Dict:
    feats = {}
    if "m1_daily_avg_bal" not in df.columns:
        return feats

    bal = df["m1_daily_avg_bal"].values.astype(float)

    if "withdraw" in cache:
        total_spend = cache["withdraw"]["sum"]
        feats["balance_to_spend_pressure"] = bal / (total_spend + EPS)
        feats["m1_withdraw_balance_ratio"] = (
            cache["withdraw"]["recent"] / (bal + EPS)
        )

    total_outflow = sum(
        cache[g]["sum"] for g in OUTFLOW_GROUPS if g in cache
    )
    feats["balance_to_outflow_ratio"] = bal / (total_outflow + EPS)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 13 — CASHFLOW FEATURES
# ─────────────────────────────────────────────────────────────

def _cashflow_features(cache: Dict) -> Dict:
    feats = {}

    total_inflow = sum(
        cache[g]["sum"] for g in INFLOW_GROUPS if g in cache
    )
    total_outflow = sum(
        cache[g]["sum"] for g in OUTFLOW_GROUPS if g in cache
    )

    feats["total_inflow_6m"]  = total_inflow
    feats["total_outflow_6m"] = total_outflow
    feats["net_cashflow_6m"]  = total_inflow - total_outflow
    feats["net_flow_ratio"]   = (
        (total_inflow - total_outflow) / (total_inflow + total_outflow + EPS)
    )
    feats["spend_to_inflow"]  = total_outflow / (total_inflow + EPS)

    if "withdraw" in cache and "deposit" in cache:
        feats["withdraw_deposit_ratio"] = (
            cache["withdraw"]["sum"] / (cache["deposit"]["sum"] + EPS)
        )
        feats["m1_withdraw_deposit_ratio"] = (
            cache["withdraw"]["recent"] / (cache["deposit"]["recent"] + EPS)
        )

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 14 — CASHFLOW SLOPE FEATURES
# ─────────────────────────────────────────────────────────────

def _cashflow_slope_features(df: pd.DataFrame, cache: Dict) -> Dict:
    feats = {}

    inflow_months  = np.zeros((len(df), len(MONTHS)))
    outflow_months = np.zeros((len(df), len(MONTHS)))

    for i, m in enumerate(MONTHS):
        for g in INFLOW_GROUPS:
            col = f"{m}_{g}_{VALUE_SUFFIX}"
            if col in df.columns:
                inflow_months[:, i] += df[col].values.astype(float)
        for g in OUTFLOW_GROUPS:
            col = f"{m}_{g}_{VALUE_SUFFIX}"
            if col in df.columns:
                outflow_months[:, i] += df[col].values.astype(float)

    net_monthly = inflow_months - outflow_months

    feats["net_cashflow_slope"]              = _compute_ols_slope(net_monthly)
    feats["inflow_slope"]                    = _compute_ols_slope(inflow_months)
    feats["outflow_slope"]                   = _compute_ols_slope(outflow_months)
    feats["inflow_outflow_slope_divergence"] = (
        feats["inflow_slope"] - feats["outflow_slope"]
    )
    feats["net_cashflow_m1"] = net_monthly[:, 0]

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 15 — CASHFLOW VOLATILITY
# ─────────────────────────────────────────────────────────────

def _cashflow_volatility(df: pd.DataFrame, cache: Dict) -> Dict:
    feats = {}

    net_monthly = np.zeros((len(df), len(MONTHS)))
    for i, m in enumerate(MONTHS):
        for g in INFLOW_GROUPS:
            col = f"{m}_{g}_{VALUE_SUFFIX}"
            if col in df.columns:
                net_monthly[:, i] += df[col].values.astype(float)
        for g in OUTFLOW_GROUPS:
            col = f"{m}_{g}_{VALUE_SUFFIX}"
            if col in df.columns:
                net_monthly[:, i] -= df[col].values.astype(float)

    feats["cashflow_volatility"]    = net_monthly.std(axis=1)
    feats["cashflow_volatility_cv"] = (
        net_monthly.std(axis=1) / (np.abs(net_monthly.mean(axis=1)) + EPS)
    )

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 16 — P2P FEATURES
# ─────────────────────────────────────────────────────────────

def _p2p_features(cache: Dict) -> Dict:
    feats = {}
    if "mm_send" not in cache or "received" not in cache:
        return feats

    send    = cache["mm_send"]["sum"]
    receive = cache["received"]["sum"]

    feats["p2p_net_flow"]           = receive - send
    feats["p2p_receive_send_ratio"] = receive / (send + EPS)
    feats["p2p_m1_ratio"]           = (
        cache["received"]["recent"] / (cache["mm_send"]["recent"] + EPS)
    )

    total_inflow = sum(cache[g]["sum"] for g in INFLOW_GROUPS if g in cache)
    feats["p2p_inflow_share"] = receive / (total_inflow + EPS)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 17 — BANKING FEATURES
# ─────────────────────────────────────────────────────────────

def _banking_features(df: pd.DataFrame, cache: Dict) -> Dict:
    feats = {}
    if "transfer_from_bank" not in cache:
        return feats

    bank = cache["transfer_from_bank"]

    feats["bank_transfer_slope"]  = _compute_ols_slope(bank["data"])
    feats["bank_transfer_trend"]  = bank["recent"] - bank["old"]
    feats["bank_transfer_m1"]     = bank["recent"]
    feats["bank_has_bank_inflow"] = (bank["sum"] > 0).astype(int)

    if "arpu" in df.columns:
        arpu = df["arpu"].values.astype(float)
        feats["deposit_intensity"] = (
            cache["deposit"]["sum"] / (arpu + EPS)
            if "deposit" in cache else np.zeros(len(df))
        )
        feats["bank_transfer_vs_arpu"] = bank["sum"] / (arpu * 6 + EPS)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 18 — INTERACTION FEATURES (SHAP-EVIDENCED)
# ─────────────────────────────────────────────────────────────

def _interaction_features(
    df: pd.DataFrame,
    cache: Dict,
    feature_blocks: Dict,
) -> Dict:
    feats = {}

    if "balance_trend" in feature_blocks and "m2_daily_avg_bal" in df.columns:
        bal_trend = np.asarray(feature_blocks["balance_trend"])
        m2_bal    = df["m2_daily_avg_bal"].values.astype(float)
        feats["balance_trend_x_balance_level"] = bal_trend * m2_bal

    if "deposit" in cache and "m1_daily_avg_bal" in df.columns:
        if "deposit_recency_ratio" in feature_blocks:
            dep_recency = np.asarray(feature_blocks["deposit_recency_ratio"])
        else:
            data = cache["deposit"]["data"]
            dep_recency = data[:, :3].mean(axis=1) / (data[:, 3:].mean(axis=1) + EPS)

        m1_bal = df["m1_daily_avg_bal"].values.astype(float)
        feats["deposit_recency_x_balance"] = dep_recency * m1_bal

    if "withdraw" in cache:
        data      = cache["withdraw"]["data"]
        w_recency = data[:, :3].mean(axis=1) / (data[:, 3:].mean(axis=1) + EPS)

        if "spend_to_inflow" in feature_blocks:
            spend_ratio = np.asarray(feature_blocks["spend_to_inflow"])
            feats["withdraw_recency_x_spend_ratio"] = w_recency * spend_ratio

    if "balance_cv" in feature_blocks and "balance_drawdown" in feature_blocks:
        feats["balance_cv_x_drawdown"] = (
            np.asarray(feature_blocks["balance_cv"])
            * np.asarray(feature_blocks["balance_drawdown"])
        )

    if "net_cashflow_slope" in feature_blocks and "m1_daily_avg_bal" in df.columns:
        feats["cashflow_slope_x_balance"] = (
            np.asarray(feature_blocks["net_cashflow_slope"])
            * df["m1_daily_avg_bal"].values.astype(float)
        )

    # ── v2.2 NEW interactions (volume × value signals) ────────────────
    # Interaction: deposit value recency × deposit volume recency.
    # Both declining together = strong stress signal (neither frequency
    # nor amount of deposits is recovering).
    if "deposit_recency_ratio" in feature_blocks and \
       "deposit_vol_recency_ratio" in feature_blocks:
        feats["deposit_value_x_volume_recency"] = (
            np.asarray(feature_blocks["deposit_recency_ratio"])
            * np.asarray(feature_blocks["deposit_vol_recency_ratio"])
        )

    # Interaction: withdraw value acceleration × withdraw volume acceleration.
    # Both accelerating = customer spending more and more frequently = pressure.
    if "withdraw_acceleration" in feature_blocks and \
       "withdraw_vol_acceleration" in feature_blocks:
        feats["withdraw_value_x_volume_acceleration"] = (
            np.asarray(feature_blocks["withdraw_acceleration"])
            * np.asarray(feature_blocks["withdraw_vol_acceleration"])
        )

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 19 — CATEGORICAL FEATURES
# ─────────────────────────────────────────────────────────────

def _categorical_features(df: pd.DataFrame) -> Dict:
    feats = {}

    # Segment: ordinal encode LVC < MVC < HVC
    if "segment" in df.columns:
        # Force to string first — handles CategoricalDtype, None, and NaN
        seg_series = df["segment"].astype(str).str.strip().str.upper()
        seg_series = seg_series.replace({"NAN": "MVC", "NONE": "MVC", "": "MVC"})
        feats["segment_encoded"] = (
            seg_series.map(SEGMENT_ORDER).fillna(1).astype(int)
        )

    # Earning pattern: deterministic label encode (sorted unique values)
    if "earning_pattern" in df.columns:
        series = df["earning_pattern"].astype(str).str.strip()
        series = series.replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
        unique_patterns = sorted(series.dropna().unique())
        pattern_map = {v: i for i, v in enumerate(unique_patterns)}
        feats["earning_pattern_encoded"] = (
            series.map(pattern_map).fillna(-1).astype(int).values
        )

    # Smartphone ownership binary
    if "smartphone" in df.columns:
        feats["has_smartphone"] = (
            df["smartphone"].astype(str).str.strip().str.lower()
            .isin(["yes", "1", "true"])
        ).astype(int)

    # Gender binary
    if "gender" in df.columns:
        feats["is_male"] = (
            df["gender"].astype(str).str.strip().str.upper() == "M"
        ).astype(int)

    # NOTE: 'age' intentionally excluded — raw column passes through.
    # NOTE: 'activity_rate' intentionally excluded — x_90_d_activity_rate
    #       passes through as-is. Do not re-add either without renaming.

    return feats



# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 20 — ZERO INDICATOR FLAGS
#
# IMPORTANT: called on raw df BEFORE concat. Calling after concat
# would flag engineered features, producing thousands of redundant
# indicator columns. Do not move this call in build_features().
# ─────────────────────────────────────────────────────────────

def _zero_indicators(df: pd.DataFrame) -> Dict:
    feats = {}
    skip  = {TARGET, ID_COL}
    numeric_cols = df.select_dtypes(include="number").columns

    for col in numeric_cols:
        if col in skip:
            continue
        zero_rate = (df[col] == 0).mean()
        if 0.60 <= zero_rate <= 0.98:
            feats[f"{col}_is_zero"] = (df[col] == 0).astype(np.int8)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 21 — VALUE-VOLUME RATIO FEATURES (NEW v2.2)
#
# Computes average transaction size (value / volume) and its 6-month trend.
#
# Financial rationale:
#   Rising avg_txn_size + falling volume = fewer, larger transactions
#   → income consolidation or distressed large withdrawals.
#   Falling avg_txn_size + rising volume = more frequent small transactions
#   → daily subsistence spending, consistent with liquidity pressure.
#   These two dimensions together identify stress patterns invisible
#   to either value-only or volume-only features.
# ─────────────────────────────────────────────────────────────

def _value_volume_ratio_features(cache: Dict) -> Dict:
    feats = {}

    for g in ALL_GROUPS:
        if g not in cache or f"{g}_vol" not in cache:
            continue

        val_cache = cache[g]
        vol_cache = cache[f"{g}_vol"]

        # Average transaction size over the full 6-month window
        feats[f"avg_txn_size_{g}"] = (
            val_cache["mean"] / (vol_cache["mean"] + EPS)
        )

        # Trend in avg transaction size: M1 size vs M6 size
        # Positive = transactions getting larger (fewer, bigger)
        # Negative = transactions getting smaller (more, smaller)
        m1_size = val_cache["recent"] / (vol_cache["recent"] + EPS)
        m6_size = val_cache["old"]    / (vol_cache["old"]    + EPS)
        feats[f"avg_txn_size_{g}_trend"] = m1_size - m6_size

        # Recent vs past avg transaction size ratio
        recent_val_avg = val_cache["data"][:, :3].mean(axis=1)
        past_val_avg   = val_cache["data"][:, 3:].mean(axis=1)
        recent_vol_avg = vol_cache["data"][:, :3].mean(axis=1)
        past_vol_avg   = vol_cache["data"][:, 3:].mean(axis=1)

        recent_size = recent_val_avg / (recent_vol_avg + EPS)
        past_size   = past_val_avg   / (past_vol_avg   + EPS)
        feats[f"avg_txn_size_{g}_recency_ratio"] = recent_size / (past_size + EPS)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 22 — UNIQUE ENTITY FEATURES (NEW v2.2)
#
# Tracks unique agents/merchants/recipients/senders over M1–M6.
#
# Financial rationale:
#   Network contraction (fewer unique counterparties) is a leading
#   indicator of financial stress. A customer who previously deposited
#   with 5 agents but now uses 1 has reduced financial mobility —
#   either through geographic restriction, relationship loss, or
#   deliberate cash conservation.
#   Declining unique-merchant count → restricted consumption patterns.
#   Declining unique-recipient count → reduced social/economic network.
# ─────────────────────────────────────────────────────────────

def _unique_entity_features(df: pd.DataFrame) -> Dict:
    feats = {}

    for g, entity in ENTITY_SUFFIX_MAP.items():
        cols = [
            f"{m}_{g}_{entity}"
            for m in MONTHS
            if f"{m}_{g}_{entity}" in df.columns
        ]
        if len(cols) < 2:
            continue

        data = df[cols].values.astype(float)
        n_months = data.shape[1]

        # 6-month mean unique entities
        feats[f"{g}_unique_{entity}_mean"] = data.mean(axis=1)

        # Trend: M1 unique entities vs M6 (most recent vs oldest)
        feats[f"{g}_unique_{entity}_trend"] = data[:, 0] - data[:, -1]

        # Most recent month unique entities
        feats[f"{g}_unique_{entity}_m1"] = data[:, 0]

        # Recency ratio: M1–M3 avg vs M4–M6 avg
        if n_months >= 6:
            recent_avg = data[:, :3].mean(axis=1)
            past_avg   = data[:, 3:].mean(axis=1)
            feats[f"{g}_unique_{entity}_recency_ratio"] = (
                recent_avg / (past_avg + EPS)
            )

        # OLS slope: is the unique-entity count trending up or down?
        feats[f"{g}_unique_{entity}_slope"] = _compute_ols_slope(data)

    return feats


# ─────────────────────────────────────────────────────────────
# FEATURE BLOCK 23 — VOLUME-BASED CASHFLOW FEATURES (NEW v2.2)
#
# Aggregates transaction counts across inflow/outflow groups monthly.
#
# Financial rationale:
#   Customers often reduce TRANSACTION FREQUENCY before reducing
#   TRANSACTION VALUE — frequency decline is an earlier warning signal.
#   Volume-slope divergence (inflow count declining faster than outflow
#   count) is a leading indicator that the value-based cashflow slope
#   will follow. This captures the warning 1–2 months earlier.
# ─────────────────────────────────────────────────────────────

def _volume_cashflow_features(df: pd.DataFrame) -> Dict:
    feats = {}

    inflow_vol_months  = np.zeros((len(df), len(MONTHS)))
    outflow_vol_months = np.zeros((len(df), len(MONTHS)))

    for i, m in enumerate(MONTHS):
        for g in INFLOW_GROUPS:
            col = f"{m}_{g}_{VOLUME_SUFFIX}"
            if col in df.columns:
                inflow_vol_months[:, i] += df[col].values.astype(float)
        for g in OUTFLOW_GROUPS:
            col = f"{m}_{g}_{VOLUME_SUFFIX}"
            if col in df.columns:
                outflow_vol_months[:, i] += df[col].values.astype(float)

    net_vol_monthly = inflow_vol_months - outflow_vol_months

    feats["net_txn_volume_slope"]      = _compute_ols_slope(net_vol_monthly)
    feats["inflow_volume_slope"]       = _compute_ols_slope(inflow_vol_months)
    feats["outflow_volume_slope"]      = _compute_ols_slope(outflow_vol_months)
    feats["volume_slope_divergence"]   = (
        feats["inflow_volume_slope"] - feats["outflow_volume_slope"]
    )
    feats["net_txn_volume_m1"]         = net_vol_monthly[:, 0]
    feats["total_txn_volume_6m"]       = (
        inflow_vol_months.sum(axis=1) + outflow_vol_months.sum(axis=1)
    )

    # Volume momentum: most recent month net volume change
    if net_vol_monthly.shape[1] >= 2:
        feats["net_txn_volume_momentum"] = (
            net_vol_monthly[:, 0] - net_vol_monthly[:, 1]
        )

    # Inflow volume recency ratio
    recent_in = inflow_vol_months[:, :3].mean(axis=1)
    past_in   = inflow_vol_months[:, 3:].mean(axis=1)
    feats["inflow_volume_recency_ratio"] = recent_in / (past_in + EPS)

    # Outflow volume recency ratio
    recent_out = outflow_vol_months[:, :3].mean(axis=1)
    past_out   = outflow_vol_months[:, 3:].mean(axis=1)
    feats["outflow_volume_recency_ratio"] = recent_out / (past_out + EPS)

    return feats

_htr=build_features(train_df); _hte=build_features(test_df)
_hcols=[c for c in _htr.columns if c not in {TARGET,ID_COL}]
_existing=set(feature_cols)
_hextra=[c for c in _hcols if c not in _existing]
print('henry feats:',len(_hcols),'| nouveaux:',len(_hextra))
_htr=_htr[_hextra].add_prefix('h_'); _hte=_hte[_hextra].add_prefix('h_')
for c in _htr.columns:
    if not pd.api.types.is_numeric_dtype(_htr[c]):
        _htr[c]=_htr[c].astype('float64'); _hte[c]=_hte[c].astype('float64')
X_train=pd.concat([X_train.reset_index(drop=True),_htr.reset_index(drop=True)],axis=1)
X_test=pd.concat([X_test.reset_index(drop=True),_hte.reset_index(drop=True)],axis=1)
cat_cols=[c for c in cat_cols if c in X_train.columns]
print('X union',X_train.shape,'| X_test',X_test.shape)


from sklearn.metrics import log_loss, roc_auc_score
def combined_score(y_true,y_prob):
    y_prob=np.clip(y_prob,1e-7,1-1e-7)
    ll=log_loss(y_true,y_prob); auc=roc_auc_score(y_true,y_prob)
    return 0.6*(1-ll)+0.4*auc,ll,auc

# ---------- Optuna LGBM + XGB (8 trials chacun) ----------
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb, xgboost as xgb
N_TRIALS=8
try:
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    import subprocess,sys; subprocess.run([sys.executable,'-m','pip','install','-q','optuna'],check=False)
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
skf3=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
def logloss_np(yv,pv):
    pv=np.clip(pv,1e-7,1-1e-7); return float(-np.mean(yv*np.log(pv)+(1-yv)*np.log(1-pv)))
best={'LightGBM':dict(learning_rate=0.03,num_leaves=31,min_child_samples=40,feature_fraction=0.8,
      bagging_fraction=0.8,bagging_freq=1,lambda_l2=3.0,max_depth=8),
      'XGBoost':dict(max_depth=6,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,
      min_child_weight=5,reg_lambda=1.0)}
try:
    def lgb_obj(tr):
        p=dict(objective='binary',metric='binary_logloss',
          learning_rate=tr.suggest_float('lr',0.01,0.1,log=True),
          num_leaves=tr.suggest_int('leaves',15,127),
          min_child_samples=tr.suggest_int('mc',10,100),
          feature_fraction=tr.suggest_float('ff',0.5,1.0),
          bagging_fraction=tr.suggest_float('bf',0.5,1.0),bagging_freq=1,
          lambda_l2=tr.suggest_float('l2',1e-3,10.0,log=True),
          max_depth=tr.suggest_int('depth',4,12),verbosity=-1,num_threads=-1,seed=SEED)
        ls=[]
        for itr,iva in skf3.split(X_train,y):
            dtr=lgb.Dataset(X_train.iloc[itr],y[itr],categorical_feature=cat_cols,free_raw_data=False)
            dva=lgb.Dataset(X_train.iloc[iva],y[iva],categorical_feature=cat_cols,free_raw_data=False)
            m=lgb.train(p,dtr,num_boost_round=1000,valid_sets=[dva],callbacks=[lgb.early_stopping(50,verbose=False)])
            ls.append(logloss_np(y[iva],m.predict(X_train.iloc[iva],num_iteration=m.best_iteration)))
        return float(np.mean(ls))
    st=optuna.create_study(direction='minimize'); st.optimize(lgb_obj,n_trials=N_TRIALS,show_progress_bar=False)
    bp=st.best_params
    best['LightGBM']=dict(learning_rate=bp['lr'],num_leaves=bp['leaves'],min_child_samples=bp['mc'],
        feature_fraction=bp['ff'],bagging_fraction=bp['bf'],bagging_freq=1,lambda_l2=bp['l2'],max_depth=bp['depth'])
    print('LGBM optuna ll=%.5f'%st.best_value,flush=True)
except Exception as e: print('LGBM optuna fail:',e)
try:
    def xgb_obj(tr):
        p=dict(objective='binary:logistic',eval_metric='logloss',tree_method='hist',
          max_depth=tr.suggest_int('depth',3,10),
          learning_rate=tr.suggest_float('lr',0.01,0.15,log=True),
          subsample=tr.suggest_float('sub',0.5,1.0),
          colsample_bytree=tr.suggest_float('col',0.4,1.0),
          min_child_weight=tr.suggest_int('mcw',1,20),
          reg_lambda=tr.suggest_float('l2',1e-3,10.0,log=True),seed=SEED,nthread=-1)
        ls=[]
        for itr,iva in skf3.split(X_train,y):
            dtr=xgb.DMatrix(X_train.iloc[itr],label=y[itr],enable_categorical=True)
            dva=xgb.DMatrix(X_train.iloc[iva],label=y[iva],enable_categorical=True)
            m=xgb.train(p,dtr,num_boost_round=1200,evals=[(dva,'val')],early_stopping_rounds=50,verbose_eval=False)
            ls.append(logloss_np(y[iva],m.predict(dva,iteration_range=(0,m.best_iteration+1))))
        return float(np.mean(ls))
    st=optuna.create_study(direction='minimize'); st.optimize(xgb_obj,n_trials=N_TRIALS,show_progress_bar=False)
    bp=st.best_params
    best['XGBoost']=dict(max_depth=bp['depth'],learning_rate=bp['lr'],subsample=bp['sub'],
        colsample_bytree=bp['col'],min_child_weight=bp['mcw'],reg_lambda=bp['l2'])
    print('XGB optuna ll=%.5f'%st.best_value,flush=True)
except Exception as e: print('XGB optuna fail:',e)
print('params prêts',flush=True)

# ---------- CV multi-modèles + isotonic par-fold ----------
from sklearn.isotonic import IsotonicRegression
results={}
def lgb_train(Xtr,ytr,Xva,yva,Xte,seed,spw=None):
    dtr=lgb.Dataset(Xtr,ytr,categorical_feature=cat_cols,free_raw_data=False)
    dva=lgb.Dataset(Xva,yva,categorical_feature=cat_cols,free_raw_data=False)
    p=dict(objective='binary',metric='binary_logloss',verbosity=-1,num_threads=-1,seed=seed,**best['LightGBM'])
    if spw: p['scale_pos_weight']=spw
    m=lgb.train(p,dtr,num_boost_round=2500,valid_sets=[dva],callbacks=[lgb.early_stopping(100,verbose=False)])
    return m.predict(Xva,num_iteration=m.best_iteration),m.predict(Xte,num_iteration=m.best_iteration)
def lgb_spw_train(Xtr,ytr,Xva,yva,Xte,seed):
    return lgb_train(Xtr,ytr,Xva,yva,Xte,seed,spw=5.67)
def xgb_train(Xtr,ytr,Xva,yva,Xte,seed):
    dtr=xgb.DMatrix(Xtr,label=ytr,enable_categorical=True)
    dva=xgb.DMatrix(Xva,label=yva,enable_categorical=True)
    dte=xgb.DMatrix(Xte,enable_categorical=True)
    p=dict(objective='binary:logistic',eval_metric='logloss',tree_method='hist',seed=seed,nthread=-1,**best['XGBoost'])
    m=xgb.train(p,dtr,num_boost_round=2500,evals=[(dva,'val')],early_stopping_rounds=100,verbose_eval=False)
    it=m.best_iteration+1
    return m.predict(dva,iteration_range=(0,it)),m.predict(dte,iteration_range=(0,it))
def cat_train(Xtr,ytr,Xva,yva,Xte,seed):
    cat_idx=[Xtr.columns.get_loc(c) for c in cat_cols]
    ptr=Pool(Xtr,ytr,cat_features=cat_idx); pva=Pool(Xva,yva,cat_features=cat_idx); pte=Pool(Xte,cat_features=cat_idx)
    m=CatBoostClassifier(loss_function='Logloss',eval_metric='Logloss',iterations=600,
        learning_rate=0.05,depth=5,l2_leaf_reg=5.0,random_strength=0.5,
        bagging_temperature=0.0,task_type='CPU',random_seed=seed,verbose=False,
        early_stopping_rounds=80)
    m.fit(ptr,eval_set=pva,use_best_model=True)
    return m.predict_proba(pva)[:,1],m.predict_proba(pte)[:,1]
def hgb_train(Xtr,ytr,Xva,yva,Xte,seed):
    Xt=Xtr.copy();Xv=Xva.copy();Xe=Xte.copy()
    for c in cat_cols:
        Xt[c]=Xt[c].cat.codes;Xv[c]=Xv[c].cat.codes;Xe[c]=Xe[c].cat.codes
    m=HistGradientBoostingClassifier(learning_rate=0.04,max_depth=6,max_iter=400,
        min_samples_leaf=40,l2_regularization=0.2,max_leaf_nodes=31,random_state=seed,
        early_stopping=True,validation_fraction=0.1)
    m.fit(Xt,ytr)
    return m.predict_proba(Xv)[:,1],m.predict_proba(Xe)[:,1]
def lr_train(Xtr,ytr,Xva,yva,Xte,seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    num=[c for c in Xtr.columns if pd.api.types.is_numeric_dtype(Xtr[c])]
    cc=[c for c in cat_cols if c in Xtr.columns]
    med=Xtr[num].median(); sc=StandardScaler().fit(Xtr[num].fillna(med))
    def build(df):
        return sc.transform(df[num].fillna(med)),pd.get_dummies(df[cc].astype(str),dummy_na=True)
    Xn_tr,Xc_tr=build(Xtr);Xn_va,Xc_va=build(Xva);Xn_te,Xc_te=build(Xte)
    allc=sorted(set(Xc_tr.columns)|set(Xc_va.columns)|set(Xc_te.columns))
    Xc_tr=Xc_tr.reindex(columns=allc,fill_value=0);Xc_va=Xc_va.reindex(columns=allc,fill_value=0);Xc_te=Xc_te.reindex(columns=allc,fill_value=0)
    m=LogisticRegression(C=0.5,max_iter=2000,solver='lbfgs')
    m.fit(np.hstack([Xn_tr,Xc_tr.values]),ytr)
    return (m.predict_proba(np.hstack([Xn_va,Xc_va.values]))[:,1],
            m.predict_proba(np.hstack([Xn_te,Xc_te.values]))[:,1])
MODEL_CFG={
 'CatBoost':(cat_train,[42,123,777]),
 'HistGB':(hgb_train,[42,123]),
 'LightGBM':(lgb_train,[42,123,777]),
 'XGBoost':(xgb_train,[42,123]),
 'LGBM_spw':(lgb_spw_train,[42]),
 'LogReg':(lr_train,[42]),
}
skf=StratifiedKFold(n_splits=N_FOLDS,shuffle=True,random_state=SEED)
for name,(fn,seeds) in MODEL_CFG.items():
    oof_s,t_s,tcal_s=[],[],[]
    for sd in seeds:
        oof=np.zeros(len(y));tp=np.zeros(len(X_test));tpc=np.zeros(len(X_test))
        for itr,iva in skf.split(X_train,y):
            pv,pt=fn(X_train.iloc[itr],y[itr],X_train.iloc[iva],y[iva],X_test,sd)
            oof[iva]=pv;tp+=pt/N_FOLDS
            # isotonic par-fold : calibrateur fit sur les preds OOF du fold (honnêtes vs le modèle)
            try:
                iso=IsotonicRegression(out_of_bounds='clip')
                iso.fit(pv,y[iva])
                tpc+=iso.predict(pt)/N_FOLDS
            except Exception:
                tpc+=pt/N_FOLDS
        oof_s.append(oof);t_s.append(tp);tcal_s.append(tpc)
        s,ll,auc=combined_score(y,oof)
        print(f'[{name} s{sd}] score={s:.5f} ll={ll:.5f} auc={auc:.5f}',flush=True)
        np.save(f'{OUT_DIR}/oof_{name}_s{sd}.npy',oof)
        np.save(f'{OUT_DIR}/test_{name}_s{sd}.npy',tp)
        np.save(f'{OUT_DIR}/testcal_{name}_s{sd}.npy',tpc)
    om=np.mean(oof_s,0);tm=np.mean(t_s,0);cm=np.mean(tcal_s,0)
    s,ll,auc=combined_score(y,om)
    results[name]=dict(oof=om,test=tm,test_cal=cm,oof_score=s,logloss=ll,auc=auc)
    print(f'== {name} OOF: {s:.5f} ll={ll:.5f} auc={auc:.5f} ==',flush=True)
    np.save(f'{OUT_DIR}/oof_{name}.npy',om);np.save(f'{OUT_DIR}/test_{name}.npy',tm);np.save(f'{OUT_DIR}/testcal_{name}.npy',cm)

# ---------- ensemble : poids sur OOF brut, appliqué aux 2 versions test ----------
names=list(results.keys())
O=np.stack([results[n]['oof'] for n in names])
Tr=np.stack([results[n]['test'] for n in names])
Tc=np.stack([results[n]['test_cal'] for n in names])
rng=np.random.default_rng(SEED);bw,bs=np.ones(len(names))/len(names),-1
for _ in range(30000):
    w=rng.dirichlet(np.ones(len(names)));sc,_,_=combined_score(y,w@O)
    if sc>bs: bs,bw=sc,w
w=bw/bw.sum()
print('poids:',dict(zip(names,w.round(4))),'oof_score=%.5f'%bs)
for tag,T in [('brut',Tr),('calibre',Tc)]:
    tp=np.clip(w@T,1e-4,1-1e-4)
    sub=pd.DataFrame({ID_COL:test_df[ID_COL].values,'Target':tp})
    fn=f'{OUT_DIR}/submission_{tag}.csv'; sub.to_csv(fn,index=False)
    print(tag,'moyenne=%.4f saved ->'%tp.mean(),fn)
# OOF du blend pour reference
bo=w@O; s,ll,auc=combined_score(y,bo); print(f'blend OOF: {s:.5f} ll={ll:.5f} auc={auc:.5f}')