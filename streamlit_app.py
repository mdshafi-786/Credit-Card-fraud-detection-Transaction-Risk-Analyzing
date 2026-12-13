"""
FraudShield AI — Streamlit Application
Credit Card Fraud Detection & Transaction Risk Operations Console
"""

import streamlit as st
import json
import re
import sqlite3
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import io

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield AI — Risk Operations Console",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# Paths & Constants
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "backend" / "transactions.db"
EDA_DIR = BASE_DIR / "notebooks" / "eda_outputs"
FRAUD_PROB_THRESHOLD = 0.50
RISK_SCORE_THRESHOLD = 60.0

CITIES = ["Bengaluru", "Mumbai", "Hyderabad", "Jaipur", "Ahmedabad",
          "Kolkata", "Chennai", "Visakhapatnam", "Pune", "Delhi"]
MERCHANT_CATEGORIES = ["Fuel", "Online Shopping", "Healthcare", "Restaurants",
                       "Clothing", "Travel", "Jewelry", "Grocery", "Electronics", "Entertainment"]
DEVICE_TYPES = ["Mobile", "Laptop", "Tablet", "POS Terminal"]
PAYMENT_METHODS = ["Online", "Contactless", "Chip & PIN", "Mobile Wallet"]
RISK_PROFILES = ["Low", "Medium", "High"]

# ─────────────────────────────────────────────────────────────
# Central CSS Injection (styles.css)
# ─────────────────────────────────────────────────────────────
def inject_css():
    """Load Dark Glassmorphism + Bento Grid CSS from styles.css."""
    css_candidates = [
        BASE_DIR / "styles.css",
        Path("styles.css"),
        Path(__file__).parent / "styles.css",
    ]
    for cp in css_candidates:
        if cp.exists():
            try:
                css_content = cp.read_text(encoding="utf-8")
                st.markdown(f"<style>\n{css_content}\n</style>", unsafe_allow_html=True)
                return
            except Exception:
                pass


inject_css()

# ─────────────────────────────────────────────────────────────
# Lucide SVG Icon Set & Reusable UI Helper Components
# ─────────────────────────────────────────────────────────────
LUCIDE_ICONS = {
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "activity": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "alert": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "check": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "rupee": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3h12"/><path d="M6 8h12"/><path d="m6 13 8.5 8"/><path d="M6 13h3"/><path d="M9 13c6.667 0 6.667-10 0-10"/></svg>',
    "gauge": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>',
    "zap": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "bar-chart": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>',
    "clock": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "smartphone": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="20" x="5" y="2" rx="2" ry="2"/><path d="M12 18h.01"/></svg>',
    "map-pin": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>',
    "user": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>',
    "credit-card": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="14" x="2" y="5" rx="2"/><line x1="2" x2="22" y1="10" y2="10"/></svg>',
    "sliders": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/></svg>',
    "upload": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/></svg>',
    "search": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "database": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
}

ACCENT_STYLES = {
    "indigo": ("#6366F1", "rgba(99, 102, 241, 0.45)", "rgba(99, 102, 241, 0.16)"),
    "cyan": ("#22D3EE", "rgba(34, 211, 238, 0.45)", "rgba(34, 211, 238, 0.16)"),
    "red": ("#F43F5E", "rgba(244, 63, 94, 0.45)", "rgba(244, 63, 94, 0.16)"),
    "amber": ("#F59E0B", "rgba(245, 158, 11, 0.45)", "rgba(245, 158, 11, 0.16)"),
    "green": ("#10B981", "rgba(16, 185, 129, 0.45)", "rgba(16, 185, 129, 0.16)"),
}


def icon_svg(name, size=None):
    svg = LUCIDE_ICONS.get(name, LUCIDE_ICONS["layers"])
    if size:
        svg = re.sub(r'width="\d+" height="\d+"', f'width="{size}" height="{size}"', svg)
    return svg


def section_header(title, icon_name="layers"):
    """Render a consistent 12px uppercase section header with a Lucide icon."""
    st.markdown(
        f'<div class="fs-section-header">{icon_svg(icon_name)}<span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def kpi_card(label, value, subtitle="", icon_name="activity", accent="indigo"):
    """Render a glassmorphic KPI card with semantic accent and tabular numerals."""
    accent_hex, border_rgba, glow_rgba = ACCENT_STYLES.get(accent, ACCENT_STYLES["indigo"])
    sub_html = f'<div class="fs-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="fs-kpi-card" style="--kpi-accent: {accent_hex}; --kpi-accent-border: {border_rgba}; --kpi-glow: {glow_rgba};">
            <div class="fs-kpi-top">
                <div class="fs-kpi-label">{label}</div>
                <div class="fs-kpi-icon">{icon_svg(icon_name)}</div>
            </div>
            <div class="fs-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def glass_card(body_html, title=None, icon_name="layers"):
    """Render a standalone glassmorphic card with optional section header."""
    header_html = (
        f'<div class="fs-section-header">{icon_svg(icon_name)}<span>{title}</span></div>'
        if title
        else ""
    )
    st.markdown(
        f'<div class="fs-glass-card">{header_html}{body_html}</div>',
        unsafe_allow_html=True,
    )


def risk_badge(status_or_level):
    """Return an HTML pill badge for Fraud/Genuine or High/Medium/Low risk."""
    val = str(status_or_level).strip()
    lower = val.lower()
    if lower in ("fraud", "high", "high risk"):
        cls = "fs-badge-high"
        ico = icon_svg("alert", 13)
    elif lower in ("medium", "suspicious", "medium risk"):
        cls = "fs-badge-medium"
        ico = icon_svg("zap", 13)
    elif lower in ("genuine", "low", "low risk"):
        cls = "fs-badge-low"
        ico = icon_svg("check", 13)
    else:
        cls = "fs-badge-neutral"
        ico = icon_svg("activity", 13)
    return f'<span class="fs-badge {cls}">{ico}<span>{val}</span></span>'


def risk_level_from_score(score):
    if score < 40.0:
        return "Low"
    if score < 70.0:
        return "Medium"
    return "High"


def strip_emojis(text):
    """Strip leading emoji characters from model explainability strings for clean UI rendering."""
    return re.sub(r'^[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f\s]+', '', str(text)).strip()


def compute_reason_weights(reasons, aug, txn_dict):
    """Compute normalized visual contribution percentages for Top Reasons bars."""
    weights = []
    for r in reasons:
        rl = r.lower()
        if "spending surge" in rl or "elevated ticket" in rl:
            w = min(95, max(35, int(aug.get("amount_vs_avg_ratio", 1.5) * 22)))
        elif "authentication" in rl:
            w = min(92, max(40, int(aug.get("fails_24h", 1) * 28)))
        elif "geo-spatial" in rl or "location" in rl:
            w = min(90, max(45, int(min(aug.get("distance", 200), 1500) / 18)))
        elif "unusual timing" in rl:
            w = 62
        elif "high velocity" in rl:
            w = min(88, max(45, int(aug.get("velocity_score", 4) * 11)))
        elif "cross-border" in rl:
            w = 68
        elif "customer profile" in rl:
            w = 72
        elif "low risk" in rl:
            w = 18
        else:
            w = 40
        weights.append(w)
    return weights


# ─────────────────────────────────────────────────────────────
# Database Helpers (standalone, no backend imports)
# ─────────────────────────────────────────────────────────────
@contextmanager
def get_db():
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def db_exists():
    """Check if database exists; automatically bootstrap from transactions.parquet if running on fresh cloud host."""
    if not DB_PATH.exists() or DB_PATH.stat().st_size == 0:
        parquet_file = BASE_DIR / "transactions.parquet"
        if parquet_file.exists():
            try:
                DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                df_init = pd.read_parquet(parquet_file)
                df_init = df_init.rename(columns={c: c.lower() for c in df_init.columns})
                if "suspicious_transaction" in df_init.columns:
                    df_init["is_suspicious"] = df_init["suspicious_transaction"].apply(
                        lambda x: 1 if str(x).strip().lower() in ["yes", "1", "true"] else 0
                    )
                else:
                    df_init["is_suspicious"] = 0
                if "fraud_probability" not in df_init.columns and "fraud_risk_score" in df_init.columns:
                    df_init["fraud_probability"] = (df_init["fraud_risk_score"] / 100.0).round(4)
                if "top_reasons" not in df_init.columns:
                    df_init["top_reasons"] = "[]"
                with sqlite3.connect(str(DB_PATH)) as init_conn:
                    df_init.to_sql("transactions", init_conn, if_exists="replace", index=False)
            except Exception:
                pass
    return DB_PATH.exists()


# ─────────────────────────────────────────────────────────────
# ML Engine (standalone, mirrors backend/app/ml/engine.py)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_ml_engine():
    """Load all ML artifacts once and cache."""
    engine = {}
    try:
        engine["classifier"] = joblib.load(MODELS_DIR / "model_fraud_classifier.pkl")
        engine["regressor"] = joblib.load(MODELS_DIR / "model_risk_score.pkl")
        engine["scaler"] = joblib.load(MODELS_DIR / "scaler.pkl")
        engine["encoders"] = joblib.load(MODELS_DIR / "encoders.pkl")
        with open(MODELS_DIR / "feature_columns.json", "r") as f:
            engine["feature_columns"] = json.load(f)
        with open(MODELS_DIR / "feature_importances.json", "r") as f:
            engine["feature_importances"] = json.load(f)
        with open(MODELS_DIR / "threshold_config.json", "r") as f:
            engine["threshold_config"] = json.load(f)
        with open(MODELS_DIR / "metrics_summary.json", "r") as f:
            engine["metrics_summary"] = json.load(f)
        engine["loaded"] = True
    except Exception as e:
        engine["loaded"] = False
        engine["error"] = str(e)
    return engine


def prepare_features(engine, txn_dict):
    """Prepare feature vector from transaction dict."""
    dt = pd.to_datetime(txn_dict["transaction_datetime"])
    hour = dt.hour
    day_of_week = dt.dayofweek
    is_night = 1 if 0 <= hour <= 5 else 0

    home_loc = txn_dict["customer_home_location"]
    txn_loc = txn_dict["transaction_location"]
    inferred_mismatch = "Yes" if home_loc != txn_loc else "No"
    location_mismatch = txn_dict.get("location_mismatch") or inferred_mismatch
    loc_mismatch_bin = 1 if location_mismatch == "Yes" else 0

    distance = txn_dict.get("distance_from_home_km")
    if distance is None:
        distance = 0.0 if home_loc == txn_loc else 350.0

    avg_amt = txn_dict.get("customer_avg_transaction_amount")
    if avg_amt is None or avg_amt <= 0:
        avg_amt = float(txn_dict["transaction_amount"])

    amt = float(txn_dict["transaction_amount"])
    amount_vs_avg_ratio = amt / (avg_amt + 1e-5)

    tx_24h = int(txn_dict.get("transactions_last_24h") or 1)
    fails_24h = int(txn_dict.get("failed_attempts_last_24h") or 0)
    velocity_score = tx_24h + fails_24h

    risk_profile = txn_dict.get("customer_risk_profile", "Medium")
    risk_map = engine["encoders"].get("risk_map", {"Low": 0, "Medium": 1, "High": 2})
    risk_ord = risk_map.get(risk_profile, 1)

    intl_bin = 1 if txn_dict.get("international_transaction") == "Yes" else 0

    row = {col: 0.0 for col in engine["feature_columns"]}
    row["Transaction_Amount"] = amt
    row["Transaction_Hour"] = float(hour)
    row["Customer_Age"] = float(txn_dict.get("customer_age", 35))
    row["Customer_Income_Annual"] = float(txn_dict.get("customer_income_annual", 60000))
    row["Customer_Tenure_Years"] = float(txn_dict.get("customer_tenure_years", 3.0))
    row["Transactions_Last_30_Days"] = float(txn_dict.get("transactions_last_30_days", 15))
    row["Customer_Avg_Transaction_Amount"] = float(avg_amt)
    row["Distance_From_Home_km"] = float(distance)
    row["Transactions_Last_24h"] = float(tx_24h)
    row["Failed_Attempts_Last_24h"] = float(fails_24h)
    row["day_of_week"] = float(day_of_week)
    row["is_night_transaction"] = float(is_night)
    row["amount_vs_avg_ratio"] = float(amount_vs_avg_ratio)
    row["velocity_score"] = float(velocity_score)
    row["Customer_Risk_Profile_Ord"] = float(risk_ord)
    row["International_Transaction_Bin"] = float(intl_bin)
    row["Location_Mismatch_Bin"] = float(loc_mismatch_bin)

    one_hot_mappings = [
        (txn_dict.get("merchant_category", "Online Shopping"), "Merchant_Category_"),
        (txn_dict.get("device_type", "Mobile"), "Device_Type_"),
        (txn_dict.get("payment_method", "Online"), "Payment_Method_"),
        (home_loc, "Customer_Home_Location_"),
        (txn_loc, "Transaction_Location_")
    ]
    for val, prefix in one_hot_mappings:
        col_name = f"{prefix}{val}"
        if col_name in row:
            row[col_name] = 1.0

    df_features = pd.DataFrame([row])[engine["feature_columns"]]
    cols_to_scale = engine["encoders"]["numeric_cols_to_scale"]
    df_scaled = df_features.copy()
    df_scaled[cols_to_scale] = engine["scaler"].transform(df_features[cols_to_scale])

    augmented_info = {
        "hour": hour, "day_of_week": day_of_week, "is_night": is_night,
        "location_mismatch": location_mismatch, "loc_mismatch_bin": loc_mismatch_bin,
        "distance": distance, "avg_amt": avg_amt,
        "amount_vs_avg_ratio": amount_vs_avg_ratio, "velocity_score": velocity_score,
        "tx_24h": tx_24h, "fails_24h": fails_24h
    }
    return df_scaled, augmented_info


def generate_reasons(txn_dict, aug, prob, score):
    """Generate explainability reasons."""
    reasons = []
    if aug["amount_vs_avg_ratio"] >= 2.5:
        reasons.append(f"🔺 Spending Surge: Transaction amount (₹{txn_dict['transaction_amount']:,.2f}) is {aug['amount_vs_avg_ratio']:.1f}x higher than customer average (₹{aug['avg_amt']:,.2f})")
    elif aug["amount_vs_avg_ratio"] >= 1.5:
        reasons.append(f"📈 Elevated Ticket Size: Amount is {aug['amount_vs_avg_ratio']:.1f}x higher than typical ticket size")

    if aug["fails_24h"] >= 2:
        reasons.append(f"🔐 Authentication Warnings: {aug['fails_24h']} consecutive failed PIN/password attempts in the last 24 hours")
    elif aug["fails_24h"] == 1:
        reasons.append("🔐 Authentication Warning: 1 failed transaction attempt in the last 24 hours")

    if aug["loc_mismatch_bin"] == 1:
        reasons.append(f"📍 Geo-Spatial Discrepancy: Transaction in {txn_dict['transaction_location']}, but customer home is {txn_dict['customer_home_location']} ({aug['distance']:.0f} km away)")

    if aug["is_night"] == 1:
        reasons.append("🌙 Unusual Timing: Transaction during high-risk late night hours (12:00 AM - 05:59 AM)")

    if aug["velocity_score"] >= 4:
        reasons.append(f"⚡ High Velocity: {aug['velocity_score']} cumulative attempts & transactions within 24 hours")

    if txn_dict.get("international_transaction") == "Yes":
        reasons.append("🌍 Cross-Border Risk: International cross-border payment detected")

    if txn_dict.get("customer_risk_profile") == "High":
        reasons.append("⚠️ Customer Profile: Account marked under High Risk tier")

    if not reasons:
        if score < 40.0 and prob < 0.30:
            reasons.append("✅ Low Risk: Activity aligns with historical customer baseline and verified geographical profile")
        else:
            reasons.append("📊 Statistical Variance: Deviations detected across multiple multidimensional risk factors")

    return reasons[:4]


def predict_one(engine, txn_dict):
    """Run inference on a single transaction."""
    df_scaled, aug = prepare_features(engine, txn_dict)

    fraud_prob = float(engine["classifier"].predict_proba(df_scaled)[0, 1])
    fraud_threshold = engine["threshold_config"].get("fraud_probability_threshold", FRAUD_PROB_THRESHOLD)
    fraud_status = "Fraud" if fraud_prob >= fraud_threshold else "Genuine"

    risk_score_raw = float(engine["regressor"].predict(df_scaled)[0])
    risk_score = float(np.clip(risk_score_raw, 0.0, 100.0))

    susp_threshold = engine["threshold_config"].get("risk_score_suspicious_threshold", RISK_SCORE_THRESHOLD)
    rule_hit = (aug["loc_mismatch_bin"] == 1 and aug["distance"] > 150.0 and aug["fails_24h"] >= 2)
    is_suspicious = bool(risk_score >= susp_threshold or fraud_prob >= fraud_threshold or rule_hit)

    reasons = generate_reasons(txn_dict, aug, fraud_prob, risk_score)

    return {
        "fraud_status": fraud_status,
        "fraud_probability": round(fraud_prob, 4),
        "risk_score": round(risk_score, 2),
        "is_suspicious": is_suspicious,
        "top_reasons": reasons,
        "augmented_info": aug
    }


# ─────────────────────────────────────────────────────────────
# Feature Catalog & Configuration (All 18 Model Features)
# ─────────────────────────────────────────────────────────────
FEATURE_CONFIG = {
    "merchant_category": {
        "col": "merchant_category",
        "label": "Merchant Category",
        "type": "cat",
        "desc": "Category of merchant terminal"
    },
    "transaction_location": {
        "col": "transaction_location",
        "label": "Transaction City / Location",
        "type": "cat",
        "desc": "City where card was swiped / charged"
    },
    "customer_home_location": {
        "col": "customer_home_location",
        "label": "Customer Home City",
        "type": "cat",
        "desc": "Cardholder registered home residence"
    },
    "device_type": {
        "col": "device_type",
        "label": "Device Type",
        "type": "cat",
        "desc": "Device used (Mobile, Laptop, Tablet, POS)"
    },
    "payment_method": {
        "col": "payment_method",
        "label": "Payment Method",
        "type": "cat",
        "desc": "Payment mechanism (Online, Contactless, Chip & PIN, Mobile Wallet)"
    },
    "customer_risk_profile": {
        "col": "customer_risk_profile",
        "label": "Customer Risk Profile",
        "type": "cat",
        "desc": "Pre-assigned historical risk tier (Low, Medium, High)"
    },
    "international_transaction": {
        "col": "international_transaction",
        "label": "International Transaction",
        "type": "cat",
        "desc": "Cross-border payment flag"
    },
    "location_mismatch": {
        "col": "location_mismatch",
        "label": "Location Mismatch",
        "type": "cat",
        "desc": "Home city vs Transaction city mismatch"
    },
    "transaction_hour": {
        "col": "transaction_hour",
        "label": "Transaction Hour (0-23)",
        "type": "cat",
        "desc": "Time of day (0 to 23)"
    },
    "transaction_amount": {
        "col": "transaction_amount",
        "label": "Transaction Amount (₹)",
        "type": "num",
        "desc": "Monetary value of transaction in INR",
        "cases": [
            "WHEN transaction_amount < 2500 THEN '< ₹2,500'",
            "WHEN transaction_amount < 7500 THEN '₹2,500 - 7,500'",
            "WHEN transaction_amount < 15000 THEN '₹7,500 - 15,000'",
            "WHEN transaction_amount < 30000 THEN '₹15,000 - 30,000'",
            "ELSE '> ₹30,000'"
        ]
    },
    "customer_age": {
        "col": "customer_age",
        "label": "Customer Age",
        "type": "num",
        "desc": "Age of the customer",
        "cases": [
            "WHEN customer_age < 26 THEN '18 - 25 yrs'",
            "WHEN customer_age < 36 THEN '26 - 35 yrs'",
            "WHEN customer_age < 51 THEN '36 - 50 yrs'",
            "WHEN customer_age < 66 THEN '51 - 65 yrs'",
            "ELSE '65+ yrs'"
        ]
    },
    "customer_income_annual": {
        "col": "customer_income_annual",
        "label": "Annual Income (₹)",
        "type": "num",
        "desc": "Annual income reported by customer",
        "cases": [
            "WHEN customer_income_annual < 300000 THEN '< ₹3 Lakh'",
            "WHEN customer_income_annual < 600000 THEN '₹3L - 6L'",
            "WHEN customer_income_annual < 1000000 THEN '₹6L - 10L'",
            "WHEN customer_income_annual < 1500000 THEN '₹10L - 15L'",
            "ELSE '> ₹15 Lakh'"
        ]
    },
    "distance_from_home_km": {
        "col": "distance_from_home_km",
        "label": "Distance From Home (km)",
        "type": "num",
        "desc": "Calculated distance between home and terminal",
        "cases": [
            "WHEN distance_from_home_km = 0 THEN '0 km (Home City)'",
            "WHEN distance_from_home_km < 100 THEN '1 - 100 km'",
            "WHEN distance_from_home_km < 500 THEN '100 - 500 km'",
            "WHEN distance_from_home_km < 1000 THEN '500 - 1,000 km'",
            "ELSE '> 1,000 km'"
        ]
    },
    "customer_avg_transaction_amount": {
        "col": "customer_avg_transaction_amount",
        "label": "Customer Avg Ticket Size (₹)",
        "type": "num",
        "desc": "Baseline average spending per transaction",
        "cases": [
            "WHEN customer_avg_transaction_amount < 2500 THEN '< ₹2,500'",
            "WHEN customer_avg_transaction_amount < 5000 THEN '₹2,500 - 5,000'",
            "WHEN customer_avg_transaction_amount < 10000 THEN '₹5,000 - 10,000'",
            "ELSE '> ₹10,000'"
        ]
    },
    "transactions_last_24h": {
        "col": "transactions_last_24h",
        "label": "Velocity: Transactions Last 24h",
        "type": "cat",
        "desc": "Number of card uses in past 24 hours"
    },
    "failed_attempts_last_24h": {
        "col": "failed_attempts_last_24h",
        "label": "Security: Failed Attempts Last 24h",
        "type": "cat",
        "desc": "Declined or incorrect PIN/OTP entries"
    },
    "customer_tenure_years": {
        "col": "customer_tenure_years",
        "label": "Customer Relationship Tenure",
        "type": "num",
        "desc": "Years as an active bank customer",
        "cases": [
            "WHEN customer_tenure_years < 1 THEN '< 1 year'",
            "WHEN customer_tenure_years < 3 THEN '1 - 3 years'",
            "WHEN customer_tenure_years < 5 THEN '3 - 5 years'",
            "ELSE '5+ years'"
        ]
    },
    "transactions_last_30_days": {
        "col": "transactions_last_30_days",
        "label": "Monthly Frequency (Last 30 Days)",
        "type": "num",
        "desc": "Total count of transactions in past month",
        "cases": [
            "WHEN transactions_last_30_days < 10 THEN '0 - 9'",
            "WHEN transactions_last_30_days < 20 THEN '10 - 19'",
            "WHEN transactions_last_30_days < 30 THEN '20 - 29'",
            "ELSE '30+'"
        ]
    }
}


def build_filter_conditions(filters):
    """Build standardized SQL WHERE conditions and params from filters dictionary."""
    conditions = []
    params = []
    if not filters:
        return conditions, params

    if filters.get("merchant_category") and filters["merchant_category"] != "All":
        conditions.append("merchant_category = ?")
        params.append(filters["merchant_category"])
    if filters.get("location") and filters["location"] != "All":
        conditions.append("transaction_location = ?")
        params.append(filters["location"])
    if filters.get("home_location") and filters["home_location"] != "All":
        conditions.append("customer_home_location = ?")
        params.append(filters["home_location"])
    if filters.get("device_type") and filters["device_type"] != "All":
        conditions.append("device_type = ?")
        params.append(filters["device_type"])
    if filters.get("payment_method") and filters["payment_method"] != "All":
        conditions.append("payment_method = ?")
        params.append(filters["payment_method"])
    if filters.get("risk_profile") and filters["risk_profile"] != "All":
        conditions.append("customer_risk_profile = ?")
        params.append(filters["risk_profile"])
    if filters.get("international_transaction") and filters["international_transaction"] != "All":
        conditions.append("international_transaction = ?")
        params.append(filters["international_transaction"])
    if filters.get("location_mismatch") and filters["location_mismatch"] != "All":
        conditions.append("location_mismatch = ?")
        params.append(filters["location_mismatch"])
    if filters.get("fraud_status") and filters["fraud_status"] != "All":
        conditions.append("fraud_status = ?")
        params.append(filters["fraud_status"])
    if filters.get("is_suspicious") is not None:
        conditions.append("is_suspicious = ?")
        params.append(1 if filters["is_suspicious"] else 0)
    if filters.get("min_amount") is not None:
        conditions.append("transaction_amount >= ?")
        params.append(float(filters["min_amount"]))
    if filters.get("max_amount") is not None:
        conditions.append("transaction_amount <= ?")
        params.append(float(filters["max_amount"]))
    if filters.get("min_age") is not None:
        conditions.append("customer_age >= ?")
        params.append(int(filters["min_age"]))
    if filters.get("max_age") is not None:
        conditions.append("customer_age <= ?")
        params.append(int(filters["max_age"]))
    if filters.get("min_hour") is not None:
        conditions.append("transaction_hour >= ?")
        params.append(int(filters["min_hour"]))
    if filters.get("max_hour") is not None:
        conditions.append("transaction_hour <= ?")
        params.append(int(filters["max_hour"]))
    if filters.get("search"):
        conditions.append("(transaction_id LIKE ? OR transaction_location LIKE ? OR customer_home_location LIKE ?)")
        term = f"%{filters['search']}%"
        params.extend([term, term, term])
    if filters.get("risk_level") and filters["risk_level"] != "All":
        rl = filters["risk_level"]
        if rl == "Low":
            conditions.append("fraud_risk_score < 40.0")
        elif rl == "Medium":
            conditions.append("fraud_risk_score >= 40.0 AND fraud_risk_score < 70.0")
        elif rl == "High":
            conditions.append("fraud_risk_score >= 70.0")

    return conditions, params


# ─────────────────────────────────────────────────────────────
# Dashboard Data Queries
# ─────────────────────────────────────────────────────────────
def get_dashboard_summary(filters=None):
    """Get aggregated dashboard summary from SQLite."""
    if not db_exists():
        return None

    conditions, params = build_filter_conditions(filters)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with get_db() as conn:
        cursor = conn.cursor()

        cursor.execute(f"""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count,
                SUM(CASE WHEN fraud_status = 'Genuine' THEN 1 ELSE 0 END) as genuine_count,
                AVG(transaction_amount) as avg_amount,
                AVG(fraud_risk_score) as avg_risk_score,
                SUM(CASE WHEN is_suspicious = 1 THEN 1 ELSE 0 END) as susp_count
            FROM transactions {where_clause}
        """, params)
        agg = cursor.fetchone()
        total = agg["total"] or 0
        fraud_count = agg["fraud_count"] or 0
        genuine_count = agg["genuine_count"] or 0
        avg_amount = float(agg["avg_amount"] or 0.0)
        avg_risk_score = float(agg["avg_risk_score"] or 0.0)
        susp_count = agg["susp_count"] or 0

        cursor.execute(f"""
            SELECT merchant_category as category, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count,
                   AVG(fraud_risk_score) as avg_risk_score
            FROM transactions {where_clause}
            GROUP BY merchant_category ORDER BY count DESC
        """, params)
        cat_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in cat_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT location_mismatch, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY location_mismatch
        """, params)
        loc_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in loc_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT device_type, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY device_type
        """, params)
        dev_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in dev_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT payment_method, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY payment_method
        """, params)
        pay_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in pay_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT transaction_hour as hour, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY transaction_hour ORDER BY transaction_hour ASC
        """, params)
        hour_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in hour_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT customer_risk_profile as risk_profile, COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY customer_risk_profile
        """, params)
        profile_breakdown = [dict(r) for r in cursor.fetchall()]
        for c in profile_breakdown:
            c["fraud_rate"] = round(c["fraud_count"] / c["count"] * 100, 2) if c["count"] > 0 else 0.0

        cursor.execute(f"""
            SELECT 
                CASE 
                    WHEN fraud_risk_score < 20 THEN '0-20'
                    WHEN fraud_risk_score < 40 THEN '20-40'
                    WHEN fraud_risk_score < 60 THEN '40-60'
                    WHEN fraud_risk_score < 80 THEN '60-80'
                    ELSE '80-100'
                END as bin,
                COUNT(*) as count,
                SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count
            FROM transactions {where_clause}
            GROUP BY bin ORDER BY bin ASC
        """, params)
        risk_dist = [dict(r) for r in cursor.fetchall()]

    fraud_rate_pct = round((fraud_count / total * 100), 2) if total > 0 else 0.0
    susp_rate_pct = round((susp_count / total * 100), 2) if total > 0 else 0.0

    return {
        "total_transactions": total,
        "fraud_transactions": fraud_count,
        "genuine_transactions": genuine_count,
        "fraud_rate_pct": fraud_rate_pct,
        "average_transaction_amount": round(avg_amount, 2),
        "average_fraud_risk_score": round(avg_risk_score, 2),
        "suspicious_transactions": susp_count,
        "suspicious_rate_pct": susp_rate_pct,
        "breakdown_by_category": cat_breakdown,
        "breakdown_by_location_mismatch": loc_breakdown,
        "breakdown_by_device": dev_breakdown,
        "breakdown_by_payment_method": pay_breakdown,
        "breakdown_by_hour": hour_breakdown,
        "breakdown_by_risk_profile": profile_breakdown,
        "risk_score_distribution": risk_dist
    }


def get_feature_breakdown(feature_key, filters=None):
    """Aggregate breakdown and metrics for any model feature from SQLite."""
    if not db_exists():
        return None
    cfg = FEATURE_CONFIG.get(feature_key)
    if not cfg:
        return None

    conditions, params = build_filter_conditions(filters)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    if cfg["type"] == "cat":
        expr = cfg["col"]
        order = f"{cfg['col']} ASC" if cfg["col"] in ["transaction_hour", "transactions_last_24h", "failed_attempts_last_24h"] else "count DESC"
    else:
        expr = "CASE " + " ".join(cfg["cases"]) + " END"
        order = "count DESC"

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT {expr} as bucket,
                   COUNT(*) as count,
                   SUM(CASE WHEN fraud_status = 'Fraud' THEN 1 ELSE 0 END) as fraud_count,
                   AVG(fraud_risk_score) as avg_risk,
                   AVG(transaction_amount) as avg_amount
            FROM transactions {where_clause}
            GROUP BY bucket
            ORDER BY {order}
        """, params)
        rows = [dict(r) for r in cursor.fetchall()]
        for r in rows:
            r["fraud_rate"] = round(r["fraud_count"] / r["count"] * 100, 2) if r["count"] > 0 else 0.0
            r["avg_risk"] = round(float(r["avg_risk"] or 0.0), 1)
            r["avg_amount"] = round(float(r["avg_amount"] or 0.0), 2)
            r["genuine_count"] = r["count"] - r["fraud_count"]
        return rows


def get_transactions_df(page=1, page_size=50, filters=None):
    """Fetch paginated transaction data as DataFrame with all model feature filters."""
    if not db_exists():
        return pd.DataFrame(), 0

    conditions, params = build_filter_conditions(filters)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM transactions {where_clause}", params)
        total = cursor.fetchone()[0]

        offset = (page - 1) * page_size
        cursor.execute(f"""
            SELECT * FROM transactions {where_clause}
            ORDER BY transaction_datetime DESC
            LIMIT ? OFFSET ?
        """, params + [page_size, offset])
        rows = cursor.fetchall()
        if rows:
            df = pd.DataFrame([dict(r) for r in rows])
        else:
            df = pd.DataFrame()

    return df, total


# ─────────────────────────────────────────────────────────────
# Plotly Theme & Chart Helpers
# ─────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94A3B8", size=12),
    margin=dict(l=36, r=24, t=36, b=36),
    legend=dict(
        bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94A3B8", size=12),
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
    xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)"),
    hoverlabel=dict(
        bgcolor="#111827",
        bordercolor="rgba(99, 102, 241, 0.45)",
        font=dict(family="Inter, sans-serif", color="#E5E7EB", size=12),
    ),
)


def risk_gauge(score):
    """Render a circular/radial Plotly risk score gauge (0-100) colored by risk level."""
    if score < 40:
        gauge_color = "#10B981"
        bar_bg = "rgba(16, 185, 129, 0.12)"
    elif score < 70:
        gauge_color = "#F59E0B"
        bar_bg = "rgba(245, 158, 11, 0.14)"
    else:
        gauge_color = "#F43F5E"
        bar_bg = "rgba(244, 63, 94, 0.18)"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number=dict(
            font=dict(size=44, color=gauge_color, family="JetBrains Mono, monospace"),
            suffix="/100",
            valueformat=".1f",
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickcolor="#64748B",
                tickwidth=1.5,
                tickfont=dict(color="#94A3B8", family="JetBrains Mono, monospace", size=11),
            ),
            bar=dict(color=gauge_color, thickness=0.28),
            bgcolor=bar_bg,
            borderwidth=1,
            bordercolor="rgba(255, 255, 255, 0.08)",
            steps=[
                dict(range=[0, 40], color="rgba(16, 185, 129, 0.08)"),
                dict(range=[40, 70], color="rgba(245, 158, 11, 0.08)"),
                dict(range=[70, 100], color="rgba(244, 63, 94, 0.12)"),
            ],
            threshold=dict(
                line=dict(color="#E5E7EB", width=2.5),
                thickness=0.82,
                value=RISK_SCORE_THRESHOLD,
            ),
        ),
        title=dict(
            text="<span style='font-family: Inter, sans-serif; font-weight: 600; letter-spacing: 0.08em; color: #94A3B8;'>RISK SCORE INDEX</span>",
            font=dict(size=12),
        ),
    ))
    fig.update_layout(
        height=260,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#94A3B8"),
        margin=dict(l=24, r=24, t=48, b=16),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# App State, Top Bar & Horizontal Pill Navigation
# ─────────────────────────────────────────────────────────────
PAGES = [
    "Dashboard",
    "Transaction Check",
    "Batch Upload",
    "Transaction Explorer",
    "Model Insights",
]

if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGES:
    st.session_state["current_page"] = PAGES[0]

engine = load_ml_engine()

# Top Bar: Logo + Title + Single Status Chip Row + Live Pulsing Dot
st.markdown(
    f"""
    <div class="fs-topbar">
        <div class="fs-brand">
            <div class="fs-logo-badge">{icon_svg("shield", 22)}</div>
            <div>
                <div class="fs-brand-title">FraudShield AI</div>
                <div class="fs-brand-sub">Risk Operations Console</div>
            </div>
        </div>
        <div class="fs-status-row">
            <div class="fs-chip">{icon_svg("cpu", 14)}<span>Dual ML Core</span></div>
            <div class="fs-chip">{icon_svg("shield", 14)}<span>Stripe Radar Rules</span></div>
            <div class="fs-chip fs-mono">{icon_svg("clock", 14)}<span>0.02ms latency</span></div>
            <div class="fs-chip fs-chip-live"><span class="fs-pulse-dot"></span><span>System Active</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Horizontal Pill-Style Tab Bar (no duplicate Previous/Next buttons)
selected_page = st.segmented_control(
    "Navigation",
    PAGES,
    default=st.session_state["current_page"],
    label_visibility="collapsed",
)
if selected_page and selected_page != st.session_state["current_page"]:
    st.session_state["current_page"] = selected_page
    st.rerun()

page = st.session_state["current_page"]


# ─────────────────────────────────────────────────────────────
# PAGE 1: Dashboard
# ─────────────────────────────────────────────────────────────
if page == "Dashboard":
    st.markdown(
        """
        <div class="fs-page-header">
            <h1 class="fs-page-title">Risk Operations Dashboard</h1>
            <p class="fs-page-subtitle">Real-time fraud intelligence across scored transactions using Logistic Regression, LightGBM, and behavioral rules.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Global Filters (All Model Features)", expanded=False):
        fcol1, fcol2, fcol3, fcol4 = st.columns(4)
        with fcol1:
            f_cat = st.selectbox("Merchant Category", ["All"] + MERCHANT_CATEGORIES, key="dash_cat")
            f_pay = st.selectbox("Payment Method", ["All"] + PAYMENT_METHODS, key="dash_pay")
            f_status = st.selectbox("Fraud Status", ["All", "Fraud", "Genuine"], key="dash_status")
        with fcol2:
            f_loc = st.selectbox("Transaction City", ["All"] + CITIES, key="dash_loc")
            f_risk = st.selectbox("Risk Profile", ["All"] + RISK_PROFILES, key="dash_risk")
            f_susp = st.selectbox("Suspicious Status", ["All", "Suspicious", "Normal"], key="dash_susp")
        with fcol3:
            f_home = st.selectbox("Customer Home City", ["All"] + CITIES, key="dash_home")
            f_intl = st.selectbox("International", ["All", "Yes", "No"], key="dash_intl")
            f_hour_range = st.slider("Transaction Hour", 0, 23, (0, 23), key="dash_hour")
        with fcol4:
            f_dev = st.selectbox("Device Type", ["All"] + DEVICE_TYPES, key="dash_dev")
            f_mismatch = st.selectbox("Location Mismatch", ["All", "Yes", "No"], key="dash_mismatch")
            f_amt_range = st.slider("Amount Range (₹)", 0, 100000, (0, 100000), step=1000, key="dash_amt")

    filters = {}
    if f_cat != "All":
        filters["merchant_category"] = f_cat
    if f_loc != "All":
        filters["location"] = f_loc
    if f_home != "All":
        filters["home_location"] = f_home
    if f_dev != "All":
        filters["device_type"] = f_dev
    if f_pay != "All":
        filters["payment_method"] = f_pay
    if f_risk != "All":
        filters["risk_profile"] = f_risk
    if f_intl != "All":
        filters["international_transaction"] = f_intl
    if f_mismatch != "All":
        filters["location_mismatch"] = f_mismatch
    if f_status != "All":
        filters["fraud_status"] = f_status
    if f_susp != "All":
        filters["is_suspicious"] = (f_susp == "Suspicious")
    if f_amt_range != (0, 100000):
        filters["min_amount"] = f_amt_range[0]
        filters["max_amount"] = f_amt_range[1]
    if f_hour_range != (0, 23):
        filters["min_hour"] = f_hour_range[0]
        filters["max_hour"] = f_hour_range[1]

    summary = get_dashboard_summary(filters or None)

    if summary:
        # Row 1: 6 KPI Glass Cards
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            kpi_card("Total Transactions", f"{summary['total_transactions']:,}", "Scored records", "activity", "indigo")
        with k2:
            kpi_card("Fraud", f"{summary['fraud_transactions']:,}", f"{summary['fraud_rate_pct']}% fraud rate", "alert", "red")
        with k3:
            kpi_card("Genuine", f"{summary['genuine_transactions']:,}", "Verified legitimate", "check", "green")
        with k4:
            kpi_card("Avg Amount", f"₹{summary['average_transaction_amount']:,.0f}", "Mean ticket value", "rupee", "cyan")
        with k5:
            kpi_card("Avg Risk Score", f"{summary['average_fraud_risk_score']:.1f}", "Scale 0 - 100", "gauge", "indigo")
        with k6:
            kpi_card("Suspicious", f"{summary['suspicious_transactions']:,}", f"{summary['suspicious_rate_pct']}% flagged", "zap", "amber")

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Row 2 (Bento Grid): Large Hourly Fraud Trend + Location Mismatch Donut
        b1_left, b1_right = st.columns([1.65, 1], gap="medium")
        with b1_left:
            with st.container(border=True):
                section_header("Hourly Fraud Rate Trend", "clock")
                hour_df = pd.DataFrame(summary["breakdown_by_hour"])
                if not hour_df.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=hour_df["hour"],
                        y=hour_df["fraud_rate"],
                        mode="lines+markers",
                        name="Fraud Rate (%)",
                        line=dict(color="#22D3EE", width=3, shape="spline"),
                        marker=dict(size=7, color="#22D3EE", line=dict(color="#0B0F1A", width=1.5)),
                        fill="tozeroy",
                        fillcolor="rgba(34, 211, 238, 0.10)",
                        hovertemplate="Hour %{x}:00<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=350,
                        xaxis_title="Hour of Day (0-23)",
                        yaxis_title="Fraud Rate (%)",
                        showlegend=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with b1_right:
            with st.container(border=True):
                section_header("Location Mismatch Impact", "map-pin")
                loc_df = pd.DataFrame(summary["breakdown_by_location_mismatch"])
                if not loc_df.empty:
                    loc_df["label"] = loc_df["location_mismatch"].map(
                        {"Yes": "Location Mismatch", "No": "Home City Match"}
                    ).fillna(loc_df["location_mismatch"])
                    fig = px.pie(
                        loc_df,
                        names="label",
                        values="fraud_count",
                        color="label",
                        color_discrete_map={"Location Mismatch": "#F43F5E", "Home City Match": "#10B981"},
                        hole=0.58,
                    )
                    donut_layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ["xaxis", "yaxis", "legend"]}
                    fig.update_layout(
                        **donut_layout,
                        height=350,
                        showlegend=True,
                        legend=dict(
                            bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#94A3B8", size=12),
                            orientation="h",
                            yanchor="bottom",
                            y=-0.12,
                            xanchor="center",
                            x=0.5,
                        ),
                    )
                    fig.update_traces(
                        textinfo="percent",
                        textfont=dict(color="#E5E7EB", size=13),
                        hovertemplate="%{label}<br>Fraud Count: %{value:,} (%{percent})<extra></extra>",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Row 3 (Bento Grid): Fraud by Merchant Category + Fraud by Device
        b2_left, b2_right = st.columns([1.2, 1], gap="medium")
        with b2_left:
            with st.container(border=True):
                section_header("Fraud Rate by Merchant Category", "bar-chart")
                cat_df = pd.DataFrame(summary["breakdown_by_category"])
                if not cat_df.empty:
                    fig = go.Figure(go.Bar(
                        x=cat_df["category"],
                        y=cat_df["fraud_rate"],
                        name="Fraud Rate (%)",
                        marker=dict(
                            color=cat_df["fraud_rate"],
                            colorscale=[[0, "#6366F1"], [0.5, "#22D3EE"], [1, "#F43F5E"]],
                            cornerradius=6,
                        ),
                        text=[f"{v:.1f}%" for v in cat_df["fraud_rate"]],
                        textposition="outside",
                        textfont=dict(color="#E5E7EB", size=11),
                        hovertemplate="%{x}<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=360,
                        showlegend=False,
                        xaxis_title="Merchant Category",
                        yaxis_title="Fraud Rate (%)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with b2_right:
            with st.container(border=True):
                section_header("Fraud by Device Type", "smartphone")
                dev_df = pd.DataFrame(summary["breakdown_by_device"])
                if not dev_df.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=dev_df["device_type"],
                        y=dev_df["count"],
                        name="Total",
                        marker=dict(color="#6366F1", cornerradius=6),
                        hovertemplate="%{x}<br>Total: %{y:,}<extra></extra>",
                    ))
                    fig.add_trace(go.Bar(
                        x=dev_df["device_type"],
                        y=dev_df["fraud_count"],
                        name="Fraud",
                        marker=dict(color="#F43F5E", cornerradius=6),
                        hovertemplate="%{x}<br>Fraud: %{y:,}<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=360,
                        barmode="group",
                        xaxis_title="Device Type",
                        yaxis_title="Transactions (Count)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Row 4 (Bento Grid): Risk Score Distribution + Customer Risk Profile + Payment Method
        b3_left, b3_mid, b3_right = st.columns([1.15, 0.9, 0.95], gap="medium")
        with b3_left:
            with st.container(border=True):
                section_header("Risk Score Distribution", "gauge")
                risk_df = pd.DataFrame(summary["risk_score_distribution"])
                if not risk_df.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=risk_df["bin"],
                        y=risk_df["count"],
                        name="Total",
                        marker=dict(color="#6366F1", cornerradius=6),
                        opacity=0.85,
                        hovertemplate="Score %{x}<br>Total: %{y:,}<extra></extra>",
                    ))
                    fig.add_trace(go.Bar(
                        x=risk_df["bin"],
                        y=risk_df["fraud_count"],
                        name="Fraud",
                        marker=dict(color="#F43F5E", cornerradius=6),
                        hovertemplate="Score %{x}<br>Fraud: %{y:,}<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=340,
                        barmode="overlay",
                        xaxis_title="Risk Score Bin (0-100)",
                        yaxis_title="Transactions (Count)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with b3_mid:
            with st.container(border=True):
                section_header("Customer Risk Profile", "user")
                prof_df = pd.DataFrame(summary["breakdown_by_risk_profile"])
                if not prof_df.empty:
                    color_map = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#F43F5E"}
                    fig = go.Figure(go.Bar(
                        x=prof_df["risk_profile"],
                        y=prof_df["fraud_rate"],
                        name="Fraud Rate (%)",
                        marker=dict(
                            color=[color_map.get(p, "#6366F1") for p in prof_df["risk_profile"]],
                            cornerradius=6,
                        ),
                        text=[f"{v:.1f}%" for v in prof_df["fraud_rate"]],
                        textposition="outside",
                        textfont=dict(color="#E5E7EB", size=11),
                        hovertemplate="%{x} Risk<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=340,
                        showlegend=False,
                        xaxis_title="Risk Profile Tier",
                        yaxis_title="Fraud Rate (%)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        with b3_right:
            with st.container(border=True):
                section_header("Payment Method", "credit-card")
                pay_df = pd.DataFrame(summary["breakdown_by_payment_method"])
                if not pay_df.empty:
                    fig = go.Figure(go.Bar(
                        x=pay_df["payment_method"],
                        y=pay_df["fraud_rate"],
                        name="Fraud Rate (%)",
                        marker=dict(
                            color=pay_df["fraud_rate"],
                            colorscale=[[0, "#6366F1"], [1, "#22D3EE"]],
                            cornerradius=6,
                        ),
                        text=[f"{v:.1f}%" for v in pay_df["fraud_rate"]],
                        textposition="outside",
                        textfont=dict(color="#E5E7EB", size=11),
                        hovertemplate="%{x}<br>Fraud Rate: %{y:.2f}%<extra></extra>",
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        height=340,
                        showlegend=False,
                        xaxis_title="Payment Method",
                        yaxis_title="Fraud Rate (%)",
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Interactive Feature Deep Dive
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            section_header("Model Feature Deep Dive", "sliders")
            feature_options = {k: v["label"] for k, v in FEATURE_CONFIG.items()}
            sel_feature_col = st.selectbox(
                "Select a model feature to inspect",
                list(feature_options.keys()),
                format_func=lambda k: feature_options[k],
                key="dash_feature_selector",
            )
            feat_data = get_feature_breakdown(sel_feature_col, filters or None)
            if feat_data:
                df_feat = pd.DataFrame(feat_data)
                fk1, fk2, fk3, fk4 = st.columns(4)
                highest_fraud_row = df_feat.loc[df_feat["fraud_rate"].idxmax()]
                lowest_fraud_row = df_feat.loc[df_feat["fraud_rate"].idxmin()]
                most_common_row = df_feat.loc[df_feat["count"].idxmax()]
                with fk1:
                    kpi_card("Highest Fraud Rate", str(highest_fraud_row["bucket"]), f"{highest_fraud_row['fraud_rate']}% ({highest_fraud_row['fraud_count']:,} txns)", "alert", "red")
                with fk2:
                    kpi_card("Lowest Fraud Rate", str(lowest_fraud_row["bucket"]), f"{lowest_fraud_row['fraud_rate']}% ({lowest_fraud_row['fraud_count']:,} txns)", "check", "green")
                with fk3:
                    kpi_card("Highest Volume", str(most_common_row["bucket"]), f"{most_common_row['count']:,} transactions", "activity", "cyan")
                with fk4:
                    kpi_card("Peak Avg Risk", str(df_feat.loc[df_feat["avg_risk"].idxmax()]["bucket"]), f"Score {df_feat['avg_risk'].max():.1f}/100", "gauge", "amber")

                fig_feature = make_subplots(specs=[[{"secondary_y": True}]])
                fig_feature.add_trace(
                    go.Bar(
                        name="Genuine",
                        x=df_feat["bucket"],
                        y=df_feat["genuine_count"],
                        marker=dict(color="#10B981", cornerradius=6),
                        opacity=0.85,
                    ),
                    secondary_y=False,
                )
                fig_feature.add_trace(
                    go.Bar(
                        name="Fraud",
                        x=df_feat["bucket"],
                        y=df_feat["fraud_count"],
                        marker=dict(color="#F43F5E", cornerradius=6),
                        opacity=0.92,
                    ),
                    secondary_y=False,
                )
                fig_feature.add_trace(
                    go.Scatter(
                        name="Fraud Rate (%)",
                        x=df_feat["bucket"],
                        y=df_feat["fraud_rate"],
                        mode="lines+markers",
                        line=dict(color="#22D3EE", width=2.5),
                        marker=dict(size=7, color="#22D3EE"),
                    ),
                    secondary_y=True,
                )
                fig_feature.update_layout(
                    **PLOTLY_LAYOUT,
                    height=380,
                    barmode="stack",
                )
                fig_feature.update_yaxes(title_text="Transactions (Count)", secondary_y=False, gridcolor="rgba(255,255,255,0.06)")
                fig_feature.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, gridcolor="rgba(255,255,255,0.04)")
                st.plotly_chart(fig_feature, use_container_width=True)

                with st.expander(f"Feature Breakdown Table: {feature_options[sel_feature_col]}", expanded=False):
                    display_df = df_feat.rename(columns={
                        "bucket": "Feature Value / Bucket",
                        "count": "Total Volume",
                        "genuine_count": "Genuine Count",
                        "fraud_count": "Fraud Count",
                        "fraud_rate": "Fraud Rate (%)",
                        "avg_risk": "Avg Risk Score (0-100)",
                        "avg_amount": "Avg Amount (₹)",
                    }).copy()
                    display_df["Avg Amount (₹)"] = display_df["Avg Amount (₹)"].apply(lambda x: f"₹{x:,.2f}")
                    display_df["Fraud Rate (%)"] = display_df["Fraud Rate (%)"].apply(lambda x: f"{x:.2f}%")
                    st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.warning("No database available. Please seed the database first.")


# ─────────────────────────────────────────────────────────────
# PAGE 2: Transaction Check
# ─────────────────────────────────────────────────────────────
elif page == "Transaction Check":
    st.markdown(
        """
        <div class="fs-page-header">
            <h1 class="fs-page-title">Real-Time Transaction Check</h1>
            <p class="fs-page-subtitle">Score a single transaction through the Dual ML Engine for fraud probability, risk index, and top risk drivers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        # Quick Presets
        section_header("Quick Test Presets", "zap")
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            if st.button("Safe Transaction", use_container_width=True, type="secondary"):
                st.session_state["preset"] = {
                    "amount": 2500.0, "avg_amount": 2400.0, "category": "Grocery", "age": 32,
                    "income": 750000, "risk": "Low", "home": "Mumbai",
                    "txn_loc": "Mumbai", "distance": 0.0, "loc_mismatch": "No",
                    "device": "Mobile", "payment": "Online",
                    "intl": "No", "fails": 0, "tx24h": 2, "tenure": 4.0, "tx30d": 18
                }
        with pc2:
            if st.button("Medium Risk", use_container_width=True, type="secondary"):
                st.session_state["preset"] = {
                    "amount": 15000.0, "avg_amount": 5000.0, "category": "Electronics", "age": 28,
                    "income": 500000, "risk": "Medium", "home": "Delhi",
                    "txn_loc": "Jaipur", "distance": 280.0, "loc_mismatch": "Yes",
                    "device": "Laptop", "payment": "Contactless",
                    "intl": "No", "fails": 1, "tx24h": 4, "tenure": 2.0, "tx30d": 22
                }
        with pc3:
            if st.button("High Risk / Fraud", use_container_width=True, type="secondary"):
                st.session_state["preset"] = {
                    "amount": 48000.0, "avg_amount": 3500.0, "category": "Jewelry", "age": 45,
                    "income": 400000, "risk": "High", "home": "Chennai",
                    "txn_loc": "Delhi", "distance": 1750.0, "loc_mismatch": "Yes",
                    "device": "Tablet", "payment": "Mobile Wallet",
                    "intl": "Yes", "fails": 3, "tx24h": 7, "tenure": 1.0, "tx30d": 35
                }

        preset = st.session_state.get("preset", {})

        with st.form("txn_form", clear_on_submit=False):
            # Group 1: Financial
            with st.container(border=True):
                section_header("Financial", "rupee")
                c1, c2, c3 = st.columns(3)
                with c1:
                    amount = st.number_input("Transaction Amount (₹)", min_value=1.0,
                                             value=float(preset.get("amount", 5000.0)), step=100.0)
                with c2:
                    avg_amount = st.number_input("Customer Avg Ticket (₹)", min_value=1.0,
                                                 value=float(preset.get("avg_amount", 5000.0)), step=100.0)
                with c3:
                    category = st.selectbox("Merchant Category", MERCHANT_CATEGORIES,
                                            index=MERCHANT_CATEGORIES.index(preset.get("category", "Online Shopping")))
                c4, c5 = st.columns(2)
                with c4:
                    txn_date = st.date_input("Transaction Date", value=datetime.now().date())
                with c5:
                    txn_time = st.time_input("Transaction Time", value=datetime.now().time())

            # Group 2: Location
            with st.container(border=True):
                section_header("Location", "map-pin")
                g1, g2 = st.columns(2)
                with g1:
                    home_loc = st.selectbox("Customer Home City", CITIES,
                                            index=CITIES.index(preset.get("home", "Mumbai")))
                with g2:
                    txn_loc = st.selectbox("Transaction City", CITIES,
                                           index=CITIES.index(preset.get("txn_loc", "Mumbai")))
                g3, g4 = st.columns(2)
                with g3:
                    default_dist = preset.get("distance", 0.0 if home_loc == txn_loc else 350.0)
                    distance = st.number_input("Distance From Home (km)", min_value=0.0,
                                               value=float(default_dist), step=25.0)
                with g4:
                    mismatch_opts = ["Auto-Detect", "Yes", "No"]
                    preset_mismatch = preset.get("loc_mismatch", "Auto-Detect")
                    loc_mismatch_choice = st.selectbox(
                        "Location Mismatch",
                        mismatch_opts,
                        index=mismatch_opts.index(preset_mismatch) if preset_mismatch in mismatch_opts else 0,
                    )

            # Group 3: Customer Profile
            with st.container(border=True):
                section_header("Customer Profile", "user")
                cp1, cp2, cp3 = st.columns(3)
                with cp1:
                    age = st.number_input("Customer Age", min_value=18, max_value=100,
                                          value=int(preset.get("age", 35)))
                with cp2:
                    income = st.number_input("Annual Income (₹)", min_value=0,
                                             value=int(preset.get("income", 600000)), step=50000)
                with cp3:
                    risk_profile = st.selectbox("Risk Profile Tier", RISK_PROFILES,
                                                index=RISK_PROFILES.index(preset.get("risk", "Medium")))
                cp4, cp5 = st.columns(2)
                with cp4:
                    tenure = st.number_input("Customer Tenure (years)", min_value=0.0,
                                             value=float(preset.get("tenure", 3.0)), step=0.5)
                with cp5:
                    txns_30d = st.number_input("Txns Last 30 Days", min_value=0,
                                               value=int(preset.get("tx30d", 15)))

            # Group 4: Device & Velocity
            with st.container(border=True):
                section_header("Device & Velocity", "smartphone")
                cd1, cd2, cd3 = st.columns(3)
                with cd1:
                    device = st.selectbox("Device Type", DEVICE_TYPES,
                                          index=DEVICE_TYPES.index(preset.get("device", "Mobile")))
                with cd2:
                    payment = st.selectbox("Payment Method", PAYMENT_METHODS,
                                           index=PAYMENT_METHODS.index(preset.get("payment", "Online")))
                with cd3:
                    intl = st.selectbox("International", ["No", "Yes"],
                                        index=1 if preset.get("intl") == "Yes" else 0)
                cd4, cd5 = st.columns(2)
                with cd4:
                    txns_24h = st.number_input("Transactions (Last 24h)", min_value=0,
                                               value=int(preset.get("tx24h", 1)))
                with cd5:
                    failed_attempts = st.number_input("Failed Attempts (Last 24h)", min_value=0,
                                                      value=int(preset.get("fails", 0)))

            # Derived Features Compact Monospace Strip
            calc_ratio = amount / (avg_amount + 1e-5)
            calc_velocity = txns_24h + failed_attempts
            calc_night = "Yes" if 0 <= txn_time.hour <= 5 else "No"
            calc_mismatch = (
                loc_mismatch_choice
                if loc_mismatch_choice != "Auto-Detect"
                else ("Yes" if home_loc != txn_loc else "No")
            )

            st.markdown(
                f"""
                <div class="fs-derived-strip">
                    <span>DERIVED FEATURES</span>
                    <span>Ratio: <b>{calc_ratio:.2f}x</b></span>
                    <span>Velocity: <b>{calc_velocity}</b></span>
                    <span>Late Night: <b>{calc_night}</b></span>
                    <span>Mismatch: <b>{calc_mismatch}</b></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            submitted = st.form_submit_button("Analyze Transaction", use_container_width=True, type="primary")

    if submitted and engine.get("loaded"):
        txn_datetime = datetime.combine(txn_date, txn_time).strftime("%Y-%m-%d %H:%M:%S")
        txn_dict = {
            "transaction_amount": amount,
            "customer_avg_transaction_amount": avg_amount,
            "merchant_category": category,
            "transaction_datetime": txn_datetime,
            "customer_age": age,
            "customer_income_annual": income,
            "customer_risk_profile": risk_profile,
            "customer_home_location": home_loc,
            "transaction_location": txn_loc,
            "distance_from_home_km": distance,
            "location_mismatch": None if loc_mismatch_choice == "Auto-Detect" else loc_mismatch_choice,
            "device_type": device,
            "payment_method": payment,
            "international_transaction": intl,
            "customer_tenure_years": tenure,
            "transactions_last_30_days": txns_30d,
            "failed_attempts_last_24h": failed_attempts,
            "transactions_last_24h": txns_24h,
        }
        with st.spinner("Analyzing transaction..."):
            st.session_state["last_txn_result"] = predict_one(engine, txn_dict)
            st.session_state["last_txn_dict"] = txn_dict

    # Right Sticky Result Panel
    with right_col:
        st.markdown('<div class="fs-sticky-anchor"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            section_header("Risk Assessment Result", "shield")
            result = st.session_state.get("last_txn_result")
            last_txn = st.session_state.get("last_txn_dict", {})

            if result:
                score = result["risk_score"]
                r_level = risk_level_from_score(score)
                prob_pct = result["fraud_probability"] * 100.0
                prob_color = "#F43F5E" if result["fraud_status"] == "Fraud" else ("#F59E0B" if r_level == "Medium" else "#10B981")

                st.plotly_chart(risk_gauge(score), use_container_width=True)

                susp_html = risk_badge("Suspicious") if result["is_suspicious"] else ""
                st.markdown(
                    f"""
                    <div style="display: flex; flex-direction: column; align-items: center; gap: 10px; margin-bottom: 18px;">
                        <div style="display: flex; gap: 8px; flex-wrap: wrap; justify-content: center;">
                            {risk_badge(r_level + " Risk")}
                            {risk_badge(result["fraud_status"])}
                            {susp_html}
                        </div>
                        <div style="font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: #94A3B8; margin-top: 4px;">
                            Fraud Probability
                        </div>
                        <div class="fs-mono" style="font-size: 2.25rem; font-weight: 700; color: {prob_color}; line-height: 1.1;">
                            {prob_pct:.1f}%
                        </div>
                        <div class="fs-mono" style="font-size: 0.75rem; color: #64748B;">
                            Threshold Boundary: {FRAUD_PROB_THRESHOLD*100:.0f}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                section_header("Top Reasons", "bar-chart")
                weights = compute_reason_weights(result["top_reasons"], result["augmented_info"], last_txn)
                bar_color = "#F43F5E" if r_level == "High" else ("#F59E0B" if r_level == "Medium" else "#10B981")
                for reason, w in zip(result["top_reasons"], weights):
                    clean_reason = strip_emojis(reason)
                    st.markdown(
                        f"""
                        <div class="fs-reason-item">
                            <div style="display: flex; justify-content: space-between; align-items: baseline; gap: 8px;">
                                <div class="fs-reason-text">{clean_reason}</div>
                                <span class="fs-mono" style="font-size: 0.72rem; color: #94A3B8; flex-shrink: 0;">{w}%</span>
                            </div>
                            <div class="fs-reason-bar-track">
                                <div class="fs-reason-bar-fill" style="width: {w}%; background: {bar_color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    """
                    <div style="text-align: center; padding: 48px 16px; color: #94A3B8;">
                        <div style="margin-bottom: 12px; color: #6366F1;">Ready for Scoring</div>
                        <div style="font-size: 0.88rem; line-height: 1.5; color: #64748B;">
                            Configure transaction attributes on the left or choose a quick preset, then click <b>Analyze Transaction</b> to view the risk gauge, probability, and contributing factors.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────
# PAGE 3: Batch Upload
# ─────────────────────────────────────────────────────────────
elif page == "Batch Upload":
    st.markdown(
        """
        <div class="fs-page-header">
            <h1 class="fs-page-title">Batch CSV Scoring</h1>
            <p class="fs-page-subtitle">Upload a transaction CSV to run bulk fraud inference and export scored results with risk explanations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_data = {
        "transaction_amount": [2500, 15000, 48000],
        "merchant_category": ["Grocery", "Electronics", "Jewelry"],
        "transaction_datetime": ["2025-06-15 10:30:00", "2025-06-15 14:00:00", "2025-06-16 02:15:00"],
        "customer_age": [32, 28, 45],
        "customer_income_annual": [750000, 500000, 400000],
        "customer_risk_profile": ["Low", "Medium", "High"],
        "customer_home_location": ["Mumbai", "Delhi", "Chennai"],
        "transaction_location": ["Mumbai", "Jaipur", "Delhi"],
        "device_type": ["Mobile", "Laptop", "Tablet"],
        "payment_method": ["Online", "Contactless", "Mobile Wallet"],
        "international_transaction": ["No", "No", "Yes"],
        "failed_attempts_last_24h": [0, 1, 3],
        "transactions_last_24h": [2, 4, 7],
    }
    sample_df = pd.DataFrame(sample_data)
    csv_buffer = io.StringIO()
    sample_df.to_csv(csv_buffer, index=False)

    with st.container(border=True):
        top_u1, top_u2 = st.columns([3, 1])
        with top_u1:
            section_header("Upload Transaction Dataset (CSV)", "upload")
        with top_u2:
            st.download_button(
                "Download sample CSV",
                csv_buffer.getvalue(),
                "fraud_check_template.csv",
                "text/csv",
                use_container_width=True,
                type="secondary",
            )

        uploaded_file = st.file_uploader(
            "Drag and drop your CSV file here or browse",
            type=["csv"],
            help="Upload a CSV with transaction data for batch scoring",
        )

    if uploaded_file is not None and engine.get("loaded"):
        df_upload = pd.read_csv(uploaded_file)
        st.markdown(
            f'<div class="fs-mono" style="font-size: 0.85rem; color: #94A3B8; margin: 8px 0 12px;">Loaded <b>{len(df_upload):,}</b> transactions for batch scoring</div>',
            unsafe_allow_html=True,
        )

        if st.button("Score All Transactions", type="primary", use_container_width=True):
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, row in df_upload.iterrows():
                txn_dict = row.to_dict()
                for field in ["device_type", "payment_method", "international_transaction"]:
                    if field not in txn_dict or pd.isna(txn_dict.get(field)):
                        if field == "device_type":
                            txn_dict[field] = "Mobile"
                        elif field == "payment_method":
                            txn_dict[field] = "Online"
                        elif field == "international_transaction":
                            txn_dict[field] = "No"

                for field in ["failed_attempts_last_24h", "transactions_last_24h"]:
                    if field not in txn_dict or pd.isna(txn_dict.get(field)):
                        txn_dict[field] = 0 if "failed" in field else 1

                try:
                    pred = predict_one(engine, txn_dict)
                    results.append({
                        "transaction_id": txn_dict.get("transaction_id", f"BATCH_{idx+1:04d}"),
                        "transaction_amount": txn_dict["transaction_amount"],
                        "merchant_category": txn_dict.get("merchant_category", ""),
                        "fraud_status": pred["fraud_status"],
                        "fraud_probability": pred["fraud_probability"],
                        "risk_score": pred["risk_score"],
                        "is_suspicious": pred["is_suspicious"],
                        "top_reason": strip_emojis(pred["top_reasons"][0]) if pred["top_reasons"] else "",
                    })
                except Exception as e:
                    results.append({
                        "transaction_id": f"BATCH_{idx+1:04d}",
                        "transaction_amount": txn_dict.get("transaction_amount", 0),
                        "merchant_category": txn_dict.get("merchant_category", ""),
                        "fraud_status": "ERROR",
                        "fraud_probability": 0,
                        "risk_score": 0,
                        "is_suspicious": False,
                        "top_reason": str(e),
                    })

                progress_bar.progress((idx + 1) / len(df_upload))
                status_text.text(f"Processing {idx+1}/{len(df_upload)}...")

            status_text.text("Batch scoring complete.")
            results_df = pd.DataFrame(results)

            fraud_count = len(results_df[results_df["fraud_status"] == "Fraud"])
            susp_count = len(results_df[results_df["is_suspicious"] == True])
            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                kpi_card("Total Processed", f"{len(results_df):,}", "Batch evaluation rows", "activity", "indigo")
            with bc2:
                kpi_card("Fraud Detected", f"{fraud_count:,}", f"{fraud_count / max(1, len(results_df)) * 100:.1f}% positive rate", "alert", "red")
            with bc3:
                kpi_card("Suspicious Flagged", f"{susp_count:,}", "Behavioral anomalies", "zap", "amber")

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                section_header("Scored Results", "bar-chart")
                st.dataframe(
                    results_df.style.map(
                        lambda v: "background-color: rgba(244,63,94,0.16); color: #FDA4AF;"
                        if v == "Fraud" else ("background-color: rgba(16,185,129,0.16); color: #6EE7B7;" if v == "Genuine" else ""),
                        subset=["fraud_status"],
                    ),
                    use_container_width=True,
                    height=400,
                )
                csv_out = io.StringIO()
                results_df.to_csv(csv_out, index=False)
                st.download_button(
                    "Download Scored CSV",
                    csv_out.getvalue(),
                    "batch_scored_results.csv",
                    "text/csv",
                    use_container_width=True,
                    type="primary",
                )


# ─────────────────────────────────────────────────────────────
# PAGE 4: Transaction Explorer
# ─────────────────────────────────────────────────────────────
elif page == "Transaction Explorer":
    st.markdown(
        """
        <div class="fs-page-header">
            <h1 class="fs-page-title">Transaction Explorer</h1>
            <p class="fs-page-subtitle">Search, filter, and audit scored transactions across the database with record-level forensic inspection.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not db_exists():
        st.warning("Database not found. Please seed the database first.")
    else:
        with st.container(border=True):
            section_header("Filter Transactions", "search")
            fc1, fc2, fc3, fc4, fc5 = st.columns(5)
            with fc1:
                search = st.text_input("Search ID / Location", "")
            with fc2:
                fs = st.selectbox("Fraud Status", ["All", "Fraud", "Genuine"], key="exp_fs")
            with fc3:
                mc = st.selectbox("Category", ["All"] + MERCHANT_CATEGORIES, key="exp_mc")
            with fc4:
                rl = st.selectbox("Risk Level", ["All", "Low", "Medium", "High"], key="exp_rl")
            with fc5:
                susp = st.selectbox("Suspicious", ["All", "Yes", "No"], key="exp_susp")

            with st.expander("Additional Feature Filters", expanded=False):
                ef1, ef2, ef3, ef4 = st.columns(4)
                with ef1:
                    dev = st.selectbox("Device Type", ["All"] + DEVICE_TYPES, key="exp_dev")
                with ef2:
                    pay = st.selectbox("Payment Method", ["All"] + PAYMENT_METHODS, key="exp_pay")
                with ef3:
                    intl = st.selectbox("International", ["All", "Yes", "No"], key="exp_intl")
                with ef4:
                    mismatch = st.selectbox("Location Mismatch", ["All", "Yes", "No"], key="exp_mismatch")

        filters = {}
        if search:
            filters["search"] = search
        if fs != "All":
            filters["fraud_status"] = fs
        if mc != "All":
            filters["merchant_category"] = mc
        if rl != "All":
            filters["risk_level"] = rl
        if susp != "All":
            filters["is_suspicious"] = susp == "Yes"
        if dev != "All":
            filters["device_type"] = dev
        if pay != "All":
            filters["payment_method"] = pay
        if intl != "All":
            filters["international_transaction"] = intl
        if mismatch != "All":
            filters["location_mismatch"] = mismatch

        page_size = 50
        if "explorer_page" not in st.session_state:
            st.session_state["explorer_page"] = 1

        df_txns, total = get_transactions_df(
            page=st.session_state["explorer_page"],
            page_size=page_size,
            filters=filters or None,
        )
        total_pages = max(1, (total + page_size - 1) // page_size)
        if st.session_state["explorer_page"] > total_pages:
            st.session_state["explorer_page"] = 1

        nav1, nav2, nav3 = st.columns([1, 3, 1])
        with nav1:
            if st.button("Previous", disabled=st.session_state["explorer_page"] <= 1, use_container_width=True, type="secondary"):
                st.session_state["explorer_page"] -= 1
                st.rerun()
        with nav2:
            st.markdown(
                f'<div class="fs-mono" style="text-align: center; padding-top: 8px; color: #94A3B8; font-size: 0.84rem;">Showing <b>{len(df_txns)}</b> of <b>{total:,}</b> records &bull; Page <b>{st.session_state["explorer_page"]}</b> of <b>{total_pages}</b></div>',
                unsafe_allow_html=True,
            )
        with nav3:
            if st.button("Next", disabled=st.session_state["explorer_page"] >= total_pages, use_container_width=True, type="secondary"):
                st.session_state["explorer_page"] += 1
                st.rerun()

        if not df_txns.empty:
            df_view = df_txns.copy()
            if "fraud_risk_score" in df_view.columns:
                df_view["risk_level"] = df_view["fraud_risk_score"].apply(risk_level_from_score)

            display_cols = [
                "transaction_id", "transaction_amount", "merchant_category",
                "transaction_datetime", "transaction_location", "fraud_status",
                "risk_level", "fraud_probability", "fraud_risk_score",
                "is_suspicious", "customer_risk_profile", "device_type", "payment_method"
            ]
            available_cols = [c for c in display_cols if c in df_view.columns]

            def style_fraud(val):
                if val == "Fraud":
                    return "background-color: rgba(244,63,94,0.18); color: #FDA4AF; font-weight: 600;"
                if val == "Genuine":
                    return "background-color: rgba(16,185,129,0.16); color: #6EE7B7; font-weight: 600;"
                return ""

            def style_risk_level(val):
                if val == "High":
                    return "background-color: rgba(244,63,94,0.18); color: #FDA4AF; font-weight: 600;"
                if val == "Medium":
                    return "background-color: rgba(245,158,11,0.18); color: #FCD34D; font-weight: 600;"
                if val == "Low":
                    return "background-color: rgba(16,185,129,0.16); color: #6EE7B7; font-weight: 600;"
                return ""

            styled_df = df_view[available_cols].style
            if "fraud_status" in available_cols:
                styled_df = styled_df.map(style_fraud, subset=["fraud_status"])
            if "risk_level" in available_cols:
                styled_df = styled_df.map(style_risk_level, subset=["risk_level"])

            st.dataframe(styled_df, use_container_width=True, height=480, hide_index=True)

            # Record Detail View
            with st.container(border=True):
                section_header("Transaction Detail View", "database")
                selected_id = st.selectbox(
                    "Select Transaction ID",
                    df_txns["transaction_id"].tolist() if "transaction_id" in df_txns.columns else [],
                )
                if selected_id:
                    detail = df_txns[df_txns["transaction_id"] == selected_id].iloc[0]
                    dc1, dc2, dc3 = st.columns(3)
                    with dc1:
                        glass_card(
                            f"""
                            <div style="font-size: 0.85rem; line-height: 1.8; color: #E5E7EB;">
                                <div><span style="color:#94A3B8;">ID:</span> <span class="fs-mono">{detail.get('transaction_id', 'N/A')}</span></div>
                                <div><span style="color:#94A3B8;">Amount:</span> <span class="fs-mono">₹{detail.get('transaction_amount', 0):,.2f}</span></div>
                                <div><span style="color:#94A3B8;">Category:</span> {detail.get('merchant_category', 'N/A')}</div>
                                <div><span style="color:#94A3B8;">Date:</span> <span class="fs-mono">{detail.get('transaction_datetime', 'N/A')}</span></div>
                                <div><span style="color:#94A3B8;">Location:</span> {detail.get('transaction_location', 'N/A')}</div>
                            </div>
                            """,
                            title="Transaction Info",
                            icon_name="credit-card",
                        )
                    with dc2:
                        glass_card(
                            f"""
                            <div style="font-size: 0.85rem; line-height: 1.8; color: #E5E7EB;">
                                <div><span style="color:#94A3B8;">Age:</span> <span class="fs-mono">{detail.get('customer_age', 'N/A')}</span></div>
                                <div><span style="color:#94A3B8;">Income:</span> <span class="fs-mono">₹{detail.get('customer_income_annual', 0):,}</span></div>
                                <div><span style="color:#94A3B8;">Home City:</span> {detail.get('customer_home_location', 'N/A')}</div>
                                <div><span style="color:#94A3B8;">Risk Profile:</span> {detail.get('customer_risk_profile', 'N/A')}</div>
                                <div><span style="color:#94A3B8;">Device:</span> {detail.get('device_type', 'N/A')}</div>
                            </div>
                            """,
                            title="Customer Info",
                            icon_name="user",
                        )
                    with dc3:
                        reasons = detail.get("top_reasons", "[]")
                        if isinstance(reasons, str):
                            try:
                                reasons = json.loads(reasons)
                            except Exception:
                                reasons = []
                        reasons_html = "".join(
                            f'<div style="font-size:0.8rem; color:#CBD5E1; margin-top:4px;">&bull; {strip_emojis(r)}</div>'
                            for r in reasons
                        )
                        r_score = float(detail.get("fraud_risk_score", 0))
                        r_lvl = risk_level_from_score(r_score)
                        glass_card(
                            f"""
                            <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
                                {risk_badge(detail.get('fraud_status', 'Genuine'))}
                                {risk_badge(r_lvl + ' Risk')}
                            </div>
                            <div style="font-size: 0.85rem; line-height: 1.8; color: #E5E7EB;">
                                <div><span style="color:#94A3B8;">Fraud Probability:</span> <span class="fs-mono">{detail.get('fraud_probability', 0)*100:.1f}%</span></div>
                                <div><span style="color:#94A3B8;">Risk Score:</span> <span class="fs-mono">{r_score:.1f}/100</span></div>
                                <div><span style="color:#94A3B8;">Suspicious:</span> {'Yes' if detail.get('is_suspicious') else 'No'}</div>
                            </div>
                            {reasons_html}
                            """,
                            title="ML Verdict",
                            icon_name="shield",
                        )


# ─────────────────────────────────────────────────────────────
# PAGE 5: Model Insights
# ─────────────────────────────────────────────────────────────
elif page == "Model Insights":
    st.markdown(
        """
        <div class="fs-page-header">
            <h1 class="fs-page-title">Model Insights & Explainability</h1>
            <p class="fs-page-subtitle">Evaluation metrics for Logistic Regression vs LightGBM, feature importances, confusion matrix, and thresholds.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if engine.get("loaded"):
        metrics = engine["metrics_summary"]
        clf_data = metrics["classification_models"]
        reg_data = metrics["regression_models"]

        def calc_accuracy(cm):
            total = sum(sum(row) for row in cm)
            return (cm[0][0] + cm[1][1]) / total if total > 0 else 0.0

        # Model Comparison Cards: Logistic Regression vs LightGBM
        section_header("Model Comparison (Logistic Regression vs LightGBM)", "cpu")
        lr_m = clf_data["Logistic Regression"]
        lgbm_m = clf_data["LightGBM"]
        lr_acc = calc_accuracy(lr_m["confusion_matrix"])
        lgbm_acc = calc_accuracy(lgbm_m["confusion_matrix"])
        lgbm_reg = reg_data["LightGBM Regressor"]

        mc1, mc2 = st.columns(2, gap="medium")
        with mc1:
            glass_card(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <div style="font-size:1.25rem; font-weight:700; color:#E5E7EB;">Logistic Regression</div>
                    {risk_badge("Selected Classifier")}
                </div>
                <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:8px; text-align:center;">
                    <div><div style="font-size:11px; color:#94A3B8;">ACCURACY</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#22D3EE;">{lr_acc*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">PRECISION</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#E5E7EB;">{lr_m['precision']*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">RECALL</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#10B981;">{lr_m['recall']*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">F1</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#E5E7EB;">{lr_m['f1']:.3f}</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">ROC-AUC</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#6366F1;">{lr_m['roc_auc']:.4f}</div></div>
                </div>
                """,
                title="Production Fraud Classifier",
                icon_name="shield",
            )
        with mc2:
            glass_card(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <div style="font-size:1.25rem; font-weight:700; color:#E5E7EB;">LightGBM</div>
                    {risk_badge("Selected Risk Regressor")}
                </div>
                <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:8px; text-align:center;">
                    <div><div style="font-size:11px; color:#94A3B8;">ACCURACY</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#22D3EE;">{lgbm_acc*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">PRECISION</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#E5E7EB;">{lgbm_m['precision']*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">RECALL</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#F59E0B;">{lgbm_m['recall']*100:.1f}%</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">F1</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#E5E7EB;">{lgbm_m['f1']:.3f}</div></div>
                    <div><div style="font-size:11px; color:#94A3B8;">ROC-AUC</div><div class="fs-mono" style="font-size:1.1rem; font-weight:700; color:#6366F1;">{lgbm_m['roc_auc']:.4f}</div></div>
                </div>
                <div class="fs-mono" style="margin-top:10px; font-size:0.78rem; color:#94A3B8;">
                    Regressor Score Metrics: R² {lgbm_reg['r2']:.4f} &bull; MAE {lgbm_reg['mae']:.2f} &bull; RMSE {lgbm_reg['rmse']:.2f}
                </div>
                """,
                title="Gradient Boosted Benchmark & Risk Regressor",
                icon_name="activity",
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # Row 2: Confusion Matrix Heatmap + Classification Metrics Chart
        mi_left, mi_right = st.columns([1, 1.35], gap="medium")
        with mi_left:
            with st.container(border=True):
                section_header("Confusion Matrix Heatmap", "layers")
                cm_model = st.selectbox(
                    "Model",
                    list(clf_data.keys()),
                    index=0,
                    key="cm_model_select",
                )
                cm = np.array(clf_data[cm_model]["confusion_matrix"])
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=["Predicted Genuine", "Predicted Fraud"],
                    y=["Actual Genuine", "Actual Fraud"],
                    text=[[f"{val:,}" for val in row] for row in cm],
                    texttemplate="%{text}",
                    textfont=dict(size=15, family="JetBrains Mono, monospace", color="#E5E7EB"),
                    colorscale=[[0, "rgba(99, 102, 241, 0.15)"], [1, "rgba(34, 211, 238, 0.75)"]],
                    showscale=False,
                    hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>",
                ))
                cm_layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k != "yaxis"}
                fig_cm.update_layout(
                    **cm_layout,
                    height=340,
                    yaxis=dict(autorange="reversed", gridcolor="rgba(255,255,255,0.06)"),
                )
                st.plotly_chart(fig_cm, use_container_width=True)

        with mi_right:
            with st.container(border=True):
                section_header("All Classification Models Comparison", "bar-chart")
                clf_df = pd.DataFrame([
                    {
                        "Model": name,
                        "Accuracy": calc_accuracy(m["confusion_matrix"]),
                        "Precision": m["precision"],
                        "Recall": m["recall"],
                        "F1": m["f1"],
                        "ROC-AUC": m["roc_auc"],
                    }
                    for name, m in clf_data.items()
                ])
                metric_colors = {
                    "Accuracy": "#22D3EE",
                    "Precision": "#818CF8",
                    "Recall": "#10B981",
                    "F1": "#F59E0B",
                    "ROC-AUC": "#6366F1",
                }
                fig_clf = go.Figure()
                for metric_name, col_hex in metric_colors.items():
                    fig_clf.add_trace(go.Bar(
                        name=metric_name,
                        x=clf_df["Model"],
                        y=clf_df[metric_name],
                        marker=dict(color=col_hex, cornerradius=5),
                    ))
                fig_clf.update_layout(
                    **PLOTLY_LAYOUT,
                    height=340,
                    barmode="group",
                    yaxis_title="Score (0.0 - 1.0)",
                )
                st.plotly_chart(fig_clf, use_container_width=True)

        # Feature Importances Horizontal Bar Chart
        with st.container(border=True):
            section_header("Feature Importances & Model Weights", "sliders")
            fi = engine["feature_importances"]
            fi_all_df = pd.DataFrame([
                {"Feature": k, "Importance": v}
                for k, v in sorted(fi.items(), key=lambda x: x[1], reverse=True)
            ])
            f_ctrl1, f_ctrl2 = st.columns([1.2, 1.5])
            with f_ctrl1:
                fi_scope = st.radio(
                    "Display Scope",
                    ["Top 15 Primary Drivers", "Top 25 Important Features", "All 55 Features"],
                    horizontal=True,
                    key="fi_scope_radio",
                )
            with f_ctrl2:
                fi_search = st.text_input("Search Feature by Name", "", key="fi_search_box")

            plot_df = fi_all_df.copy()
            if fi_search:
                plot_df = plot_df[plot_df["Feature"].str.contains(fi_search, case=False)]
            elif fi_scope == "Top 15 Primary Drivers":
                plot_df = plot_df.head(15)
            elif fi_scope == "Top 25 Important Features":
                plot_df = plot_df.head(25)

            chart_height = max(380, min(1100, len(plot_df) * 24))
            fig_fi = go.Figure(go.Bar(
                x=plot_df["Importance"],
                y=plot_df["Feature"],
                orientation="h",
                name="Importance",
                marker=dict(
                    color=plot_df["Importance"],
                    colorscale=[[0, "#6366F1"], [0.5, "#22D3EE"], [1, "#F43F5E"]],
                    cornerradius=6,
                ),
                hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
            ))
            fig_fi.update_layout(
                **PLOTLY_LAYOUT,
                height=chart_height,
                showlegend=False,
                xaxis_title="Absolute Model Weight / Importance",
            )
            fig_fi.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_fi, use_container_width=True)

        # Threshold & Training Summary
        thresh = engine["threshold_config"]
        tc1, tc2, tc3, tc4 = st.columns(4)
        with tc1:
            kpi_card("Fraud Prob Threshold", f"{thresh['fraud_probability_threshold']*100:.0f}%", "Classifier cutoff", "shield", "indigo")
        with tc2:
            kpi_card("Suspicious Threshold", f"{thresh['risk_score_suspicious_threshold']:.0f}/100", "Risk score cutoff", "amber", "amber")
        with tc3:
            kpi_card("Training Cohort", f"{metrics['train_samples']:,}", "Stratified samples", "database", "cyan")
        with tc4:
            kpi_card("Holdout Validation", f"{metrics['test_samples']:,}", f"{metrics['total_features']} features", "check", "green")
    else:
        st.error(f"ML Engine failed to load: {engine.get('error', 'Unknown error')}")


# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="fs-footer">
        <div><b>FraudShield AI</b> &bull; Risk Operations Console</div>
        <div class="fs-mono">Dual ML Engine (Logistic Regression + LightGBM)</div>
    </div>
    """,
    unsafe_allow_html=True,
)
