"""
Superstore Discount Prediction App
===================================
A Streamlit web application that uses a pre-trained scikit-learn Pipeline
(RandomForestRegressor) to predict the discount percentage for a Superstore sale.
"""

import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# ─── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Superstore Discount Predictor",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS for a polished look ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero header gradient ── */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }

    /* ── Card wrapper ── */
    .card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 1.8rem 2rem;
        box-shadow: 0 1px 3px rgba(0,0,0,.06);
        margin-bottom: 1.5rem;
    }
    .card-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #374151;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ── Result banner ── */
    .result-box {
        text-align: center;
        padding: 2rem 1rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff;
        margin-top: 1rem;
    }
    .result-box .label {
        font-size: 1rem;
        font-weight: 500;
        opacity: 0.9;
    }
    .result-box .value {
        font-size: 3.2rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 0.82rem;
        padding: 2rem 0 1rem;
    }

    /* ── Button tweaks ── */
    div.stButton > button {
        width: 100%;
        padding: 0.7rem 1.4rem;
        font-size: 1.05rem;
        font-weight: 600;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #ffffff;
        border: none;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(102, 126, 234, 0.45);
        color: #ffffff;
        border: none;
    }
    div.stButton > button:active {
        transform: translateY(0);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Mapping of Sub-Categories per Category ─────────────────────────────────────
SUBCATEGORY_MAP: dict[str, list[str]] = {
    "Furniture": ["Bookcases", "Chairs", "Furnishings", "Tables"],
    "Office Supplies": [
        "Appliances", "Art", "Binders", "Envelopes",
        "Fasteners", "Labels", "Paper", "Storage", "Supplies",
    ],
    "Technology": ["Accessories", "Copiers", "Machines", "Phones"],
}

CATEGORIES = list(SUBCATEGORY_MAP.keys())
REGIONS = ["South", "West", "Central", "East"]
SEGMENTS = ["Consumer", "Corporate", "Home Office"]
SHIP_MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]


# ─── Load model (cached so it only reads from disk once) ────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained scikit-learn pipeline from disk."""
    model_path = Path(__file__).parent / "model.pkl"
    with open(model_path, "rb") as f:
        return pickle.load(f)


# ─── Header ──────────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">🛒 Superstore Discount Predictor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">'
    "Enter the details of a sale below and click <strong>Predict Discount</strong> "
    "to estimate the discount percentage using a trained Random Forest model."
    "</p>",
    unsafe_allow_html=True,
)

# ─── Main form ───────────────────────────────────────────────────────────────────
try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "⚠️ **model.pkl not found.**  "
        "Please make sure the trained model file is in the same directory as this app.",
    )
    st.stop()
except Exception as exc:
    st.error(f"⚠️ Failed to load the model: `{exc}`")
    st.stop()

col_left, col_right = st.columns(2, gap="large")

# ── Left column: Numeric inputs ──────────────────────────────────────────────────
with col_left:
    st.markdown(
        '<div class="card">'
        '<div class="card-header">📊 Numeric Inputs</div>',
        unsafe_allow_html=True,
    )

    sales = st.number_input(
        "Sales ($)",
        min_value=0.0,
        value=250.0,
        step=10.0,
        format="%.2f",
        help="Total sales amount in dollars.",
    )
    profit = st.number_input(
        "Profit ($)",
        value=50.0,
        step=5.0,
        format="%.2f",
        help="Profit earned from this sale (can be negative).",
    )
    quantity = st.number_input(
        "Quantity",
        min_value=1,
        max_value=100,
        value=3,
        step=1,
        help="Number of items in this order.",
    )

    st.markdown("</div>", unsafe_allow_html=True)

# ── Right column: Categorical inputs ─────────────────────────────────────────────
with col_right:
    st.markdown(
        '<div class="card">'
        '<div class="card-header">🏷️ Categorical Inputs</div>',
        unsafe_allow_html=True,
    )

    category = st.selectbox("Category", CATEGORIES, help="Product category.")

    # Dynamically filter sub-categories based on selected category
    sub_category = st.selectbox(
        "Sub-Category",
        SUBCATEGORY_MAP[category],
        help="Product sub-category (filtered by the selected category).",
    )

    region = st.selectbox("Region", REGIONS, help="Geographic region of the customer.")

    segment = st.selectbox("Segment", SEGMENTS, help="Customer segment type.")

    ship_mode = st.selectbox("Ship Mode", SHIP_MODES, help="Shipping mode for the order.")

    st.markdown("</div>", unsafe_allow_html=True)

# ─── Predict button ─────────────────────────────────────────────────────────────
st.markdown("")  # small spacer
predict_clicked = st.button("🔮  Predict Discount")

if predict_clicked:
    try:
        # Build a single-row DataFrame matching the pipeline's expected columns
        input_data = pd.DataFrame(
            {
                "Sales": [sales],
                "Quantity": [quantity],
                "Profit": [profit],
                "Category": [category],
                "Sub-Category": [sub_category],
                "Region": [region],
                "Segment": [segment],
                "Ship Mode": [ship_mode],
            }
        )

        prediction = model.predict(input_data)[0]

        # Clamp to [0, 1] since discounts are ratios
        prediction = max(0.0, min(prediction, 1.0))

        # ── Display result ───────────────────────────────────────────────────
        st.markdown(
            f"""
            <div class="result-box">
                <div class="label">Predicted Discount</div>
                <div class="value">{prediction * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Also show the standard Streamlit metric for accessibility
        st.success(
            f"✅ The model predicts a **{prediction * 100:.1f}%** discount for this sale."
        )

        # Expandable details
        with st.expander("Input Summary"):
            st.dataframe(input_data, use_container_width=True, hide_index=True)

    except Exception as exc:
        st.error(f"❌ Prediction failed: `{exc}`")

# ─── Footer ──────────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="footer">Built with Streamlit · Model: Random Forest Regressor (scikit-learn Pipeline)</p>',
    unsafe_allow_html=True,
)
