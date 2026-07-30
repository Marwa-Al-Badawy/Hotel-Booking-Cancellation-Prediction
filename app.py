import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt

# ==========================================================
# Page Config
# ==========================================================

st.set_page_config(
    page_title="Hotel Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)

# ==========================================================
# Load Files
# ==========================================================

model = joblib.load("best_model.pkl")
month_map=joblib.load("month_map.pkl")
country_frq=joblib.load("country_frq.pkl")
agent_frq=joblib.load("agent_frq.pkl")
ct= joblib.load("column_transformer.pkl")
scaler=joblib.load("scaler.pkl")

# Raw cleaned dataset used ONLY for the Analytics page (filters + charts).
# Adjust the filename/path below if yours is named differently.
df_raw = pd.read_csv("hotel_bookings.csv")


# ==========================================================
# Colors
# ==========================================================

BG = "#0B1220"
CARD = "#1E293B"
ACCENT = "#3B82F6"
GREEN = "#22C55E"
RED = "#EF4444"
TEXT = "#F8FAFC"
MUTED = "#CBD5E1"
BORDER = "#334155"

PLOTLY_TEMPLATE = "plotly_dark"

# ==========================================================
# CSS
# ==========================================================

st.markdown(f"""
<style>

/* ==========================================================
   Background
========================================================== */

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

/* إزالة الهيدر الأبيض */

header {{
    background: transparent !important;
}}

[data-testid="stHeader"] {{
    background: {BG} !important;
    height:0rem;
}}

[data-testid="stDecoration"] {{
    display:none;
}}

.block-container {{
    padding-top:1rem !important;
}}

/* ==========================================================
   Text
========================================================== */

h1,h2,h3,h4,h5,h6,p,label,span {{
    color:{TEXT};
}}

/* ==========================================================
   Sidebar
========================================================== */

section[data-testid="stSidebar"] {{
    background:{CARD};
    border-right:1px solid {BORDER};
}}

section[data-testid="stSidebar"] * {{
    color:{TEXT} !important;
}}

/* ==========================================================
   Metric Cards
========================================================== */

div[data-testid="stMetric"] {{
    background:{CARD};
    border:1px solid {BORDER};
    border-radius:18px;
    padding:18px;
    box-shadow:0 4px 15px rgba(0,0,0,.25);
}}

div[data-testid="stMetricLabel"] {{
    color:{MUTED} !important;
    font-size:15px !important;
    font-weight:600 !important;
}}

div[data-testid="stMetricValue"] {{
    color:{ACCENT} !important;
    font-size:34px !important;
    font-weight:bold !important;
}}

div[data-testid="stMetricDelta"] {{
    color:{GREEN} !important;
}}

/* ==========================================================
   Prediction Box
========================================================== */

.pred-box {{
    background:{CARD};
    border:1px solid {BORDER};
    border-radius:20px;
    padding:30px;
    box-shadow:0 4px 15px rgba(0,0,0,.25);
}}

.pred-title {{
    color:{MUTED};
    font-size:18px;
    font-weight:600;
}}

.pred-value {{
    color:{GREEN};
    font-size:42px;
    font-weight:bold;
}}

/* ==========================================================
   Buttons
========================================================== */

.stButton > button {{
    width:100%;
    background:{ACCENT};
    color:white;
    border:none;
    border-radius:12px;
    font-weight:600;
    padding:10px;
}}

.stButton > button:hover {{
    background:#2563EB;
    color:white;
}}

/* ==========================================================
   Inputs
========================================================== */

.stTextInput input,
.stNumberInput input {{
    background:{CARD} !important;
    color:{TEXT} !important;
    border:1px solid {BORDER} !important;
    border-radius:10px;
}}

div[data-baseweb="select"] > div {{
    background:{CARD} !important;
    border:1px solid {BORDER} !important;
    border-radius:10px;
    color:{TEXT} !important;
}}

div[data-baseweb="select"] svg {{
    fill:{TEXT} !important;
}}

/* ==========================================================
   DataFrame
========================================================== */

[data-testid="stDataFrame"] {{
    border-radius:15px;
    overflow:hidden;
}}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Sidebar
# ==========================================================

page = st.sidebar.radio(

"Navigation",

[
"🔮 Prediction",
"📊 Analytics"
]

)

# ==========================================================
# PAGE 1
# ==========================================================

if page == "🔮 Prediction":

    st.title("Hotel Booking Cancellation Prediction")

    st.divider()

    # =========================
    # Inputs
    # =========================

    col1, col2, col3 = st.columns(3)

    with col1:

        hotel = st.selectbox(
            "Hotel",
            ["City Hotel", "Resort Hotel"]
        )

        lead_time = st.number_input(
            "Lead Time",
            min_value=0,
            value=100
        )

        arrival_year = st.selectbox(
            "Arrival Year",
            [2015,2016,2017]
        )

        arrival_month = st.selectbox(
            "Arrival Month",
            [
                "January","February","March","April",
                "May","June","July","August",
                "September","October","November","December"
            ]
        )

        arrival_week = st.number_input(
            "Arrival Week Number",
            min_value=1,
            max_value=53,
            value=20
        )

        arrival_day = st.number_input(
            "Arrival Day",
            min_value=1,
            max_value=31,
            value=15
        )


    with col2:

        weekend_nights = st.number_input(
            "Weekend Nights",
            min_value=0,
            value=1
        )

        week_nights = st.number_input(
            "Week Nights",
            min_value=0,
            value=3
        )

        adults = st.number_input(
            "Adults",
            min_value=0,
            value=2
        )

        children = st.number_input(
            "Children",
            min_value=0,
            value=0
        )

        babies = st.number_input(
            "Babies",
            min_value=0,
            value=0
        )

        adr = st.number_input(
            "ADR",
            min_value=0.0,
            value=100.0
        )


    with col3:

        meal = st.selectbox(
            "Meal",
            ["BB","HB","FB","SC","Undefined"]
        )

        market_segment = st.selectbox(
            "Market Segment",
            [
                "Direct",
                "Corporate",
                "Online TA",
                "Offline TA/TO",
                "Groups",
                "Complementary",
                "Undefined"
            ]
        )

        distribution_channel = st.selectbox(
            "Distribution Channel",
            [
                "Direct",
                "TA/TO",
                "Corporate",
                "GDS",
                "Undefined"
            ]
        )

        deposit_type = st.selectbox(
            "Deposit Type",
            [
                "No Deposit",
                "Non Refund",
                "Refundable"
            ]
        )

        customer_type = st.selectbox(
            "Customer Type",
            [
                "Transient",
                "Transient-Party",
                "Contract",
                "Group"
            ]
        )


    st.divider()


    reserved_room = st.selectbox(
        "Reserved Room Type",
        list("ABCDEFGHIL")
    )

    assigned_room = st.selectbox(
        "Assigned Room Type",
        list("ABCDEFGHIKL")
    )


    previous_cancellations = st.number_input(
        "Previous Cancellations",
        min_value=0,
        value=0
    )


    previous_bookings = st.number_input(
        "Previous Bookings Not Canceled",
        min_value=0,
        value=0
    )


    booking_changes = st.number_input(
        "Booking Changes",
        min_value=0,
        value=0
    )


    waiting_days = st.number_input(
        "Days In Waiting List",
        min_value=0,
        value=0
    )


    parking = st.number_input(
        "Required Parking Spaces",
        min_value=0,
        value=0
    )


    special_requests = st.number_input(
        "Special Requests",
        min_value=0,
        value=0
    )


    is_repeated_guest = st.selectbox(
        "Repeated Guest",
        [0,1]
    )


    agent = st.number_input(
        "Agent",
        min_value=0,
        value=0
    )


    country = st.text_input(
        "Country",
        value="PRT"
    )


    # =========================
    # Prediction
    # =========================

    if st.button("Predict Booking"):


        data = pd.DataFrame({

            "hotel":[hotel],

            "lead_time":[lead_time],

            "arrival_date_year":[arrival_year],

            "arrival_date_month":[arrival_month],

            "arrival_date_week_number":[arrival_week],

            "arrival_date_day_of_month":[arrival_day],

            "stays_in_weekend_nights":[weekend_nights],

            "stays_in_week_nights":[week_nights],

            "adults":[adults],

            "children":[children],

            "babies":[babies],

            "meal":[meal],

            "country":[country],

            "market_segment":[market_segment],

            "distribution_channel":[distribution_channel],

            "is_repeated_guest":[is_repeated_guest],

            "previous_cancellations":[previous_cancellations],

            "previous_bookings_not_canceled":[previous_bookings],

            "reserved_room_type":[reserved_room],

            "assigned_room_type":[assigned_room],

            "booking_changes":[booking_changes],

            "deposit_type":[deposit_type],

            "agent":[agent],

            "days_in_waiting_list":[waiting_days],

            "customer_type":[customer_type],

            "adr":[adr],

            "required_car_parking_spaces":[parking],

            "total_of_special_requests":[special_requests]

        })


        # Feature Engineering

        data["total_nights"] = (
            data["stays_in_weekend_nights"]
            +
            data["stays_in_week_nights"]
        )


        data["total_guests"] = (
            data["adults"]
            +
            data["children"]
            +
            data["babies"]
        )


        data["total_stay_cost"] = (
            data["adr"]
            *
            data["total_nights"]
        )


        data["is_same_room"] = (
            data["reserved_room_type"]
            ==
            data["assigned_room_type"]
        ).astype(int)


        #mapping

        data["arrival_date_month"] = data["arrival_date_month"].map(month_map)

        data["arrival_date_month_sin"] = np.sin(
            2 * np.pi * data["arrival_date_month"] / 12
        )

        data["arrival_date_month_cos"] = np.cos(
            2 * np.pi * data["arrival_date_month"] / 12
        )
        data.drop("arrival_date_month", axis=1, inplace=True)

        data["country"] = data["country"].map(country_frq)

        data["agent"] = data["agent"].map(agent_frq)

        data["booking_changes_capped"] = data["booking_changes"].clip(upper=5)

        # Transform

        data = ct.transform(data)

        #scale

        data = scaler.transform(data)

        # Predict

        prediction = model.predict(data)[0]


        probability = model.predict_proba(data)[0][1]


        if prediction == 1:

            st.error(
                f"⚠️ Booking will be Cancelled\n\nProbability: {probability:.2%}"
            )

        else:

            st.success(
                f"✅ Booking will not be Cancelled\n\nProbability: {probability:.2%}"
            )

   
   
# =====================================================
# PAGE 3 — ANALYTICS (dynamic filters + charts)
# =====================================================

elif page == "📊 Analytics":

    st.title("📊 Booking Analytics")

    st.divider()

    # -----------------------------------------------
    # Filters
    # -----------------------------------------------

    f1, f2, f3, f4 = st.columns(4)

    with f1:
        hotel_filter = st.multiselect(
            "Hotel Type",
            options=sorted(df_raw["hotel"].dropna().unique()),
            default=sorted(df_raw["hotel"].dropna().unique())
        )

    with f2:
        segment_filter = st.multiselect(
            "Market Segment",
            options=sorted(df_raw["market_segment"].dropna().unique()),
            default=sorted(df_raw["market_segment"].dropna().unique())
        )

    with f3:
        deposit_filter = st.multiselect(
            "Deposit Type",
            options=sorted(df_raw["deposit_type"].dropna().unique()),
            default=sorted(df_raw["deposit_type"].dropna().unique())
        )

    with f4:
        year_filter = st.multiselect(
            "Arrival Year",
            options=sorted(df_raw["arrival_date_year"].dropna().unique()),
            default=sorted(df_raw["arrival_date_year"].dropna().unique())
        )

    s1, s2 = st.columns(2)

    with s1:
        lead_min, lead_max = int(df_raw["lead_time"].min()), int(df_raw["lead_time"].max())
        lead_range = st.slider(
            "Lead Time (days)",
            min_value=lead_min,
            max_value=lead_max,
            value=(lead_min, lead_max)
        )

    with s2:
        adr_min, adr_max = float(df_raw["adr"].min()), float(df_raw["adr"].max())
        adr_range = st.slider(
            "ADR (Average Daily Rate)",
            min_value=adr_min,
            max_value=adr_max,
            value=(adr_min, adr_max)
        )

    # -----------------------------------------------
    # Apply filters
    # -----------------------------------------------

    dff = df_raw[
        df_raw["hotel"].isin(hotel_filter)
        & df_raw["market_segment"].isin(segment_filter)
        & df_raw["deposit_type"].isin(deposit_filter)
        & df_raw["arrival_date_year"].isin(year_filter)
        & df_raw["lead_time"].between(lead_range[0], lead_range[1])
        & df_raw["adr"].between(adr_range[0], adr_range[1])
    ]

    st.divider()

    # -----------------------------------------------
    # KPI cards
    # -----------------------------------------------

    total_bookings = len(dff)
    cancel_rate = dff["is_canceled"].mean() * 100 if total_bookings else 0
    avg_adr = dff["adr"].mean() if total_bookings else 0
    avg_lead = dff["lead_time"].mean() if total_bookings else 0

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric("Total Bookings", f"{total_bookings:,}")

    with k2:
        st.metric("Cancellation Rate", f"{cancel_rate:.1f}%")

    with k3:
        st.metric("Avg ADR", f"{avg_adr:.1f}")

    with k4:
        st.metric("Avg Lead Time", f"{avg_lead:.0f} days")

    st.divider()

    # -----------------------------------------------
    # Charts
    # -----------------------------------------------

    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]

    c1, c2 = st.columns(2)

    with c1:

        by_hotel = dff.groupby("hotel")["is_canceled"].mean().reset_index()
        by_hotel["is_canceled"] *= 100

        fig_hotel = px.bar(
            by_hotel,
            x="hotel",
            y="is_canceled",
            title="Cancellation Rate by Hotel Type",
            labels={"is_canceled": "Cancellation Rate (%)", "hotel": "Hotel"},
            color="hotel",
            color_discrete_sequence=[ACCENT, GREEN]
        )
        fig_hotel.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_hotel, use_container_width=True)

    with c2:

        by_segment = dff.groupby("market_segment")["is_canceled"].mean().reset_index()
        by_segment["is_canceled"] *= 100

        fig_segment = px.bar(
            by_segment.sort_values("is_canceled"),
            x="is_canceled",
            y="market_segment",
            orientation="h",
            title="Cancellation Rate by Market Segment",
            labels={"is_canceled": "Cancellation Rate (%)", "market_segment": "Segment"}
        )
        fig_segment.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_segment, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:

        monthly = dff.groupby("arrival_date_month")["is_canceled"].mean().reset_index()
        monthly["is_canceled"] *= 100
        monthly["arrival_date_month"] = pd.Categorical(
            monthly["arrival_date_month"], categories=month_order, ordered=True
        )
        monthly = monthly.sort_values("arrival_date_month")

        fig_month = px.line(
            monthly,
            x="arrival_date_month",
            y="is_canceled",
            markers=True,
            title="Cancellation Rate by Month",
            labels={"is_canceled": "Cancellation Rate (%)", "arrival_date_month": "Month"}
        )
        fig_month.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_month, use_container_width=True)

    with c4:

        fig_adr = px.histogram(
            dff,
            x="adr",
            color="is_canceled",
            nbins=40,
            barmode="overlay",
            title="ADR Distribution — Cancelled vs Not",
            labels={"adr": "ADR", "is_canceled": "Cancelled"},
            color_discrete_sequence=[GREEN, RED]
        )
        fig_adr.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_adr, use_container_width=True)

    c5, c6 = st.columns(2)

    with c5:

        fig_lead = px.box(
            dff,
            x="is_canceled",
            y="lead_time",
            color="is_canceled",
            title="Lead Time vs Cancellation",
            labels={"lead_time": "Lead Time (days)", "is_canceled": "Cancelled"},
            color_discrete_sequence=[GREEN, RED]
        )
        fig_lead.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_lead, use_container_width=True)

    with c6:

        deposit_counts = dff["deposit_type"].value_counts().reset_index()
        deposit_counts.columns = ["deposit_type", "count"]

        fig_deposit = px.pie(
            deposit_counts,
            names="deposit_type",
            values="count",
            title="Bookings by Deposit Type",
            hole=0.4
        )
        fig_deposit.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            font_color=TEXT
        )
        st.plotly_chart(fig_deposit, use_container_width=True)
