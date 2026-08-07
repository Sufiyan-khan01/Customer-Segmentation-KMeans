# ==========================================================
# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
# Streamlit Web Application
# ==========================================================


# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Smart Customer Segmentation",
    page_icon="👥",
    layout="wide"
)


# ==========================================================
# MAIN PAGE STYLING
# IMPORTANT:
# No sidebar styling is used here.
# ==========================================================

st.markdown(
    """
    <style>

    /* ======================================================
       MAIN CONTENT ONLY
       ====================================================== */

    .main .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-left: 4rem;
        padding-right: 4rem;
        padding-bottom: 3rem;
    }


    /* ======================================================
       MAIN TITLE
       ====================================================== */

    .main h1 {
        font-size: 46px;
    }


    /* ======================================================
       MAIN SECTION HEADINGS
       ====================================================== */

    .main h2 {
        font-size: 30px;
    }

    .main h3 {
        font-size: 24px;
    }


    /* ======================================================
       BUTTONS
       ====================================================== */

    .main .stButton > button {
        min-height: 45px;
        font-size: 16px;
    }


    /* ======================================================
       NUMBER INPUT LABELS
       ====================================================== */

    .main .stNumberInput label {
        font-size: 16px;
        font-weight: 600;
    }


    /* ======================================================
       METRICS
       ====================================================== */

    .main [data-testid="stMetricValue"] {
        font-size: 28px;
    }


    /* ======================================================
       EXPANDERS
       ====================================================== */

    .main .streamlit-expanderHeader {
        font-size: 17px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "kmeans_model.pkl"
    )

    scaler = joblib.load(
        "scaler.pkl"
    )

    segment_names = joblib.load(
        "segment_names.pkl"
    )

    return model, scaler, segment_names


# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(
        "customer_dataset.csv"
    )


# ==========================================================
# LOAD FILES
# ==========================================================

model, scaler, segment_names = load_model()

df = load_dataset()


# ==========================================================
# DEFAULT VALUES
# ==========================================================

if "annual_income" not in st.session_state:

    st.session_state.annual_income = 50.0


if "spending_score" not in st.session_state:

    st.session_state.spending_score = 50.0


if "sample_loaded" not in st.session_state:

    st.session_state.sample_loaded = False


# ==========================================================
# SAMPLE CUSTOMER FUNCTION
# ==========================================================

def load_sample_customer():

    sample_customer = df.sample(
        n=1,
        random_state=42
    ).iloc[0]

    st.session_state.annual_income = float(
        sample_customer["Annual Income (k$)"]
    )

    st.session_state.spending_score = float(
        sample_customer["Spending Score (1-100)"]
    )

    st.session_state.sample_loaded = True


# ==========================================================
# RESET FUNCTION
# ==========================================================

def reset_form():

    st.session_state.annual_income = 50.0

    st.session_state.spending_score = 50.0

    st.session_state.sample_loaded = False


# ==========================================================
# SIDEBAR
# IMPORTANT:
# This is intentionally kept simple and unchanged.
# ==========================================================

with st.sidebar:

    st.title(
        "👥 Smart Customer Segmentation"
    )

    st.markdown("---")

    st.subheader(
        "Project Information"
    )

    st.write(
        """
        This dashboard performs smart customer
        segmentation with the K-Means clustering
        algorithm.

        Customers are grouped by their annual
        income and spending score to reveal
        meaningful purchasing patterns.
        """
    )

    st.markdown("---")

    st.write(
        "**Algorithm:** K-Means Clustering"
    )

    st.write(
        "**Number of Clusters:** 5"
    )

    st.write(
        f"**Dataset:** {len(df):,} Records"
    )

    st.write(
        "**Features:** 2 Customer Parameters"
    )

    st.write(
        "**Scaling:** StandardScaler"
    )

    st.markdown("---")

    st.subheader(
        "Features Used"
    )

    st.write(
        "• Annual Income (k$)"
    )

    st.write(
        "• Spending Score (1-100)"
    )

    st.markdown("---")

    st.subheader(
        "Customer Segments"
    )

    for cluster in sorted(segment_names):

        st.write(
            f"• {segment_names[cluster]}"
        )

    st.markdown("---")

    st.write(
        "**Developer:** Khan Sufiyan"
    )


# ==========================================================
# MAIN TITLE
# ==========================================================

st.markdown(
    """
    <h1 style="
        text-align:center;
        font-size:46px;
        margin-top:10px;
        margin-bottom:5px;
    ">
        👥 Smart Customer Segmentation
    </h1>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <p style="
        text-align:center;
        color:#777;
        font-size:20px;
        margin-bottom:35px;
    ">
        AI-powered customer insights with K-Means clustering
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# PROJECT DESCRIPTION
# ==========================================================

st.info(
    """
    Enter the customer's annual income and spending score
    below. The trained K-Means model will analyze the
    customer's profile and assign the customer to the
    most suitable customer segment.
    """
)


# ==========================================================
# SAMPLE CUSTOMER
# ==========================================================

st.markdown("---")

st.header(
    "🧪 Try a Sample Customer"
)


sample_col1, sample_col2, sample_col3 = st.columns(
    [2, 4, 2]
)


with sample_col2:

    st.button(
        "📋 Use Sample Customer",
        use_container_width=True,
        on_click=load_sample_customer
    )


# ==========================================================
# SAMPLE MESSAGE
# ==========================================================

if st.session_state.sample_loaded:

    st.success(
        "Sample customer information has been loaded."
    )


# ==========================================================
# CUSTOMER INFORMATION
# ==========================================================

st.markdown("---")

st.header(
    "👤 Customer Information"
)


# ==========================================================
# INPUTS
# ==========================================================

input_col1, input_col2 = st.columns(
    [1, 1],
    gap="large"
)


# ==========================================================
# ANNUAL INCOME
# ==========================================================

with input_col1:

    annual_income = st.number_input(
        "💰 Annual Income (k$)",
        min_value=1.0,
        max_value=500.0,
        step=1.0,
        key="annual_income"
    )


# ==========================================================
# SPENDING SCORE
# ==========================================================

with input_col2:

    spending_score = st.number_input(
        "🛍️ Spending Score (1-100)",
        min_value=1.0,
        max_value=100.0,
        step=1.0,
        key="spending_score"
    )


# ==========================================================
# PREDICTION BUTTON
# ==========================================================

st.markdown("---")

predict_col1, predict_col2, predict_col3 = st.columns(
    [2, 4, 2]
)


with predict_col2:

    predict_button = st.button(
        "🔍 Predict Customer Segment",
        use_container_width=True
    )


# ==========================================================
# RESET BUTTON
# ==========================================================

reset_col1, reset_col2, reset_col3 = st.columns(
    [3, 2, 3]
)


with reset_col2:

    st.button(
        "🔄 Reset Form",
        use_container_width=True,
        on_click=reset_form
    )


# ==========================================================
# PREDICTION
# ==========================================================

if predict_button:

    customer = pd.DataFrame(
        {
            "Annual Income (k$)": [
                annual_income
            ],

            "Spending Score (1-100)": [
                spending_score
            ]
        }
    )


    with st.spinner(
        "Analyzing customer information..."
    ):

        customer_scaled = scaler.transform(
            customer
        )

        prediction = model.predict(
            customer_scaled
        )


    predicted_cluster = int(
        prediction[0]
    )


    predicted_segment = segment_names[
        predicted_cluster
    ]


    # ======================================================
    # CLUSTER CENTRES
    # ======================================================

    centers = scaler.inverse_transform(
        model.cluster_centers_
    )


    centroid_income = centers[
        predicted_cluster
    ][0]


    centroid_spending = centers[
        predicted_cluster
    ][1]


    # ======================================================
    # PREDICTION RESULT
    # ======================================================

    st.markdown("---")

    st.header(
        "📊 Prediction Result"
    )


    st.success(
        f"✅ Customer Segment: {predicted_segment}"
    )


    st.subheader(
        f"The customer is predicted to belong to "
        f"the **{predicted_segment}** segment."
    )


    st.write(
        """
        Based on the customer's annual income and
        spending score, the K-Means model has assigned
        the customer to the most suitable cluster.
        """
    )


    # ======================================================
    # CUSTOMER DETAILS
    # ======================================================

    st.markdown("---")

    st.subheader(
        "📌 Customer Segment Details"
    )


    detail_col1, detail_col2 = st.columns(
        2,
        gap="large"
    )


    with detail_col1:

        st.metric(
            "Annual Income",
            f"{annual_income:.2f} k$"
        )

        st.metric(
            "Cluster",
            predicted_cluster
        )


    with detail_col2:

        st.metric(
            "Spending Score",
            f"{spending_score:.0f}"
        )

        st.metric(
            "Cluster Centre Income",
            f"{centroid_income:.2f} k$"
        )


    st.info(
        f"""
        **Cluster Centre**

        Annual Income: **{centroid_income:.2f} k$**

        Spending Score: **{centroid_spending:.2f}**

        The customer has been assigned to
        **{predicted_segment}** based on the similarity
        of their income and spending behavior to this
        cluster.
        """
    )


# ==========================================================
# ELBOW METHOD
# ==========================================================

st.markdown("---")

st.header(
    "📈 Elbow Method"
)


st.write(
    """
    The Elbow Method helps determine an appropriate
    number of clusters by analyzing the Within-Cluster
    Sum of Squares (WCSS).
    """
)


try:

    elbow_image = plt.imread(
        "elbow_plot.png"
    )

    chart_left, chart_center, chart_right = st.columns(
        [1, 3, 1]
    )

    with chart_center:

        st.image(
            elbow_image,
            width=800
        )

except FileNotFoundError:

    st.warning(
        "Elbow Method chart not found. "
        "Please run train_model.py first."
    )


# ==========================================================
# CUSTOMER SEGMENTATION
# ==========================================================

st.markdown("---")

st.header(
    "📊 Customer Segmentation"
)


st.write(
    """
    This scatter plot shows how customers are divided
    into five groups based on annual income and
    spending score.
    """
)


try:

    segmentation_image = plt.imread(
        "customer_segments.png"
    )

    chart_left, chart_center, chart_right = st.columns(
        [1, 3, 1]
    )

    with chart_center:

        st.image(
            segmentation_image,
            width=800
        )

except FileNotFoundError:

    st.warning(
        "Customer segmentation chart not found. "
        "Please run train_model.py first."
    )


# ==========================================================
# CUSTOMER SEGMENTATION WITH CENTROIDS
# ==========================================================

st.markdown("---")

st.header(
    "🎯 Customer Segmentation with Centroids"
)


st.write(
    """
    The X markers represent the centroid of each
    customer segment calculated by the K-Means
    clustering algorithm.
    """
)


try:

    centroid_image = plt.imread(
        "customer_segments_centroids.png"
    )

    chart_left, chart_center, chart_right = st.columns(
        [1, 3, 1]
    )

    with chart_center:

        st.image(
            centroid_image,
            width=800
        )

except FileNotFoundError:

    st.warning(
        "Centroid chart not found. "
        "Please run train_model.py first."
    )


# ==========================================================
# CUSTOMER SEGMENT SUMMARY
# ==========================================================

st.markdown("---")

st.header(
    "📋 Customer Segment Summary"
)


# ==========================================================
# GET CENTRES
# ==========================================================

centers = scaler.inverse_transform(
    model.cluster_centers_
)


# ==========================================================
# GENERATE CLUSTERS FOR DATASET
# ==========================================================

if "Cluster" not in df.columns:

    dataset_features = df[
        [
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    dataset_scaled = scaler.transform(
        dataset_features
    )

    df_summary = df.copy()

    df_summary["Cluster"] = model.predict(
        dataset_scaled
    )

else:

    df_summary = df.copy()


# ==========================================================
# CREATE SUMMARY
# ==========================================================

segment_summary = []


for cluster in sorted(segment_names):

    cluster_count = int(
        (
            df_summary["Cluster"] == cluster
        ).sum()
    )


    segment_summary.append(
        {
            "Cluster": cluster,

            "Segment": segment_names[
                cluster
            ],

            "Customers": cluster_count,

            "Annual Income (k$)": round(
                centers[cluster][0],
                2
            ),

            "Spending Score": round(
                centers[cluster][1],
                2
            )
        }
    )


summary_df = pd.DataFrame(
    segment_summary
)


st.dataframe(
    summary_df,
    use_container_width=True,
    hide_index=True
)


# ==========================================================
# DATASET PREVIEW
# ==========================================================

with st.expander(
    "📂 View Dataset"
):

    st.write(
        "First 10 records from the customer dataset:"
    )

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# DATASET INFORMATION
# ==========================================================

with st.expander(
    "📋 Dataset Information"
):

    dataset_col1, dataset_col2, dataset_col3 = st.columns(
        3
    )


    with dataset_col1:

        st.metric(
            "Total Records",
            f"{len(df):,}"
        )


    with dataset_col2:

        st.metric(
            "Total Columns",
            len(df.columns)
        )


    with dataset_col3:

        st.metric(
            "Missing Values",
            int(
                df.isnull().sum().sum()
            )
        )


    if df.isnull().sum().sum() == 0:

        st.success(
            "Dataset check passed: no missing values found."
        )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")


footer_col1, footer_col2, footer_col3 = st.columns(
    [2, 3, 2]
)


with footer_col2:

    st.markdown(
        "### 👥 Smart Customer Segmentation"
    )

    st.caption(
        "Machine Learning using K-Means Clustering"
    )

    st.caption(
        "Built with Streamlit"
    )

    st.caption(
        "Developed by Khan Sufiyan"
    )