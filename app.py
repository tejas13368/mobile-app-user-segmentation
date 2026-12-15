import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="E-Commerce User Segmentation",
    page_icon="📊",
    layout="wide",
)

st.title("E-Commerce User Segmentation & Targeting UI")
st.caption("K-Means clustering dashboard for customer personas, PCA projections, and campaign rules.")

ROOT_CSV = "ecommerce_user_segmentation.csv"
SEG_PATH = "data/processed/segmented_users.csv"
DIRECT_COLAB_CSV = "/content/ecommerce_user_segmentation.csv"
RAW_DIR = "data/raw"
ELBOW_IMG = "outputs/figures/elbow_silhouette.png"


@st.cache_data
def load_source_df():
    for candidate in (ROOT_CSV, SEG_PATH, DIRECT_COLAB_CSV):
        if os.path.exists(candidate):
            return pd.read_csv(candidate), candidate
    if os.path.exists(RAW_DIR):
        csv_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".csv"))
        if csv_files:
            path = os.path.join(RAW_DIR, csv_files[0])
            return pd.read_csv(path), path
    return None, None


@st.cache_data
def run_segmentation(df_raw: pd.DataFrame, k_clusters: int):
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if "id" not in c.lower() and c != "Cluster"]

    X_raw = df_raw[feature_cols].fillna(df_raw[feature_cols].median()).copy()
    skewed_cols = []
    X_trans = X_raw.copy()

    for col in X_trans.columns:
        if (X_trans[col] >= 0).all() and X_trans[col].skew() > 1.5:
            X_trans[col] = np.log1p(X_trans[col])
            skewed_cols.append(col)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_trans)

    km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)

    df_out = df_raw.copy()
    df_out["Cluster"] = labels
    sil_score = silhouette_score(X_scaled, labels) if len(df_out) > k_clusters else np.nan
    return df_out, feature_cols, skewed_cols, X_raw, X_scaled, scaler, km, sil_score


source_df, source_path = load_source_df()
if source_df is None or source_df.empty:
    st.warning("Dataset not found. Expected `ecommerce_user_segmentation.csv` or `data/processed/segmented_users.csv`.")
    st.stop()

st.sidebar.header("Controls")
st.sidebar.info(f"Source: `{source_path}` ({len(source_df):,} rows)")
k_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=8, value=5)

df, feature_cols, skewed_cols, X_raw, X_scaled, scaler, km, sil_score = run_segmentation(
    source_df, k_clusters
)

if not feature_cols:
    st.error("No numeric non-ID feature columns found.")
    st.stop()

available_clusters = sorted(df["Cluster"].unique())
selected_clusters = st.sidebar.multiselect(
    "Filter Clusters",
    options=available_clusters,
    default=available_clusters,
)
if not selected_clusters:
    st.warning("Select at least one cluster.")
    st.stop()

filtered_df = df[df["Cluster"].isin(selected_clusters)]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Users", f"{len(df):,}")
m2.metric("Filtered Users", f"{len(filtered_df):,}")
m3.metric("Clusters (k)", k_clusters)
m4.metric("Silhouette Score", f"{sil_score:.3f}" if pd.notna(sil_score) else "N/A")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Cluster Personas",
    "2. Elbow & PCA Charts",
    "3. Predict New User",
    "4. Campaign Rules",
])

with tab1:
    st.subheader("Mean Feature Values by Cluster")
    summary = df.groupby("Cluster")[feature_cols].mean().round(2)
    counts = df["Cluster"].value_counts().sort_index()
    summary["User_Count"] = counts
    summary["Share_%"] = (counts / len(df) * 100).round(1)
    st.dataframe(summary, use_container_width=True)

    if "Segment_Label" in df.columns:
        st.subheader("K-Means Cluster vs. Existing Segment_Label")
        st.dataframe(pd.crosstab(df["Cluster"], df["Segment_Label"]), use_container_width=True)

    st.subheader("Cluster Feature Heatmap (Z-Score)")
    norm_summary = (summary[feature_cols] - summary[feature_cols].mean()) / (
        summary[feature_cols].std().replace(0, 1)
    )
    fig_hm, ax_hm = plt.subplots(figsize=(9, max(3, k_clusters * 0.7)))
    sns.heatmap(norm_summary, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_hm)
    st.pyplot(fig_hm)

    st.subheader("Segmented Users Preview")
    st.dataframe(filtered_df.head(100), use_container_width=True)

with tab2:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Elbow & Silhouette")
        if os.path.exists(ELBOW_IMG):
            st.image(ELBOW_IMG, use_container_width=True)
        else:
            st.info("Run the clustering cell first to generate `outputs/figures/elbow_silhouette.png`.")

    with col_r:
        st.subheader("PCA 2D Cluster Projection")
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        var_pct = (pca.explained_variance_ratio_ * 100).round(1)

        fig_pca, ax_pca = plt.subplots(figsize=(7, 5))
        for c in selected_clusters:
            mask = df["Cluster"].values == c
            ax_pca.scatter(
                coords[mask, 0],
                coords[mask, 1],
                label=f"Cluster {c} (n={mask.sum()})",
                alpha=0.65,
                s=28,
            )
        centers_pca = pca.transform(km.cluster_centers_)
        ax_pca.scatter(centers_pca[:, 0], centers_pca[:, 1], c="black", marker="X", s=150, label="Centroids")
        ax_pca.set_xlabel(f"PC1 ({var_pct[0]}% variance)")
        ax_pca.set_ylabel(f"PC2 ({var_pct[1]}% variance)")
        ax_pca.legend()
        ax_pca.grid(True, alpha=0.3)
        st.pyplot(fig_pca)

with tab3:
    st.subheader("Predict Segment for a New User")
    input_vals = {}
    cols_ui = st.columns(2)
    for idx, col in enumerate(feature_cols):
        default_val = float(np.median(X_raw[col]))
        min_val = float(np.min(X_raw[col]))
        max_val = float(np.max(X_raw[col]))
        if min_val == max_val:
            max_val = min_val + 1.0
        step_val = (max_val - min_val) / 100.0
        with cols_ui[idx % 2]:
            input_vals[col] = st.number_input(
                label=col,
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                step=step_val,
                key=f"pred_{col}",
            )

    if st.button("Predict Segment"):
        user_df = pd.DataFrame([input_vals])[feature_cols].copy()
        for col in skewed_cols:
            user_df[col] = np.log1p(np.maximum(user_df[col], 0))
        user_scaled = scaler.transform(user_df)
        pred_cluster = int(km.predict(user_scaled)[0])
        st.success(f"Assigned to **Cluster {pred_cluster}**")

with tab4:
    st.subheader("Retention & Offer Strategy by Tier")
    st.markdown(
        """
        | Tier / Persona | Typical Pattern | Recommended Action |
        | :--- | :--- | :--- |
        | **Platinum** | Lowest recency, highest frequency & monetary, lowest cart abandonment & returns | VIP rewards, exclusive drops, early access |
        | **Gold** | Low recency, high session/purchase activity, strong campaign response | Loyalty multipliers, bundle recommendations |
        | **Silver** | Moderate recency, frequency, and monetary spend | Targeted category promos, cross-sell nudges |
        | **Copper** | Higher recency & cart abandonment, lower spend | Discount codes, abandoned-cart reminders |
        | **Iron** | Highest recency & cart abandonment/returns, lowest spend | Win-back campaigns, onboarding & trust signals |
        """
    )
