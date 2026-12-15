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
st.caption("Simple customer-grouping dashboard to see shopper types, test new users, and pick offers.")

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


def build_persona_profiles(df_in: pd.DataFrame, feature_cols: list):
    means = df_in.groupby("Cluster")[feature_cols].mean()

    score = pd.Series(0.0, index=means.index)
    for col in means.columns:
        low_col = col.lower()
        std_val = means[col].std()
        if pd.isna(std_val) or std_val == 0:
            continue
        z_col = (means[col] - means[col].mean()) / std_val
        if any(k in low_col for k in ["recency", "abandon", "return", "churn"]):
            score -= z_col
        else:
            score += z_col

    ordered_clusters = score.sort_values(ascending=False).index.tolist()
    label_pool = [
        ("VIP Champions", "High value & frequent activity — offer loyalty perks & early access."),
        ("Loyal Regulars", "Steady buyers — offer bundle deals & repeat-order rewards."),
        ("Growing Shoppers", "Moderate activity — nudge with category recommendations."),
        ("Occasional Browsers", "Light engagement — send targeted promos on favorite items."),
        ("At-Risk / Inactive", "Low recent activity — send win-back offers & simple reminders."),
    ]

    profiles = {}
    for idx, c in enumerate(ordered_clusters):
        if idx < len(label_pool):
            title, tip = label_pool[idx]
        else:
            title, tip = f"Segment Group {idx + 1}", "Tailor offers to this group's average behavior."
        profiles[c] = {"title": title, "tip": tip}
    return profiles


source_df, source_path = load_source_df()
if source_df is None or source_df.empty:
    st.warning("Dataset not found. Expected `ecommerce_user_segmentation.csv` or `data/processed/segmented_users.csv`.")
    st.stop()

st.sidebar.header("Controls")
st.sidebar.info(f"Source: `{source_path}` ({len(source_df):,} rows)")
k_clusters = st.sidebar.slider("Number of Shopper Groups (k)", min_value=2, max_value=8, value=5)

df, feature_cols, skewed_cols, X_raw, X_scaled, scaler, km, sil_score = run_segmentation(
    source_df, k_clusters
)

if not feature_cols:
    st.error("No numeric non-ID feature columns found.")
    st.stop()

profiles = build_persona_profiles(df, feature_cols)
cluster_options = sorted(df["Cluster"].unique())

selected_clusters = st.sidebar.multiselect(
    "Filter Shopper Groups",
    options=cluster_options,
    default=cluster_options,
    format_func=lambda c: f"{profiles[c]['title']} (Cluster {c})",
)
if not selected_clusters:
    st.warning("Select at least one shopper group.")
    st.stop()

filtered_df = df[df["Cluster"].isin(selected_clusters)]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Shoppers", f"{len(df):,}")
m2.metric("Shown Shoppers", f"{len(filtered_df):,}")
m3.metric("Shopper Groups (k)", k_clusters)
if pd.notna(sil_score):
    quality = "Strong separation" if sil_score >= 0.5 else ("Moderate separation" if sil_score >= 0.25 else "Overlapping groups")
    m4.metric("Group Clarity Score", f"{sil_score:.3f}", delta=quality, delta_color="off")
else:
    m4.metric("Group Clarity Score", "N/A")

top_profile = profiles[sorted(profiles.keys(), key=lambda c: list(profiles.keys()).index(c))[0]]
st.info(
    f"**Simple Takeaway:** Instead of treating all **{len(df):,}** shoppers the same, the app sorts them into **{k_clusters}** behavioral groups. "
    f"Your highest-engagement group is **{top_profile['title']}** — {top_profile['tip'].lower()}"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Shopper Groups",
    "2. Visual Map (PCA)",
    "3. Check a New Shopper",
    "4. Offer Playbook",
])

with tab1:
    st.subheader("Who Is in Each Group?")
    summary = df.groupby("Cluster")[feature_cols].mean().round(2)
    counts = df["Cluster"].value_counts().sort_index()
    summary["Shoppers"] = counts
    summary["Share_%"] = (counts / len(df) * 100).round(1)
    summary.insert(0, "Group_Name", [profiles[c]["title"] for c in summary.index])

    cards_per_row = 3
    for start_idx in range(0, len(selected_clusters), cards_per_row):
        row_clusters = selected_clusters[start_idx : start_idx + cards_per_row]
        cols_cards = st.columns(len(row_clusters))
        for col_ui, c in zip(cols_cards, row_clusters):
            c_count = int((df["Cluster"] == c).sum())
            c_share = c_count / len(df) * 100
            with col_ui.container(border=True):
                st.markdown(f"### {profiles[c]['title']}")
                st.caption(f"Cluster {c} • **{c_count:,}** shoppers (**{c_share:.1f}%**)")
                for metric_name in ["Monetary", "Frequency", "Recency"]:
                    if metric_name in summary.columns:
                        st.write(f"- **Avg {metric_name}:** {summary.loc[c, metric_name]}")
                st.write(f"**Action:** {profiles[c]['tip']}")

    with st.expander("View Full Average Table & Group Comparison"):
        st.dataframe(summary, use_container_width=True)
        if "Segment_Label" in df.columns:
            st.markdown("**Comparison vs. Existing Segment_Label**")
            st.dataframe(pd.crosstab(df["Cluster"], df["Segment_Label"]), use_container_width=True)

    with st.expander("View Technical Heatmap & Sample Rows"):
        num_summary = df.groupby("Cluster")[feature_cols].mean()
        norm_summary = (num_summary - num_summary.mean()) / num_summary.std().replace(0, 1)
        fig_hm, ax_hm = plt.subplots(figsize=(9, max(3, k_clusters * 0.7)))
        sns.heatmap(norm_summary, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_hm)
        st.pyplot(fig_hm)
        st.dataframe(filtered_df.head(100), use_container_width=True)

with tab2:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Elbow & Silhouette")
        if os.path.exists(ELBOW_IMG):
            st.image(ELBOW_IMG, use_container_width=True)
        else:
            st.info("Optional chart not uploaded yet (`outputs/figures/elbow_silhouette.png`). The live PCA map on the right works automatically.")

    with col_r:
        st.subheader("2D Shopper Map (PCA)")
        st.caption("Dots closer together have more similar shopping habits.")
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        var_pct = (pca.explained_variance_ratio_ * 100).round(1)

        fig_pca, ax_pca = plt.subplots(figsize=(7, 5))
        for c in selected_clusters:
            mask = df["Cluster"].values == c
            ax_pca.scatter(
                coords[mask, 0],
                coords[mask, 1],
                label=f"{profiles[c]['title']} (n={mask.sum()})",
                alpha=0.65,
                s=28,
            )
        centers_pca = pca.transform(km.cluster_centers_)
        ax_pca.scatter(centers_pca[:, 0], centers_pca[:, 1], c="black", marker="X", s=150, label="Group Centers")
        ax_pca.set_xlabel(f"Pattern Axis 1 ({var_pct[0]}% detail)")
        ax_pca.set_ylabel(f"Pattern Axis 2 ({var_pct[1]}% detail)")
        ax_pca.legend()
        ax_pca.grid(True, alpha=0.3)
        st.pyplot(fig_pca)

with tab3:
    st.subheader("See Which Group a New Shopper Fits")
    st.caption("Click a quick sample below or adjust values manually, then click **Predict Group**.")

    preset_mode = st.radio(
        "Quick Sample Shopper",
        options=["Custom / Current", "High-Value Shopper", "Occasional Shopper", "Inactive Shopper"],
        horizontal=True,
    )

    quantiles = X_raw.quantile([0.15, 0.50, 0.85])
    preset_row = None
    if preset_mode == "High-Value Shopper":
        preset_row = quantiles.loc[0.85].to_dict()
    elif preset_mode == "Occasional Shopper":
        preset_row = quantiles.loc[0.50].to_dict()
    elif preset_mode == "Inactive Shopper":
        preset_row = quantiles.loc[0.15].to_dict()

    if preset_row is not None:
        for col, val in preset_row.items():
            min_v = float(np.min(X_raw[col]))
            max_v = float(np.max(X_raw[col]))
            st.session_state[f"pred_{col}"] = float(np.clip(val, min_v, max_v))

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
                value=st.session_state.get(f"pred_{col}", default_val),
                step=step_val,
                key=f"pred_{col}",
            )

    if st.button("Predict Group"):
        user_df = pd.DataFrame([input_vals])[feature_cols].copy()
        for col in skewed_cols:
            user_df[col] = np.log1p(np.maximum(user_df[col], 0))
        user_scaled = scaler.transform(user_df)
        pred_cluster = int(km.predict(user_scaled)[0])
        p_info = profiles[pred_cluster]
        st.success(f"Matched to **{p_info['title']}** (Cluster {pred_cluster}) — {p_info['tip']}")

with tab4:
    st.subheader("How to Talk to Each Shopper Group")
    st.markdown(
        """
        | Shopper Tier | What Their Habits Look Like | Best Offer or Action |
        | :--- | :--- | :--- |
        | **Platinum** | Buys often, spends more, visited recently, low cart drop-offs | VIP rewards, early access to drops, exclusive perks |
        | **Gold** | Active sessions and steady orders, responds well to offers | Loyalty point boosts, helpful product bundles |
        | **Silver** | Medium visits and spending | Category discounts, "frequently bought together" ideas |
        | **Copper** | Longer gaps between visits or higher cart abandonment | Small discount codes, gentle cart reminders |
        | **Iron** | Rarely visits or buys lately, lower spend | Welcome-back deals, clear trust & delivery info |
        """
    )
