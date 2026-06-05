import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="DBSCAN Clustering",
    page_icon="📊",
    layout="wide"
)

# ============================================
# LOAD DATA
# ============================================

df = pd.read_csv("clustered_data.csv")

# ============================================
# TITLE
# ============================================

st.title("📊 Customer Segmentation using DBSCAN")

st.write(
    "Customer Segmentation based on Income and Spending Score"
)

# ============================================
# METRICS
# ============================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(df)
)

col2.metric(
    "Clusters Found",
    df['Cluster'].nunique()
)

col3.metric(
    "Noise Points",
    len(df[df['Cluster']==-1])
)

# ============================================
# DATASET PREVIEW
# ============================================

st.subheader("Dataset Preview")

st.dataframe(df.head())

# ============================================
# AGE DISTRIBUTION
# ============================================

fig1 = px.histogram(
    df,
    x='Age',
    title='Age Distribution'
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# ============================================
# INCOME DISTRIBUTION
# ============================================

fig2 = px.histogram(
    df,
    x='Annual Income (k$)',
    title='Income Distribution'
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ============================================
# SPENDING DISTRIBUTION
# ============================================

fig3 = px.histogram(
    df,
    x='Spending Score (1-100)',
    title='Spending Score Distribution'
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ============================================
# CLUSTER DISTRIBUTION
# ============================================

cluster_count = (
    df['Cluster']
    .value_counts()
    .reset_index()
)

cluster_count.columns = [
    'Cluster',
    'Count'
]

fig4 = px.bar(
    cluster_count,
    x='Cluster',
    y='Count',
    title='Cluster Distribution'
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# ============================================
# DBSCAN CLUSTERS
# ============================================

fig5 = px.scatter(
    df,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    color='Cluster',
    title='DBSCAN Customer Clusters',
    hover_data=['Age']
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

# ============================================
# NOISE POINTS
# ============================================

st.subheader("Noise Points Detected")

noise_df = df[df['Cluster'] == -1]

st.dataframe(noise_df)