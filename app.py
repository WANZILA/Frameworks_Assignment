import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import clean_and_tokenize

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")
st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers (metadata.csv).")

def load_data(upload):
    if upload is not None:
        return pd.read_csv(upload)
    default_path = "data/metadata.csv"
    if os.path.exists(default_path):
        return pd.read_csv(default_path)
    return pd.DataFrame({
        "title": ["COVID-19 Vaccines", "Pandemic Response Study", "SARS-CoV-2 Transmission"],
        "abstract": ["Vaccine research", "Policy response", "Transmission dynamics"],
        "publish_time": ["2020-05-01", "2021-02-10", "2020-12-20"],
        "journal": ["Nature", "The Lancet", "Science"],
        "source_x": ["WHO", "PMC", "Elsevier"]
    })

with st.sidebar:
    st.header("Data")
    upload = st.file_uploader("Upload metadata.csv", type=["csv"])
    st.caption("If omitted, the app will try to use `data/metadata.csv` or a tiny demo dataset.")

df = load_data(upload)

# Prep
if "publish_time" not in df.columns:
    df["publish_time"] = pd.NaT
df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
df["year"] = df["publish_time"].dt.year
df["journal"] = df.get("journal", pd.Series([None]*len(df))).fillna("Unknown")
source_col = "source_x" if "source_x" in df.columns else ("source" if "source" in df.columns else None)

min_year = int(df["year"].min()) if df["year"].notna().any() else 2019
max_year = int(df["year"].max()) if df["year"].notna().any() else 2022

with st.sidebar:
    st.header("Filters")
    yr = st.slider("Select year range", min_value=min(2015, min_year), max_value=max(2025, max_year),
                   value=(max(2015, min_year), min(2025, max_year)))
    top_n = st.number_input("Top N journals", min_value=5, max_value=30, value=10, step=1)
    show_rows = st.number_input("Show sample rows", min_value=5, max_value=50, value=10, step=5)

mask = (df["year"].between(yr[0], yr[1])) | (df["year"].isna())
filtered = df.loc[mask].copy()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Publications by Year")
    year_counts = filtered["year"].value_counts().sort_index()
    fig1, ax1 = plt.subplots()
    ax1.bar(year_counts.index.astype(str), year_counts.values)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Count")
    ax1.set_title("Publications by Year")
    st.pyplot(fig1)

with col2:
    st.subheader(f"Top {int(top_n)} Journals")
    top_journals = filtered["journal"].value_counts().head(int(top_n))
    fig2, ax2 = plt.subplots()
    ax2.barh(top_journals.index[::-1], top_journals.values[::-1])
    ax2.set_xlabel("Count")
    ax2.set_ylabel("Journal")
    ax2.set_title("Top Journals")
    st.pyplot(fig2)

st.subheader("Word Cloud of Paper Titles")
try:
    from wordcloud import WordCloud
    tokens = []
    for t in filtered["title"].dropna().tolist():
        tokens.extend(clean_and_tokenize(t))
    text = " ".join(tokens)
    if text.strip():
        wc = WordCloud(width=1000, height=400, background_color="white").generate(text)
        fig3, ax3 = plt.subplots()
        ax3.imshow(wc, interpolation="bilinear")
        ax3.axis("off")
        st.pyplot(fig3)
    else:
        st.info("No title text available to build a word cloud.")
except Exception as e:
    st.warning(f"Word cloud unavailable: {e}")

st.subheader("Source Distribution")
if source_col is not None:
    src_counts = filtered[source_col].fillna("Unknown").value_counts().head(15)
    fig4, ax4 = plt.subplots()
    ax4.barh(src_counts.index[::-1], src_counts.values[::-1])
    ax4.set_xlabel("Count")
    ax4.set_ylabel("Source")
    ax4.set_title("Top Sources (metadata)")
    st.pyplot(fig4)
else:
    st.info("No source column found (`source_x` or `source`). Skipping.")

st.subheader("Sample of Data")
show_cols = [c for c in ["title","authors","journal","publish_time","year"] if c in filtered.columns]
if not show_cols:
    show_cols = filtered.columns[:6]
st.dataframe(filtered[show_cols].head(int(show_rows)))