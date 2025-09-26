import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

from utils import clean_and_tokenize

DATA_PATH = "data/metadata.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def safe_read_metadata(path):
    if not os.path.exists(path):
        demo = pd.DataFrame({
            "title": ["COVID-19 Vaccines", "Pandemic Response Study", "SARS-CoV-2 Transmission"],
            "abstract": ["Vaccine research", "Policy response", "Transmission dynamics"],
            "publish_time": ["2020-05-01", "2021-02-10", "2020-12-20"],
            "journal": ["Nature", "The Lancet", "Science"],
            "source_x": ["WHO", "PMC", "Elsevier"]
        })
        print(f"[WARN] {path} not found. Using a tiny demo dataset instead.")
        return demo
    return pd.read_csv(path)  # add nrows=50000 if too big

def main():
    df = safe_read_metadata(DATA_PATH)

    if "publish_time" not in df.columns:
        df["publish_time"] = pd.NaT

    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df["year"] = df["publish_time"].dt.year

    df["title"] = df.get("title", pd.Series([None]*len(df))).fillna("")
    df["abstract"] = df.get("abstract", pd.Series([None]*len(df))).fillna("")
    df["journal"] = df.get("journal", pd.Series([None]*len(df))).fillna("Unknown")
    source_col = "source_x" if "source_x" in df.columns else ("source" if "source" in df.columns else None)

    print("=== BASIC INFO ===")
    print(df.shape)
    print(df.dtypes)
    print(df.isnull().sum())

    # Publications by year
    year_counts = df["year"].value_counts().sort_index()
    year_counts.to_csv(f"{OUT_DIR}/year_counts.csv")
    plt.figure()
    plt.bar(year_counts.index.astype(str), year_counts.values)
    plt.title("Publications by Year")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/publications_by_year.png", dpi=150)
    plt.close()

    # Top journals
    top_journals = df["journal"].value_counts().head(10)
    top_journals.to_csv(f"{OUT_DIR}/top_journals.csv")
    plt.figure()
    plt.barh(top_journals.index[::-1], top_journals.values[::-1])
    plt.title("Top Journals Publishing COVID-19 Research")
    plt.xlabel("Count")
    plt.ylabel("Journal")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/top_journals.png", dpi=150)
    plt.close()

    # Title word frequencies
    tokens = []
    for t in df["title"].dropna().tolist():
        tokens.extend(clean_and_tokenize(t))
    from collections import Counter
    common = Counter(tokens).most_common(50)
    freq_df = pd.DataFrame(common, columns=["word", "count"])
    freq_df.to_csv(f"{OUT_DIR}/title_word_freq.csv", index=False)

    # Word cloud (optional)
    try:
        from wordcloud import WordCloud
        text = " ".join([w for w, c in common for _ in range(c)])
        if text.strip():
            wc = WordCloud(width=1000, height=500, background_color="white")
            wc_img = wc.generate(text).to_image()
            wc_path = f"{OUT_DIR}/title_wordcloud.png"
            wc_img.save(wc_path)
            print(f"[OK] Saved word cloud to {wc_path}")
    except Exception as e:
        print(f"[WARN] wordcloud not available or failed: {e}")

    # Source distribution
    if source_col is not None:
        src_counts = df[source_col].fillna("Unknown").value_counts().head(15)
        src_counts.to_csv(f"{OUT_DIR}/source_counts.csv")
        plt.figure()
        plt.barh(src_counts.index[::-1], src_counts.values[::-1])
        plt.title("Top Sources (metadata)")
        plt.xlabel("Count")
        plt.ylabel("Source")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/source_distribution.png", dpi=150)
        plt.close()
    else:
        print("[INFO] No source column found; skipping source distribution.")

    print("\nAll outputs saved to the 'outputs/' folder.")

if __name__ == "__main__":
    main()