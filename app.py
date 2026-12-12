from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent

@st.cache_resource
def onerici_hazirla():
    df = pd.read_csv(ROOT / "books_data.csv")
    df["average_rating"] = pd.to_numeric(df["average_rating"], errors="coerce")
    df = df.dropna(subset=["Book-Title"]).copy(); df["authors"] = df["authors"].fillna("")
    df = df.drop_duplicates(subset=["Book-Title", "authors"]).reset_index(drop=True)
    text = df["Book-Title"].astype(str) + " " + df["authors"].astype(str)
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(text)
    model = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
    return df, matrix, model

st.set_page_config(page_title="Kitap Onerileri", page_icon="📖")
st.title("Kitap Oneri Sistemi")
st.write("Kitap adi ve yazar bilgisinden TF-IDF ozellikleri cikarir; benzer kitaplari cosine mesafesiyle siralar.")
df, matrix, model = onerici_hazirla()
secim = st.selectbox("Bir kitap sec", df["Book-Title"].drop_duplicates().tolist())
adet = st.slider("Oneri sayisi", 1, 10, 5)
if st.button("Benzer kitaplari bul", type="primary"):
    idx = int(df.index[df["Book-Title"] == secim][0])
    distances, indices = model.kneighbors(matrix[idx], n_neighbors=min(adet + 5, len(df)))
    similar = [int(i) for i in indices[0] if df.iloc[int(i)]["Book-Title"] != secim][:adet]
    rows = df.iloc[similar][["Book-Title", "authors", "average_rating"]].copy()
    scores = [1 - float(distances[0][list(indices[0]).index(i)]) for i in similar]
    rows.insert(0, "Benzerlik", [round(s, 3) for s in scores])
    st.dataframe(rows, hide_index=True, use_container_width=True)
