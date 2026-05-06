import streamlit as st
import pandas as pd
import numpy as np
import faiss
import re
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from google import genai

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Product Recommender",
    page_icon="🛒",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .product-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        transition: box-shadow 0.2s;
    }
    .product-card:hover { box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
    .product-name {
        font-size: 1rem;
        font-weight: 600;
        color: #111827;
        margin-bottom: 0.4rem;
    }
    .product-meta {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin-bottom: 0.5rem;
    }
    .badge {
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
    }
    .badge-price  { background:#dbeafe; color:#1d4ed8; }
    .badge-rating { background:#fef9c3; color:#854d0e; }
    .badge-cat    { background:#f3e8ff; color:#6b21a8; }
    .rank-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 28px; height: 28px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-weight: 700;
        font-size: 0.8rem;
        margin-right: 0.5rem;
        flex-shrink: 0;
    }
    .metric-box {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .metric-box .val { font-size: 1.5rem; font-weight: 700; color: #111827; }
    .metric-box .lbl { font-size: 0.75rem; color: #6b7280; margin-top: 2px; }
    .ai-response {
        background: linear-gradient(135deg, #f0f4ff 0%, #faf5ff 100%);
        border: 1px solid #c7d2fe;
        border-radius: 12px;
        padding: 1.2rem;
        margin-top: 1rem;
        line-height: 1.7;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #374151;
        margin: 1.2rem 0 0.6rem;
        padding-bottom: 4px;
        border-bottom: 2px solid #e5e7eb;
    }
    div[data-testid="stTabs"] button { font-size: 0.9rem; }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        font-size: 1rem;
    }
    .stButton > button:hover { opacity: 0.9; }
    .stTextInput > div > div > input { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DATASET_PATH = "amazon.csv"
GEMINI_API_KEY = "____"

# ── Data & model loading (cached) ─────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_data():
    def clean_price(x):
        if isinstance(x, str):
            x = re.sub(r"[₹$,]", "", x)
            return float(x) if x.replace(".", "").isdigit() else None
        return x

    df = pd.read_csv(DATASET_PATH)
    df["discounted_price"] = df["discounted_price"].apply(clean_price)
    df["actual_price"]     = df["actual_price"].apply(clean_price)
    df["rating"]           = pd.to_numeric(df["rating"],       errors="coerce")
    df["rating_count"]     = pd.to_numeric(df["rating_count"], errors="coerce")
    df = df.dropna(subset=["product_name", "about_product"]).reset_index(drop=True)

    def combine_text(row):
        return (
            f"Product Name: {row['product_name']}\n"
            f"Category: {row['category']}\n"
            f"Description: {row['about_product']}\n"
            f"Review Title: {row.get('review_title','')}\n"
            f"Review Content: {row.get('review_content','')}"
        )
    df["combined_text"] = df.apply(combine_text, axis=1)
    return df

@st.cache_resource(show_spinner="Building BM25 index…")
def build_bm25(texts):
    tokenized = [t.lower().split() for t in texts]
    return BM25Okapi(tokenized)

@st.cache_resource(show_spinner="Loading embedding model…")
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource(show_spinner="Building FAISS index…")
def build_faiss(_embedder, texts):
    embeddings = _embedder.encode(texts, show_progress_bar=False)
    dim = embeddings.shape[1]
    idx = faiss.IndexFlatL2(dim)
    idx.add(np.array(embeddings).astype("float32"))
    return idx, embeddings

# ── Retrieval ──────────────────────────────────────────────────────────────────
def hybrid_retrieval(query, df, bm25, embedder, faiss_index, top_k=5):
    tokenized_query = query.lower().split()
    bm25_scores     = bm25.get_scores(tokenized_query)

    query_emb = embedder.encode([query])
    D, I = faiss_index.search(np.array(query_emb).astype("float32"), top_k)

    bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() + 1e-9)

    results = {}
    for idx in I[0]:
        results[idx] = 0.6 + 0.4 * bm25_norm[idx]

    ranked = sorted(results.items(), key=lambda x: x[1], reverse=True)
    return df.iloc[[i for i, _ in ranked[:top_k]]]

# ── Gemini call ────────────────────────────────────────────────────────────────
def call_gemini(prompt):
    client   = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

def build_context(products_df):
    ctx = ""
    for _, row in products_df.iterrows():
        ctx += (
            f"\nProduct Name: {row['product_name']}\n"
            f"Price: {row['discounted_price']}\n"
            f"Rating: {row['rating']}\n"
            f"Category: {row['category']}\n"
            f"Description: {row['about_product']}\n"
            f"Top Review: {row.get('review_content','N/A')}\n\n"
        )
    return ctx

# ── Evaluation helpers ────────────────────────────────────────────────────────
def get_top_category(cat):
    return cat.split("|")[0].strip() if isinstance(cat, str) else ""

def get_relevant_set(query_cat, df):
    cats = df["category"].apply(get_top_category)
    return set(df.index[cats == query_cat].tolist())

def precision_at_k(retrieved, relevant, k):
    return len(set(retrieved[:k]) & relevant) / k if k else 0.0

def recall_at_k(retrieved, relevant, k):
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0

def rr_at_k(retrieved, relevant, k):
    for rank, idx in enumerate(retrieved[:k], 1):
        if idx in relevant:
            return 1.0 / rank
    return 0.0

# ── Load everything ───────────────────────────────────────────────────────────
df      = load_data()
bm25    = build_bm25(df["combined_text"].tolist())
embedder = load_embedder()
faiss_index, _ = build_faiss(embedder, df["combined_text"].tolist())

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🛒 E-Commerce Product Recommender</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Hybrid BM25 + Semantic Search · Powered by Gemini AI</div>', unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    top_k       = st.slider("Number of results (K)", 3, 15, 5)
    show_ai     = st.toggle("AI Recommendations (Gemini)", value=True)
    show_pros   = st.toggle("Show Pros & Cons", value=False)
    st.divider()
    st.markdown("### 📊 Dataset Info")
    st.metric("Total Products", f"{len(df):,}")
    st.metric("Categories", df["category"].apply(get_top_category).nunique())
    avg_rating = df["rating"].mean()
    st.metric("Avg Rating", f"{avg_rating:.2f} ⭐")
    st.divider()
    st.markdown("### 🔍 Sample Queries")
    sample_queries = [
        "Best budget wireless headphones",
        "Gaming laptop under 60000",
        "USB C hub multiport adapter",
        "Smart watch fitness tracker",
        "Noise cancelling earbuds",
    ]
    for sq in sample_queries:
        if st.button(sq, use_container_width=True, key=f"sq_{sq}"):
            st.session_state["query_input"] = sq

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Search & Recommend", "📊 Evaluation Metrics", "📋 Browse Catalog"])

# ─────────────────────────────── TAB 1: Search ───────────────────────────────
with tab1:
    query = st.text_input(
        "What are you looking for?",
        value=st.session_state.get("query_input", ""),
        placeholder="e.g. best budget wireless headphones for online classes",
        key="query_input",
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        search_clicked = st.button("🔍 Search", use_container_width=True)

    if search_clicked and query.strip():
        with st.spinner("Searching products…"):
            results = hybrid_retrieval(query, df, bm25, embedder, faiss_index, top_k=top_k)

        st.markdown(f'<div class="section-title">Top {top_k} results for "{query}"</div>', unsafe_allow_html=True)

        # Product cards in two columns
        cols = st.columns(2)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i % 2]:
                price_str  = f"₹{row['discounted_price']:,.0f}" if pd.notna(row['discounted_price']) else "N/A"
                rating_str = f"⭐ {row['rating']}" if pd.notna(row['rating']) else "N/A"
                cat_str    = get_top_category(row['category'])
                link_html  = f'<a href="{row["product_link"]}" target="_blank" style="font-size:0.75rem;color:#6366f1;">View on Amazon ↗</a>' if pd.notna(row.get("product_link")) else ""

                st.markdown(f"""
<div class="product-card">
  <div style="display:flex;align-items:flex-start;gap:4px;margin-bottom:6px;">
    <span class="rank-badge">{i+1}</span>
    <span class="product-name">{row['product_name']}</span>
  </div>
  <div class="product-meta">
    <span class="badge badge-price">{price_str}</span>
    <span class="badge badge-rating">{rating_str}</span>
    <span class="badge badge-cat">{cat_str}</span>
  </div>
  <div style="font-size:0.8rem;color:#4b5563;line-height:1.5;margin-top:4px;">
    {str(row.get('about_product',''))[:160]}…
  </div>
  <div style="margin-top:8px;">{link_html}</div>
</div>
""", unsafe_allow_html=True)

        # AI recommendation
        if show_ai:
            st.markdown('<div class="section-title">🤖 AI Recommendation</div>', unsafe_allow_html=True)
            with st.spinner("Generating AI recommendation…"):
                context = build_context(results)
                if show_pros:
                    prompt = f"""You are an intelligent e-commerce recommendation assistant.
User Query: {query}

Based on the following products, recommend the best products.
Show pros and cons in brief bullet points for each.
Explain why each product is suitable using reviews and ratings.

Products:
{context}"""
                else:
                    prompt = f"""You are an intelligent e-commerce recommendation assistant.
User Query: {query}

Based on the following products, recommend the best 3.
Explain why each product is suitable using reviews and ratings.

Products:
{context}"""
                ai_response = call_gemini(prompt)

            st.markdown(f'<div class="ai-response">{ai_response}</div>', unsafe_allow_html=True)

    elif search_clicked:
        st.warning("Please enter a search query.")
    else:
        st.info("👆 Enter a query above or click a sample query in the sidebar to get started.")

# ─────────────────────────────── TAB 2: Evaluation ───────────────────────────
with tab2:
    st.markdown("### Evaluate Retrieval Quality")
    st.markdown("Run Precision@K, Recall@K, and MRR@K on a set of test queries.")

    default_queries = (
        "best budget wireless headphones|Electronics\n"
        "gaming laptop under 60000|Computers&Accessories\n"
        "fast charging cable for android|Electronics\n"
        "usb c hub multiport adapter|Computers&Accessories\n"
        "smart watch fitness tracker|Electronics\n"
        "mechanical keyboard for programming|Computers&Accessories\n"
        "portable bluetooth speaker waterproof|Electronics\n"
        "noise cancelling earbuds|Electronics\n"
        "gaming mouse high dpi|Computers&Accessories\n"
        "webcam 1080p for video calls|Computers&Accessories"
    )

    eval_input = st.text_area(
        "Test queries (format: query|TopLevelCategory)",
        value=default_queries,
        height=220,
    )
    eval_k = st.slider("K value", 1, 20, 5, key="eval_k")

    if st.button("▶ Run Evaluation", use_container_width=False):
        lines = [l.strip() for l in eval_input.strip().splitlines() if "|" in l]
        if not lines:
            st.error("No valid queries found. Format: query|Category")
        else:
            rows = []
            prog = st.progress(0, text="Evaluating…")
            for idx_q, line in enumerate(lines):
                q_text, q_cat = line.rsplit("|", 1)
                q_text, q_cat = q_text.strip(), q_cat.strip()
                ret_df  = hybrid_retrieval(q_text, df, bm25, embedder, faiss_index, top_k=eval_k)
                ret_idx = ret_df.index.tolist()
                rel_set = get_relevant_set(q_cat, df)
                rows.append({
                    "Query":          q_text,
                    "Category":       q_cat,
                    "Relevant Pool":  len(rel_set),
                    f"P@{eval_k}":    round(precision_at_k(ret_idx, rel_set, eval_k), 4),
                    f"R@{eval_k}":    round(recall_at_k(ret_idx, rel_set, eval_k), 4),
                    f"RR@{eval_k}":   round(rr_at_k(ret_idx, rel_set, eval_k), 4),
                })
                prog.progress((idx_q + 1) / len(lines), text=f"Evaluated {idx_q+1}/{len(lines)}")

            prog.empty()
            res_df = pd.DataFrame(rows)

            # Summary metrics
            mp  = res_df[f"P@{eval_k}"].mean()
            mr  = res_df[f"R@{eval_k}"].mean()
            mrr = res_df[f"RR@{eval_k}"].mean()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Queries Evaluated", len(res_df))
            c2.metric(f"Mean P@{eval_k}",   f"{mp:.4f}")
            c3.metric(f"Mean R@{eval_k}",   f"{mr:.4f}")
            c4.metric(f"MRR@{eval_k}",      f"{mrr:.4f}")

            st.markdown('<div class="section-title">Per-Query Breakdown</div>', unsafe_allow_html=True)

            def color_p(val):
                if val == 1.0: return "background-color:#dcfce7;color:#166534"
                if val == 0.0: return "background-color:#fee2e2;color:#991b1b"
                return "background-color:#fef9c3;color:#854d0e"

            styled = res_df.style.applymap(color_p, subset=[f"P@{eval_k}", f"RR@{eval_k}"])
            st.dataframe(styled, use_container_width=True)

            # K-sweep
            st.markdown('<div class="section-title">Metrics across K values</div>', unsafe_allow_html=True)
            sweep_rows = []
            for kv in [1, 3, 5, 10]:
                p_l, r_l, rr_l = [], [], []
                for line in lines:
                    qt, qc = line.rsplit("|", 1)
                    qt, qc = qt.strip(), qc.strip()
                    ri   = hybrid_retrieval(qt, df, bm25, embedder, faiss_index, top_k=kv).index.tolist()
                    rs   = get_relevant_set(qc, df)
                    p_l.append(precision_at_k(ri, rs, kv))
                    r_l.append(recall_at_k(ri, rs, kv))
                    rr_l.append(rr_at_k(ri, rs, kv))
                sweep_rows.append({
                    "K": kv,
                    "Precision@K": round(np.mean(p_l), 4),
                    "Recall@K":    round(np.mean(r_l), 4),
                    "MRR@K":       round(np.mean(rr_l), 4),
                })
            st.dataframe(pd.DataFrame(sweep_rows), use_container_width=True)

# ─────────────────────────────── TAB 3: Catalog ──────────────────────────────
with tab3:
    st.markdown("### Browse Product Catalog")

    col_cat, col_rating, col_search = st.columns([2, 2, 3])
    with col_cat:
        cats = ["All"] + sorted(df["category"].apply(get_top_category).unique().tolist())
        selected_cat = st.selectbox("Category", cats)
    with col_rating:
        min_rating = st.slider("Min Rating", 0.0, 5.0, 3.5, step=0.1)
    with col_search:
        name_search = st.text_input("Search by name", placeholder="e.g. boAt")

    filtered = df.copy()
    if selected_cat != "All":
        filtered = filtered[filtered["category"].apply(get_top_category) == selected_cat]
    filtered = filtered[filtered["rating"].fillna(0) >= min_rating]
    if name_search:
        filtered = filtered[filtered["product_name"].str.contains(name_search, case=False, na=False)]

    st.markdown(f"**{len(filtered):,} products** found")

    display_cols = ["product_name", "discounted_price", "actual_price", "rating", "rating_count", "category"]
    available   = [c for c in display_cols if c in filtered.columns]
    st.dataframe(
        filtered[available].rename(columns={
            "product_name":    "Product",
            "discounted_price":"Price (₹)",
            "actual_price":    "MRP (₹)",
            "rating":          "Rating",
            "rating_count":    "Reviews",
            "category":        "Category",
        }).head(200),
        use_container_width=True,
        height=420,
    )