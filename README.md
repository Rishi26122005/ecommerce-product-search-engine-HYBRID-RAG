<div align="center">

# E-Commerce Intelligent Product search & Recommendation Engine

### A Hybrid Semantic Search + LLM-Powered Product Discovery System

<br/>

<!-- Tech Stack Badges -->
<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white" />
  <img src="https://img.shields.io/badge/Sentence_Transformers-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white" />
  <img src="https://img.shields.io/badge/BM25-6DB33F?style=for-the-badge&logo=apache&logoColor=white" />
  <img src="https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
</p>

<br/>

</div>

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Why Not a General Search Engine?](#-why-not-a-general-search-engine)
- [Why Not a Standard E-Commerce Search Platform?](#-why-not-a-standard-e-commerce-search-platform)
- [Why Not RAG (Retrieval-Augmented Generation)?](#-why-not-rag-retrieval-augmented-generation)
- [What Makes This Different](#-what-makes-this-different)
- [Project Architecture](#-project-architecture)
- [How It Works](#-how-it-works)
- [Tech Stack](#-tech-stack)
- [Evaluation Metrics](#-evaluation-metrics)
- [Dataset](#-dataset)
- [Getting Started](#-getting-started)
- [Results](#-results)

---

## Problem Statement

Online shoppers are overwhelmed. A typical e-commerce catalog contains **millions of products**, yet most users struggle to find what they actually want — not because the product doesn't exist, but because **existing search systems fail to understand intent**.

Consider these real user queries:

> *"Best budget headphones for online classes"*
> *"Fast charging cable compatible with my Samsung"*
> *"Watch with more battery life under ₹5000"*

Traditional systems match keywords. They don't understand **context, intent, or nuance**. They return results based on what words exist in the title — not what the user actually needs.

The result? Frustrated users, high bounce rates, and lost conversions.

**This project solves that.** It builds an intelligent recommendation engine that:
- Understands the **semantic meaning** behind natural language queries
- Retrieves the most contextually relevant products using a **hybrid search strategy**
- Delivers **personalized, explainable recommendations** powered by a large language model
- Evaluates retrieval quality using standard IR metrics (Precision@K, Recall@K, MRR@K)

---

## Why Not a General Search Engine 🌐?

General-purpose search engines (Google, Bing, etc.) are optimized for **web document discovery**, not product recommendation. Here's why they fall short for e-commerce:

| Dimension | General Search Engine | This System |
|---|---|---|
| **Data Source** | Entire public web | Curated product catalog |
| **Intent Understanding** | Informational / navigational | Transactional / product-specific |
| **Personalization** | Minimal | Context-aware per query |
| **Metadata Awareness** | Page-level signals | Price, rating, reviews, category |
| **Response Format** | Blue links | Ranked products with explanations |
| **Semantic Depth** | Surface-level NLP | Dense vector embeddings |
| **Review Integration** | None | First-class signal in retrieval |

A general search engine answers *"What is the best headphone?"* with articles and blog posts. This system answers it with **actual purchasable products**, ranked by relevance, complete with pros/cons and review-backed reasoning.

---

## Why Not a Standard E-Commerce Search Platform?

Platforms like Elasticsearch-based store search, or even Amazon/Flipkart's built-in search, rely predominantly on **BM25 keyword matching** and **business rules** (sponsored listings, stock availability, margin). They suffer from:

- **Vocabulary mismatch**: Searching *"wireless earbuds for gym"* won't surface a product titled *"Bluetooth Sport In-Ear Headphones"* unless the exact words match.
- **No contextual understanding**: The query *"IQoo mobile"* may retrieve irrelevant products if the brand isn't indexed correctly.
- **Cold-start limitations**: New or niche products with low interaction data get buried.
- **No explainability**: Results are just a ranked list — no reasoning, no comparison, no context.
- **No LLM-layer**: Users can't get a recommendation narrative explaining *why* a product suits their query.

This system goes beyond keyword matching by introducing **semantic vector search** and an **LLM reasoning layer** on top of retrieval.

---

## Why Not RAG (Retrieval-Augmented Generation) 🤔?

**RAG (Retrieval-Augmented Generation)** is a powerful pattern — but in its classic form, it's designed for **question-answering over documents** (PDFs, knowledge bases, wikis). Applying vanilla RAG to product recommendation introduces problems:

### Classic RAG Limitations for E-Commerce:

**1. Pure Dense Retrieval Misses Exact Matches**
RAG typically uses only vector similarity search. For a query like *"IQoo mobile"*, a semantic model may embed it near *"smartphones"* generically — but miss the specific brand. BM25 keyword search catches these exact-match cases far better.

**2. No Structured Metadata Filtering**
RAG operates over raw text chunks. Products have structured attributes — price, rating, discount, category — that need to be preserved and surfaced in responses. Standard RAG loses this structure.

**3. Context Window Bloat**
In classic RAG, all retrieved chunks are dumped into the LLM context. For product catalogs, this means sending noisy, redundant content. This system builds a **structured context** with clean fields per product.

**4. No Retrieval Quality Measurement**
Standard RAG pipelines rarely evaluate their retrieval quality. This project implements **Precision@K, Recall@K, and MRR@K** to rigorously benchmark retrieval performance.

### What This System Does Instead:

It implements **Hybrid RAG** — combining the best of both worlds:
- ✅ Dense semantic search via FAISS + Sentence Transformers
- ✅ Sparse keyword search via BM25
- ✅ Normalized score fusion with weighted combination
- ✅ Structured product context for the LLM
- ✅ Quantitative evaluation framework

---

## What Makes This Different

![System Architecture](hrag_architecture.jpeg)

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│           HYBRID RETRIEVAL ENGINE            │
│                                             │
│  ┌─────────────┐      ┌──────────────────┐  │
│  │ BM25 (Sparse│      │ FAISS + MiniLM   │  │
│  │  Keyword)   │      │ (Dense Semantic) │  │
│  └──────┬──────┘      └────────┬─────────┘  │
│         │    Normalized Score  │             │
│         └──────────┬───────────┘             │
│                    │  Weighted Fusion         │
│                    │  (0.4 BM25 + 0.6 Dense) │
│                    ▼                         │
│           Top-K Ranked Products              │
└─────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────┐
│     STRUCTURED CONTEXT BUILDER   │
│  Name | Price | Rating | Reviews │
└──────────────────┬───────────────┘
                   │
                   ▼
         ┌─────────────────┐
         │                 │
         │         LLM     │
         └────────┬────────┘
                  │
                  ▼
    Explainable Recommendations
    with Pros, Cons & Reasoning
```

- **No hallucination risk**: The LLM only reasons over *retrieved* products — it never invents products.
- **Dual-mode output**: Raw search metadata (for UI integration) + natural language recommendations (for conversational UX).
- **Evaluation-driven**: Every component is measured with IR metrics across multiple K values.

---

## Project Architecture

```
e-commerce-product-recommendation/
│
├── e-commerce-product-recommendation.ipynb   # Main notebook
├── amazon.csv                                # Dataset (Amazon products)
└── README.md
```

### Pipeline Stages:

1. **Data Ingestion & Cleaning** — Load Amazon product CSV, clean prices, ratings, handle nulls.
2. **Text Enrichment** — Combine product name, category, description, review title, and review content into a single rich text field.
3. **BM25 Index** — Tokenize and build a sparse BM25 index over all product texts.
4. **Semantic Embeddings** — Encode all products using `all-MiniLM-L6-v2` (384-dim vectors).
5. **FAISS Index** — Build a flat L2 FAISS index over the embeddings for fast nearest-neighbor search.
6. **Hybrid Retrieval** — At query time, compute BM25 + FAISS scores, normalize, and fuse.
7. **LLM Layer** — Pass structured context for top-K products to Gemini 2.5 Flash for recommendation generation.
8. **Evaluation** — Run Precision@K, Recall@K, MRR@K across 10 diverse queries at K ∈ {1, 3, 5, 10}.

---

## How It Works

### Step 1 — Hybrid Retrieval

```python
def hybrid_retrieval(query, top_k=5):
    # Sparse: BM25 keyword scores
    bm25_scores = bm25.get_scores(query.lower().split())

    # Dense: FAISS vector similarity
    query_embedding = embedding_model.encode([query])
    D, I = index.search(query_embedding, top_k)

    # Normalize and fuse (60% semantic, 40% keyword)
    bm25_norm = normalize(bm25_scores)
    for idx in I[0]:
        results[idx] = 0.6 + 0.4 * bm25_norm[idx]

    return top_k_ranked_products
```

### Step 2 — LLM Recommendation

The retrieved products are formatted into a structured prompt sent to **Gemini 2.5 Flash**, which returns:
- The best 3 products from the candidate list
- Reasoning grounded in reviews and ratings
- Pros and cons for each recommendation

### Step 3 — Metadata Search

A complementary `search_with_metadata()` function returns raw structured results (name, price, rating, image link, product link) for direct UI rendering.

---

## Tech Stack

| Tool | Role |
|---|---|
| **Python 3** | Core language |
| **Pandas / NumPy** | Data processing & numerical ops |
| **`sentence-transformers`** (`all-MiniLM-L6-v2`) | Dense semantic embeddings |
| **FAISS** (`faiss-cpu`) | High-speed vector similarity search |
| **`rank_bm25`** (`BM25Okapi`) | Sparse keyword retrieval |
| **Google Gemini 2.5 Flash** | LLM for recommendation generation |
| **`tqdm`** | Progress tracking during encoding |

---

## Evaluation Metrics

The system is evaluated using standard **Information Retrieval metrics**, with category-level ground truth (top-level product category acts as the relevance label):

| Metric | What It Measures |
|---|---|
| **Precision@K** | Of the top-K results, how many are truly relevant? |
| **Recall@K** | Of all relevant items, how many appear in top-K? |
| **MRR@K (Mean Reciprocal Rank)** | How early does the first relevant result appear? |

Evaluated across `K ∈ {1, 3, 5, 10}` to show how retrieval quality scales.

### Sample Evaluation Queries:

```
best budget wireless headphones         → Electronics
gaming laptop under 60000               → Computers & Accessories
fast charging cable for android         → Electronics
smart watch fitness tracker             → Electronics
mechanical keyboard for programming     → Computers & Accessories
noise cancelling earbuds                → Electronics
gaming mouse high dpi                   → Computers & Accessories
```

---

## 📦 Dataset

- **Source**: Amazon product catalog (`amazon.csv`)
- **Fields used**: `product_name`, `category`, `about_product`, `review_title`, `review_content`, `discounted_price`, `actual_price`, `rating`, `rating_count`, `product_link`, `img_link`
- Products with missing `product_name` or `about_product` are dropped during preprocessing.

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/e-commerce-product-recommendation.git
cd e-commerce-product-recommendation
```

### 2. Install Dependencies

```bash
pip install faiss-cpu sentence-transformers rank_bm25 pandas numpy tqdm google-genai
```

### 3. Add Your Dataset

Place your `amazon.csv` file in the project root directory.

### 4. Set Up Gemini API Key

In the notebook, replace the placeholder with your key:

```python
GEMINI_API_KEY = "your_actual_api_key_here"
```

> Get your key at [Google AI Studio](https://aistudio.google.com/)

### 5. Run the Notebook

```bash
jupyter notebook e-commerce-product-recommendation.ipynb
```

---

## Results

The hybrid retrieval system demonstrates strong performance across evaluation queries, with the weighted fusion of BM25 + dense embeddings consistently outperforming either method alone — particularly for queries that combine intent (semantic) with specific keywords (brand names, exact specs).

Retrieval quality improves as K increases (higher recall), while precision remains competitive — confirming that the top-ranked results are highly relevant.

---

## Key Takeaways

- **Hybrid > Pure Dense or Pure Sparse**: The 60/40 fusion of FAISS semantic search and BM25 handles both natural language queries and exact-keyword queries better than either alone.
- **LLM adds the final mile**: Retrieval surfaces candidates; Gemini 2.5 Flash transforms them into explainable, human-friendly recommendations.
- **Evaluation matters**: Measuring Precision, Recall, and MRR across K values ensures the system isn't just "vibes-based" — it's quantifiably good.

---

## About
**Rushindra K**
