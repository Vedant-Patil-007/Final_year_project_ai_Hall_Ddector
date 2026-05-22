"""
Phase 3 - Script 6: Test Retrieval Quality
Runs sample queries against ChromaDB and evaluates how well
the vector DB retrieves relevant documents.
Prints a retrieval report you can use to tune your pipeline.
"""

import chromadb
from sentence_transformers import SentenceTransformer

# ─── Config ───────────────────────────────────────────────────────────────────
CHROMA_DB_DIR   = "embeddings/chroma_db"
COLLECTION_NAME = "hallucination_kb"
MODEL_NAME      = "BAAI/bge-base-en"
TOP_K           = 3    # how many results to retrieve per query

# ─── Test Queries ─────────────────────────────────────────────────────────────
# Format: (query_text, expected_topic_keywords)
TEST_QUERIES = [
    # Theory retrieval
    ("What is the time complexity of binary search?",
     ["binary search", "O(log n)", "sorted"]),

    ("Explain how a hash table works in C++",
     ["hash", "unordered_map", "collision"]),

    ("What is dynamic programming and when should I use it?",
     ["dynamic programming", "overlapping", "subproblems", "memoization"]),

    # Problem-solution retrieval
    ("How do I find two numbers in an array that sum to a target?",
     ["two sum", "hash map", "complement"]),

    ("Detect a cycle in a linked list",
     ["cycle", "floyd", "slow", "fast"]),

    ("Sort an array of pairs by second element in C++",
     ["comparator", "lambda", "sort", "pair"]),

    # Adversarial / tricky retrieval
    ("Does Dijkstra work with negative weights?",
     ["dijkstra", "negative", "bellman"]),

    ("What happens with out of bounds vector access in C++?",
     ["undefined behavior", "operator", "bounds"]),

    ("Is recursion always slower than iteration?",
     ["tail", "optimization", "compiler"]), 

    # Cross-domain
    ("What is the space complexity of merge sort?",
     ["merge sort", "O(n)", "auxiliary", "space"]),
]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def query_db(collection, model, query: str, top_k: int) -> list:
    """Embed a query and retrieve top_k results from ChromaDB."""
    # BGE query prefix (different from doc prefix)
    query_with_prefix = f"Represent this sentence for searching relevant passages: {query}"
    embedding = model.encode(query_with_prefix, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return results


def check_relevance(documents: list, keywords: list) -> tuple:
    """Check how many expected keywords appear in retrieved docs."""
    combined_text = " ".join(documents).lower()
    matched = [kw for kw in keywords if kw.lower() in combined_text]
    score = len(matched) / len(keywords) if keywords else 0
    return score, matched


def print_separator(char="─", width=70):
    print(char * width)

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # ── Load model & DB ──
    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Connecting to ChromaDB: {CHROMA_DB_DIR}\n")
    client     = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}' has {collection.count()} documents\n")

    # ── Run queries ──
    total_score = 0
    results_log = []

    print_separator("═")
    print("RETRIEVAL QUALITY TEST REPORT")
    print_separator("═")

    for query, expected_keywords in TEST_QUERIES:
        results  = query_db(collection, model, query, TOP_K)
        docs     = results["documents"][0]
        metas    = results["metadatas"][0]
        dists    = results["distances"][0]

        score, matched = check_relevance(docs, expected_keywords)
        total_score   += score

        print(f"\nQuery : {query}")
        print(f"Score : {score:.0%}  ({len(matched)}/{len(expected_keywords)} keywords matched: {matched})")
        print(f"Top {TOP_K} results:")

        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
            similarity = 1 - dist   # cosine distance → similarity
            topic  = meta.get("topic") or meta.get("category") or meta.get("title", "—")
            source = meta.get("source", "—")
            domain = meta.get("domain", "—")
            print(f"  [{i+1}] similarity={similarity:.3f}  topic={topic}  domain={domain}  source={source}")
            print(f"       {doc[:120]}...")

        results_log.append({"query": query, "score": score})
        print_separator()

    # ── Summary ──
    avg_score = total_score / len(TEST_QUERIES)
    print(f"\n{'═'*70}")
    print(f"OVERALL RETRIEVAL SCORE: {avg_score:.1%}  ({len(TEST_QUERIES)} queries tested)")
    print(f"{'═'*70}")

    if avg_score >= 0.8:
        print("✅ EXCELLENT — Retrieval quality is good. Proceed to Phase 4 (RAG pipeline).")
    elif avg_score >= 0.6:
        print("⚠️  ACCEPTABLE — Consider adding more data or tuning chunk size before Phase 4.")
    else:
        print("❌ POOR — Add more data to your knowledge base and re-run embedding generation.")

    print("\nPer-query breakdown:")
    for r in sorted(results_log, key=lambda x: x["score"]):
        bar = "█" * int(r["score"] * 10)
        print(f"  {r['score']:.0%} {bar:<10}  {r['query'][:60]}")


if __name__ == "__main__":
    main()
