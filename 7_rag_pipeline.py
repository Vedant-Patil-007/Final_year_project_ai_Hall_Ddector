"""
Phase 4 - Script 7: RAG Pipeline (Google Gemini Version - FREE)
Retrieves relevant chunks from ChromaDB, builds a grounded prompt,
and calls Google Gemini API (free tier) to generate a cited answer.

Setup:
  1. Get free API key: https://aistudio.google.com/app/apikey
  2. pip install google-generativeai
  3. Set key: $env:GEMINI_API_KEY = "AIza-your-key-here"   (Windows PowerShell)
              export GEMINI_API_KEY="AIza-your-key-here"   (Linux/Mac)
"""

import os
import json
import chromadb
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# ─── Config ───────────────────────────────────────────────────────────────────
CHROMA_DB_DIR   = "embeddings/chroma_db"
COLLECTION_NAME = "hallucination_kb"
EMBED_MODEL     = "BAAI/bge-base-en"
TOP_K           = 4        # chunks to retrieve per query
GEMINI_MODEL    = "gemini-1.5-flash"   # free tier model

GEMINI_API_KEY  = os.environ.get("GEMINI_API_KEY", "")

LOG_DIR = "rag_pipeline/logs"
os.makedirs(LOG_DIR, exist_ok=True)

# ─── Validate API key ─────────────────────────────────────────────────────────
if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not set!")
    print("  Windows : $env:GEMINI_API_KEY = 'AIza-your-key'")
    print("  Linux   : export GEMINI_API_KEY='AIza-your-key'")
    print("  Get key : https://aistudio.google.com/app/apikey")
    exit(1)

genai.configure(api_key=GEMINI_API_KEY)

# ─── RAG System Prompt ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert AI coding assistant specializing in C++ and Data Structures & Algorithms (DSA).

You will be given a user question and retrieved knowledge chunks from a verified knowledge base.

STRICT RULES:
1. Answer ONLY using the provided context chunks.
2. If the context does not contain enough information, say: "I don't have enough verified information to answer this confidently."
3. NEVER fabricate time complexities, algorithm behaviors, or code.
4. Always cite which chunk(s) you used by referencing [Chunk N].
5. If asked about complexity, always state both average AND worst case.
6. For code questions, always mention edge cases.

Format your response EXACTLY as:
ANSWER: <your answer here on one line>
SOURCES: <list the chunk numbers you used, e.g. Chunk 1, Chunk 2>
CONFIDENCE: <HIGH, MEDIUM, or LOW based on how well the context supports the answer>
"""

# ─── Retrieval ────────────────────────────────────────────────────────────────

def retrieve_chunks(collection, embed_model, query: str, top_k: int) -> list:
    """Embed query and retrieve top_k most relevant chunks from ChromaDB."""
    query_emb = embed_model.encode(
        f"Represent this sentence for searching relevant passages: {query}",
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text":       doc,
            "metadata":   meta,
            "similarity": round(1 - dist, 4),
        })
    return chunks


def build_rag_prompt(query: str, chunks: list) -> str:
    """Build the full RAG prompt with retrieved context injected."""
    context_block = ""
    for i, chunk in enumerate(chunks, 1):
        meta   = chunk["metadata"]
        topic  = meta.get("topic") or meta.get("title") or meta.get("category", "General")
        domain = meta.get("domain", "")
        sim    = chunk["similarity"]
        context_block += (
            f"[Chunk {i}] Topic: {topic} | Domain: {domain} | Similarity: {sim}\n"
            f"{chunk['text']}\n\n"
        )

    return (
        f"USER QUESTION:\n{query}\n\n"
        f"RETRIEVED CONTEXT:\n{context_block}"
        f"Answer the question using ONLY the context above. "
        f"Follow the exact format: ANSWER: / SOURCES: / CONFIDENCE:"
    )


# ─── Gemini API Call ──────────────────────────────────────────────────────────

def call_gemini(prompt: str) -> str:
    """Call Google Gemini API with system prompt + user prompt."""
    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=SYSTEM_PROMPT,
        )
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"  [Gemini API Error] {e}")
        return f"ANSWER: Error calling Gemini API: {e}\nSOURCES: None\nCONFIDENCE: LOW"


# ─── Parse LLM Response ───────────────────────────────────────────────────────

def parse_response(raw: str) -> tuple:
    """Extract ANSWER, SOURCES, CONFIDENCE from LLM response."""
    answer     = ""
    sources    = ""
    confidence = "UNKNOWN"

    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("ANSWER:"):
            answer = line.replace("ANSWER:", "").strip()
        elif line.startswith("SOURCES:"):
            sources = line.replace("SOURCES:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            confidence = line.replace("CONFIDENCE:", "").strip().upper()
            # normalize
            if "HIGH"   in confidence: confidence = "HIGH"
            elif "MED"  in confidence: confidence = "MEDIUM"
            elif "LOW"  in confidence: confidence = "LOW"

    # Fallback if LLM didn't follow format exactly
    if not answer:
        answer = raw.strip()

    return answer, sources, confidence


# ─── Full RAG Query ───────────────────────────────────────────────────────────

def rag_query(collection, embed_model, query: str, verbose=True) -> dict:
    """
    Full RAG pipeline:
      1. Retrieve relevant chunks from ChromaDB
      2. Build grounded prompt
      3. Call Gemini API
      4. Parse and return structured result
    """
    # 1. Retrieve
    chunks = retrieve_chunks(collection, embed_model, query, TOP_K)

    # 2. Build prompt
    prompt = build_rag_prompt(query, chunks)

    # 3. Generate
    raw_response = call_gemini(prompt)

    # 4. Parse
    answer, sources, confidence = parse_response(raw_response)

    result = {
        "query":      query,
        "answer":     answer,
        "sources":    sources,
        "confidence": confidence,
        "chunks":     chunks,
        "raw":        raw_response,
    }

    if verbose:
        top_sim = chunks[0]["similarity"] if chunks else 0
        print(f"\n{'='*65}")
        print(f"QUERY     : {query}")
        print(f"{'─'*65}")
        print(f"ANSWER    : {answer}")
        print(f"SOURCES   : {sources}")
        print(f"CONFIDENCE: {confidence}")
        print(f"TOP SIM   : {top_sim}")
        print(f"{'─'*65}")
        print("Retrieved chunks:")
        for i, c in enumerate(chunks, 1):
            t = c['metadata'].get('topic') or c['metadata'].get('title', '—')
            print(f"  [{i}] sim={c['similarity']:.3f}  {t}")

    return result


def save_log(results: list):
    """Save query results to JSON log (excluding raw embeddings)."""
    path = os.path.join(LOG_DIR, "rag_query_log.json")
    clean = []
    for r in results:
        entry = {k: v for k, v in r.items() if k not in ("chunks",)}
        # Add simplified chunk info
        entry["chunk_topics"] = [
            c["metadata"].get("topic") or c["metadata"].get("title", "—")
            for c in r.get("chunks", [])
        ]
        clean.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Query log saved: {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading embedding model: {EMBED_MODEL}")
    embed_model = SentenceTransformer(EMBED_MODEL)

    print(f"Connecting to ChromaDB: {CHROMA_DB_DIR}")
    client     = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Collection loaded: {collection.count()} documents")
    print(f"Using LLM: Google Gemini ({GEMINI_MODEL}) — FREE tier\n")

    # Demo queries — mix of safe and hallucination-prone
    demo_queries = [
        "What is the time complexity of binary search?",
        "How do I detect a cycle in a linked list in C++?",
        "Can Dijkstra's algorithm handle negative edge weights?",
        "What is the space complexity of merge sort?",
        "Write a C++ function to find two numbers that sum to a target.",
        "Is building a heap from an array O(n) or O(n log n)?",
        "What is dynamic programming and when should I use memoization?",
        "Does std::map maintain sorted order in C++?",
    ]

    results = []
    for query in demo_queries:
        result = rag_query(collection, embed_model, query)
        results.append(result)

    save_log(results)
    print(f"\n✅ Phase 4 complete. Ran {len(results)} RAG queries.")
    print("   Next: run 8_hallucination_detection.py to check answers for hallucinations.")


if __name__ == "__main__":
    main()
