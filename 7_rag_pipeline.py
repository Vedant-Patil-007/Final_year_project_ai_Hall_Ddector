"""
Phase 4 - Script 7: RAG Pipeline (Google Gemini - Free Tier Fixed)
Uses gemini-1.5-flash-8b which has genuine free quota.

Setup:
  pip install google-genai
  $env:GEMINI_API_KEY = "AIza-your-key-here"
"""

import os
import json
import time
import chromadb
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# ─── Config ───────────────────────────────────────────────────────────────────
CHROMA_DB_DIR   = "embeddings/chroma_db"
COLLECTION_NAME = "hallucination_kb"
EMBED_MODEL     = "BAAI/bge-base-en"
TOP_K           = 4
GEMINI_MODEL    = "gemini-1.5-flash-8b"   # genuinely free, 1500 req/day

GEMINI_API_KEY  = os.environ.get("GEMINI_API_KEY", "")
DELAY_BETWEEN   = 4   # seconds between queries to avoid rate limits

LOG_DIR = "rag_pipeline/logs"
os.makedirs(LOG_DIR, exist_ok=True)

if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not set!")
    print("  Windows : $env:GEMINI_API_KEY = 'AIza-your-key'")
    print("  Get key : https://aistudio.google.com/app/apikey")
    exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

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
ANSWER: <your answer here>
SOURCES: <chunk numbers used, e.g. Chunk 1, Chunk 2>
CONFIDENCE: <HIGH, MEDIUM, or LOW>
"""

# ─── Retrieval ────────────────────────────────────────────────────────────────

def retrieve_chunks(collection, embed_model, query: str, top_k: int) -> list:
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
        f"Answer using ONLY the context above. "
        f"Format: ANSWER: / SOURCES: / CONFIDENCE:"
    )


# ─── Gemini API Call with retry ───────────────────────────────────────────────

def call_gemini(prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1024,
                    temperature=0.2,
                ),
            )
            return response.text

        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err:
                # Extract retry delay from error if possible
                wait = 30 * (attempt + 1)
                print(f"  [Rate limit] Waiting {wait}s before retry {attempt+1}/{retries}...")
                time.sleep(wait)
            else:
                print(f"  [Gemini Error] {e}")
                return f"ANSWER: API error: {e}\nSOURCES: None\nCONFIDENCE: LOW"

    return "ANSWER: Failed after retries — rate limit exceeded.\nSOURCES: None\nCONFIDENCE: LOW"


# ─── Parse Response ───────────────────────────────────────────────────────────

def parse_response(raw: str) -> tuple:
    answer     = ""
    sources    = ""
    confidence = "UNKNOWN"

    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("ANSWER:"):
            answer     = line.replace("ANSWER:", "").strip()
        elif line.startswith("SOURCES:"):
            sources    = line.replace("SOURCES:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            confidence = line.replace("CONFIDENCE:", "").strip().upper()
            if "HIGH"  in confidence: confidence = "HIGH"
            elif "MED" in confidence: confidence = "MEDIUM"
            elif "LOW" in confidence: confidence = "LOW"

    if not answer:
        answer = raw.strip()

    return answer, sources, confidence


# ─── Full RAG Query ───────────────────────────────────────────────────────────

def rag_query(collection, embed_model, query: str, verbose=True) -> dict:
    chunks       = retrieve_chunks(collection, embed_model, query, TOP_K)
    prompt       = build_rag_prompt(query, chunks)
    raw_response = call_gemini(prompt)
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
        print(f"ANSWER    : {answer[:300]}")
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
    path = os.path.join(LOG_DIR, "rag_query_log.json")
    clean = []
    for r in results:
        entry = {k: v for k, v in r.items() if k != "chunks"}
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
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    collection    = chroma_client.get_collection(COLLECTION_NAME)
    print(f"Collection loaded: {collection.count()} documents")
    print(f"Using LLM       : {GEMINI_MODEL} (free tier — 1500 req/day)")
    print(f"Delay between   : {DELAY_BETWEEN}s (to stay within rate limits)\n")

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
    for i, query in enumerate(demo_queries):
        result = rag_query(collection, embed_model, query)
        results.append(result)
        # Polite delay between requests to avoid hitting per-minute limit
        if i < len(demo_queries) - 1:
            print(f"  ⏳ Waiting {DELAY_BETWEEN}s before next query...")
            time.sleep(DELAY_BETWEEN)

    save_log(results)
    print(f"\n✅ Phase 4 complete. Ran {len(results)} RAG queries.")
    print("   Next: run 8_hallucination_detection.py")


if __name__ == "__main__":
    main()
