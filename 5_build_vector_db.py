"""
Phase 3 - Script 5: Build ChromaDB Vector Database
Loads embeddings from Phase 3 Script 4 and stores them in ChromaDB.
ChromaDB persists to disk so you don't re-embed every run.
"""

import os
import pickle
import chromadb
from chromadb.config import Settings

# ─── Config ───────────────────────────────────────────────────────────────────
EMBEDDINGS_FILE = "embeddings/all_embeddings.pkl"
CHROMA_DB_DIR   = "embeddings/chroma_db"
COLLECTION_NAME = "hallucination_kb"

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    # ── Load pre-computed embeddings ──
    if not os.path.exists(EMBEDDINGS_FILE):
        print(f"[ERROR] Run 4_generate_embeddings.py first!")
        print(f"        Expected: {EMBEDDINGS_FILE}")
        return

    print(f"Loading embeddings from: {EMBEDDINGS_FILE}")
    with open(EMBEDDINGS_FILE, "rb") as f:
        records = pickle.load(f)
    print(f"  Loaded {len(records)} records\n")

    # ── Init ChromaDB (persistent on disk) ──
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

    # Delete collection if it exists (fresh rebuild)
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # cosine similarity
    )
    print(f"Created collection: {COLLECTION_NAME}\n")

    # ── Insert in batches of 100 ──
    BATCH_SIZE = 100
    total = len(records)

    for start in range(0, total, BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]

        ids        = [r["id"]                    for r in batch]
        embeddings = [r["embedding"].tolist()    for r in batch]
        documents  = [r["text"]                  for r in batch]
        metadatas  = [r["metadata"]              for r in batch]

        collection.add(
            ids        = ids,
            embeddings = embeddings,
            documents  = documents,
            metadatas  = metadatas,
        )

        end = min(start + BATCH_SIZE, total)
        print(f"  Inserted batch {start}–{end} ({end}/{total})")

    print(f"\n✅ ChromaDB built successfully!")
    print(f"   Collection : {COLLECTION_NAME}")
    print(f"   Total docs : {collection.count()}")
    print(f"   Persisted  : {CHROMA_DB_DIR}")


if __name__ == "__main__":
    main()
