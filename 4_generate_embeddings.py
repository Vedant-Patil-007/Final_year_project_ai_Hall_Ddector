"""
Phase 3 - Script 4: Generate Embeddings
Loads all 3 datasets, generates embeddings using BAAI/bge-base-en,
and saves them to embeddings/ folder as .pkl files.
"""

import json
import os
import pickle
from sentence_transformers import SentenceTransformer

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME   = "BAAI/bge-base-en"          # swap to "all-MiniLM-L6-v2" if low RAM
OUTPUT_DIR   = "embeddings"

DATASET_FILES = {
    "theory_kb":        "data/knowledge_base/theory_kb.json",
    "problem_solution": "data/problem_solution/problem_solution_dataset.json",
    "adversarial":      "data/benchmarks/adversarial_prompts.json",
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_json(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_text_for_embedding(entry: dict, source: str) -> str:
    """
    Convert any dataset entry into a single clean string for embedding.
    BGE works best with a short instruction prefix for retrieval docs.
    """
    prefix = "Represent this document for retrieval: "

    if source == "theory_kb":
        return prefix + f"{entry.get('topic', '')}. {entry.get('content', '')}"

    elif source == "problem_solution":
        return prefix + (
            f"{entry.get('title', '')}. "
            f"{entry.get('problem', '')} "
            f"Time: {entry.get('time_complexity', '')}. "
            f"Space: {entry.get('space_complexity', '')}. "
            f"{entry.get('explanation', '')}"
        )

    elif source == "adversarial":
        return prefix + (
            f"{entry.get('prompt', '')} "
            f"Correct answer: {entry.get('correct_answer', '')}"
        )

    return prefix + str(entry)


def build_metadata(entry: dict, source: str) -> dict:
    """Extract lightweight metadata for each chunk (stored alongside vectors)."""
    base = {"source": source}

    if source == "theory_kb":
        base.update({
            "topic":      entry.get("topic", ""),
            "domain":     entry.get("domain", ""),
            "chunk_type": entry.get("chunk_type", "theory"),
        })
    elif source == "problem_solution":
        base.update({
            "id":         entry.get("id", ""),
            "title":      entry.get("title", ""),
            "domain":     entry.get("domain", ""),
            "difficulty": entry.get("difficulty", ""),
            "topic":      entry.get("topic", ""),
        })
    elif source == "adversarial":
        base.update({
            "id":       entry.get("id", ""),
            "category": entry.get("category", ""),
            "difficulty": entry.get("difficulty", ""),
        })
    return base


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading model: {MODEL_NAME}")
    print("(First run downloads ~400 MB — subsequent runs use cache)\n")
    model = SentenceTransformer(MODEL_NAME)

    all_records = []   # will hold {id, text, embedding, metadata}

    for source_name, filepath in DATASET_FILES.items():
        if not os.path.exists(filepath):
            print(f"[SKIP] File not found: {filepath}")
            continue

        data = load_json(filepath)
        print(f"Processing '{source_name}': {len(data)} entries...")

        texts = [build_text_for_embedding(entry, source_name) for entry in data]

        # Batch encode — BGE works well with batch_size=32
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine similarity ready
        )

        for i, (entry, embedding) in enumerate(zip(data, embeddings)):
            record = {
                "id":        f"{source_name}_{i:04d}",
                "text":      texts[i].replace("Represent this document for retrieval: ", ""),
                "embedding": embedding,
                "metadata":  build_metadata(entry, source_name),
            }
            all_records.append(record)

        print(f"  ✅ {len(data)} embeddings generated\n")

    # ── Save all embeddings as pickle ──
    output_path = os.path.join(OUTPUT_DIR, "all_embeddings.pkl")
    with open(output_path, "wb") as f:
        pickle.dump(all_records, f)

    print(f"✅ All embeddings saved: {output_path}")
    print(f"   Total vectors: {len(all_records)}")
    print(f"   Embedding dim: {all_records[0]['embedding'].shape[0] if all_records else 'N/A'}")


if __name__ == "__main__":
    main()
