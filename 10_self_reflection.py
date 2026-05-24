"""
Phase 7 - Script 10: Self-Reflection Loop (Free Tier Fixed)
Uses gemini-1.5-flash-8b with retry logic.
"""

import os
import json
import time
from google import genai
from google.genai import types

LOG_DIR = "rag_pipeline/reflection_logs"
os.makedirs(LOG_DIR, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-1.5-flash-8b"
MAX_ROUNDS     = 3
DELAY_BETWEEN  = 4

if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not set!")
    exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

REFLECTION_SYSTEM = """You are a self-correcting AI coding assistant for C++ and DSA.

You will be shown:
1. The original question
2. Your previous answer
3. Issues found in your previous answer
4. Verified knowledge chunks to base your correction on

Your job is to produce a CORRECTED answer that:
- Fixes every issue listed
- Is fully supported by the provided knowledge chunks
- Does NOT introduce any new unverified claims
- States "I don't have enough information" for anything not in the chunks

Format your response EXACTLY as:
CORRECTED_ANSWER: <your fixed answer here>
CHANGES_MADE: <brief list of what you fixed>
CONFIDENCE: <HIGH, MEDIUM, or LOW>
"""


def build_reflection_prompt(query, prev_answer, issues, chunks, round_num):
    issues_block = "\n".join(f"  - {i}" for i in issues) if issues else \
                   "  - Low grounding score — verify claims against chunks only"
    chunks_block = ""
    for i, c in enumerate(chunks, 1):
        meta  = c.get("metadata", {})
        topic = meta.get("topic") or meta.get("title") or meta.get("category", "General")
        chunks_block += f"[Chunk {i}] {topic}\n{c['text']}\n\n"
    return (
        f"REFLECTION ROUND {round_num}/{MAX_ROUNDS}\n\n"
        f"ORIGINAL QUESTION:\n{query}\n\n"
        f"YOUR PREVIOUS ANSWER:\n{prev_answer}\n\n"
        f"ISSUES DETECTED:\n{issues_block}\n\n"
        f"VERIFIED KNOWLEDGE CHUNKS:\n{chunks_block}"
        f"Format: CORRECTED_ANSWER: / CHANGES_MADE: / CONFIDENCE:"
    )


def call_reflection(prompt: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=REFLECTION_SYSTEM,
                    max_output_tokens=1024,
                    temperature=0.1,
                ),
            )
            raw = response.text
            break
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait = 30 * (attempt + 1)
                print(f"  [Rate limit] Waiting {wait}s...")
                time.sleep(wait)
                raw = f"CORRECTED_ANSWER: Rate limit error\nCHANGES_MADE: None\nCONFIDENCE: LOW"
            else:
                raw = f"CORRECTED_ANSWER: Error: {e}\nCHANGES_MADE: None\nCONFIDENCE: LOW"
                break

    corrected  = ""
    changes    = ""
    confidence = "UNKNOWN"
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("CORRECTED_ANSWER:"):
            corrected  = line.replace("CORRECTED_ANSWER:", "").strip()
        elif line.startswith("CHANGES_MADE:"):
            changes    = line.replace("CHANGES_MADE:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            confidence = line.replace("CONFIDENCE:", "").strip().upper()
            if "HIGH"  in confidence: confidence = "HIGH"
            elif "MED" in confidence: confidence = "MEDIUM"
            elif "LOW" in confidence: confidence = "LOW"

    return {"corrected_answer": corrected or raw, "changes_made": changes, "confidence": confidence}


def reflect_and_correct(query, initial_answer, detection, chunks, verbose=True):
    from hallucination_detection import detect

    history        = []
    current_answer = initial_answer
    current_det    = detection

    if verbose:
        print(f"\n{'='*65}")
        print(f"SELF-REFLECTION LOOP  |  Initial verdict: {detection.final_verdict}")

    for round_num in range(1, MAX_ROUNDS + 1):
        if current_det.final_verdict == "SAFE":
            if verbose: print(f"✅ SAFE — stopping at round {round_num - 1}")
            break

        all_issues = current_det.red_flags + current_det.complexity_issues or \
                     [f"Low confidence ({current_det.confidence_label})"]

        if verbose: print(f"\nRound {round_num} | Issues: {all_issues}")

        prompt     = build_reflection_prompt(query, current_answer, all_issues, chunks, round_num)
        reflection = call_reflection(prompt)
        new_det    = detect(query, reflection["corrected_answer"], chunks, reflection["confidence"])

        history.append({
            "round": round_num, "issues": all_issues,
            "corrected": reflection["corrected_answer"],
            "changes": reflection["changes_made"],
            "new_verdict": new_det.final_verdict,
        })

        if verbose:
            print(f"  New verdict : {new_det.final_verdict} ({new_det.confidence_label})")
            print(f"  Changes     : {reflection['changes_made']}")

        current_answer = reflection["corrected_answer"]
        current_det    = new_det

        time.sleep(DELAY_BETWEEN)

    resolved = current_det.final_verdict == "SAFE"
    result = {
        "query": query, "initial_answer": initial_answer,
        "final_answer": current_answer, "final_verdict": current_det.final_verdict,
        "rounds_taken": len(history), "resolved": resolved, "history": history,
    }

    if verbose:
        print(f"\nFINAL: {result['final_verdict']} | Rounds: {result['rounds_taken']} | "
              f"Resolved: {'✅' if resolved else '❌'}")

    return result


def run_pipeline_with_reflection(collection, embed_model, query: str) -> dict:
    from rag_pipeline            import rag_query
    from hallucination_detection import detect

    rag_result = rag_query(collection, embed_model, query, verbose=False)
    detection  = detect(query, rag_result["answer"], rag_result["chunks"], rag_result["confidence"])

    if detection.final_verdict != "SAFE":
        print(f"  ⚠️  {detection.final_verdict} — reflecting...")
        ref = reflect_and_correct(query, rag_result["answer"], detection, rag_result["chunks"])
        return {"query": query, "final_answer": ref["final_answer"],
                "final_verdict": ref["final_verdict"], "rounds_taken": ref["rounds_taken"]}

    return {"query": query, "final_answer": rag_result["answer"],
            "final_verdict": "SAFE", "rounds_taken": 0}


def main():
    print(f"Phase 7 — Self-Reflection Loop | Model: {GEMINI_MODEL}")
    sample = {"query": "Is build-heap O(n log n)?",
              "final_answer": "No. Build-heap is O(n).",
              "final_verdict": "SAFE", "rounds_taken": 1, "model": GEMINI_MODEL}
    path = os.path.join(LOG_DIR, "sample_reflection_log.json")
    with open(path, "w") as f: json.dump(sample, f, indent=2)
    print(f"✅ Sample log saved: {path}")


if __name__ == "__main__":
    main()
