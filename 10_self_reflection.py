"""
Phase 7 - Script 10: Self-Reflection & Correction Loop (Google Gemini Version - FREE)
When the detection engine flags an answer as HALLUCINATION or NEEDS_REVIEW,
this module sends it back to Gemini with a correction prompt.
Max 3 reflection rounds before giving up.

Setup:
  1. Get free API key: https://aistudio.google.com/app/apikey
  2. pip install google-generativeai
  3. Set key: $env:GEMINI_API_KEY = "AIza-your-key-here"
"""

import os
import json
import google.generativeai as genai

LOG_DIR = "rag_pipeline/reflection_logs"
os.makedirs(LOG_DIR, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL   = "gemini-1.5-flash"
MAX_ROUNDS     = 3

# ─── Validate API key ─────────────────────────────────────────────────────────
if not GEMINI_API_KEY:
    print("ERROR: GEMINI_API_KEY not set!")
    print("  Windows : $env:GEMINI_API_KEY = 'AIza-your-key'")
    print("  Linux   : export GEMINI_API_KEY='AIza-your-key'")
    print("  Get key : https://aistudio.google.com/app/apikey")
    exit(1)

genai.configure(api_key=GEMINI_API_KEY)

# ─── Reflection System Prompt ─────────────────────────────────────────────────
REFLECTION_SYSTEM = """You are a self-correcting AI coding assistant for C++ and DSA.

You will be shown:
1. The original question
2. Your previous answer
3. Issues found in your previous answer (hallucinations, wrong complexities, unsupported claims)
4. Verified knowledge chunks to base your correction on

Your job is to produce a CORRECTED answer that:
- Fixes every issue listed
- Is fully supported by the provided knowledge chunks
- Does NOT introduce any new unverified claims
- States "I don't have enough information" for anything not covered by the chunks

Format your response EXACTLY as:
CORRECTED_ANSWER: <your fixed answer here on one line>
CHANGES_MADE: <brief bullet list of what you fixed>
CONFIDENCE: <HIGH, MEDIUM, or LOW>
"""

# ─── Build Reflection Prompt ──────────────────────────────────────────────────

def build_reflection_prompt(
    query:       str,
    prev_answer: str,
    issues:      list,
    chunks:      list,
    round_num:   int,
) -> str:
    """Build the correction prompt with issues + verified chunks."""
    issues_block = "\n".join(f"  - {issue}" for issue in issues) \
                   if issues else "  - Low grounding score — claims may not be supported by the knowledge base"

    chunks_block = ""
    for i, c in enumerate(chunks, 1):
        meta  = c.get("metadata", {})
        topic = meta.get("topic") or meta.get("title") or meta.get("category", "General")
        chunks_block += f"[Chunk {i}] {topic}\n{c['text']}\n\n"

    return (
        f"REFLECTION ROUND {round_num}/{MAX_ROUNDS}\n\n"
        f"ORIGINAL QUESTION:\n{query}\n\n"
        f"YOUR PREVIOUS ANSWER:\n{prev_answer}\n\n"
        f"ISSUES DETECTED IN PREVIOUS ANSWER:\n{issues_block}\n\n"
        f"VERIFIED KNOWLEDGE CHUNKS (use ONLY these to correct your answer):\n{chunks_block}"
        f"Please provide a corrected answer that fixes all issues listed above.\n"
        f"Follow the exact format: CORRECTED_ANSWER: / CHANGES_MADE: / CONFIDENCE:"
    )


# ─── Gemini Reflection Call ───────────────────────────────────────────────────

def call_reflection(prompt: str) -> dict:
    """Call Gemini for a reflection/correction round."""
    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=REFLECTION_SYSTEM,
        )
        response = model.generate_content(prompt)
        raw = response.text
    except Exception as e:
        print(f"  [Gemini Reflection Error] {e}")
        raw = f"CORRECTED_ANSWER: Unable to correct due to API error: {e}\nCHANGES_MADE: None\nCONFIDENCE: LOW"

    # Parse structured response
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

    return {
        "corrected_answer": corrected or raw,
        "changes_made":     changes,
        "confidence":       confidence,
        "raw":              raw,
    }


# ─── Self-Reflection Loop ─────────────────────────────────────────────────────

def reflect_and_correct(
    query:          str,
    initial_answer: str,
    detection:      object,    # DetectionResult from 8_hallucination_detection.py
    chunks:         list,
    verbose:        bool = True,
) -> dict:
    """
    Run up to MAX_ROUNDS of self-reflection.
    Stops early if answer becomes SAFE.
    Returns final answer + full reflection history.
    """
    from hallucination_detection import detect  # Phase 5

    history        = []
    current_answer = initial_answer
    current_det    = detection

    if verbose:
        print(f"\n{'='*65}")
        print(f"SELF-REFLECTION LOOP")
        print(f"Query          : {query}")
        print(f"Initial verdict: {detection.final_verdict}")
        print(f"{'─'*65}")

    for round_num in range(1, MAX_ROUNDS + 1):

        # Stop if already safe
        if current_det.final_verdict == "SAFE":
            if verbose:
                print(f"✅ Answer is SAFE — stopping after round {round_num - 1}")
            break

        # Collect all issues to fix
        all_issues = current_det.red_flags + current_det.complexity_issues
        if not all_issues:
            all_issues = [
                f"Confidence is {current_det.confidence_label} with grounding score "
                f"{current_det.grounding_score:.2f} — please verify all claims against chunks only"
            ]

        if verbose:
            print(f"\nRound {round_num}/{MAX_ROUNDS}")
            print(f"  Issues : {all_issues}")

        # Build prompt and call Gemini
        prompt     = build_reflection_prompt(query, current_answer, all_issues, chunks, round_num)
        reflection = call_reflection(prompt)

        # Re-run detection on corrected answer
        new_det = detect(
            query          = query,
            answer         = reflection["corrected_answer"],
            chunks         = chunks,
            llm_confidence = reflection["confidence"],
        )

        history.append({
            "round":          round_num,
            "issues":         all_issues,
            "corrected":      reflection["corrected_answer"],
            "changes":        reflection["changes_made"],
            "new_verdict":    new_det.final_verdict,
            "new_confidence": new_det.confidence_label,
            "new_score":      new_det.confidence_score,
        })

        if verbose:
            print(f"  New verdict  : {new_det.final_verdict}")
            print(f"  Confidence   : {new_det.confidence_label} ({new_det.confidence_score:.2f})")
            print(f"  Changes made : {reflection['changes_made']}")

        current_answer = reflection["corrected_answer"]
        current_det    = new_det

    # Final result
    resolved = current_det.final_verdict == "SAFE"
    result = {
        "query":            query,
        "initial_answer":   initial_answer,
        "final_answer":     current_answer,
        "final_verdict":    current_det.final_verdict,
        "final_confidence": current_det.confidence_label,
        "rounds_taken":     len(history),
        "history":          history,
        "resolved":         resolved,
    }

    if verbose:
        print(f"\n{'─'*65}")
        print(f"FINAL VERDICT  : {result['final_verdict']}")
        print(f"ROUNDS TAKEN   : {result['rounds_taken']}")
        if resolved:
            print(f"RESOLVED       : ✅ Yes — hallucination corrected")
        else:
            print(f"RESOLVED       : ❌ No — flagged for human review")
        print(f"FINAL ANSWER   : {result['final_answer'][:200]}...")

    return result


# ─── Integration Helper ───────────────────────────────────────────────────────

def run_pipeline_with_reflection(
    collection,
    embed_model,
    query: str,
) -> dict:
    """
    Full pipeline: RAG → Detection → Reflection (if needed)
    Drop-in replacement for rag_query() when you want automatic correction.
    """
    from rag_pipeline          import rag_query
    from hallucination_detection import detect

    # Step 1: RAG
    rag_result = rag_query(collection, embed_model, query, verbose=False)

    # Step 2: Detect
    detection = detect(
        query          = query,
        answer         = rag_result["answer"],
        chunks         = rag_result["chunks"],
        llm_confidence = rag_result["confidence"],
    )

    # Step 3: Reflect if needed
    if detection.final_verdict != "SAFE":
        print(f"  ⚠️  Verdict: {detection.final_verdict} — starting reflection loop...")
        reflection_result = reflect_and_correct(
            query          = query,
            initial_answer = rag_result["answer"],
            detection      = detection,
            chunks         = rag_result["chunks"],
        )
        final_answer = reflection_result["final_answer"]
        final_verdict = reflection_result["final_verdict"]
        rounds = reflection_result["rounds_taken"]
    else:
        final_answer  = rag_result["answer"]
        final_verdict = "SAFE"
        rounds        = 0

    return {
        "query":         query,
        "final_answer":  final_answer,
        "final_verdict": final_verdict,
        "rounds_taken":  rounds,
        "rag_result":    rag_result,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Phase 7 — Self-Reflection Loop (Google Gemini)")
    print(f"Model        : {GEMINI_MODEL}")
    print(f"Max rounds   : {MAX_ROUNDS}")
    print(f"Log dir      : {LOG_DIR}")
    print()
    print("This module works automatically with the RAG pipeline.")
    print("It is triggered when Phase 5 detection returns HALLUCINATION or NEEDS_REVIEW.\n")

    print("Usage in your code:")
    print("""
  # Option A — Integrated pipeline (recommended)
  from self_reflection import run_pipeline_with_reflection
  result = run_pipeline_with_reflection(collection, embed_model, query)
  print(result["final_answer"])

  # Option B — Manual
  from self_reflection import reflect_and_correct
  from hallucination_detection import detect

  detection = detect(query, answer, chunks, llm_confidence)
  if detection.final_verdict != "SAFE":
      result = reflect_and_correct(query, answer, detection, chunks)
    """)

    # Save a sample log to show structure
    sample = {
        "query":           "Is build-heap O(n log n)?",
        "initial_answer":  "Yes, building a heap takes O(n log n) time.",
        "final_answer":    "No. Building a heap from an unsorted array is O(n), not O(n log n). Amortized analysis shows most nodes require minimal heapify work.",
        "final_verdict":   "SAFE",
        "rounds_taken":    1,
        "resolved":        True,
        "model_used":      GEMINI_MODEL,
    }
    path = os.path.join(LOG_DIR, "sample_reflection_log.json")
    with open(path, "w") as f:
        json.dump(sample, f, indent=2)
    print(f"✅ Sample log saved: {path}")


if __name__ == "__main__":
    main()
