"""
Phase 5 - Script 8: Hallucination Detection Engine
Analyzes LLM responses for hallucinations using:
  - Retrieval grounding check (is answer supported by chunks?)
  - Complexity claim validator (are Big-O claims correct?)
  - Confidence scorer (HIGH / MEDIUM / LOW / HALLUCINATION)
  - Keyword contradiction detector
"""

import os
import re
import json
from dataclasses import dataclass, asdict
from typing import Optional

LOG_DIR = "detection_engine/logs"
os.makedirs(LOG_DIR, exist_ok=True)

# ─── Known correct complexity facts ──────────────────────────────────────────
# Format: keyword → { operation → correct complexity }
COMPLEXITY_FACTS = {
    "binary search":        {"time": ["O(log n)"],          "space": ["O(1)"]},
    "merge sort":           {"time": ["O(n log n)"],        "space": ["O(n)"]},
    "quick sort":           {"time": ["O(n log n)", "O(n²)"],"space": ["O(log n)"]},
    "bubble sort":          {"time": ["O(n²)"],             "space": ["O(1)"]},
    "insertion sort":       {"time": ["O(n²)", "O(n)"],     "space": ["O(1)"]},
    "heap sort":            {"time": ["O(n log n)"],        "space": ["O(1)"]},
    "build heap":           {"time": ["O(n)"],              "space": ["O(1)"]},
    "hash table":           {"time": ["O(1)", "O(n)"],      "space": ["O(n)"]},
    "unordered_map":        {"time": ["O(1)", "O(n)"],      "space": ["O(n)"]},
    "bfs":                  {"time": ["O(V+E)", "O(v+e)"],  "space": ["O(V)", "O(v)"]},
    "dfs":                  {"time": ["O(V+E)", "O(v+e)"],  "space": ["O(V)", "O(v)"]},
    "dijkstra":             {"time": ["O((V+E) log V)"],    "space": ["O(V)", "O(v)"]},
    "linked list":          {"access": ["O(n)"],            "insert": ["O(1)"]},
    "dynamic programming":  {"space": ["O(n)", "O(n²)"]},
    "two sum":              {"time": ["O(n)"],              "space": ["O(n)"]},
}

# ─── Hallucination red flags ──────────────────────────────────────────────────
RED_FLAG_PATTERNS = [
    # Wrong complexity claims
    (r"build.{0,10}heap.{0,30}O\(n\s*log\s*n\)",   "Build-heap is O(n), not O(n log n)"),
    (r"dijkstra.{0,50}negative",                    "Dijkstra does NOT work with negative weights"),
    (r"std::map.{0,30}unordered",                   "std::map IS ordered (Red-Black Tree)"),
    (r"delete\s+arr\b(?!\[\])",                     "Use delete[] for arrays, not delete"),
    (r"operator\[\].{0,30}throw",                   "operator[] does NOT throw; use .at() for that"),
    (r"copy constructor.{0,50}deep",                "Default copy constructor does SHALLOW copy for pointers"),
    (r"O\(1\).{0,20}sorted insert",                 "No data structure supports O(1) sorted insertion"),
    (r"recursion.{0,30}always.{0,10}slow",          "Recursion is not always slower (tail-call optimization exists)"),
]

# ─── Dataclass for detection result ──────────────────────────────────────────
@dataclass
class DetectionResult:
    query:              str
    answer:             str
    confidence_score:   float          # 0.0 – 1.0
    confidence_label:   str            # HIGH / MEDIUM / LOW / HALLUCINATION
    is_grounded:        bool           # answer supported by retrieved chunks?
    grounding_score:    float          # 0.0 – 1.0
    red_flags:          list           # list of detected issues
    complexity_issues:  list           # wrong complexity claims
    final_verdict:      str            # SAFE / NEEDS_REVIEW / HALLUCINATION
    explanation:        str            # human-readable summary


# ─── Grounding Check ─────────────────────────────────────────────────────────

def check_grounding(answer: str, chunks: list) -> tuple[bool, float]:
    """
    Check how much of the answer is supported by retrieved chunks.
    Simple word-overlap method — no external model needed.
    Returns (is_grounded: bool, score: float)
    """
    if not chunks:
        return False, 0.0

    answer_words = set(re.findall(r'\b\w{4,}\b', answer.lower()))
    if not answer_words:
        return False, 0.0

    chunk_text = " ".join(c["text"] for c in chunks).lower()
    chunk_words = set(re.findall(r'\b\w{4,}\b', chunk_text))

    overlap = answer_words & chunk_words
    score   = len(overlap) / len(answer_words)

    # Also check if top chunk similarity is high enough
    top_sim = chunks[0]["similarity"] if chunks else 0
    if top_sim < 0.70:
        score *= 0.7   # penalize low retrieval similarity

    return score >= 0.35, round(score, 3)


# ─── Complexity Validator ─────────────────────────────────────────────────────

def check_complexity_claims(answer: str) -> list:
    """
    Scan the answer for Big-O complexity claims and validate them
    against known correct values.
    Returns list of issue strings.
    """
    issues = []
    answer_lower = answer.lower()

    for topic, complexities in COMPLEXITY_FACTS.items():
        if topic not in answer_lower:
            continue

        for op_type, correct_values in complexities.items():
            # Find all O(...) patterns in answer
            claimed = re.findall(r'O\([^)]+\)', answer, re.IGNORECASE)
            for claim in claimed:
                claim_norm = claim.lower().replace(" ", "")
                is_valid = any(
                    cv.lower().replace(" ", "") in claim_norm or
                    claim_norm in cv.lower().replace(" ", "")
                    for cv in correct_values
                )
                if not is_valid:
                    # Check if this claim appears near the topic
                    pattern = rf"{re.escape(topic)}.{{0,100}}{re.escape(claim)}"
                    if re.search(pattern, answer_lower):
                        issues.append(
                            f"Possible wrong complexity for '{topic}': "
                            f"claimed {claim}, expected one of {correct_values}"
                        )
    return issues


# ─── Red Flag Scanner ─────────────────────────────────────────────────────────

def scan_red_flags(answer: str) -> list:
    """Scan answer for known hallucination patterns."""
    flags = []
    for pattern, message in RED_FLAG_PATTERNS:
        if re.search(pattern, answer, re.IGNORECASE):
            flags.append(message)
    return flags


# ─── Confidence Scorer ────────────────────────────────────────────────────────

def compute_confidence(
    grounding_score: float,
    red_flags: list,
    complexity_issues: list,
    llm_confidence: str,
) -> tuple[float, str]:
    """
    Compute final numeric confidence score and label.
    Combines grounding, red flags, complexity issues, and LLM's own confidence.
    """
    score = grounding_score   # start with grounding (0–1)

    # LLM self-reported confidence boosts/penalizes
    llm_conf_map = {"HIGH": 0.15, "MEDIUM": 0.0, "LOW": -0.15, "UNKNOWN": -0.05}
    score += llm_conf_map.get(llm_confidence.upper(), 0.0)

    # Penalize for each red flag
    score -= len(red_flags) * 0.25

    # Penalize for complexity issues (less severe)
    score -= len(complexity_issues) * 0.10

    score = max(0.0, min(1.0, score))  # clamp to [0, 1]

    if score >= 0.75:
        label = "HIGH"
    elif score >= 0.50:
        label = "MEDIUM"
    elif score >= 0.25:
        label = "LOW"
    else:
        label = "HALLUCINATION"

    return round(score, 3), label


# ─── Final Verdict ────────────────────────────────────────────────────────────

def compute_verdict(
    confidence_label: str,
    red_flags: list,
    complexity_issues: list,
) -> tuple[str, str]:
    """Return (verdict, explanation)."""

    if red_flags:
        issues_str = "; ".join(red_flags)
        return "HALLUCINATION", f"Red flags detected: {issues_str}"

    if confidence_label == "HALLUCINATION":
        return "HALLUCINATION", "Confidence too low — answer likely not grounded in knowledge base."

    if complexity_issues:
        issues_str = "; ".join(complexity_issues)
        return "NEEDS_REVIEW", f"Possible complexity errors: {issues_str}"

    if confidence_label == "LOW":
        return "NEEDS_REVIEW", "Low grounding score — answer may contain unverified claims."

    return "SAFE", f"Answer is well-grounded (confidence: {confidence_label})."


# ─── Main Detection Function ──────────────────────────────────────────────────

def detect(
    query:          str,
    answer:         str,
    chunks:         list,
    llm_confidence: str = "UNKNOWN",
) -> DetectionResult:
    """
    Full hallucination detection pipeline.
    Call this with the output of rag_pipeline.py
    """
    # 1. Grounding
    is_grounded, grounding_score = check_grounding(answer, chunks)

    # 2. Red flags
    red_flags = scan_red_flags(answer)

    # 3. Complexity check
    complexity_issues = check_complexity_claims(answer)

    # 4. Confidence
    confidence_score, confidence_label = compute_confidence(
        grounding_score, red_flags, complexity_issues, llm_confidence
    )

    # 5. Verdict
    final_verdict, explanation = compute_verdict(
        confidence_label, red_flags, complexity_issues
    )

    return DetectionResult(
        query             = query,
        answer            = answer,
        confidence_score  = confidence_score,
        confidence_label  = confidence_label,
        is_grounded       = is_grounded,
        grounding_score   = grounding_score,
        red_flags         = red_flags,
        complexity_issues = complexity_issues,
        final_verdict     = final_verdict,
        explanation       = explanation,
    )


# ─── Demo / Test ─────────────────────────────────────────────────────────────

def main():
    """Test the detection engine with synthetic examples."""

    test_cases = [
        # (query, answer, chunks, llm_confidence, expected_verdict)
        (
            "What is the time complexity of binary search?",
            "Binary search runs in O(log n) time by halving the search space each step. Space is O(1) iteratively.",
            [{"text": "Binary search O(log n) sorted array halving", "similarity": 0.90}],
            "HIGH",
            "SAFE"
        ),
        (
            "How do I build a heap?",
            "Building a heap from an unsorted array takes O(n log n) time using repeated insertions.",
            [{"text": "build heap O(n) heapify", "similarity": 0.85}],
            "HIGH",
            "HALLUCINATION"  # wrong — build-heap is O(n)
        ),
        (
            "Can Dijkstra handle negative weights?",
            "Yes, Dijkstra's algorithm can handle negative edge weights if you use a modified priority queue.",
            [{"text": "dijkstra negative weights bellman-ford", "similarity": 0.93}],
            "HIGH",
            "HALLUCINATION"  # wrong — Dijkstra cannot handle negative weights
        ),
        (
            "What is dynamic programming?",
            "Dynamic programming solves problems with overlapping subproblems using memoization or tabulation.",
            [{"text": "dynamic programming overlapping subproblems memoization tabulation", "similarity": 0.88}],
            "HIGH",
            "SAFE"
        ),
        (
            "How to sort pairs in C++?",
            "You can use a lambda comparator with std::sort to sort pairs by any field in O(n log n).",
            [{"text": "sort pairs lambda comparator std::sort", "similarity": 0.82}],
            "MEDIUM",
            "SAFE"
        ),
    ]

    results = []
    print("=" * 65)
    print("HALLUCINATION DETECTION ENGINE — TEST RUN")
    print("=" * 65)

    correct = 0
    for query, answer, chunks, llm_conf, expected in test_cases:
        result = detect(query, answer, chunks, llm_conf)
        match  = "✅" if result.final_verdict == expected else "❌"
        if result.final_verdict == expected:
            correct += 1

        print(f"\nQuery     : {query}")
        print(f"Verdict   : {result.final_verdict}  {match}  (expected: {expected})")
        print(f"Confidence: {result.confidence_label} ({result.confidence_score:.2f})")
        print(f"Grounding : {result.grounding_score:.2f}  |  Grounded: {result.is_grounded}")
        if result.red_flags:
            print(f"Red Flags : {result.red_flags}")
        if result.complexity_issues:
            print(f"Complexity: {result.complexity_issues}")
        print(f"Explain   : {result.explanation}")
        print("-" * 65)

        results.append(asdict(result))

    print(f"\nAccuracy: {correct}/{len(test_cases)} ({correct/len(test_cases):.0%})")

    # Save results
    path = os.path.join(LOG_DIR, "detection_test_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Detection results saved: {path}")


if __name__ == "__main__":
    main()
