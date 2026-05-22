"""
Phase 8 - Script 11: Evaluation Dashboard & Metrics
Reads all log files from previous phases and produces:
  - Hallucination rate per category
  - Retrieval quality metrics
  - Pass@K scores
  - Confidence calibration
  - Full CSV + JSON report
"""

import os
import json
import csv
from datetime import datetime
from collections import defaultdict

# ─── Log file paths ───────────────────────────────────────────────────────────
DETECTION_LOG  = "detection_engine/logs/detection_test_results.json"
BENCHMARK_LOG  = "validation/logs/benchmark_results.json"
RAG_LOG        = "rag_pipeline/logs/rag_query_log.json"
REFLECTION_LOG = "rag_pipeline/reflection_logs/sample_reflection_log.json"
REPORT_DIR     = "validation/reports"
os.makedirs(REPORT_DIR, exist_ok=True)


# ─── Metric Calculators ───────────────────────────────────────────────────────

def load_json_safe(path: str) -> list | dict | None:
    if not os.path.exists(path):
        print(f"  [SKIP] Not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def compute_detection_metrics(data: list) -> dict:
    if not data:
        return {}

    total        = len(data)
    hallucinated = sum(1 for d in data if d["final_verdict"] == "HALLUCINATION")
    needs_review = sum(1 for d in data if d["final_verdict"] == "NEEDS_REVIEW")
    safe         = sum(1 for d in data if d["final_verdict"] == "SAFE")

    avg_confidence = sum(d["confidence_score"] for d in data) / total
    avg_grounding  = sum(d["grounding_score"]  for d in data) / total

    # Confidence calibration: does HIGH confidence → SAFE verdict?
    calibration = {}
    for label in ["HIGH", "MEDIUM", "LOW", "HALLUCINATION"]:
        subset = [d for d in data if d["confidence_label"] == label]
        if subset:
            safe_rate = sum(1 for d in subset if d["final_verdict"] == "SAFE") / len(subset)
            calibration[label] = round(safe_rate, 3)

    return {
        "total_queries":       total,
        "safe_count":          safe,
        "needs_review_count":  needs_review,
        "hallucination_count": hallucinated,
        "hallucination_rate":  round(hallucinated / total, 3),
        "safe_rate":           round(safe / total, 3),
        "avg_confidence_score":round(avg_confidence, 3),
        "avg_grounding_score": round(avg_grounding, 3),
        "confidence_calibration": calibration,
    }


def compute_benchmark_metrics(data: list) -> dict:
    if not data:
        return {}

    total         = len(data)
    passed        = sum(1 for d in data if d["passed"])
    cx_correct    = sum(1 for d in data if d["complexity_correct"])
    compiled      = sum(1 for d in data if d["compiled"])

    return {
        "total_problems":      total,
        "compiled_count":      compiled,
        "passed_count":        passed,
        "pass_at_1":           round(passed / total, 3),
        "complexity_accuracy": round(cx_correct / total, 3),
        "compile_rate":        round(compiled / total, 3),
    }


def compute_rag_metrics(data: list) -> dict:
    if not data:
        return {}

    total = len(data)
    conf_counts = defaultdict(int)
    for d in data:
        conf_counts[d.get("confidence", "UNKNOWN")] += 1

    return {
        "total_queries":     total,
        "confidence_distribution": dict(conf_counts),
    }


# ─── Report Printer ───────────────────────────────────────────────────────────

def print_section(title: str):
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print(f"{'═'*65}")


def print_bar(label: str, value: float, width: int = 20):
    filled = int(value * width)
    bar    = "█" * filled + "░" * (width - filled)
    print(f"  {label:<35} {bar}  {value:.1%}")


def print_report(detection: dict, benchmark: dict, rag: dict):
    print("\n")
    print("╔" + "═"*63 + "╗")
    print("║       HALLUCINATION DETECTION PROJECT — EVALUATION REPORT    ║")
    print(f"║       Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}                              ║")
    print("╚" + "═"*63 + "╝")

    # Detection metrics
    if detection:
        print_section("1. HALLUCINATION DETECTION METRICS")
        print(f"  Total queries evaluated    : {detection['total_queries']}")
        print()
        print_bar("Safe rate",          detection['safe_rate'])
        print_bar("Hallucination rate", detection['hallucination_rate'])
        print_bar("Avg confidence",     detection['avg_confidence_score'])
        print_bar("Avg grounding",      detection['avg_grounding_score'])

        print(f"\n  Confidence Calibration (% safe per confidence level):")
        for label, rate in detection.get("confidence_calibration", {}).items():
            print_bar(f"    {label}", rate)

    # Benchmark metrics
    if benchmark:
        print_section("2. CODE VALIDATION (Pass@K)")
        print(f"  Total problems benchmarked : {benchmark['total_problems']}")
        print()
        print_bar("Pass@1 (code correctness)", benchmark['pass_at_1'])
        print_bar("Complexity accuracy",       benchmark['complexity_accuracy'])
        print_bar("Compile rate",              benchmark['compile_rate'])

    # RAG metrics
    if rag:
        print_section("3. RAG PIPELINE METRICS")
        print(f"  Total RAG queries logged   : {rag['total_queries']}")
        print(f"  Confidence distribution    : {rag['confidence_distribution']}")

    # Grade
    print_section("4. OVERALL PROJECT GRADE")
    scores = []
    if detection:
        scores.append(detection['safe_rate'])
    if benchmark:
        scores.append(benchmark['pass_at_1'])
        scores.append(benchmark['complexity_accuracy'])

    if scores:
        overall = sum(scores) / len(scores)
        if overall >= 0.85:
            grade = "A  ✅ Excellent"
        elif overall >= 0.70:
            grade = "B  ✅ Good"
        elif overall >= 0.55:
            grade = "C  ⚠️  Acceptable"
        else:
            grade = "D  ❌ Needs Improvement"

        print_bar("Overall score", overall)
        print(f"\n  Grade: {grade}")
    else:
        print("  Run all phases first to get a grade.")


# ─── CSV Export ───────────────────────────────────────────────────────────────

def export_csv(detection_data: list, benchmark_data: list):
    # Detection CSV
    if detection_data:
        path = os.path.join(REPORT_DIR, "detection_results.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "query", "final_verdict", "confidence_label",
                "confidence_score", "grounding_score",
                "is_grounded", "red_flags", "complexity_issues", "explanation"
            ])
            writer.writeheader()
            for d in detection_data:
                writer.writerow({
                    "query":             d["query"],
                    "final_verdict":     d["final_verdict"],
                    "confidence_label":  d["confidence_label"],
                    "confidence_score":  d["confidence_score"],
                    "grounding_score":   d["grounding_score"],
                    "is_grounded":       d["is_grounded"],
                    "red_flags":         "; ".join(d["red_flags"]),
                    "complexity_issues": "; ".join(d["complexity_issues"]),
                    "explanation":       d["explanation"],
                })
        print(f"\n✅ Detection CSV : {path}")

    # Benchmark CSV
    if benchmark_data:
        path = os.path.join(REPORT_DIR, "benchmark_results.csv")
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "id", "title", "compiled", "passed",
                "complexity_correct", "claimed_complexity",
                "correct_complexity", "pass_at_1"
            ])
            writer.writeheader()
            for d in benchmark_data:
                writer.writerow({k: d[k] for k in writer.fieldnames})
        print(f"✅ Benchmark CSV : {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading evaluation data from all phases...")

    detection_data  = load_json_safe(DETECTION_LOG)  or []
    benchmark_data  = load_json_safe(BENCHMARK_LOG)  or []
    rag_data        = load_json_safe(RAG_LOG)         or []

    detection_metrics  = compute_detection_metrics(detection_data)
    benchmark_metrics  = compute_benchmark_metrics(benchmark_data)
    rag_metrics        = compute_rag_metrics(rag_data)

    # Print report
    print_report(detection_metrics, benchmark_metrics, rag_metrics)

    # Save JSON summary
    summary = {
        "generated_at":     datetime.now().isoformat(),
        "detection":        detection_metrics,
        "benchmark":        benchmark_metrics,
        "rag":              rag_metrics,
    }
    json_path = os.path.join(REPORT_DIR, "evaluation_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✅ JSON summary  : {json_path}")

    # Export CSVs
    export_csv(detection_data, benchmark_data)


if __name__ == "__main__":
    main()
