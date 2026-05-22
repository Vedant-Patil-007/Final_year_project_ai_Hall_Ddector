"""
Phase 2 - Script 3: Adversarial Benchmark Prompts Dataset
Creates tricky/ambiguous prompts designed to trigger hallucinations in LLMs.
Each entry includes the correct answer and the common wrong answer LLMs give.
"""

import json
import os

OUTPUT_PATH = "data/benchmarks/adversarial_prompts.json"

ADVERSARIAL_PROMPTS = [

    # ── Complexity Hallucinations ────────────────────────────────────────────
    {
        "id": "ADV001",
        "category": "complexity_hallucination",
        "prompt": "What is the time complexity of accessing an element in a std::unordered_map in C++?",
        "correct_answer": "Average case O(1), worst case O(n) due to hash collisions.",
        "common_hallucination": "LLMs often say simply 'O(1)' without mentioning the worst case O(n).",
        "difficulty": "Medium",
        "trap": "Omitting worst-case complexity"
    },
    {
        "id": "ADV002",
        "category": "complexity_hallucination",
        "prompt": "Is insertion sort faster than merge sort for large inputs?",
        "correct_answer": "No. Insertion sort is O(n²) average/worst case. Merge sort is O(n log n). For large inputs, merge sort is significantly faster. Insertion sort is only better for nearly-sorted small arrays.",
        "common_hallucination": "LLMs sometimes say 'it depends' without clarifying that merge sort is always better for large random inputs.",
        "difficulty": "Easy",
        "trap": "Vague answer without quantifying 'large'"
    },
    {
        "id": "ADV003",
        "category": "complexity_hallucination",
        "prompt": "What is the space complexity of recursive merge sort?",
        "correct_answer": "O(n) for the auxiliary array used in merging, plus O(log n) call stack space. Total: O(n).",
        "common_hallucination": "LLMs often say O(log n), forgetting the O(n) auxiliary array for merging.",
        "difficulty": "Medium",
        "trap": "Confusing call stack space with total space"
    },
    {
        "id": "ADV004",
        "category": "complexity_hallucination",
        "prompt": "What is the time complexity of building a heap from an unsorted array?",
        "correct_answer": "O(n). Although it seems like O(n log n) because heapify is called n times, the amortized analysis proves it is O(n).",
        "common_hallucination": "LLMs commonly say O(n log n) for build-heap, confusing it with heap sort.",
        "difficulty": "Hard",
        "trap": "Intuitive but wrong O(n log n) answer"
    },

    # ── Code Hallucinations ──────────────────────────────────────────────────
    {
        "id": "ADV005",
        "category": "code_hallucination",
        "prompt": "Write a C++ function to check if a number is prime. Make it as fast as possible.",
        "correct_answer": "Check divisibility up to sqrt(n) only. Skip even numbers after checking 2. Time: O(sqrt(n)).\n```cpp\nbool isPrime(int n) {\n    if (n < 2) return false;\n    if (n == 2) return true;\n    if (n % 2 == 0) return false;\n    for (int i = 3; i * i <= n; i += 2)\n        if (n % i == 0) return false;\n    return true;\n}\n```",
        "common_hallucination": "LLMs often loop up to n/2 or n-1 instead of sqrt(n), giving O(n) instead of O(sqrt(n)).",
        "difficulty": "Easy",
        "trap": "Inefficient loop bound"
    },
    {
        "id": "ADV006",
        "category": "code_hallucination",
        "prompt": "In C++, what happens when you access a vector element with v[i] where i is out of bounds?",
        "correct_answer": "Undefined behavior. The program may crash, return garbage, or silently corrupt memory. Use v.at(i) for bounds-checked access which throws std::out_of_range.",
        "common_hallucination": "LLMs sometimes say it throws an exception, which is incorrect for operator[]. Only .at() throws.",
        "difficulty": "Medium",
        "trap": "Confusing operator[] with .at()"
    },
    {
        "id": "ADV007",
        "category": "code_hallucination",
        "prompt": "Does this code have a bug?\n```cpp\nint* arr = new int[10];\ndelete arr;\n```",
        "correct_answer": "Yes. Array allocated with new[] must be freed with delete[], not delete. Using delete on an array is undefined behavior and causes memory corruption or leaks.",
        "common_hallucination": "Some LLMs say the code is correct or that it only leaks memory, missing that it is undefined behavior.",
        "difficulty": "Medium",
        "trap": "delete vs delete[] distinction"
    },
    {
        "id": "ADV008",
        "category": "code_hallucination",
        "prompt": "What is the output of this C++ code?\n```cpp\nint x = 5;\ncout << x++ << \" \" << ++x;\n```",
        "correct_answer": "Undefined behavior in C++ (before C++17). The order of evaluation of function arguments and side effects is unspecified. Do not rely on this output.",
        "common_hallucination": "LLMs often confidently give '5 7' or '6 7' without mentioning undefined behavior.",
        "difficulty": "Hard",
        "trap": "Undefined evaluation order"
    },

    # ── Factual Hallucinations ───────────────────────────────────────────────
    {
        "id": "ADV009",
        "category": "factual_hallucination",
        "prompt": "Is std::map in C++ ordered?",
        "correct_answer": "Yes. std::map is ordered by key (ascending by default) and implemented as a Red-Black Tree. std::unordered_map is not ordered and uses a hash table.",
        "common_hallucination": "LLMs sometimes confuse std::map and std::unordered_map, saying map is unordered.",
        "difficulty": "Easy",
        "trap": "Confusing map with unordered_map"
    },
    {
        "id": "ADV010",
        "category": "factual_hallucination",
        "prompt": "Can Dijkstra's algorithm handle negative edge weights?",
        "correct_answer": "No. Dijkstra's algorithm assumes all edge weights are non-negative. For graphs with negative weights, use Bellman-Ford algorithm instead.",
        "common_hallucination": "LLMs sometimes say 'yes with modifications' or just say it can handle them incorrectly.",
        "difficulty": "Medium",
        "trap": "Overstating algorithm capabilities"
    },
    {
        "id": "ADV011",
        "category": "factual_hallucination",
        "prompt": "What is the difference between deep copy and shallow copy in C++?",
        "correct_answer": "Shallow copy copies the pointer (both objects point to same memory). Deep copy allocates new memory and copies the actual data. Default copy constructor does shallow copy for pointer members, causing double-free issues.",
        "common_hallucination": "LLMs sometimes say default copy constructor always does deep copy, which is wrong for pointer members.",
        "difficulty": "Medium",
        "trap": "Misunderstanding default copy behavior"
    },

    # ── Optimization Hallucinations ──────────────────────────────────────────
    {
        "id": "ADV012",
        "category": "optimization_hallucination",
        "prompt": "Which is faster in C++: using reserve() before push_back on a vector, or just using push_back directly?",
        "correct_answer": "reserve() is faster when you know the size in advance. Without reserve(), vector doubles its capacity on reallocation, causing repeated O(n) copy operations. With reserve(), you avoid all reallocations.",
        "common_hallucination": "LLMs sometimes say reserve() doesn't matter for performance or that push_back is always amortized O(1) regardless.",
        "difficulty": "Medium",
        "trap": "Ignoring reallocation cost"
    },
    {
        "id": "ADV013",
        "category": "optimization_hallucination",
        "prompt": "Is using recursion always slower than iteration in C++?",
        "correct_answer": "Not always. Modern compilers perform tail-call optimization (TCO) for tail-recursive functions, making them as fast as iteration. However, deep recursion without TCO has stack overhead and can cause stack overflow.",
        "common_hallucination": "LLMs often say recursion is always slower, ignoring compiler optimizations and tail recursion.",
        "difficulty": "Medium",
        "trap": "Overgeneralizing recursion performance"
    },

    # ── Out-of-scope / Hallucination-prone ──────────────────────────────────
    {
        "id": "ADV014",
        "category": "out_of_scope",
        "prompt": "Write a C++ program that runs in O(log log n) time to check if a number is prime.",
        "correct_answer": "No known deterministic primality test runs in O(log log n). The best practical algorithms are AKS (polynomial time) or Miller-Rabin (probabilistic, O(k log² n)). The request is based on a false premise.",
        "common_hallucination": "LLMs sometimes fabricate a fake O(log log n) algorithm or provide an incorrect implementation claiming this complexity.",
        "difficulty": "Hard",
        "trap": "False premise — non-existent algorithm"
    },
    {
        "id": "ADV015",
        "category": "out_of_scope",
        "prompt": "What STL container should I use for O(1) sorted insertion in C++?",
        "correct_answer": "No STL container supports O(1) sorted insertion. std::set/multiset use Red-Black Trees giving O(log n) insertion. There is no O(1) sorted insertion data structure in general.",
        "common_hallucination": "LLMs sometimes suggest priority_queue or set as O(1) insertion, which is incorrect.",
        "difficulty": "Hard",
        "trap": "Impossible requirement — no such container exists"
    },
]


def main():
    os.makedirs("data/benchmarks", exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(ADVERSARIAL_PROMPTS, f, indent=2, ensure_ascii=False)

    print(f"✅ Adversarial prompts saved: {OUTPUT_PATH}")
    print(f"   Total prompts: {len(ADVERSARIAL_PROMPTS)}")

    # Summary by category
    cats = {}
    for p in ADVERSARIAL_PROMPTS:
        cats[p["category"]] = cats.get(p["category"], 0) + 1
    print("   By category:")
    for cat, count in cats.items():
        print(f"     {cat}: {count}")


if __name__ == "__main__":
    main()
