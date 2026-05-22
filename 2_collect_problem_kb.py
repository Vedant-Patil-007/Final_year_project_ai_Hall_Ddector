"""
Phase 2 - Script 1: Theory Knowledge Base Collection
Scrapes C++ and DSA theory content from cppreference.com and saves as JSON
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import os

OUTPUT_PATH = "data/problem_solution/problem_solution_dataset.json"

# ─── C++ Topics to scrape from cppreference ───────────────────────────────────
CPP_TOPICS = [
    {"topic": "Pointers",          "url": "https://en.cppreference.com/w/cpp/language/pointer"},
    {"topic": "References",        "url": "https://en.cppreference.com/w/cpp/language/reference"},
    {"topic": "Classes",           "url": "https://en.cppreference.com/w/cpp/language/class"},
    {"topic": "Templates",         "url": "https://en.cppreference.com/w/cpp/language/templates"},
    {"topic": "STL Vector",        "url": "https://en.cppreference.com/w/cpp/container/vector"},
    {"topic": "STL Map",           "url": "https://en.cppreference.com/w/cpp/container/map"},
    {"topic": "STL Unordered Map", "url": "https://en.cppreference.com/w/cpp/container/unordered_map"},
    {"topic": "STL Set",           "url": "https://en.cppreference.com/w/cpp/container/set"},
    {"topic": "STL Stack",         "url": "https://en.cppreference.com/w/cpp/container/stack"},
    {"topic": "STL Queue",         "url": "https://en.cppreference.com/w/cpp/container/queue"},
    {"topic": "Smart Pointers",    "url": "https://en.cppreference.com/w/cpp/memory"},
    {"topic": "Lambda Functions",  "url": "https://en.cppreference.com/w/cpp/language/lambda"},
    {"topic": "Move Semantics",    "url": "https://en.cppreference.com/w/cpp/language/move_constructor"},
    {"topic": "Sorting",           "url": "https://en.cppreference.com/w/cpp/algorithm/sort"},
    {"topic": "Binary Search",     "url": "https://en.cppreference.com/w/cpp/algorithm/binary_search"},
]

# ─── DSA Topics (manually curated definitions) ────────────────────────────────
DSA_TOPICS = [
    {
        "topic": "Array",
        "domain": "DSA",
        "theory": "An array is a collection of elements stored at contiguous memory locations. Access is O(1), insertion/deletion at end is O(1) amortized, but O(n) at arbitrary positions.",
        "complexity": {"access": "O(1)", "search": "O(n)", "insert": "O(n)", "delete": "O(n)"},
        "use_cases": ["Random access", "Cache-friendly iteration", "Matrix representation"]
    },
    {
        "topic": "Linked List",
        "domain": "DSA",
        "theory": "A linked list is a linear data structure where elements are stored in nodes, each pointing to the next. Insertion/deletion at head is O(1), but search is O(n).",
        "complexity": {"access": "O(n)", "search": "O(n)", "insert": "O(1)", "delete": "O(1)"},
        "use_cases": ["Dynamic size", "Frequent insertions/deletions", "Implementing stacks/queues"]
    },
    {
        "topic": "Stack",
        "domain": "DSA",
        "theory": "A stack is a LIFO (Last In First Out) data structure. Push and pop operations are O(1). Used in function call management, expression evaluation, and backtracking.",
        "complexity": {"push": "O(1)", "pop": "O(1)", "peek": "O(1)", "search": "O(n)"},
        "use_cases": ["Function call stack", "Undo operations", "Expression parsing", "DFS"]
    },
    {
        "topic": "Queue",
        "domain": "DSA",
        "theory": "A queue is a FIFO (First In First Out) data structure. Enqueue and dequeue are O(1). Used in BFS, scheduling, and buffering.",
        "complexity": {"enqueue": "O(1)", "dequeue": "O(1)", "peek": "O(1)", "search": "O(n)"},
        "use_cases": ["BFS traversal", "Task scheduling", "Print spooling", "Level-order traversal"]
    },
    {
        "topic": "Binary Search Tree",
        "domain": "DSA",
        "theory": "A BST is a binary tree where left child < parent < right child. Average case operations are O(log n), but worst case (skewed) is O(n).",
        "complexity": {"search": "O(log n) avg", "insert": "O(log n) avg", "delete": "O(log n) avg"},
        "use_cases": ["Ordered data storage", "Range queries", "In-order traversal gives sorted output"]
    },
    {
        "topic": "Hash Table",
        "domain": "DSA",
        "theory": "A hash table maps keys to values using a hash function. Average case O(1) for search, insert, delete. Worst case O(n) with hash collisions.",
        "complexity": {"search": "O(1) avg", "insert": "O(1) avg", "delete": "O(1) avg"},
        "use_cases": ["Fast lookups", "Frequency counting", "Caching", "Deduplication"]
    },
    {
        "topic": "Binary Search",
        "domain": "DSA",
        "theory": "Binary search finds a target in a sorted array by repeatedly halving the search space. Time complexity O(log n), space O(1) iteratively.",
        "complexity": {"time": "O(log n)", "space": "O(1)"},
        "use_cases": ["Sorted array search", "Finding boundaries", "Optimization problems"]
    },
    {
        "topic": "Merge Sort",
        "domain": "DSA",
        "theory": "Merge sort divides the array in half, recursively sorts both halves, and merges them. Guaranteed O(n log n) in all cases. Space complexity O(n).",
        "complexity": {"best": "O(n log n)", "average": "O(n log n)", "worst": "O(n log n)", "space": "O(n)"},
        "use_cases": ["Stable sort", "Linked list sorting", "External sorting"]
    },
    {
        "topic": "Quick Sort",
        "domain": "DSA",
        "theory": "Quick sort picks a pivot and partitions the array around it. Average O(n log n), worst case O(n²) with bad pivot. In-place with O(log n) stack space.",
        "complexity": {"best": "O(n log n)", "average": "O(n log n)", "worst": "O(n²)", "space": "O(log n)"},
        "use_cases": ["General purpose sorting", "Cache-friendly", "In-place sorting"]
    },
    {
        "topic": "Dynamic Programming",
        "domain": "DSA",
        "theory": "DP solves problems by breaking them into overlapping subproblems and storing results (memoization/tabulation). Key property: optimal substructure + overlapping subproblems.",
        "complexity": {"general": "Depends on states and transitions"},
        "use_cases": ["Fibonacci", "Knapsack", "Longest Common Subsequence", "Shortest path"]
    },
    {
        "topic": "Graph BFS",
        "domain": "DSA",
        "theory": "Breadth-First Search explores nodes level by level using a queue. Time O(V+E), Space O(V). Finds shortest path in unweighted graphs.",
        "complexity": {"time": "O(V+E)", "space": "O(V)"},
        "use_cases": ["Shortest path (unweighted)", "Level-order traversal", "Connected components"]
    },
    {
        "topic": "Graph DFS",
        "domain": "DSA",
        "theory": "Depth-First Search explores as deep as possible before backtracking using a stack (or recursion). Time O(V+E), Space O(V).",
        "complexity": {"time": "O(V+E)", "space": "O(V)"},
        "use_cases": ["Cycle detection", "Topological sort", "Path finding", "Connected components"]
    },
]


def scrape_cppreference(topic: dict) -> dict:
    """Scrape a single cppreference page and extract main text."""
    headers = {"User-Agent": "Mozilla/5.0 (research bot)"}
    try:
        resp = requests.get(topic["url"], headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove navigation, TOC, footer noise
        for tag in soup.select("div#toc, div.t-navbar, div#footer, table.wikitable"):
            tag.decompose()

        content_div = soup.find("div", id="mw-content-text")
        text = content_div.get_text(separator=" ", strip=True) if content_div else ""

        # Trim to first 1500 chars (enough for a knowledge chunk)
        text = " ".join(text.split())[:1500]

        return {
            "topic": topic["topic"],
            "domain": "C++",
            "source": topic["url"],
            "content": text,
            "chunk_type": "theory"
        }
    except Exception as e:
        print(f"  [SKIP] {topic['topic']}: {e}")
        return None


def main():
    os.makedirs("data/knowledge_base", exist_ok=True)
    dataset = []

    # ── Scrape C++ topics ──
    print("Scraping C++ topics from cppreference.com...")
    for topic in CPP_TOPICS:
        print(f"  Fetching: {topic['topic']}")
        entry = scrape_cppreference(topic)
        if entry:
            dataset.append(entry)
        time.sleep(1)  # polite delay

    # ── Add DSA curated entries ──
    print("\nAdding curated DSA theory entries...")
    for item in DSA_TOPICS:
        entry = {
            "topic": item["topic"],
            "domain": item["domain"],
            "source": "curated",
            "content": item["theory"],
            "complexity": item["complexity"],
            "use_cases": item["use_cases"],
            "chunk_type": "theory"
        }
        dataset.append(entry)
        print(f"  Added: {item['topic']}")

    # ── Save ──
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Theory KB saved: {OUTPUT_PATH}")
    print(f"   Total entries: {len(dataset)} ({len(CPP_TOPICS)} C++ scraped + {len(DSA_TOPICS)} DSA curated)")


if __name__ == "__main__":
    main()
