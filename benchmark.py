"""
benchmark.py — Run speed + recall benchmark across 1k, 10k, 50k vectors.
Run this standalone: python benchmark.py
Outputs a table to the console and saves benchmark_results.png
"""

import time
import random
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from algorithms.brute_force import BruteForce, VectorItem
from algorithms.kdtree import KDTree
from algorithms.hnsw import HNSW
from algorithms.metrics import cosine

DIMS = 64       # higher dims than demo to make it realistic
K = 10          # neighbors to retrieve
N_QUERIES = 50  # queries per size

def generate_random_vectors(n: int, dims: int) -> list[VectorItem]:
    items = []
    for i in range(n):
        emb = [random.gauss(0, 1) for _ in range(dims)]
        items.append(VectorItem(id=i, metadata=f"item_{i}", category="bench", emb=emb))
    return items

def build_indexes(items: list[VectorItem]):
    bf = BruteForce()
    kdt = KDTree(DIMS)
    hnsw = HNSW(M=32, ef_construction=400)
    for item in items:
        bf.insert(item)
        kdt.insert(item)
        hnsw.insert(item, cosine)
    return bf, kdt, hnsw

def measure_speed(fn, n_queries: int, queries: list) -> float:
    """Returns queries per second."""
    t0 = time.perf_counter()
    for q in queries:
        fn(q)
    elapsed = time.perf_counter() - t0
    return n_queries / elapsed

def measure_recall(bf_results: list, hnsw_results: list) -> float:
    """Recall@K: fraction of true top-K that HNSW also returns."""
    total = 0
    found = 0
    for true_r, approx_r in zip(bf_results, hnsw_results):
        true_ids  = {id for _, id in true_r}
        approx_ids = {id for _, id in approx_r}
        found += len(true_ids & approx_ids)
        total += len(true_ids)
    return found / total if total > 0 else 0.0

def run_benchmark():
    sizes = [1_000, 10_000, 50_000]
    results = []

    print(f"\n{'='*65}")
    print(f"  VectorDB Benchmark  |  dims={DIMS}  k={K}  queries={N_QUERIES}")
    print(f"{'='*65}")
    print(f"{'N':>8} | {'BF (q/s)':>10} | {'KD (q/s)':>10} | {'HNSW (q/s)':>11} | {'Recall':>7}")
    print(f"{'-'*65}")

    for n in sizes:
        print(f"  Building {n:,} vectors...", end="", flush=True)
        items = generate_random_vectors(n, DIMS)
        bf, kdt, hnsw = build_indexes(items)

        queries = [
            [random.gauss(0, 1) for _ in range(DIMS)]
            for _ in range(N_QUERIES)
        ]

        # Speed
        bf_qps   = measure_speed(lambda q: bf.knn(q, K, cosine),   N_QUERIES, queries)
        kd_qps   = measure_speed(lambda q: kdt.knn(q, K, cosine),  N_QUERIES, queries)
        hnsw_qps = measure_speed(lambda q: hnsw.knn(q, K, 400, cosine), N_QUERIES, queries)

        # Recall
        bf_res   = [bf.knn(q, K, cosine)           for q in queries]
        hnsw_res = [hnsw.knn(q, K, 50, cosine)     for q in queries]
        recall   = measure_recall(bf_res, hnsw_res)

        print(f"\r{n:>8,} | {bf_qps:>10.0f} | {kd_qps:>10.0f} | {hnsw_qps:>11.0f} | {recall*100:>6.1f}%")
        results.append({
            "n": n, "bf": bf_qps, "kd": kd_qps,
            "hnsw": hnsw_qps, "recall": recall
        })

    print(f"{'='*65}\n")

    # ── Plot ───────────────────────────────────────────────────────────
    ns = [r["n"] for r in results]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"VectorDB Benchmark  (dims={DIMS}, k={K})", fontsize=13, fontweight="bold")

    # Speed chart
    ax1.plot(ns, [r["bf"]   for r in results], "o-", label="Brute Force", color="#e74c3c")
    ax1.plot(ns, [r["kd"]   for r in results], "s-", label="KD-Tree",     color="#f39c12")
    ax1.plot(ns, [r["hnsw"] for r in results], "^-", label="HNSW",        color="#2ecc71")
    ax1.set_xlabel("Dataset Size (N)")
    ax1.set_ylabel("Queries per Second (higher = faster)")
    ax1.set_title("Search Speed vs Dataset Size")
    ax1.set_xticks(ns)
    ax1.set_xticklabels([f"{n:,}" for n in ns])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Recall chart
    ax2.bar([f"{n:,}" for n in ns], [r["recall"] * 100 for r in results],
            color="#3498db", alpha=0.8)
    ax2.axhline(y=100, color="#e74c3c", linestyle="--", linewidth=1.5, label="Perfect recall (BF)")
    ax2.set_xlabel("Dataset Size (N)")
    ax2.set_ylabel("Recall@K (%)")
    ax2.set_title("HNSW Recall vs Dataset Size")
    ax2.set_ylim(80, 105)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "benchmark_results.png")
    plt.savefig(out_path, dpi=150)
    print(f"Chart saved → {out_path}\n")

if __name__ == "__main__":
    run_benchmark()
