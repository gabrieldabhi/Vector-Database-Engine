import time
import pickle
import threading
from typing import List, Tuple, Optional
from dataclasses import dataclass

from algorithms.brute_force import BruteForce, VectorItem
from algorithms.kdtree import KDTree
from algorithms.hnsw import HNSW
from algorithms.metrics import get_dist_fn, cosine

DIMS = 16  # demo vector dimensions

# ── VectorDB (demo 16D index) ──────────────────────────────────────────────

@dataclass
class SearchHit:
    id: int
    metadata: str
    category: str
    emb: List[float]
    dist: float

@dataclass
class SearchOut:
    hits: List[SearchHit]
    latency_us: int
    algo: str
    metric: str

@dataclass
class BenchOut:
    bf_us: int
    kd_us: int
    hnsw_us: int
    item_count: int

class VectorDB:
    def __init__(self, dims: int = DIMS, save_path: str = "vectordb.pkl"):
        self.dims = dims
        self.save_path = save_path
        self.store: dict[int, VectorItem] = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(M=16, ef_construction=200)
        self._lock = threading.Lock()
        self._next_id = 1

    def insert(self, metadata: str, category: str, emb: List[float]) -> int:
        with self._lock:
            item = VectorItem(id=self._next_id, metadata=metadata,
                              category=category, emb=emb)
            self._next_id += 1
            self.store[item.id] = item
            dist_fn = get_dist_fn("cosine")
            self.bf.insert(item)
            self.kdt.insert(item)
            self.hnsw.insert(item, dist_fn)
            return item.id

    def remove(self, id: int) -> bool:
        with self._lock:
            if id not in self.store:
                return False
            del self.store[id]
            self.bf.remove(id)
            self.hnsw.remove(id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, query: List[float], k: int,
               metric: str, algo: str) -> SearchOut:
        with self._lock:
            dist_fn = get_dist_fn(metric)
            t0 = time.perf_counter()

            if algo == "bruteforce":
                raw = self.bf.knn(query, k, dist_fn)
            elif algo == "kdtree":
                raw = self.kdt.knn(query, k, dist_fn)
            else:
                raw = self.hnsw.knn(query, k, ef=200, dist_fn=dist_fn)

            latency_us = int((time.perf_counter() - t0) * 1_000_000)
            hits = [
                SearchHit(id=id, metadata=self.store[id].metadata,
                          category=self.store[id].category,
                          emb=self.store[id].emb, dist=d)
                for d, id in raw if id in self.store
            ]
            return SearchOut(hits=hits, latency_us=latency_us,
                             algo=algo, metric=metric)

    def benchmark(self, query: List[float], k: int, metric: str) -> BenchOut:
        with self._lock:
            dist_fn = get_dist_fn(metric)
            def measure(fn):
                t = time.perf_counter()
                fn()
                return int((time.perf_counter() - t) * 1_000_000)

            return BenchOut(
                bf_us=measure(lambda: self.bf.knn(query, k, dist_fn)),
                kd_us=measure(lambda: self.kdt.knn(query, k, dist_fn)),
                hnsw_us=measure(lambda: self.hnsw.knn(query, k, 50, dist_fn)),
                item_count=len(self.store)
            )

    def all(self) -> List[VectorItem]:
        with self._lock:
            return list(self.store.values())

    def hnsw_info(self) -> dict:
        with self._lock:
            return self.hnsw.get_info()

    def size(self) -> int:
        return len(self.store)

    # ── Persistence ────────────────────────────────────────────────────

    def save(self):
        """Save entire DB state to disk."""
        with self._lock:
            state = {
                "store": self.store,
                "next_id": self._next_id,
                "dims": self.dims,
            }
            with open(self.save_path, "wb") as f:
                pickle.dump(state, f)

    def load(self):
        """Load DB state from disk and rebuild indexes."""
        try:
            with open(self.save_path, "rb") as f:
                state = pickle.load(f)
            self.store = state["store"]
            self._next_id = state["next_id"]
            dist_fn = get_dist_fn("cosine")
            # Rebuild all three indexes from stored items
            self.bf = BruteForce()
            self.kdt = KDTree(self.dims)
            self.hnsw = HNSW(M=16, ef_construction=200)
            for item in self.store.values():
                self.bf.insert(item)
                self.kdt.insert(item)
                self.hnsw.insert(item, dist_fn)
            print(f"[DB] Loaded {len(self.store)} vectors from {self.save_path}")
        except FileNotFoundError:
            print(f"[DB] No save file found at {self.save_path}, starting fresh.")


# ── DocumentDB (HNSW over real 768D Ollama embeddings) ────────────────────

@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: List[float]

class DocumentDB:
    def __init__(self, save_path: str = "docdb.pkl"):
        self.save_path = save_path
        self.store: dict[int, DocItem] = {}
        self.hnsw = HNSW(M=16, ef_construction=200)
        self.bf = BruteForce()
        self._lock = threading.Lock()
        self._next_id = 1
        self._dims = 0

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        with self._lock:
            if self._dims == 0:
                self._dims = len(emb)
            item = DocItem(id=self._next_id, title=title, text=text, emb=emb)
            self._next_id += 1
            self.store[item.id] = item
            vi = VectorItem(id=item.id, metadata=title, category="doc", emb=emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(self, query: List[float], k: int,
               max_dist: float = 0.7) -> List[Tuple[float, DocItem]]:
        with self._lock:
            if not self.store:
                return []
            if len(self.store) < 10:
                raw = self.bf.knn(query, k, cosine)
            else:
                raw = self.hnsw.knn(query, k, ef=50, dist_fn=cosine)
            return [
                (d, self.store[id])
                for d, id in raw
                if id in self.store and d <= max_dist
            ]

    def remove(self, id: int) -> bool:
        with self._lock:
            if id not in self.store:
                return False
            del self.store[id]
            self.hnsw.remove(id)
            self.bf.remove(id)
            return True

    def all(self) -> List[DocItem]:
        with self._lock:
            return list(self.store.values())

    def size(self) -> int:
        return len(self.store)

    def get_dims(self) -> int:
        return self._dims

    # ── Persistence ────────────────────────────────────────────────────

    def save(self):
        with self._lock:
            state = {
                "store": self.store,
                "next_id": self._next_id,
                "dims": self._dims,
            }
            with open(self.save_path, "wb") as f:
                pickle.dump(state, f)

    def load(self):
        try:
            with open(self.save_path, "rb") as f:
                state = pickle.load(f)
            self.store = state["store"]
            self._next_id = state["next_id"]
            self._dims = state["dims"]
            self.hnsw = HNSW(M=16, ef_construction=200)
            self.bf = BruteForce()
            for item in self.store.values():
                vi = VectorItem(id=item.id, metadata=item.title, category="doc", emb=item.emb)
                self.hnsw.insert(vi, cosine)
                self.bf.insert(vi)
            print(f"[DocDB] Loaded {len(self.store)} document chunks from {self.save_path}")
        except FileNotFoundError:
            print(f"[DocDB] No save file found at {self.save_path}, starting fresh.")
