from dataclasses import dataclass, field
from typing import List, Tuple, Callable

@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: List[float]

class BruteForce:
    def __init__(self):
        self.items: List[VectorItem] = []

    def insert(self, item: VectorItem):
        self.items.append(item)

    def knn(self, query: List[float], k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        results = [(dist_fn(query, v.emb), v.id) for v in self.items]
        results.sort(key=lambda x: x[0])
        return results[:k]

    def remove(self, id: int):
        self.items = [v for v in self.items if v.id != id]
