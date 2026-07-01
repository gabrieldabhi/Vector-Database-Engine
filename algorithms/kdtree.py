import heapq
from typing import List, Tuple, Callable, Optional
from algorithms.brute_force import VectorItem

class KDNode:
    def __init__(self, item: VectorItem):
        self.item = item
        self.left: Optional["KDNode"] = None
        self.right: Optional["KDNode"] = None

class KDTree:
    def __init__(self, dims: int):
        self.dims = dims
        self.root: Optional[KDNode] = None

    def insert(self, item: VectorItem):
        self.root = self._insert(self.root, item, depth=0)

    def _insert(self, node: Optional[KDNode], item: VectorItem, depth: int) -> KDNode:
        if node is None:
            return KDNode(item)
        axis = depth % self.dims
        if item.emb[axis] < node.item.emb[axis]:
            node.left = self._insert(node.left, item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)
        return node

    def knn(self, query: List[float], k: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        # max-heap: store (-dist, id) so we can pop the worst easily
        heap = []
        self._knn(self.root, query, k, 0, dist_fn, heap)
        results = [(-d, id) for d, id in heap]
        results.sort(key=lambda x: x[0])
        return results

    def _knn(self, node: Optional[KDNode], query: List[float], k: int,
             depth: int, dist_fn: Callable, heap: list):
        if node is None:
            return
        d = dist_fn(query, node.item.emb)
        if len(heap) < k or d < -heap[0][0]:
            heapq.heappush(heap, (-d, node.item.id))
            if len(heap) > k:
                heapq.heappop(heap)

        axis = depth % self.dims
        diff = query[axis] - node.item.emb[axis]
        closer  = node.left  if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        self._knn(closer, query, k, depth + 1, dist_fn, heap)

        # Prune: only explore farther branch if it could have closer points
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, query, k, depth + 1, dist_fn, heap)

    def rebuild(self, items: List[VectorItem]):
        self.root = None
        for item in items:
            self.insert(item)
