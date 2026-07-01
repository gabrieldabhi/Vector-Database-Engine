import math
import random
import heapq
from typing import List, Tuple, Dict, Callable, Optional
from algorithms.brute_force import VectorItem

class HNSWNode:
    def __init__(self, item: VectorItem, max_layer: int):
        self.item = item
        self.max_layer = max_layer
        # neighbors[layer] = list of neighbor ids
        self.neighbors: List[List[int]] = [[] for _ in range(max_layer + 1)]

class HNSW:
    def __init__(self, M: int = 32, ef_construction: int = 400):
        self.M = M
        self.M0 = 2 * M          # layer 0 has more connections
        self.ef_construction = ef_construction
        self.mL = 1.0 / math.log(M)  # level multiplier
        self.graph: Dict[int, HNSWNode] = {}
        self.entry_point: Optional[int] = None
        self.top_layer: int = -1

    def _random_level(self) -> int:
        return int(math.floor(-math.log(random.random()) * self.mL))

    def _search_layer(self, query: List[float], entry_id: int, ef: int,
                      layer: int, dist_fn: Callable) -> List[Tuple[float, int]]:
        visited = {entry_id}
        d0 = dist_fn(query, self.graph[entry_id].item.emb)

        # candidates: min-heap (dist, id)
        candidates = [(d0, entry_id)]
        # found: max-heap stored as (-dist, id)
        found = [(-d0, entry_id)]

        while candidates:
            cd, cid = heapq.heappop(candidates)
            worst_found = -found[0][0]
            if len(found) >= ef and cd > worst_found:
                break

            node = self.graph.get(cid)
            if node is None or layer >= len(node.neighbors):
                continue

            for nid in node.neighbors[layer]:
                if nid in visited or nid not in self.graph:
                    continue
                visited.add(nid)
                nd = dist_fn(query, self.graph[nid].item.emb)
                worst_found = -found[0][0]
                if len(found) < ef or nd < worst_found:
                    heapq.heappush(candidates, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        results = [(-d, id) for d, id in found]
        results.sort(key=lambda x: x[0])
        return results

    def insert(self, item: VectorItem, dist_fn: Callable):
        level = self._random_level()
        node = HNSWNode(item, level)
        self.graph[item.id] = node

        if self.entry_point is None:
            self.entry_point = item.id
            self.top_layer = level
            return

        ep = self.entry_point

        # Greedy descent from top_layer down to level+1
        for lc in range(self.top_layer, level, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(item.emb, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        # Insert and connect from min(top_layer, level) down to 0
        for lc in range(min(self.top_layer, level), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_construction, lc, dist_fn)
            max_conn = self.M0 if lc == 0 else self.M
            # Select best neighbors
            selected = [id for _, id in W[:max_conn]]
            node.neighbors[lc] = selected

            # Add bidirectional connections
            for nid in selected:
                neighbor = self.graph.get(nid)
                if neighbor is None:
                    continue
                if lc >= len(neighbor.neighbors):
                    neighbor.neighbors.extend([] for _ in range(lc - len(neighbor.neighbors) + 1))
                neighbor.neighbors[lc].append(item.id)

                # Prune if over limit
                if len(neighbor.neighbors[lc]) > max_conn:
                    conns = neighbor.neighbors[lc]
                    scored = sorted(
                        [(dist_fn(neighbor.item.emb, self.graph[c].item.emb), c)
                         for c in conns if c in self.graph]
                    )
                    neighbor.neighbors[lc] = [c for _, c in scored[:max_conn]]

            if W:
                ep = W[0][1]

        if level > self.top_layer:
            self.top_layer = level
            self.entry_point = item.id

    def knn(self, query: List[float], k: int, ef: int,
            dist_fn: Callable) -> List[Tuple[float, int]]:
        if self.entry_point is None:
            return []
        ep = self.entry_point

        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(query, ep, 1, lc, dist_fn)
                if W:
                    ep = W[0][1]

        W = self._search_layer(query, ep, max(ef, k), 0, dist_fn)
        return W[:k]

    def remove(self, id: int):
        if id not in self.graph:
            return
        # Remove from all neighbors' connection lists
        for node in self.graph.values():
            for layer in node.neighbors:
                if id in layer:
                    layer.remove(id)
        # Update entry point if needed
        if self.entry_point == id:
            self.entry_point = next(
                (nid for nid in self.graph if nid != id), None
            )
        del self.graph[id]

    def get_info(self) -> dict:
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes = []
        edges = []

        for id, node in self.graph.items():
            nodes.append({
                "id": id,
                "metadata": node.item.metadata,
                "category": node.item.category,
                "maxLyr": node.max_layer
            })
            for lc in range(min(node.max_layer + 1, max_l)):
                nodes_per_layer[lc] += 1
                if lc < len(node.neighbors):
                    for nid in node.neighbors[lc]:
                        if id < nid:
                            edges_per_layer[lc] += 1
                            edges.append({"src": id, "dst": nid, "lyr": lc})

        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.graph),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges
        }

    def __len__(self):
        return len(self.graph)
