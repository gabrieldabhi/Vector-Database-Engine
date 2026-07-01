# VectorDB — Python

A vector database built from scratch in Python implementing **HNSW**, **KD-Tree**, and **Brute Force** ANN search, with persistent storage and a RAG pipeline via local LLMs (Ollama).

## Project Structure

```
vectordb/
├── main.py                  ← FastAPI server (all REST endpoints)
├── benchmark.py             ← Speed + recall benchmarking script
├── demo_data.py             ← 20 pre-loaded 16D demo vectors
├── ollama_client.py         ← Ollama HTTP client + text chunker
├── index.html               ← Frontend (unchanged from original)
├── requirements.txt
├── algorithms/
│   ├── metrics.py           ← euclidean, cosine, manhattan
│   ├── brute_force.py       ← BruteForce (exact, O(N))
│   ├── kdtree.py            ← KD-Tree (exact, O(log N) low-dim)
│   └── hnsw.py              ← HNSW from scratch (approx, O(log N))
└── db/
    ├── database.py          ← VectorDB + DocumentDB with persistence
```

## Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Ollama (for RAG features)
#    https://ollama.com

# 3. Pull the required models
ollama pull nomic-embed-text
ollama pull llama3.2

# 4. Run the server
python main.py
```

Open http://localhost:8080 in your browser.

## Run Benchmark

```bash
python benchmark.py
```

Outputs speed (queries/sec) and recall@K for all three algorithms across 1k, 10k, and 50k vectors. Saves a chart to `benchmark_results.png`.

## Benchmark Results

Tested on Intel Core 5 225H | dims=64 | k=10 | 50 queries per size | M=32 | ef=400

```
       N |   BF (q/s) |   KD (q/s) |  HNSW (q/s) |  Recall
   1,000 |        129 |        555 |          85 |  100.0%
  10,000 |          5 |         81 |           5 |   96.4%
  50,000 |          1 |         41 |           3 |   75.2%
```

### Key Takeaways

- **Brute Force collapses at scale** — drops from 129 q/s at 1k to 1 q/s at 50k (129x degradation)
- **KD-Tree outperforms Brute Force by 41x** at 50k vectors
- **HNSW achieves 96.4% recall at 10k** — only 3.6% accuracy loss vs exact search
- **Speed vs accuracy tradeoff** — HNSW recall drops to 75.2% at 50k due to pure Python graph traversal limits; production implementations (hnswlib) solve this with C++ bindings

![Benchmark Chart](benchmark_results.png)

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/search?v=...&k=5&metric=cosine&algo=hnsw` | Search demo vectors |
| POST | `/insert` | Insert a demo vector |
| DELETE | `/delete/{id}` | Delete a demo vector |
| GET | `/items` | List all demo vectors |
| GET | `/benchmark?v=...` | Compare all 3 algorithms |
| GET | `/hnsw-info` | HNSW graph structure |
| GET | `/stats` | DB stats |
| GET | `/status` | Ollama status |
| POST | `/doc/insert` | Insert + embed a document |
| DELETE | `/doc/delete/{id}` | Delete a document chunk |
| GET | `/doc/list` | List all document chunks |
| POST | `/doc/search` | Semantic search over docs |
| POST | `/doc/ask` | Full RAG pipeline |

## Persistence

Data is automatically saved to disk on shutdown and loaded on startup:
- `vectordb.pkl` — demo vector index
- `docdb.pkl` — document embeddings

## Tech Stack

- **FastAPI** — REST API server
- **NumPy** — vector math
- **HNSW** — implemented from scratch (no hnswlib)
- **Ollama** — local LLM + embeddings (`nomic-embed-text`, `llama3.2`)
- **pickle** — persistence
- **Matplotlib** — benchmark charts