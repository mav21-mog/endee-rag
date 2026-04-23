# Endee Vector Database – Overview

## What is Endee?

Endee (nD) is a high-performance, open-source vector database designed to handle up to 1 billion vectors on a single node. It delivers significant performance gains through optimized indexing and SIMD-accelerated execution. Endee is available both as a self-hosted binary and as a managed cloud service at endee.io.

## Core Features

### Massive Scale
Endee is engineered to support up to 1 billion vectors on a single commodity node. Unlike distributed vector databases that require complex orchestration, Endee achieves this scale through aggressive memory layout optimizations and cache-friendly data structures.

### SIMD Acceleration
Endee supports multiple SIMD instruction sets to maximize throughput on modern CPUs:
- AVX2 for modern Intel and AMD x86_64 processors
- AVX512 for server-grade Xeon and EPYC CPUs
- NEON for Apple Silicon (M-series) and ARMv8.2+ chips
- SVE2 for ARMv9 and next-generation ARM processors

### Flexible Deployment
Endee can be deployed in three ways:
1. Native binary using the provided install.sh script
2. Manual build via CMake for custom integrations
3. Docker container (pre-built image available on Docker Hub)

## Use Cases

### Semantic Search
Store document embeddings and query by meaning rather than keywords. Endee returns the top-k most semantically similar vectors using cosine or dot-product similarity.

### Retrieval-Augmented Generation (RAG)
Combine Endee with a large language model to build question-answering systems grounded in your private documents. Endee retrieves relevant chunks; the LLM synthesizes a coherent answer.

### Recommendation Systems
Encode user preferences and item attributes as vectors. Endee's fast approximate nearest-neighbor (ANN) search enables real-time personalized recommendations.

### Agentic AI Workflows
Agents maintain long-term memory by storing conversation turns, tool results, and observations as vectors. Endee allows agents to recall relevant past context with sub-millisecond latency.

## REST API

Endee exposes a simple HTTP API:
- POST /api/v1/index/create – create a new index
- POST /api/v1/index/{name}/upsert – insert or update vectors
- POST /api/v1/index/{name}/search – similarity search
- GET  /api/v1/index/{name} – index statistics
- DELETE /api/v1/index/{name} – delete an index

## Performance

Benchmark results on a single node (AVX2, 64-core server):
- Ingestion throughput: ~500,000 vectors/second
- Query latency (p99): <5ms for 10M vectors
- Memory footprint: ~4 bytes per dimension per vector (float32)

## Licensing

Endee is licensed under the Apache License 2.0, making it free for personal, commercial, and production use. The Endee name and logo are trademarks of Endee Labs.
