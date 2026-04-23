# Machine Learning Concepts for RAG Systems

## What is Retrieval-Augmented Generation (RAG)?

RAG is a technique that enhances large language models (LLMs) by grounding their responses in an external knowledge base. Instead of relying solely on parametric memory (weights baked in during training), a RAG system retrieves relevant documents at query time and feeds them to the LLM as context.

The RAG pipeline has two main stages:
1. Indexing – documents are chunked, embedded, and stored in a vector database
2. Retrieval + Generation – at query time, the question is embedded, top-k similar chunks are fetched, and the LLM generates an answer conditioned on those chunks

## Embeddings

An embedding is a dense vector representation of text. Models like sentence-transformers (all-MiniLM-L6-v2, all-mpnet-base-v2) convert sentences into 384- or 768-dimensional float vectors. Semantically similar sentences produce nearby vectors in this high-dimensional space.

### Why Normalize?
Normalizing embeddings to unit length ensures that cosine similarity equals dot-product similarity, which simplifies math and allows many vector databases (including Endee) to use optimized dot-product kernels.

## Chunking Strategies

### Fixed-size chunking
Split documents into windows of N characters with an overlap of M characters. Simple and predictable. Suitable for most use cases.

### Sentence-based chunking
Split at sentence boundaries. Preserves semantic units but produces variable-length chunks.

### Recursive chunking
Try splitting by paragraphs first, then sentences, then characters. Balances natural boundaries with size constraints. Used by LangChain's RecursiveCharacterTextSplitter.

## Similarity Metrics

### Cosine Similarity
Measures the angle between two vectors. Range: [-1, 1]. A score of 1.0 means identical direction (same meaning). Best for normalized embeddings.

### Euclidean Distance (L2)
Measures straight-line distance. Sensitive to vector magnitude; works better on un-normalized vectors.

### Dot Product
For unit vectors, equals cosine similarity. Fastest to compute and hardware-friendly for SIMD acceleration.

## Evaluation Metrics for RAG

### Faithfulness
Are all claims in the generated answer grounded in the retrieved context? High faithfulness means no hallucinations.

### Answer Relevance
Does the answer address the user's question? A factually correct but off-topic answer has low relevance.

### Context Precision
What fraction of retrieved chunks actually contributed to the answer? High precision means less noise in the context window.

### Context Recall
Did retrieval capture all the information needed to answer the question? Low recall leads to incomplete answers.

## Improving RAG Quality

1. **Better chunking** – use semantic boundaries, not just character windows
2. **Hybrid search** – combine vector search with BM25 keyword search for robustness
3. **Re-ranking** – use a cross-encoder to re-score retrieved chunks before generation
4. **Query expansion** – generate multiple phrasings of the query and merge results
5. **Metadata filtering** – restrict search to relevant document subsets by date, author, etc.
