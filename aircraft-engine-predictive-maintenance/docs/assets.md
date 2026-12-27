# Knowledge-base and dataset setup

The public-source package deliberately excludes prepared chunk text and matching FAISS/BM25 indexes because redistribution rights have not been verified, especially for the Remadna document. The original archive remains the private source of these assets. Do not publish them without permission. Restore the following files from your own authorized copy, keeping the exact paths:

- `rag_improved/combined_kb/combined_bm25_index.pkl`
- `rag_improved/combined_kb/combined_chunks.json`
- `rag_improved/combined_kb/combined_index_bge.faiss`
- `rag_improved/processed/bm25_index.pkl`
- `rag_improved/processed/faa_index_bge.faiss`
- `rag_improved/processed/final_chunks.json`

The active configuration remains the original combined configuration; the FAA-only rollback configuration is also preserved. Both require their matching assets. No index-building pipeline or original source PDFs were supplied, so the indexes cannot be recreated from this repository alone. For FD001 dataset-dependent features, obtain the NASA dataset separately and update the existing `DATA_DIR` constant locally. Do not commit private telemetry, API keys or chat databases.
