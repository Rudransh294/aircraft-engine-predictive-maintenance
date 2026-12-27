#!/opt/anaconda3/bin/python3
"""
switch_rag_config.py — Configuration Versioning & Instant Rollback Utility
==========================================================================
Usage:
  python3 rag_improved/configs/switch_rag_config.py --status
  python3 rag_improved/configs/switch_rag_config.py --activate v2   # Promote Combined Config A (1,932 chunks)
  python3 rag_improved/configs/switch_rag_config.py --activate v1   # Rollback to FAA-only Baseline (1,599 chunks)
"""

import argparse
import json
import os
import pickle
import shutil
import sys

import faiss

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJ = os.path.abspath(os.path.join(_HERE, "..", ".."))

TARGETS = {
    "v1": os.path.join(_HERE, "rag_config_v1_faa_baseline.json"),
    "v2": os.path.join(_HERE, "rag_config_v2_combined_config_A.json"),
}
ACTIVE_PATH = os.path.join(_HERE, "active_rag_config.json")


def verify_config_alignment(cfg_path: str):
    cfg = json.load(open(cfg_path, "r", encoding="utf-8"))
    kb = cfg["knowledge_base"]
    ch_p = os.path.join(_PROJ, kb["chunks_file"])
    fa_p = os.path.join(_PROJ, kb["faiss_index_file"])
    bm_p = os.path.join(_PROJ, kb["bm25_index_file"])
    chunks = json.load(open(ch_p, "r", encoding="utf-8"))
    idx = faiss.read_index(fa_p)
    bm = pickle.load(open(bm_p, "rb"))
    ids = [c["chunk_id"] for c in chunks]
    assert len(chunks) == idx.ntotal == bm["bm25"].corpus_size == kb["num_chunks"], "Alignment count mismatch!"
    assert bm["chunk_ids"] == ids, "BM25 chunk_id ordering mismatch!"
    return cfg["config_version"], len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--activate", choices=["v1", "v2"], default=None)
    args = ap.parse_args()

    if args.activate:
        src = TARGETS[args.activate]
        ver, n = verify_config_alignment(src)
        shutil.copy2(src, ACTIVE_PATH)
        print(f"✓ Activated {ver} ({n} aligned chunks) -> {ACTIVE_PATH}")
        return

    if os.path.exists(ACTIVE_PATH):
        ver, n = verify_config_alignment(ACTIVE_PATH)
        print(f"Active config: {ver} ({n} chunks, FAISS/BM25/metadata verified aligned)")
    else:
        print("No active_rag_config.json found. Run with --activate v2 (or v1).")


if __name__ == "__main__":
    main()
