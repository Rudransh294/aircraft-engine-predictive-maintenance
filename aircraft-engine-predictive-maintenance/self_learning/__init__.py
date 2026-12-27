"""
self_learning — Self-Improving Learning Framework for Aero Engine AI
====================================================================
Provides human-verified feedback collection, mentor review & source validation,
verified BGE correction memory, adaptive retrieval dataset building (with
disabled-by-default experimental rerank flag), separate verified TCN outcomes
storage, learning analytics, and evaluation-gated model version management.

Strict safety guarantees:
  - Unverified feedback NEVER alters technical answers or neural network weights.
  - Thumbs-up ratings are NEVER treated as proof of factual correctness.
  - Original FAA + PDM KB and trained TCN checkpoints remain preserved untouched.
  - No automatic neural network retraining is performed.
"""
