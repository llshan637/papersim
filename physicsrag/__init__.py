"""PhysicsRAG: Document-grounded automated physics simulation pipeline.

Subpackages:
  rag/     — Document ingestion, embedding, retrieval
  agents/  — Multi-agent research pipeline with real tool integration

Core modules:
  extract.py      — Knowledge graph extraction from papers
  compiler.py     — Knowledge graph → SimulationBlueprint
  blueprint.py    — Blueprint intermediate representation
  codegen.py      — LLM-based code generation
  codegen_worm.py — Deterministic worm MC code generation
"""
