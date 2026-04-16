"""Multi-agent computational physics research framework.

Architecture:
  CORE (6): researcher, critic, coder, reviewer, verifier, recorder
  SPECIALIST (2): cpp-transpiler, cpp-tester

Pipeline stages:
  1. RETRIEVE → 2. PLAN → 3. GENERATE → 4. VALIDATE ←→ 5. ITERATE

Integration:
  RETRIEVE uses RAG vectorstore + skill registry + web search
  PLAN uses compiler pipeline (graph → blueprint) + critic review
  GENERATE uses template codegen → compiler → LLM fallback
  VALIDATE uses papersim to execute real simulations + verifier agent
  ITERATE patches code based on validation failure diagnosis

Validation loop:
  VALIDATE ←→ ITERATE cycles up to max_iterations times.
"""

from .base import Agent, AgentMessage, AgentContext
from .pipeline import ResearchPipeline, PipelineStage, TasteScore
from .registry import SymbolRegistry
from .tools import AgentToolkit
