"""PhysicsRAG Engine: document-grounded physics extraction, design, and code generation."""

import json
import sys
import os
from typing import Optional

from physicsrag.llm import LLMClient
from dotenv import load_dotenv


from physicsrag.extract import PhysicsGraphExtraction, visualize_graph
from physicsrag.blueprint import SimulationBlueprint
from physicsrag.compiler import compile_blueprint
from physicsrag.codegen import generate_from_blueprint
from physicsrag.codegen_worm import generate_worm_code
from physicsrag.blueprint import SpinType
from physicsrag.rag.config import STORAGE_DIR, LLM_MODEL, LLM_TEMPERATURE, TOP_K_DEFAULT, TOP_K_CODE
from physicsrag.rag.vectorstore import SimpleVectorStore
from physicsrag.rag.prompts import (
    EXTRACT_SYSTEM_PROMPT,
    EXTRACT_USER_PROMPT,
    DESIGN_SYSTEM_PROMPT,
    DESIGN_USER_PROMPT,
    CODE_SYSTEM_PROMPT,
    CODE_USER_PROMPT,
    format_retrieved_context,
)

load_dotenv()


# MC tutorial sources for filtered retrieval in code generation mode
MC_SOURCES = [
    "mc_intro_landau.pdf",
    "mc_katzgraber.pdf",
]


class PhysicsRAGEngine:
    """Document-grounded physics knowledge engine with 3 modes."""

    def __init__(self, storage_dir: str = STORAGE_DIR):
        self.store = SimpleVectorStore(storage_dir)
        self.store.load()
        self._client: Optional[LLMClient] = None

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = LLMClient()
        return self._client

    def extract(self, paper_text: str) -> PhysicsGraphExtraction:
        """Extract a knowledge graph from a paper, grounded in reference docs.

        Args:
            paper_text: The full text of the paper to extract from.

        Returns:
            PhysicsGraphExtraction with equations, assumptions, conditions, methods.
        """
        # Generate a summary query from the paper for retrieval
        summary_query = paper_text[:2000]
        chunks = self.store.query(summary_query, top_k=TOP_K_DEFAULT)

        context = format_retrieved_context(chunks)
        user_prompt = EXTRACT_USER_PROMPT.format(
            retrieved_context=context,
            paper_content=paper_text,
        )

        return self._structured_completion(EXTRACT_SYSTEM_PROMPT, user_prompt)

    def design(self, model_name: str) -> PhysicsGraphExtraction:
        """Design a physics model from document knowledge only.

        Uses multi-query retrieval to gather comprehensive context.

        Args:
            model_name: e.g., "XY model on square lattice", "2D Ising model"

        Returns:
            PhysicsGraphExtraction with Hamiltonian, equations, assumptions, methods.
        """
        # Multi-query retrieval for comprehensive coverage
        queries = [
            model_name,
            f"{model_name} Hamiltonian energy",
            f"{model_name} phase transition critical temperature",
            f"{model_name} Monte Carlo simulation",
            f"{model_name} assumptions approximations",
        ]

        all_chunks = {}
        for query in queries:
            results = self.store.query(query, top_k=5)
            for chunk in results:
                cid = chunk["chunk_id"]
                # Keep the highest score for each chunk
                if cid not in all_chunks or chunk["score"] > all_chunks[cid]["score"]:
                    all_chunks[cid] = chunk

        # Sort by score, take top_k
        sorted_chunks = sorted(all_chunks.values(), key=lambda c: c["score"], reverse=True)
        top_chunks = sorted_chunks[:TOP_K_DEFAULT]

        context = format_retrieved_context(top_chunks)
        user_prompt = DESIGN_USER_PROMPT.format(
            retrieved_context=context,
            model_name=model_name,
        )

        return self._structured_completion(DESIGN_SYSTEM_PROMPT, user_prompt)

    def generate_code(self, model_name: str) -> str:
        """Generate Monte Carlo simulation code, grounded in documents.

        Args:
            model_name: e.g., "2D Ising model Metropolis", "XY model Monte Carlo"

        Returns:
            Complete Python simulation code as a string.
        """
        # Retrieve MC method chunks
        mc_chunks = self.store.query(
            f"Monte Carlo Metropolis algorithm simulation",
            top_k=TOP_K_CODE,
            filter_sources=MC_SOURCES,
        )

        # Retrieve model physics chunks (exclude MC tutorial sources)
        model_chunks = self.store.query(
            model_name,
            top_k=TOP_K_DEFAULT,
        )
        # Filter out MC sources to avoid duplication
        model_chunks = [c for c in model_chunks if c["metadata"]["source"] not in MC_SOURCES]

        mc_context = format_retrieved_context(mc_chunks)
        model_context = format_retrieved_context(model_chunks)

        user_prompt = CODE_USER_PROMPT.format(
            mc_context=mc_context,
            model_context=model_context,
            model_name=model_name,
        )

        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            messages=[
                {"role": "system", "content": CODE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        code = response.choices[0].message.content

        # Strip markdown code fences if present
        if code.startswith("```python"):
            code = code[len("```python"):].strip()
        if code.startswith("```"):
            code = code[3:].strip()
        if code.endswith("```"):
            code = code[:-3].strip()

        return code

    def _structured_completion(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> PhysicsGraphExtraction:
        """Call OpenAI with structured output to get a PhysicsGraphExtraction."""
        response = self.client.beta.chat.completions.parse(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=PhysicsGraphExtraction,
        )

        result = response.choices[0].message.parsed
        if result is None:
            raise RuntimeError(
                f"Structured output parsing failed. "
                f"Refusal: {response.choices[0].message.refusal}"
            )
        return result

    def build_blueprint(
        self,
        model_name: str,
        paper_text: Optional[str] = None,
    ) -> SimulationBlueprint:
        """Build a SimulationBlueprint via the knowledge graph.

        If paper_text is provided, extracts the graph from the paper.
        Otherwise, uses design() to build a graph from the document library.

        Args:
            model_name: The model to build a blueprint for.
            paper_text: Optional paper text to extract from.

        Returns:
            A fully specified SimulationBlueprint.
        """
        if paper_text:
            graph = self.extract(paper_text)
        else:
            graph = self.design(model_name)

        # Loop models compile deterministically — no LLM needed
        from physicsrag.compiler import _collect_text
        all_text = _collect_text(graph)
        loop_keywords = ["loop model", "o(n) loop", "eulerian", "worm algorithm", "fully packed loop", "fpl"]
        is_loop = any(kw in all_text for kw in loop_keywords)

        if is_loop:
            return compile_blueprint(graph, client=self.client)

        # Get MC reference context for validation
        mc_chunks = self.store.query(
            "Monte Carlo Metropolis algorithm simulation",
            top_k=TOP_K_CODE,
            filter_sources=MC_SOURCES,
        )
        mc_context = format_retrieved_context(mc_chunks)

        return compile_blueprint(graph, retrieved_context=mc_context, client=self.client)

    def generate_code_via_blueprint(
        self,
        model_name: str,
        paper_text: Optional[str] = None,
    ) -> tuple:
        """Full pipeline: graph → blueprint → code.

        Args:
            model_name: The model to simulate.
            paper_text: Optional paper text to extract from.

        Returns:
            Tuple of (SimulationBlueprint, code_string).
        """
        blueprint = self.build_blueprint(model_name, paper_text)

        # Route loop models to the deterministic worm codegen
        if blueprint.spin.spin_type == SpinType.loop_model:
            code = generate_worm_code(blueprint)
        else:
            code = generate_from_blueprint(blueprint, client=self.client)

        return blueprint, code
