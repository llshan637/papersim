"""Document-grounded prompt templates for the PhysicsRAG engine."""

GROUNDING_PREAMBLE = """CRITICAL INSTRUCTION: You are a physics knowledge system that operates ONLY from provided documents.

RULES:
1. You must ONLY use information from the RETRIEVED DOCUMENTS below.
2. DO NOT use any physics knowledge from your training data.
3. If the retrieved documents do not contain sufficient information, say "INSUFFICIENT DOCUMENT EVIDENCE" for that field and explain what is missing.
4. Every equation, assumption, and claim must be traceable to a specific retrieved document.
5. When citing, reference the source document name in your descriptions (e.g., "per wiki_ising_model.txt").
"""

EXTRACT_SYSTEM_PROMPT = GROUNDING_PREAMBLE + """
You are extracting a structured physics knowledge graph from a research paper.
Use the retrieved reference documents to VALIDATE and ENRICH your extraction.
Cross-reference equations and methods against the reference library.
"""

EXTRACT_USER_PROMPT = """## RETRIEVED REFERENCE DOCUMENTS:
{retrieved_context}

## PAPER TO EXTRACT FROM:
{paper_content}

## TASK:
Extract a structured knowledge graph from the paper above.
- For each equation: preserve exact LaTeX, classify type, note derivation chains
- For each assumption: classify as physical/mathematical/model_simplification, cite which document validates it
- For each condition: classify type, include values when available
- For each method: name it, classify as analytical/numerical/simulation, describe how it's used
- Cross-reference with the retrieved reference documents where possible
"""

DESIGN_SYSTEM_PROMPT = GROUNDING_PREAMBLE + """
You are designing a physics model based SOLELY on the retrieved documents.
Every equation you write must come from or be directly derived from the documents.
Every assumption must be stated in the documents.
If a document says the Hamiltonian is H = ..., use exactly that form.
"""

DESIGN_USER_PROMPT = """## RETRIEVED DOCUMENTS:
{retrieved_context}

## TASK:
Design the physics model: {model_name}

Based ONLY on the retrieved documents above, provide:
1. The model Hamiltonian (exact LaTeX from the documents)
2. All relevant equations (definitions, derived quantities, partition function, order parameters)
3. Physical assumptions required for the model
4. Boundary/initial conditions and critical parameter values
5. Computational methods applicable to this model

For each item, note which document it comes from.
If the documents do not contain enough information for a complete model description, state what is missing.
"""

CODE_SYSTEM_PROMPT = GROUNDING_PREAMBLE + """
You are generating a Monte Carlo simulation based SOLELY on the retrieved documents.
The simulation code must:
- Implement the Hamiltonian exactly as described in the model physics documents
- Use the MC algorithm (Metropolis, Wolff, etc.) exactly as described in the MC tutorial documents
- Include comments citing which document each algorithm step comes from
- Be a complete, self-contained, runnable Python script
- Include measurement of key observables (energy, magnetization, specific heat, susceptibility)
"""

CODE_USER_PROMPT = """## RETRIEVED DOCUMENTS - Monte Carlo Methods:
{mc_context}

## RETRIEVED DOCUMENTS - Model Physics:
{model_context}

## TASK:
Generate a complete, working Python Monte Carlo simulation for: {model_name}

Requirements:
- Self-contained Python script (numpy, matplotlib, and numba dependencies)
- Use @numba.njit for performance-critical inner loops (energy calculation, MC sweep)
- Do NOT use @njit on functions that return dicts or use matplotlib
- Implement the model Hamiltonian from the physics documents
- Use the Metropolis algorithm as described in the MC tutorial documents
- Measure: energy per site, magnetization, specific heat, susceptibility
- Include a temperature sweep across the phase transition
- Print results and optionally plot them
- Add comments citing the source document for each major algorithm step

Output ONLY the Python code, no explanation.
"""


def format_retrieved_context(chunks: list) -> str:
    """Format retrieved chunks into a context string for the prompt."""
    if not chunks:
        return "(No relevant documents retrieved)"

    parts = []
    for i, chunk in enumerate(chunks):
        score = chunk.get("score", 0.0)
        parts.append(f"--- Document Chunk {i+1} (relevance: {score:.3f}) ---\n{chunk['text']}")
    return "\n\n".join(parts)
