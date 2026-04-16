# MCHL — Monte Carlo High-performance Library

An agent-driven computational physics framework that combines a multi-agent research pipeline with a high-performance Monte Carlo simulation engine. Given a physics hypothesis, the framework retrieves literature, designs simulations, generates code, validates results against known benchmarks, and iterates until convergence — with minimal human intervention.

---

## How It Works

```
User hypothesis
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│  TASTE EVALUATION                                       │
│  Score novelty / tractability / impact before committing │
│  compute. Low-scoring hypotheses are flagged early.     │
└────────────────────────┬────────────────────────────────┘
                         │ pursue
                         ▼
┌─────────────────────────────────────────────────────────┐
│  RETRIEVE → PLAN → GENERATE → VALIDATE ←→ ITERATE      │
│                                                         │
│  8 specialized agents collaborate via function calling:  │
│  researcher, critic, coder, reviewer, verifier,         │
│  recorder, cpp-transpiler, cpp-tester                   │
│                                                         │
│  Each stage has a structured gate that decides whether   │
│  to proceed, redirect, or halt.                         │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
              Validated simulation results
              with error bars and benchmarks
```

---

## Agent Architecture

### 8 Specialized Roles

| Role | Responsibility | Key Tools |
|---|---|---|
| **researcher** | Literature search, Hamiltonian analysis, universality classes | `rag_query`, `web_search`, `find_skill` |
| **critic** | Adversarial physics review — symmetry, order parameters, boundary conditions | `symbol_registry`, `rag_query` |
| **coder** | Simulation code, exact enumeration, visualization, code patching | `python_exec`, `compile_blueprint`, `generate_code` |
| **reviewer** | Detailed balance audit, indexing errors, benchmark comparison | `code_reader`, `data_reader`, `rag_query` |
| **verifier** | Run simulations, check convergence, finite-size scaling analysis | `run_ising`, `run_worm`, `run_clock`, `fss_analysis` |
| **recorder** | Symbol registry, convention tracking, decision history | `symbol_registry` |
| **cpp-transpiler** | Python to C++17 transpilation for HPC | `code_reader`, `file_write` |
| **cpp-tester** | Bitwise reproducibility, AddressSanitizer, performance benchmarking | `code_reader`, `python_exec` |

Agents invoke real tools via function calling — not simulated actions. The coder runs actual Python, the verifier executes real Monte Carlo simulations, and the researcher queries a real document vectorstore.

The framework is **provider-agnostic** via [litellm](https://github.com/BerriAI/litellm). Any LLM backend works:

```bash
# Use Claude
export LLM_MODEL="anthropic/claude-sonnet-4-20250514"
export ANTHROPIC_API_KEY="sk-ant-..."

# Or OpenAI
export LLM_MODEL="gpt-4o"
export OPENAI_API_KEY="sk-..."

# Or local Ollama
export LLM_MODEL="ollama/llama3"
```

### Honesty Enforcement

Agents are explicitly required to:
- State which checks they actually performed vs. skipped
- Report measured values alongside expected values with deviation in sigma
- Say "UNCERTAIN" or "NOT PERFORMED" rather than fabricate verification
- Not adjust assessments to match expected results

### Cross-Verification

An optional second LLM independently audits verifier conclusions against raw simulation data, catching cases where the primary verifier confabulates agreement with benchmarks.

---

## Pipeline Stages

### 1. TASTE — Hypothesis Scoring

Before committing compute, the pipeline scores the hypothesis on:
- **Novelty** (0.0-1.0): Is this question already well-answered?
- **Tractability** (0.0-1.0): Can we simulate this with available tools?
- **Impact** (0.0-1.0): Would results advance understanding?

Uses RAG retrieval and skill registry lookup to ground the assessment. Low-scoring hypotheses get an "abandon" recommendation with suggestions for reformulation.

### 2. RETRIEVE — Knowledge Gathering

Researcher agent uses function calling to:
- Search the document vectorstore (RAG) for relevant papers and textbooks
- Query the skill registry for matching simulation components
- Run web searches for reference implementations and known results

### 3. PLAN — Simulation Design

The compiler builds a `SimulationBlueprint` (intermediate representation). Researcher designs the simulation plan — algorithm choice, system sizes, parameter sweep, observables. Critic reviews for physics errors. Gate can redirect back to RETRIEVE.

### 4. GENERATE — Code Production

Three-tier code generation, from most reliable to most flexible:

1. **Template codegen** — deterministic assembly of tested mchl components (Ising, Potts, XY, Clock, Worm). No LLM involved; composes verified kernels.
2. **Compiler pipeline** — knowledge graph to blueprint to code via structured LLM calls.
3. **LLM fallback** — coder agent writes from scratch when no template exists.

Reviewer audits the generated code for detailed balance, sign errors, and numerical stability.

### 5. VALIDATE and ITERATE — Execution Loop

Verifier runs real simulations via mchl and compares against known benchmarks:
- Ising 2D: T_c = 2/ln(1+sqrt(2)) = 2.2691853...
- FPL honeycomb: bond density = 2/3 exactly
- O(n=1) critical: X_loop = 5/8

On failure, verifier produces a specific diagnosis (e.g., "Binder cumulant U4 = 0.45 at T=2.27, expected ~0.61 — check sign of dE"). Coder patches the code and loops back to VALIDATE, up to `max_iterations` times.

### Gate Safety

Gates are **fail-closed**: if the LLM returns malformed JSON that cannot be parsed, the gate blocks rather than silently proceeding. This prevents bad physics from flowing downstream when the gate evaluator misbehaves. Raw LLM output is logged for debugging.

Similarly, when an agent produces malformed tool call arguments, the error is propagated back to the agent as a tool response so it can retry with correct formatting, rather than silently executing with empty arguments.

---

## Simulation Engine (mchl)

The simulation engine provides the concrete physics that the agents orchestrate. All performance-critical kernels are JIT-compiled with Numba.

### Supported Models

| Model | Algorithm | Key Observable |
|---|---|---|
| Ising | Metropolis, Wolff cluster | Magnetization, Binder cumulant, specific heat |
| Potts (q-state) | Metropolis | Magnetization, energy |
| Clock (q-state) | Metropolis | Vector magnetization (cos/sin decomposition) |
| XY (continuous) | Metropolis | Vector magnetization |
| O(n) loop | Worm MC (short-range) | Bond density, loop count, return time |
| O(n) loop | Worm MC (long-range) | Bond density with power-law couplings |

All models support 2D and 3D lattices interchangeably — the same Ising algorithm runs on a square lattice or a diamond lattice without code changes.

### Lattice Library

**2D lattices:**
- **Square** (coordination 4, bipartite)
- **Triangular** (coordination 6, non-bipartite, requires even L)
- **Honeycomb** (coordination 3, bipartite, brick-wall PBC)

**3D lattices:**
- **Diamond** (coordination 4, bipartite, 8 sites/cell — two interpenetrating FCC sublattices)
- **Pyrite** (Pa3̄ space group, 12 sites/cell — 4 Fe at z=6 + 8 S at z=4, S₂ dimer bonds)

**Augmentation:**
- **Long-range** — adds power-law bonds J(r) ~ 1/r^{2+sigma} to any base lattice, with Walker's alias tables for O(1) weighted sampling

### Skill Registry

The skill registry bridges agent reasoning and concrete simulation components. Each registered model maps to:
- Lattice builders and algorithms (module paths)
- Observable functions
- Known benchmarks for validation
- Default parameters

```python
from mchl.skills import find_skill

skill = find_skill("6-state clock model on square lattice")
# Returns: name="clock", algorithms=["clock_sweep"],
#          benchmarks={"square_q6_T_BKT1": "0.701", ...}
```

### Finite-Size Scaling Analysis

The `fss_analysis` tool is available to agents as a function call for automated critical-point extraction:

- **Crossing point** — Binder cumulant curves at different L → Tc estimate via pairwise interpolation
- **Power-law fit** — O(L) ~ a·L^x at fixed T → critical exponent extraction
- **Scaling collapse** — data collapse quality measure with (T - Tc)·L^{1/ν}
- **Optimize collapse** — grid search over Tc and ν for best data collapse

```python
from mchl.analysis.fss import crossing_point, power_law_fit

# Find Tc from Binder cumulant crossing
result = crossing_point(T_arrays, binder_arrays, L_values=[8, 16, 32])
print(f"Tc = {result['Tc']:.4f} ± {result['Tc_err']:.4f}")

# Extract critical exponent
result = power_law_fit(L_values=[8, 16, 32, 64], obs_values=chi_at_Tc)
print(f"gamma/nu = {result['exponent']:.3f}")
```

### Key Technical Choices

- **SplitMix64 PRNG** compiled via Numba — avoids pair correlations of simple xorshift, full 2^64 period
- **Walker's alias method** for O(1) weighted neighbor sampling in long-range worm
- **Flat-array data layout** (`LatticeData` dataclass) — no Python objects in inner loops
- **Pre-allocated workspace arrays** for BFS/bridge detection — zero allocation in hot paths
- **ProcessPoolExecutor** for embarrassingly parallel sampling

---

## Integration Stack

```
Documents (PDF/text)
        │
        ▼
RAG vectorstore ──────┐
Web search (DDG) ─────┤→ Agents (function calling) → Compiler / Blueprint
Skill registry ───────┘                                      │
                                                    ┌────────┴────────┐
                                                    │                 │
                                              Template          LLM fallback
                                              codegen           (coder agent)
                                                    │                 │
                                                    └────────┬────────┘
                                                             │
                                                      mchl simulation
                                                             │
                                                      Benchmarked results
```

---

## Project Structure

```
physicsrag/                        Agent intelligence layer
  agents/
    base.py                          Agent class, AgentRole enum, AgentContext
    roles.py                         8 role definitions with system prompts + honesty clauses
    pipeline.py                      5-stage pipeline with structured gates + taste evaluation
    tools.py                         AgentToolkit: bridges agents to mchl and external systems
    registry.py                      Symbol registry + decision tracking
  rag/
    engine.py                        PhysicsRAGEngine: retrieve + design + codegen
    store.py                         SimpleVectorStore (OpenAI embeddings)
    config.py                        Prompt templates and retrieval config
    chunker.py                       Document chunking and section splitting
  codegen_templates.py               Template-based code generation (ising, potts, xy, clock, worm)
  compiler.py                        Knowledge graph → SimulationBlueprint → code
  blueprint.py                       SimulationBlueprint intermediate representation
  extract.py                         PDF/text extraction pipeline

mchl/                              Simulation engine (Numba JIT)
  lattice/
    base.py                          LatticeData dataclass (flat arrays for Numba, 2D/3D)
    square.py                        Square lattice (2D, z=4)
    triangular.py                    Triangular lattice (2D, z=6)
    honeycomb.py                     Honeycomb lattice (2D, z=3, brick-wall PBC)
    diamond.py                       Diamond lattice (3D, z=4, bipartite, 8 sites/cell)
    pyrite.py                        Pyrite lattice (3D, Pa3̄, 12 sites/cell, Fe+S)
    long_range.py                    Long-range bond augmentation + Walker alias tables
    topology.py                      BFS connectivity, bridge detection (Numba JIT)
  algorithms/
    simple_worm.py                   Worm MC for finite x (short-range honeycomb)
    long_range_worm.py               Long-range worm with alias sampling + degree constraint
    metropolis.py                    Metropolis sweeps: Ising, Potts, Clock, XY
    wolff.py                         Wolff cluster algorithm for Ising
  simulation/
    state.py                         Worm state: edge_config, degree, defects
  observables/
    spin_obs.py                      Magnetization, Binder cumulant, susceptibility, specific heat
  analysis/
    error.py                         Binning, jackknife, bootstrap, autocorrelation
    fss.py                           Finite-size scaling: crossing, power-law, collapse
  skills.py                          Skill registry: model → components + benchmarks

tests/                             469 tests (pytest)
scripts/                           Production simulation scripts
```

---

## Usage

### Agent Pipeline

```python
from physicsrag.agents.pipeline import ResearchPipeline

pipeline = ResearchPipeline(
    hypothesis="2D Ising model on square lattice",
    lattice="square",
    model="anthropic/claude-sonnet-4-20250514",  # or "gpt-4o", "ollama/llama3", etc.
)

# Optional: score hypothesis before committing compute
taste = pipeline.evaluate_taste()
print(f"Novelty: {taste.novelty}, Tractability: {taste.tractability}")

# Run full pipeline with validation loop
results = pipeline.run(max_iterations=3)
print(pipeline.summary())
```

### Direct Simulation (no agents)

```python
from mchl.lattice.honeycomb import build_honeycomb
from mchl.simulation.state import init_state
from mchl.algorithms.simple_worm import seed_rng, worm_sweep_with_stats
import numpy as np

L = 10
lat = build_honeycomb(L)
edge_config, degree, defect_u, defect_v, num_bonds = init_state(
    lat.num_sites, lat.num_edges
)
queue = np.empty(lat.num_sites, dtype=np.int32)
visited = np.empty(lat.num_sites, dtype=np.int8)
rng_state = seed_rng(42)

n, x = 1.0, 0.5
defect_u, defect_v, num_bonds, return_time, accepted, total = \
    worm_sweep_with_stats(
        edge_config, degree, defect_u, defect_v,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        n, x, max_steps=1_000_000,
        queue=queue, visited=visited, rng_state=rng_state,
    )

print(f"Bond density: {num_bonds / lat.num_edges:.4f}")
```

---

## Installation

Requires Python >= 3.10.

```bash
pip install -e .              # core simulation engine (mchl only)
pip install -e ".[agents]"    # + agent framework (litellm, pydantic)
pip install -e ".[dev]"       # + test dependencies
```

Core: NumPy (>= 1.24), Numba (>= 0.58), SciPy (>= 1.10).
Agent layer: litellm (>= 1.40), pydantic (>= 2.0), python-dotenv.

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v -n auto   # parallel (requires pytest-xdist)
```

---

## Physics Background

### O(n) Loop Model

The O(n) loop model on a graph G defines a partition function over Eulerian subgraphs:

    Z = Sum_{A in Euler(G)} n^{c(A)} * x^{|A|}

where c(A) counts loops, |A| counts occupied edges, n is the loop fugacity, and x is the bond weight. This model interpolates between percolation (n=1), the Ising model, the XY model (n=2), and self-avoiding walks (n->0).

### Worm Algorithm

The worm algorithm introduces two defect vertices that are allowed to have odd degree. Measurements are taken at Eulerian returns (u=v). Acceptance ratios preserve the measure pi(A) proportional to x^|A| * n^{c(A)}.

### Long-Range Extension

For interactions J(r) ~ 1/r^{2+sigma}, Walker's alias tables enable O(1) weighted neighbor sampling. The Metropolis-Hastings ratio is corrected for non-uniform proposal weights.

### Critical Benchmarks

| Model | Result | Value |
|---|---|---|
| Ising 2D square | T_c | 2/ln(1+sqrt(2)) = 2.2691853... |
| Ising 3D diamond | T_c | 2.7044 (series expansion) |
| O(n=1) honeycomb critical | x_c | 1/sqrt(2+sqrt(2-n)) |
| FPL honeycomb | bond density | 2/3 exactly |
| O(n=1) critical | X_loop | 5/8 |
| Clock q=6 | T_BKT (lower) | 0.701 |

---

## References

1. Y. Liu, Y. Deng, and T. M. Garoni, "Worm Monte Carlo study of the honeycomb-lattice loop model," *Nucl. Phys. B* **846**, 283--315 (2011).

2. H. Fan, Y. Deng, et al., "Long-range O(n) loop models," arXiv preprints on critical behavior with power-law interactions.

3. A. J. Walker, "An efficient method for generating discrete random variables with general distributions," *ACM Trans. Math. Software* **3**, 253--256 (1977).

---

## License

This project is under active development. Contact the authors for licensing information.
