# PaperSim

**A research NoteLLM that can simulate.**

Upload physics papers. Ask questions grounded in your documents. Then run the actual Monte Carlo simulations — the framework retrieves literature, designs simulations, generates code, validates results against known benchmarks, and iterates until convergence.

---

## Quick Start

```bash
pip install -e ".[agents]"
export ANTHROPIC_API_KEY="sk-ant-..."   # or OPENAI_API_KEY
python run.py
```

**Upload a paper, ask about it, then simulate:**
```
papersim [square]> pdf paper_ising2d.pdf
  Paper is now in RAG (47 total chunks).
  Chat is now grounded in this paper.

papersim [square]> what critical exponents does this paper report?
  The paper reports nu = 1.0 and gamma/nu = 7/4 for the 2D Ising
  model on the square lattice, consistent with Onsager's exact solution...
  [sources: paper_ising2d.pdf]

papersim [square]> run 2D Ising model on square lattice
  Running pipeline: 2D Ising model on square lattice
  ...
  Tc = 2.2692 +/- 0.0003 (exact: 2.2691853...)  PASS
```

**Two modes:**
```
papersim [square]> mode sim       # simulate mode (default) — chat + run hypotheses
papersim [square]> mode dev       # dev mode — extend the framework itself
```

**Dev mode** lets you modify the framework through conversation (physics topics only):
```
papersim [dev]> add a kagome lattice builder
    [read] papersim/lattice/triangular.py
    [write] papersim/lattice/kagome.py
    Apply this change? [Y/n]: y
    [test] tests/test_kagome.py
  Done: Added kagome lattice with tests.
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
| **verifier** | Run simulations, check convergence, finite-size scaling analysis | `run_ising`, `run_clock`, `fss_analysis` |
| **recorder** | Symbol registry, convention tracking, decision history | `symbol_registry` |
| **cpp-transpiler** | Python to C++17 transpilation for HPC | `code_reader`, `file_write` |
| **cpp-tester** | Bitwise reproducibility, AddressSanitizer, performance benchmarking | `code_reader`, `python_exec` |

Each agent interacts with real systems via **function calling** (structured JSON tool calls), not simulated actions. The pipeline orchestrates agent collaboration by sequencing them through stages; function calling is how each agent does its actual work — the coder runs real Python, the verifier executes real Monte Carlo simulations, the researcher queries a real document vectorstore.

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

## Skill Registry

The skill registry bridges agent reasoning and concrete simulation components. When a user provides a hypothesis, the researcher agent queries the registry to find matching models, algorithms, lattices, and known benchmarks — grounding the simulation design in verified components rather than generating everything from scratch.

```python
from papersim.skills import find_skill

skill = find_skill("6-state clock model on square lattice")
# Returns: name="clock", algorithms=["clock_sweep"],
#          benchmarks={"square_q6_T_BKT1": "0.701", ...}
```

### Registered Models

| Model | Algorithms | Example Benchmarks |
|---|---|---|
| **Ising** | Metropolis, Wolff cluster | T_c = 2.2691853... (2D square), 2.7044 (3D diamond) |
| **Potts** (q-state) | Metropolis | -- |
| **Clock** (q-state) | Metropolis | T_BKT = 0.701 (q=6 lower) |
| **XY** (continuous) | Metropolis | -- |

All models support 2D and 3D lattices interchangeably — the same Ising algorithm runs on a square lattice or a diamond lattice without code changes.

---

## Pipeline Stages

```
User hypothesis
      |
      v
+---------------------------------------------------------+
|  TASTE EVALUATION                                       |
|  Score novelty / tractability / impact before committing |
|  compute. Low-scoring hypotheses are flagged early.     |
+----------------------------+----------------------------+
                         | pursue
                         v
+---------------------------------------------------------+
|  RETRIEVE -> PLAN -> GENERATE -> VALIDATE <-> ITERATE   |
|                                                         |
|  8 specialized agents orchestrated through stages:      |
|  researcher, critic, coder, reviewer, verifier,         |
|  recorder, cpp-transpiler, cpp-tester                   |
|                                                         |
|  Each stage has a structured gate that decides whether   |
|  to proceed, redirect, or halt.                         |
+----------------------------+----------------------------+
                         |
                         v
              Validated simulation results
              with error bars and benchmarks
```

### 1. TASTE -- Hypothesis Scoring

Before committing compute, the pipeline scores the hypothesis on:
- **Novelty** (0.0-1.0): Is this question already well-answered?
- **Tractability** (0.0-1.0): Can we simulate this with available tools?
- **Impact** (0.0-1.0): Would results advance understanding?

Uses RAG retrieval and skill registry lookup to ground the assessment. Low-scoring hypotheses get an "abandon" recommendation with suggestions for reformulation.

### 2. RETRIEVE -- Knowledge Gathering

Researcher agent uses function calling to:
- Search the document vectorstore (RAG) for relevant papers and textbooks
- Query the skill registry for matching simulation components
- Run web searches for reference implementations and known results

### 3. PLAN -- Simulation Design

The compiler builds a `SimulationBlueprint` (intermediate representation). Researcher designs the simulation plan — algorithm choice, system sizes, parameter sweep, observables. Critic reviews for physics errors. Gate can redirect back to RETRIEVE.

### 4. GENERATE -- Code Production

Three-tier code generation, from most reliable to most flexible:

1. **Template codegen** — deterministic assembly of tested papersim components (Ising, Potts, XY, Clock). No LLM involved; composes verified kernels.
2. **Compiler pipeline** — knowledge graph to blueprint to code via structured LLM calls.
3. **LLM fallback** — coder agent writes from scratch when no template exists.

Reviewer audits the generated code for detailed balance, sign errors, and numerical stability.

### 5. VALIDATE and ITERATE -- Execution Loop

Verifier runs real simulations and compares against known benchmarks:
- Ising 2D: T_c = 2/ln(1+sqrt(2)) = 2.2691853...
- Clock q=6: T_BKT (lower) = 0.701

On failure, verifier produces a specific diagnosis (e.g., "Binder cumulant U4 = 0.45 at T=2.27, expected ~0.61 -- check sign of dE"). Coder patches the code and loops back to VALIDATE, up to `max_iterations` times.

### Gate Safety

Gates are **fail-closed**: if the LLM returns malformed JSON that cannot be parsed, the gate blocks rather than silently proceeding. This prevents bad physics from flowing downstream when the gate evaluator misbehaves.

---

## Simulation Engine

The simulation engine provides the concrete physics that the agents orchestrate. All performance-critical kernels are JIT-compiled with Numba.

### Lattice Library

**2D lattices:**
- **Square** (coordination 4, bipartite)
- **Triangular** (coordination 6, non-bipartite, requires even L)
- **Honeycomb** (coordination 3, bipartite, brick-wall PBC)

**3D lattices:**
- **Diamond** (coordination 4, bipartite, 8 sites/cell — two interpenetrating FCC sublattices)
- **Pyrite** (Pa3 space group, 12 sites/cell — 4 Fe at z=6 + 8 S at z=4)

### Finite-Size Scaling Analysis

The `fss_analysis` tool is available to agents as a function call for automated critical-point extraction:

- **Crossing point** — Binder cumulant curves at different L -> Tc estimate
- **Power-law fit** — O(L) ~ a*L^x -> critical exponent extraction
- **Scaling collapse** — data collapse quality measure with (T - Tc)*L^{1/nu}
- **Optimize collapse** — grid search over Tc and nu for best data collapse

```python
from papersim.analysis.fss import crossing_point, power_law_fit

result = crossing_point(T_arrays, binder_arrays, L_values=[8, 16, 32])
print(f"Tc = {result['Tc']:.4f} +/- {result['Tc_err']:.4f}")
```

### Key Technical Choices

- **SplitMix64 PRNG** compiled via Numba — full 2^64 period
- **Flat-array data layout** (`LatticeData` dataclass) — no Python objects in inner loops
- **Pre-allocated workspace arrays** — zero allocation in hot paths
- **ProcessPoolExecutor** for embarrassingly parallel sampling

---

## Project Structure

```
physicsrag/                        Agent intelligence layer
  agents/
    base.py                          Agent class, AgentRole enum, AgentContext
    roles.py                         8 role definitions with system prompts + honesty clauses
    pipeline.py                      5-stage pipeline with structured gates + taste evaluation
    tools.py                         AgentToolkit: bridges agents to simulation engine
    registry.py                      Symbol registry + decision tracking
  rag/
    engine.py                        PhysicsRAGEngine: retrieve + design + codegen
    vectorstore.py                   SimpleVectorStore (embeddings via litellm)
    config.py                        Prompt templates and retrieval config
  codegen_templates.py               Template-based code generation
  compiler.py                        Knowledge graph -> SimulationBlueprint -> code
  blueprint.py                       SimulationBlueprint intermediate representation
  extract.py                         PDF/text extraction pipeline

papersim/                          Simulation engine (Numba JIT)
  lattice/
    base.py                          LatticeData dataclass (flat arrays, 2D/3D)
    square.py                        Square lattice (2D, z=4)
    triangular.py                    Triangular lattice (2D, z=6)
    honeycomb.py                     Honeycomb lattice (2D, z=3)
    diamond.py                       Diamond lattice (3D, z=4, 8 sites/cell)
    pyrite.py                        Pyrite lattice (3D, 12 sites/cell)
    topology.py                      BFS connectivity (Numba JIT)
  algorithms/
    metropolis.py                    Metropolis sweeps: Ising, Potts, Clock, XY
    wolff.py                         Wolff cluster algorithm for Ising
  observables/
    spin_obs.py                      Magnetization, Binder cumulant, susceptibility, specific heat
  analysis/
    error.py                         Binning, jackknife, bootstrap, autocorrelation
    fss.py                           Finite-size scaling: crossing, power-law, collapse
  skills.py                          Skill registry: model -> components + benchmarks

tests/                             pytest test suite
scripts/                           Production simulation scripts
```

---

## Installation

Requires Python >= 3.10.

```bash
pip install -e .              # core simulation engine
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

## Critical Benchmarks

| Model | Result | Value |
|---|---|---|
| Ising 2D square | T_c | 2/ln(1+sqrt(2)) = 2.2691853... |
| Ising 3D diamond | T_c | 2.7044 (series expansion) |
| Clock q=6 | T_BKT (lower) | 0.701 |

---

## License

This project is under active development. Contact the authors for licensing information.
