# MCHL-Worm

A worm Monte Carlo framework for the O(n) loop model on honeycomb lattices, implementing the algorithms from Liu, Deng, and Garoni (*Nucl. Phys. B* **846**, 283--315, 2011), extended to support long-range interactions with power-law decay J(r) ~ 1/r^{2+sigma}.

All performance-critical kernels are JIT-compiled with Numba and use a custom SplitMix64 PRNG for reproducibility and speed.

---

## Physics Background

### O(n) Loop Model

The O(n) loop model on a graph G defines a partition function over Eulerian subgraphs (every vertex has even degree):

    Z = Sum_{A in Euler(G)} n^{c(A)} * x^{|A|}

where c(A) is the number of connected components (loops) in A, |A| is the number of occupied edges, n >= 0 is the loop fugacity, and x > 0 is the bond weight. This model interpolates between percolation (n=1), the Ising model (n=1, specific x), the XY model (n=2), and self-avoiding walks (n -> 0).

### Worm Algorithm

The worm algorithm extends the configuration space by introducing two defect vertices u and v that are allowed to have odd degree. A single worm step:

1. Pick an active defect w from {u, v} uniformly at random.
2. Pick a neighbor z of w uniformly at random.
3. Let e = edge(w, z).
4. If e is occupied: propose removal with acceptance min(1, 1/(x * n^{Delta_c})).
5. If e is vacant: propose addition with acceptance min(1, x * n^{Delta_c}).
6. On acceptance, move the defect w to z.

Here Delta_c is the change in cyclomatic number: -1 if removing a bridge, +1 if adding an edge that creates a cycle, 0 otherwise. When n=1, the loop fugacity drops out entirely and acceptance depends only on x.

Measurements are taken whenever the defects recombine (u = v), restoring an Eulerian configuration. The number of worm steps between successive Eulerian returns is the "return time".

### Fully-Packed Loop (FPL) Limit

As x -> infinity, every edge becomes occupied and the model converges to fully-packed loops. On the honeycomb lattice (coordination 3), every site has degree 3 in the full edge set, so FPL configurations have degree either 2 or 0 at each site -- in practice, bond density approaches 2/3. The acceptance ratio vanishes as 1/x in this limit, and the algorithm must work harder to explore configuration space.

### Long-Range Extension

For long-range interactions, bonds are added between all site pairs (i, j) with coupling:

    J(r) = 1 / r^{d + sigma}

where d is the spatial dimension and sigma > 0 controls the decay rate. On the periodic torus, distances use the minimum-image convention.

A hard constraint enforces non-intersecting loops: every site may have degree at most 2 in the occupied edge set. The worm algorithm is adapted with:

- **Walker's alias method** for O(1) weighted neighbor sampling proportional to J(r).
- **Metropolis-Hastings correction** for the non-uniform proposal distribution: the acceptance ratio includes factors W_w / W_z (total proposal weights at the two endpoints).
- **Degree constraint**: proposals that would raise any site's degree above 2 are rejected outright.

### Critical Curves and Phase Transitions

The O(n) loop model exhibits rich phase structure. On the honeycomb lattice, exact critical curves are known for 0 <= n <= 2:

    x_c(n) = 1 / sqrt(2 + sqrt(2 - n))

The model undergoes a second-order phase transition at x_c, with the dense phase for x > x_c and the dilute phase for x < x_c. Long-range interactions with sigma < sigma* can alter the universality class, making the interplay between sigma and n a subject of active research.

---

## Project Structure

```
mchl/                              Simulation engine (Numba JIT)
  lattice/
    base.py                          LatticeData dataclass (flat arrays for Numba)
    honeycomb.py                     Honeycomb lattice builder (brick-wall, PBC)
    square.py                        Square lattice builder
    triangular.py                    Triangular lattice builder
    long_range.py                    Long-range bond augmentation + Walker alias tables
    topology.py                      Graph utilities: BFS connectivity, bridge detection
  algorithms/
    simple_worm.py                   Algorithm 1: worm MC for finite x (short-range)
    long_range_worm.py               Long-range worm with alias sampling + degree cap
    metropolis.py                    Metropolis sweeps: Ising, Potts, XY
    wolff.py                         Wolff cluster algorithm for Ising
  simulation/
    state.py                         Worm state arrays: edge_config, degree, defects
  observables/
    spin_obs.py                      Magnetization, Binder cumulant, susceptibility
  skills.py                          Skill registry: model → lattice + algorithm + benchmarks

physicsrag/                        RAG-powered multi-agent research pipeline
  agents/
    base.py                          Agent class, AgentRole enum, AgentContext
    roles.py                         8 role definitions with system prompts
    pipeline.py                      5-stage pipeline with structured gates
    tools.py                         AgentToolkit: bridges agents to real systems
    registry.py                      Symbol registry + decision tracking
  rag/
    engine.py                        PhysicsRAGEngine: retrieve + design + codegen
    store.py                         SimpleVectorStore (OpenAI embeddings)
    config.py                        Prompt templates and retrieval config
    chunker.py                       Document chunking and section splitting
  codegen_templates.py               Template-based code generation (ising, potts, xy, worm)
  extract.py                         PDF/text extraction pipeline
  compiler.py                        Knowledge graph → SimulationBlueprint → code
  blueprint.py                       SimulationBlueprint IR schema

scripts/                           Production scripts
tests/                             389 tests (pytest)
```

---

## PhysicsRAG: Multi-Agent Research Pipeline

PhysicsRAG is a document-grounded system that uses RAG retrieval and a multi-agent pipeline to design, generate, validate, and iterate Monte Carlo simulations for novel physics models.

### Agents (8 roles)

| Role | Purpose | Tools |
|---|---|---|
| **researcher** | Physics domain expert — literature search, Hamiltonian analysis, synthesis | `rag_query`, `web_search`, `find_skill` |
| **critic** | Adversarial reviewer — finds flaws in physics reasoning (no code editing) | `symbol_registry`, `rag_query` |
| **coder** | Writes and patches simulation code, visualization, exact enumeration | `python_exec`, `compile_blueprint`, `generate_code` |
| **reviewer** | Code review — detailed balance, indexing, benchmark comparison | `code_reader`, `data_reader`, `rag_query` |
| **verifier** | Checks simulation results against known exact values | `run_ising`, `run_worm`, `python_exec` |
| **recorder** | Maintains symbol registry and decision history | `symbol_registry` |
| **cpp-transpiler** | Python → C++17 transpilation for HPC | `code_reader`, `file_write` |
| **cpp-tester** | C++ correctness testing (bitwise reproducibility, ASan) | `code_reader`, `python_exec` |

Agents use OpenAI function calling to invoke real tools. Each agent has a system prompt defining its persona and access constraints.

### Pipeline (5 stages)

```
RETRIEVE → PLAN → GENERATE → VALIDATE ←→ ITERATE
                                  (loops up to max_iterations)
```

1. **RETRIEVE** — RAG document search + skill registry lookup + web search. Researcher synthesizes domain knowledge via function calling.

2. **PLAN** — Compiler builds a SimulationBlueprint. Researcher designs the simulation plan (algorithm, system sizes, parameter sweep, observables). Critic reviews for physics errors. Gate can redirect to RETRIEVE.

3. **GENERATE** — Three-tier code generation:
   - *Template codegen* — deterministic assembly of tested mchl components (ising, potts, xy, worm)
   - *Compiler pipeline* — knowledge graph → blueprint → code
   - *LLM fallback* — coder agent writes from scratch
   - Reviewer audits the generated code.

4. **VALIDATE** — Runs real mchl simulations and the verifier compares results against known benchmarks (Tc, Binder cumulant, bond density). On failure, stores a diagnosis.

5. **ITERATE** — Coder patches code based on the failure diagnosis, then loops back to VALIDATE.

Gate decisions use structured JSON evaluation (`response_format={"type": "json_object"}`). Malformed JSON defaults to proceed.

### Integration Stack

```
RAG vectorstore ────┐
Web search (DDG) ───┤→ Agents (function calling) → Compiler/Blueprint
Skill registry ─────┘                                    ↓
                                                  Template Codegen
                                                        ↓
                                                  mchl simulation
```

### Usage

```python
from physicsrag.agents.pipeline import ResearchPipeline

pipeline = ResearchPipeline(
    hypothesis="2D Ising model on square lattice",
    lattice="square",
)
results = pipeline.run(max_iterations=3)
print(pipeline.summary())
```

---

## Installation

Requires Python >= 3.10.

```bash
# From the project root:
pip install -e .

# With development/test dependencies:
pip install -e ".[dev]"
```

Core dependencies: NumPy (>= 1.24), Numba (>= 0.58), SciPy (>= 1.10).

---

## Quick Start

```python
from mchl.lattice.honeycomb import build_honeycomb
from mchl.simulation.state import init_state
from mchl.algorithms.simple_worm import seed_rng, worm_sweep_with_stats
import numpy as np

# 1. Build a honeycomb lattice of linear size L=10
L = 10
lat = build_honeycomb(L)
lat.validate()

# 2. Initialize empty worm state
edge_config, degree, defect_u, defect_v, num_bonds = init_state(
    lat.num_sites, lat.num_edges
)

# 3. Allocate workspace arrays for BFS
queue = np.empty(lat.num_sites, dtype=np.int32)
visited = np.empty(lat.num_sites, dtype=np.int8)

# 4. Seed the RNG and run one worm sweep
rng_state = seed_rng(42)
n, x = 1.0, 0.5   # O(1) model, bond weight 0.5

defect_u, defect_v, num_bonds, return_time, accepted, total = \
    worm_sweep_with_stats(
        edge_config, degree, defect_u, defect_v,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        n, x,
        max_steps=1_000_000,
        queue=queue, visited=visited,
        rng_state=rng_state,
    )

bond_density = num_bonds / lat.num_edges
print(f"Bond density: {bond_density:.4f}, Return time: {return_time}")
```

For long-range simulations, augment the base lattice and use the long-range worm:

```python
from mchl.lattice.long_range import build_long_range_lattice, build_alias_tables
from mchl.algorithms.long_range_worm import lr_worm_sweep_until_eulerian

# Build long-range lattice with sigma=1.0
lr_lat = build_long_range_lattice(lat, sigma=1.0)
alias_prob, alias_idx, proposal_weight = build_alias_tables(lr_lat)

# Run long-range worm sweep (degree capped at 2 for non-intersecting loops)
# ... (see long_range_worm.py for full API)
```

---

## Key Algorithms

### Algorithm 1: Simple Worm (finite x)

Implemented in `mchl/algorithms/simple_worm.py`. Each sweep runs worm steps until the defects recombine into an Eulerian configuration. Cyclomatic number changes are detected via BFS-based bridge testing. Key functions:

- `worm_step()` -- single Metropolis step (propose, accept/reject, move defect)
- `worm_sweep_until_eulerian()` -- run steps until u = v, return bond count and return time
- `worm_sweep_with_stats()` -- like above, also tracking acceptance rate
- `collect_samples()` -- batch collection of Eulerian samples with output arrays

### Algorithm 2: FPL Worm (x -> infinity)

The simple worm at large x effectively becomes the FPL worm: every addition is accepted (ratio = x >> 1), while removals are accepted with probability 1/x. Bond density converges to 2/3 on the honeycomb lattice.

### Long-Range Worm with Walker's Alias Method

Implemented in `mchl/algorithms/long_range_worm.py`. For lattices with variable-weight bonds:

- **Walker's alias tables** (built in `mchl/lattice/long_range.py`) enable O(1) weighted sampling of neighbors, avoiding the O(k) linear scan that would be needed for sites with hundreds of long-range neighbors.
- The acceptance ratio is modified to account for non-uniform proposal weights, with factors W_w/W_z correcting the Metropolis-Hastings balance.
- A hard degree cap (default 2) enforces non-intersecting loops.

### PRNG: SplitMix64

All randomness uses a SplitMix64 generator (`seed_rng`, internal `_splitmix_next`) compiled with Numba. This avoids the pair correlations that plague simple xorshift generators and provides 64-bit state with full-period 2^64.

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_simple_worm.py -v

# Parallel execution (requires pytest-xdist)
pytest tests/ -v -n auto
```

---

## Running Simulations

The main production script benchmarks loop observables and the FPL limit:

```bash
python scripts/test_loop_and_fpl.py
```

This script:
- Builds an L=10 honeycomb lattice
- Sweeps over a range of bond weights x
- Collects 30,000 Eulerian samples per x value (after 5,000 thermalization sweeps)
- Runs in parallel across 14 worker processes
- Measures bond density, acceptance ratio, and return time as functions of x

---

## Results

Simulation output includes:

- **CSV files** with per-x-value statistics (bond density, acceptance ratio, return time)
- **NPZ archives** with raw sample arrays for further analysis
- **PNG plots** showing:
  - Bond density vs. x (should approach 2/3 at large x for FPL on honeycomb)
  - Acceptance ratio vs. x (should decay as ~1/x in the FPL limit)
  - Return time scaling

Key physics validations:
- Bond density converges to 2/3 at x -> infinity (FPL on coordination-3 lattice)
- Acceptance ratio scales as 1/x in the large-x regime
- At the exact critical point x_c(n=1) = 1/sqrt(2 + 1) ~ 0.577, observables match known analytic results

---

## Technical Stack

- **Python 3.10+** with NumPy, SciPy
- **Numba JIT** (`@njit(cache=True)`) for all hot-path kernels -- lattice topology, worm steps, RNG
- **SplitMix64 PRNG** compiled to native code via Numba, avoiding Python-level random calls
- **Walker's alias method** for O(1) weighted sampling in the long-range worm
- **ProcessPoolExecutor** for embarrassingly parallel sampling across parameter values
- **Flat-array data layout** (`LatticeData` dataclass) designed for Numba compatibility -- no Python objects in inner loops

---

## References

1. Y. Liu, Y. Deng, and T. M. Garoni, "Worm Monte Carlo study of the honeycomb-lattice loop model," *Nucl. Phys. B* **846**, 283--315 (2011). [doi:10.1016/j.nuclphysb.2011.01.003](https://doi.org/10.1016/j.nuclphysb.2011.01.003)

2. H. Fan, Y. Deng, et al., "Long-range O(n) loop models," *arXiv* preprints on critical behavior of loop models with power-law interactions.

3. A. J. Walker, "An efficient method for generating discrete random variables with general distributions," *ACM Trans. Math. Software* **3**, 253--256 (1977).

---

## License

This project is under active development. Contact the authors for licensing information.
