"""Compiler: translates a PhysicsGraphExtraction into a SimulationBlueprint.

Phase 1: Deterministic pattern matching on graph nodes (no LLM).
Phase 2: LLM-assisted interpretation grounded in graph data.
"""

import re
from typing import Optional, List, Tuple

from physicsrag.llm import LLMClient
from dotenv import load_dotenv

from physicsrag.extract import PhysicsGraphExtraction, EquationNode
from physicsrag.blueprint import (
    SimulationBlueprint,
    LatticeSpec,
    SpinSpec,
    EnergySpec,
    UpdateRuleSpec,
    ObservableSpec,
    ParameterSweep,
    SimulationParameters,
    CouplingParameter,
    SpinType,
    LatticeGeometry,
    BoundaryCondition,
    InteractionType,
    UpdateAlgorithm,
)
from physicsrag.rag.config import COMPILER_MODEL, COMPILER_TEMPERATURE

load_dotenv()

# ============================================================
# Lookup tables
# ============================================================

LATTICE_KEYWORDS = {
    "honeycomb": LatticeGeometry.honeycomb,
    "hexagonal": LatticeGeometry.honeycomb,
    "triangular": LatticeGeometry.triangular,
    "kagome": LatticeGeometry.kagome,
    "square": LatticeGeometry.square,
    "cubic": LatticeGeometry.cubic,
    "chain": LatticeGeometry.chain,
    "1d": LatticeGeometry.chain,
    "one-dimensional": LatticeGeometry.chain,
}

LATTICE_PROPERTIES = {
    # geometry -> (dimension, coordination_number, sublattices)
    LatticeGeometry.chain: (1, 2, 1),
    LatticeGeometry.square: (2, 4, 1),
    LatticeGeometry.triangular: (2, 6, 1),
    LatticeGeometry.honeycomb: (2, 3, 2),
    LatticeGeometry.kagome: (2, 4, 3),
    LatticeGeometry.cubic: (3, 6, 1),
    LatticeGeometry.custom: (2, 4, 1),
}

SPIN_KEYWORDS = {
    "o(n) loop": SpinType.loop_model,
    "loop model": SpinType.loop_model,
    "eulerian subgraph": SpinType.loop_model,
    "fully packed loop": SpinType.loop_model,
    "fpl": SpinType.loop_model,
    "worm algorithm": SpinType.loop_model,
    "ising": SpinType.ising,
    "xy model": SpinType.xy,
    "xy-model": SpinType.xy,
    "planar": SpinType.xy,
    "heisenberg": SpinType.heisenberg,
    "clock model": SpinType.clock,
    "clock-model": SpinType.clock,
    "potts": SpinType.potts,
    "q-state": SpinType.potts,
}

SPIN_PROPERTIES = {
    # spin_type -> (num_components, state_space)
    SpinType.ising: (1, "S_i in {-1, +1}"),
    SpinType.xy: (2, "angle theta_i in [0, 2*pi)"),
    SpinType.heisenberg: (3, "unit vector S_i on S^2"),
    SpinType.clock: (2, "angle theta_i in {2*pi*k/q : k=0,...,q-1}"),
    SpinType.potts: (1, "sigma_i in {0, 1, ..., q-1}"),
    SpinType.loop_model: (0, "edge_config e_ij in {0, 1}, Eulerian subgraphs"),
    SpinType.custom: (3, "unit vector S_i on S^2"),
}

ALGORITHM_KEYWORDS = {
    "worm algorithm": UpdateAlgorithm.worm,
    "worm monte carlo": UpdateAlgorithm.worm,
    "worm mc": UpdateAlgorithm.worm,
    "long-range worm": UpdateAlgorithm.worm_lr,
    "long range worm": UpdateAlgorithm.worm_lr,
    "metropolis": UpdateAlgorithm.metropolis,
    "monte carlo": UpdateAlgorithm.metropolis,
    "mc simulation": UpdateAlgorithm.metropolis,
    "wolff": UpdateAlgorithm.wolff,
    "swendsen-wang": UpdateAlgorithm.swendsen_wang,
    "swendsen wang": UpdateAlgorithm.swendsen_wang,
    "heat bath": UpdateAlgorithm.heatbath,
    "heat-bath": UpdateAlgorithm.heatbath,
    "parallel tempering": UpdateAlgorithm.parallel_tempering,
    "replica exchange": UpdateAlgorithm.parallel_tempering,
    "overrelaxation": UpdateAlgorithm.overrelaxation,
}


# ============================================================
# Phase 1: Deterministic extractors
# ============================================================

def _collect_text(graph: PhysicsGraphExtraction) -> str:
    """Gather all text from the graph for keyword scanning."""
    parts = [graph.target_concept_node.lower()]
    for a in graph.implicit_assumptions:
        parts.append(a.description.lower())
    for c in graph.required_conditions:
        parts.append(c.description.lower())
        if c.value:
            parts.append(c.value.lower())
    for eq in graph.standard_equations:
        parts.append(eq.name.lower())
    for m in graph.methods:
        parts.append(m.name.lower())
        parts.append(m.description.lower())
    return " ".join(parts)


def find_hamiltonian(graph: PhysicsGraphExtraction) -> Optional[EquationNode]:
    """Find the equation with equation_type='hamiltonian'."""
    for eq in graph.standard_equations:
        if eq.equation_type == "hamiltonian":
            return eq
    # Fallback: look for equation with "hamiltonian" in the name
    for eq in graph.standard_equations:
        if "hamiltonian" in eq.name.lower():
            return eq
    return None


def extract_lattice(graph: PhysicsGraphExtraction) -> Tuple[LatticeSpec, List[str]]:
    """Extract lattice specification from the graph. Returns (spec, notes)."""
    notes = []
    all_text = _collect_text(graph)

    # Match geometry
    geometry = None
    for keyword, geom in LATTICE_KEYWORDS.items():
        if keyword in all_text:
            geometry = geom
            break

    if geometry is None:
        geometry = LatticeGeometry.square
        notes.append("No lattice geometry found in graph; defaulting to square lattice")

    # Lookup properties
    dim, coord, sublattices = LATTICE_PROPERTIES[geometry]

    # Override dimension from text
    if "two-dimensional" in all_text or "2d" in all_text or "2-d" in all_text:
        dim = 2
    elif "three-dimensional" in all_text or "3d" in all_text:
        dim = 3
    elif "one-dimensional" in all_text or "1d" in all_text:
        dim = 1

    # Extract boundary conditions
    boundary = BoundaryCondition.periodic  # default
    bc_conditions = []
    for c in graph.required_conditions:
        if c.condition_type == "boundary":
            bc_conditions.append(c.description)
            desc_lower = c.description.lower()
            if "open" in desc_lower:
                boundary = BoundaryCondition.open
            elif "periodic" in desc_lower:
                boundary = BoundaryCondition.periodic
            elif "mixed" in desc_lower:
                boundary = BoundaryCondition.mixed

    lattice_assumptions = [
        a.description for a in graph.implicit_assumptions
        if any(kw in a.description.lower() for kw in [
            "lattice", "neighbor", "nearest", "geometry", "periodic", "boundary",
        ])
    ]

    return LatticeSpec(
        geometry=geometry,
        dimension=dim,
        boundary=boundary,
        coordination_number=coord,
        sublattices=sublattices,
        derived_from_conditions=bc_conditions,
        derived_from_assumptions=lattice_assumptions,
    ), notes


def extract_spin(graph: PhysicsGraphExtraction) -> Tuple[SpinSpec, List[str]]:
    """Extract spin type from the graph. Returns (spec, notes)."""
    notes = []
    all_text = _collect_text(graph)
    hamiltonian = find_hamiltonian(graph)

    # Try keyword matching
    spin_type = None
    for keyword, st in SPIN_KEYWORDS.items():
        if keyword in all_text:
            spin_type = st
            break

    # Try Hamiltonian LaTeX analysis
    if spin_type is None and hamiltonian:
        latex = hamiltonian.latex.lower()
        if "sigma" in latex and ("sigma_i" in latex or "sigma_{" in latex):
            spin_type = SpinType.ising
        elif "cos" in latex and ("theta" in latex or "\\theta" in latex):
            spin_type = SpinType.xy
        elif "\\mathbf{s}" in latex or "\\vec{s}" in latex:
            spin_type = SpinType.heisenberg
        elif "s^{\\alpha}" in latex or "s_i^" in latex:
            spin_type = SpinType.custom

    if spin_type is None:
        spin_type = SpinType.ising
        notes.append("Could not determine spin type; defaulting to Ising")

    num_components, state_space = SPIN_PROPERTIES[spin_type]

    # Check for q-states
    q_states = None
    if spin_type in (SpinType.clock, SpinType.potts):
        # Try to find q value in text
        q_match = re.search(r'(\d+)\s*-?\s*state', all_text)
        if q_match:
            q_states = int(q_match.group(1))
        else:
            q_states = 6  # common default
            notes.append("Clock/Potts model detected but q not specified; defaulting to q=6")

    # Provenance: definition equations
    def_eqs = [eq.name for eq in graph.standard_equations if eq.equation_type == "definition"]

    return SpinSpec(
        spin_type=spin_type,
        num_components=num_components,
        state_space=state_space,
        q_states=q_states,
        derived_from_equations=def_eqs,
    ), notes


def extract_update_rule(graph: PhysicsGraphExtraction) -> Tuple[UpdateRuleSpec, List[str]]:
    """Extract MC update algorithm from method nodes. Returns (spec, notes)."""
    notes = []
    algorithm = None
    source_methods = []

    for method in graph.methods:
        if method.method_type == "simulation":
            source_methods.append(method.name)
            method_text = (method.name + " " + method.description).lower()
            for keyword, alg in ALGORITHM_KEYWORDS.items():
                if keyword in method_text:
                    algorithm = alg
                    break
            if algorithm:
                break

    if algorithm is None:
        algorithm = UpdateAlgorithm.metropolis
        notes.append("No specific MC algorithm identified; defaulting to Metropolis")

    # Determine cluster capability from spin type and interaction
    # (will be refined after we know the full context)
    cluster_capable = algorithm in (UpdateAlgorithm.wolff, UpdateAlgorithm.swendsen_wang)

    # Default proposal description based on algorithm
    proposals = {
        UpdateAlgorithm.metropolis: "Pick random site, propose new state, accept with min(1, exp(-beta*dE))",
        UpdateAlgorithm.wolff: "Grow cluster from random seed by adding aligned neighbors with probability 1-exp(-2*beta*J), flip cluster",
        UpdateAlgorithm.swendsen_wang: "Build all clusters via bond percolation, flip each cluster independently",
        UpdateAlgorithm.heatbath: "Pick random site, sample new state from local Boltzmann distribution",
        UpdateAlgorithm.overrelaxation: "Reflect spin about local field direction (microcanonical)",
        UpdateAlgorithm.parallel_tempering: "Run replicas at different temperatures, propose swaps between adjacent temperatures",
        UpdateAlgorithm.hybrid: "Combine Metropolis sweeps with cluster or overrelaxation updates",
        UpdateAlgorithm.worm: "Pick active defect, pick uniform neighbor, flip edge, accept with min(1, x * n^dc). Sweep until Eulerian return.",
        UpdateAlgorithm.worm_lr: "Pick active defect, weighted neighbor via Walker alias, flip edge with MH correction W_w/W_z. Degree <= 2 constraint.",
    }

    return UpdateRuleSpec(
        algorithm=algorithm,
        proposal_description=proposals.get(algorithm, "Standard MC update"),
        acceptance_criterion="metropolis" if algorithm == UpdateAlgorithm.metropolis else algorithm.value,
        cluster_capable=cluster_capable,
        derived_from_methods=source_methods,
    ), notes


def extract_critical_values(graph: PhysicsGraphExtraction) -> List[dict]:
    """Extract critical parameter values from condition nodes."""
    critical = []
    for c in graph.required_conditions:
        if c.condition_type == "critical_value":
            critical.append({
                "description": c.description,
                "value": c.value,
            })
    return critical


def extract_interaction_type(graph: PhysicsGraphExtraction) -> Tuple[InteractionType, bool, List[str]]:
    """Determine interaction type and bond-dependence. Returns (type, bond_dependent, notes)."""
    notes = []
    all_text = _collect_text(graph)
    hamiltonian = find_hamiltonian(graph)

    bond_dependent = False
    interaction = InteractionType.nearest_neighbor  # default

    # Check assumptions for interaction range
    for a in graph.implicit_assumptions:
        desc = a.description.lower()
        # Check more specific patterns first to avoid substring false matches
        if "next-nearest" in desc or "second neighbor" in desc:
            interaction = InteractionType.next_nearest_neighbor
        elif "long-range" in desc or "long range" in desc:
            interaction = InteractionType.long_range
        elif "nearest-neighbor" in desc or "nearest neighbor" in desc:
            interaction = InteractionType.nearest_neighbor

    # Check for bond-dependent interactions (Kitaev, Gamma models)
    if hamiltonian:
        latex = hamiltonian.latex
        if any(kw in latex for kw in ["\\alpha", "\\beta", "\\gamma", "^{\\alpha}"]):
            if "bond" in all_text or "kitaev" in all_text or "gamma" in all_text:
                interaction = InteractionType.anisotropic_bond
                bond_dependent = True

    return interaction, bond_dependent, notes


def serialize_graph_for_prompt(graph: PhysicsGraphExtraction) -> str:
    """Serialize graph nodes into structured text for the LLM prompt."""
    lines = [f"Target concept: {graph.target_concept_node}\n"]

    lines.append("=== EQUATIONS ===")
    for eq in graph.standard_equations:
        lines.append(f"- [{eq.equation_type}] {eq.name}: {eq.latex}")
        if eq.derived_from:
            lines.append(f"  Derived from: {', '.join(eq.derived_from)}")

    lines.append("\n=== ASSUMPTIONS ===")
    for a in graph.implicit_assumptions:
        lines.append(f"- [{a.assumption_type}] {a.description}")
        if a.applies_to:
            lines.append(f"  Applies to: {', '.join(a.applies_to)}")

    lines.append("\n=== CONDITIONS ===")
    for c in graph.required_conditions:
        val = f" = {c.value}" if c.value else ""
        lines.append(f"- [{c.condition_type}] {c.description}{val}")

    lines.append("\n=== METHODS ===")
    for m in graph.methods:
        lines.append(f"- [{m.method_type}] {m.name}: {m.description}")

    return "\n".join(lines)


# ============================================================
# Phase 2: LLM-assisted completion
# ============================================================

# Pydantic model for the LLM-only fields
from pydantic import BaseModel, Field as PydanticField


class _BlueprintLLMOutput(BaseModel):
    """Fields that require LLM interpretation of the knowledge graph."""
    model_summary: str = PydanticField(description="One-paragraph model description")
    energy_function_pseudocode: str = PydanticField(
        description="Unambiguous pseudocode for computing E(config) from the Hamiltonian, "
        "implementable with explicit for-loops over numpy arrays (numba-compatible)"
    )
    coupling_parameters: List[CouplingParameter] = PydanticField(
        default_factory=list,
        description="All coupling constants in the Hamiltonian with names, LaTeX, and roles",
    )
    observables: List[ObservableSpec] = PydanticField(
        description="All measurable quantities with name, symbol, LaTeX formula, and pseudocode"
    )
    parameter_sweeps: List[ParameterSweep] = PydanticField(
        description="Parameters to sweep with ranges as numpy expressions"
    )
    compilation_notes: List[str] = PydanticField(
        default_factory=list,
        description="Any ambiguities, gaps, or decisions in the compilation",
    )


COMPILE_SYSTEM_PROMPT = """You are a physics simulation architect.
You are given a structured knowledge graph extracted from a physics paper or model design.
Your job is to translate the graph into precise simulation specifications.

RULES:
1. The energy pseudocode must be implementable in Python with numpy arrays and explicit for-loops
   (suitable for numba JIT compilation). Each line should map to a concrete operation on arrays or scalars.
2. Observable pseudocode must compute from a spin configuration array.
3. You must ONLY use equations and parameters from the provided graph.
4. If the graph lacks information for a field, add a note to compilation_notes.
5. Parameter sweep ranges should center on known critical values.
6. For Ising models: energy pseudocode should use sigma_i * sigma_j products.
   For XY models: use cos(theta_i - theta_j).
   For vector models: use dot products S_i . S_j.
"""

COMPILE_USER_PROMPT = """## KNOWLEDGE GRAPH DATA:
{graph_summary}

## DETERMINISTIC EXTRACTIONS (already done):
- Lattice: {lattice_geometry}, {dimension}D, {boundary} BC, coordination={coord}
- Spin type: {spin_type}, {num_components} components, state space: {state_space}
- Hamiltonian equation: {hamiltonian_latex}
- Update algorithm: {algorithm}
- Known critical values: {critical_values}

## TASK:
Fill in:
1. model_summary: one-paragraph description
2. energy_function_pseudocode: translate the Hamiltonian into step-by-step numpy pseudocode
3. coupling_parameters: list all coupling constants
4. observables: all measurable quantities (energy/site, magnetization, specific heat, susceptibility, plus any model-specific order parameters)
5. parameter_sweeps: what to sweep and over what range (use numpy expressions)
6. compilation_notes: any gaps or ambiguities
"""


def _llm_complete_blueprint(
    graph: PhysicsGraphExtraction,
    lattice: LatticeSpec,
    spin: SpinSpec,
    hamiltonian: Optional[EquationNode],
    critical_values: List[dict],
    client: Optional[LLMClient] = None,
) -> _BlueprintLLMOutput:
    """Use LLM to fill the fields that need physics interpretation."""
    if client is None:
        client = LLMClient()

    graph_summary = serialize_graph_for_prompt(graph)

    cv_str = ", ".join(
        f"{cv['description']}: {cv['value']}" for cv in critical_values
    ) if critical_values else "none known"

    user_prompt = COMPILE_USER_PROMPT.format(
        graph_summary=graph_summary,
        lattice_geometry=lattice.geometry.value,
        dimension=lattice.dimension,
        boundary=lattice.boundary.value,
        coord=lattice.coordination_number,
        spin_type=spin.spin_type.value,
        num_components=spin.num_components,
        state_space=spin.state_space,
        hamiltonian_latex=hamiltonian.latex if hamiltonian else "NOT FOUND",
        algorithm="metropolis",
        critical_values=cv_str,
    )

    response = client.beta.chat.completions.parse(
        model=COMPILER_MODEL,
        temperature=COMPILER_TEMPERATURE,
        messages=[
            {"role": "system", "content": COMPILE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=_BlueprintLLMOutput,
    )

    result = response.choices[0].message.parsed
    if result is None:
        raise RuntimeError("Blueprint LLM compilation failed")
    return result


# ============================================================
# Main compiler entry point
# ============================================================

def compile_blueprint(
    graph: PhysicsGraphExtraction,
    retrieved_context: str = "",
    client: Optional[LLMClient] = None,
) -> SimulationBlueprint:
    """Compile a PhysicsGraphExtraction into a SimulationBlueprint.

    Phase 1: Deterministic extraction (no LLM calls).
    Phase 2: LLM-assisted interpretation (one structured call).

    Args:
        graph: The source knowledge graph.
        retrieved_context: Optional reference context for validation.
        client: Optional LLMClient (for testing/injection).

    Returns:
        A fully specified SimulationBlueprint.
    """
    all_notes = []

    # Phase 1: Deterministic
    hamiltonian = find_hamiltonian(graph)
    if not hamiltonian:
        all_notes.append("WARNING: No hamiltonian equation found in graph")

    lattice, lattice_notes = extract_lattice(graph)
    all_notes.extend(lattice_notes)

    spin, spin_notes = extract_spin(graph)
    all_notes.extend(spin_notes)

    update_rule, update_notes = extract_update_rule(graph)
    all_notes.extend(update_notes)

    interaction_type, bond_dependent, interaction_notes = extract_interaction_type(graph)
    all_notes.extend(interaction_notes)

    critical_values = extract_critical_values(graph)

    # ── Loop model fast-path: skip LLM, fill deterministically ────
    if spin.spin_type == SpinType.loop_model:
        # Auto-select worm algorithm based on interaction type
        if interaction_type == InteractionType.long_range:
            update_rule.algorithm = UpdateAlgorithm.worm_lr
            update_rule.proposal_description = (
                "Pick active defect, weighted neighbor via Walker alias, "
                "flip edge with MH correction W_w/W_z. Degree <= 2 constraint."
            )
        else:
            update_rule.algorithm = UpdateAlgorithm.worm
            update_rule.proposal_description = (
                "Pick active defect, pick uniform neighbor, flip edge, "
                "accept with min(1, x * n^dc). Sweep until Eulerian return."
            )

        # Extract n (loop fugacity) and sigma from graph text
        loop_n = 1.0
        lr_sigma = None
        all_text_raw = _collect_text(graph)
        n_match = re.search(r'n\s*=\s*([\d.]+)', all_text_raw)
        if n_match:
            loop_n = float(n_match.group(1))
        sigma_match = re.search(r'sigma\s*=\s*([\d.]+)', all_text_raw)
        if not sigma_match:
            sigma_match = re.search(r'\\sigma\s*=\s*([\d.]+)', all_text_raw)
        if sigma_match:
            lr_sigma = float(sigma_match.group(1))
        if interaction_type == InteractionType.long_range and lr_sigma is None:
            lr_sigma = 1.5
            all_notes.append("Long-range sigma not specified; defaulting to 1.5")

        # Build loop model blueprint without LLM
        from physicsrag.blueprint import CouplingParameter, ObservableSpec, ParameterSweep
        energy = EnergySpec(
            hamiltonian_latex=r"Z = \sum_{A \in \mathrm{Euler}(G)} x^{|A|}\, n^{c(A)}",
            hamiltonian_name="O(n) loop model partition function",
            interaction_type=interaction_type,
            bond_dependent=False,
            energy_function_pseudocode="Loop model: no Hamiltonian. Weight = x^|A| * n^{c(A)} over Eulerian subgraphs.",
            coupling_parameters=[
                CouplingParameter(name="x", latex="x", role="bond weight", default_value="1.0"),
                CouplingParameter(name="n", latex="n", role="loop fugacity", default_value=str(loop_n)),
            ],
        )
        observables = [
            ObservableSpec(name="bond count", symbol="|A|", formula_latex=r"\sum_e A_e",
                          formula_pseudocode="sum(edge_config)"),
            ObservableSpec(name="bond density", symbol="|A|/E", formula_latex=r"|A|/|E|",
                          formula_pseudocode="sum(edge_config) / num_edges"),
            ObservableSpec(name="return time", symbol="T", formula_latex=r"T_{\mathrm{return}}",
                          formula_pseudocode="steps from defect creation to Eulerian return"),
        ]
        sweeps = [
            ParameterSweep(parameter_name="x", sweep_values="np.linspace(0.1, 3.0, 20)",
                           critical_value="x_c = 1/sqrt(2+sqrt(2)) ≈ 0.5412 for n=1 honeycomb"),
        ]

        return SimulationBlueprint(
            model_name=graph.target_concept_node,
            model_summary=f"O(n) loop model with n={loop_n} on {lattice.geometry.value} lattice. "
                          f"Worm Monte Carlo sampling of Eulerian subgraphs with non-intersecting loop constraint (degree ≤ 2)."
                          + (f" Long-range interactions J(r) ~ 1/r^{{2+{lr_sigma}}}." if lr_sigma else ""),
            lattice=lattice,
            spin=spin,
            energy=energy,
            update_rule=update_rule,
            observables=observables,
            parameter_sweeps=sweeps,
            simulation_params=SimulationParameters(),
            source_graph_concept=graph.target_concept_node,
            compilation_notes=all_notes,
            loop_fugacity=loop_n,
            lr_sigma=lr_sigma,
        )

    # Refine cluster capability based on spin type and interaction
    if spin.spin_type == SpinType.custom or bond_dependent:
        update_rule.cluster_capable = False
        update_rule.cluster_notes = (
            "Bond-dependent or custom interactions break symmetries needed for cluster algorithms"
        )
    elif spin.spin_type in (SpinType.ising, SpinType.xy, SpinType.heisenberg):
        if interaction_type == InteractionType.nearest_neighbor:
            update_rule.cluster_capable = True

    # Phase 2: LLM-assisted
    llm_result = _llm_complete_blueprint(
        graph=graph,
        lattice=lattice,
        spin=spin,
        hamiltonian=hamiltonian,
        critical_values=critical_values,
        client=client,
    )
    all_notes.extend(llm_result.compilation_notes)

    # Merge into final blueprint
    energy = EnergySpec(
        hamiltonian_latex=hamiltonian.latex if hamiltonian else "NOT FOUND",
        hamiltonian_name=hamiltonian.name if hamiltonian else graph.target_concept_node,
        interaction_type=interaction_type,
        bond_dependent=bond_dependent,
        energy_function_pseudocode=llm_result.energy_function_pseudocode,
        coupling_parameters=llm_result.coupling_parameters,
        derived_from_equations=[hamiltonian.name] if hamiltonian else [],
        derived_from_assumptions=[
            a.description for a in graph.implicit_assumptions
            if hamiltonian and hamiltonian.name in a.applies_to
        ],
    )

    return SimulationBlueprint(
        model_name=graph.target_concept_node,
        model_summary=llm_result.model_summary,
        lattice=lattice,
        spin=spin,
        energy=energy,
        update_rule=update_rule,
        observables=llm_result.observables,
        parameter_sweeps=llm_result.parameter_sweeps,
        simulation_params=SimulationParameters(),
        source_graph_concept=graph.target_concept_node,
        compilation_notes=all_notes,
    )
