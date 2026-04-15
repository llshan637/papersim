"""SimulationBlueprint: intermediate representation between a
PhysicsGraphExtraction and runnable Monte Carlo simulation code.

Every field is either deterministically extracted from the knowledge graph
or filled by a focused LLM call grounded in graph data. Provenance fields
trace each decision back to the source graph nodes.
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


# ============================================================
# Enumerated types for deterministic matching
# ============================================================

class SpinType(str, Enum):
    ising = "ising"
    xy = "xy"
    heisenberg = "heisenberg"
    clock = "clock"
    potts = "potts"
    loop_model = "loop_model"
    custom = "custom"


class LatticeGeometry(str, Enum):
    square = "square"
    triangular = "triangular"
    honeycomb = "honeycomb"
    kagome = "kagome"
    cubic = "cubic"
    chain = "chain"
    custom = "custom"


class BoundaryCondition(str, Enum):
    periodic = "periodic"
    open = "open"
    mixed = "mixed"


class InteractionType(str, Enum):
    nearest_neighbor = "nearest_neighbor"
    next_nearest_neighbor = "next_nearest_neighbor"
    long_range = "long_range"
    anisotropic_bond = "anisotropic_bond"


class UpdateAlgorithm(str, Enum):
    metropolis = "metropolis"
    wolff = "wolff"
    swendsen_wang = "swendsen_wang"
    heatbath = "heatbath"
    overrelaxation = "overrelaxation"
    parallel_tempering = "parallel_tempering"
    hybrid = "hybrid"
    worm = "worm"
    worm_lr = "worm_lr"


# ============================================================
# Blueprint sub-models
# ============================================================

class LatticeSpec(BaseModel):
    """Lattice geometry and structure for the simulation."""
    geometry: LatticeGeometry = Field(description="Lattice type")
    dimension: int = Field(description="Spatial dimension (1, 2, or 3)")
    boundary: BoundaryCondition = Field(
        default=BoundaryCondition.periodic,
        description="Boundary conditions",
    )
    coordination_number: Optional[int] = Field(
        default=None,
        description="Nearest neighbors per site (4 for square, 3 for honeycomb, etc.)",
    )
    sublattices: int = Field(default=1, description="Sublattices in unit cell")
    custom_neighbor_recipe: Optional[str] = Field(
        default=None,
        description="For custom lattices: how to build neighbor lists",
    )
    # Provenance
    derived_from_conditions: List[str] = Field(default_factory=list)
    derived_from_assumptions: List[str] = Field(default_factory=list)


class SpinSpec(BaseModel):
    """Spin degrees of freedom at each lattice site."""
    spin_type: SpinType = Field(description="Category of spin variable")
    num_components: int = Field(
        description="Dimensionality of spin (1=Ising, 2=XY, 3=Heisenberg)",
    )
    state_space: str = Field(
        description="Concrete state space: '{-1, +1}', 'angle in [0, 2*pi)', etc.",
    )
    spin_magnitude: str = Field(default="1", description="Spin magnitude S")
    q_states: Optional[int] = Field(
        default=None,
        description="For clock/Potts: number of discrete states",
    )
    # Provenance
    derived_from_equations: List[str] = Field(default_factory=list)


class CouplingParameter(BaseModel):
    """A coupling constant or parameter in the Hamiltonian."""
    name: str = Field(description="Symbol: 'J', 'Gamma', 'H'")
    latex: str = Field(description="LaTeX: r'\\Gamma'")
    role: str = Field(
        description="What it controls: 'exchange', 'anisotropy', 'external_field'",
    )
    default_value: Optional[str] = Field(default=None, description="Default numerical value")
    sweep_range: Optional[str] = Field(default=None, description="Range to sweep")


class EnergySpec(BaseModel):
    """Hamiltonian / energy function specification."""
    hamiltonian_latex: str = Field(description="Full Hamiltonian in LaTeX")
    hamiltonian_name: str = Field(description="Short name for the Hamiltonian")
    interaction_type: InteractionType = Field(description="Primary interaction topology")
    bond_dependent: bool = Field(
        default=False,
        description="Whether interaction matrix depends on bond direction",
    )
    energy_function_pseudocode: str = Field(
        description="Unambiguous pseudocode for computing E(config), "
        "directly implementable with numpy arrays and numba-compatible explicit loops",
    )
    coupling_parameters: List[CouplingParameter] = Field(default_factory=list)
    # Provenance
    derived_from_equations: List[str] = Field(default_factory=list)
    derived_from_assumptions: List[str] = Field(default_factory=list)


class UpdateRuleSpec(BaseModel):
    """Monte Carlo update algorithm specification."""
    algorithm: UpdateAlgorithm = Field(description="Primary update algorithm")
    proposal_description: str = Field(
        description="How a trial move is proposed and accepted",
    )
    acceptance_criterion: str = Field(
        default="metropolis",
        description="'metropolis', 'heatbath', etc.",
    )
    cluster_capable: bool = Field(
        default=False,
        description="Whether efficient cluster algorithms apply",
    )
    cluster_notes: Optional[str] = Field(
        default=None,
        description="Why cluster is/isn't applicable",
    )
    # Provenance
    derived_from_methods: List[str] = Field(default_factory=list)


class ObservableSpec(BaseModel):
    """A quantity to measure during the simulation."""
    name: str = Field(description="Human name: 'magnetization', 'specific heat'")
    symbol: str = Field(description="Symbol: 'M', 'C_v', 'chi'")
    formula_latex: str = Field(description="LaTeX formula")
    formula_pseudocode: str = Field(
        description="Pseudocode for computing from spin array",
    )
    is_primary: bool = Field(
        default=True,
        description="Primary measurement vs derived (like susceptibility from M)",
    )
    derived_from_observable: Optional[str] = Field(
        default=None,
        description="If derived: which primary observable it comes from",
    )
    # Provenance
    derived_from_equations: List[str] = Field(default_factory=list)


class ParameterSweep(BaseModel):
    """A parameter to sweep during the simulation."""
    parameter_name: str = Field(description="'temperature', 'field', etc.")
    sweep_values: str = Field(
        description="Python expression: 'np.linspace(0.5, 5.0, 50)'",
    )
    critical_value: Optional[str] = Field(
        default=None,
        description="Known critical value: 'T_c = 2.269'",
    )
    # Provenance
    derived_from_conditions: List[str] = Field(default_factory=list)


class SimulationParameters(BaseModel):
    """Numerical parameters for the Monte Carlo run."""
    system_sizes: List[int] = Field(default=[16, 32, 64])
    equilibration_sweeps: int = Field(default=10000)
    measurement_sweeps: int = Field(default=50000)
    num_bins: int = Field(default=10, description="Bins for error analysis")
    random_seed: Optional[int] = Field(default=None)


# ============================================================
# Top-level blueprint
# ============================================================

class SimulationBlueprint(BaseModel):
    """Complete specification for generating a Monte Carlo simulation.

    This is the intermediate representation between the knowledge graph
    (PhysicsGraphExtraction) and runnable Python code. Every field is
    mapped from the graph, so the code generator acts as a pure translator.
    """
    model_name: str = Field(description="Canonical model name")
    model_summary: str = Field(description="One-paragraph description")

    lattice: LatticeSpec
    spin: SpinSpec
    energy: EnergySpec
    update_rule: UpdateRuleSpec
    observables: List[ObservableSpec] = Field(description="All quantities to measure")
    parameter_sweeps: List[ParameterSweep] = Field(description="Parameters to vary")
    simulation_params: SimulationParameters = Field(default_factory=SimulationParameters)

    # Loop model parameters (only used when spin.spin_type == loop_model)
    loop_fugacity: Optional[float] = Field(
        default=None,
        description="Loop fugacity n in Z = Σ x^|A| n^{c(A)}",
    )
    lr_sigma: Optional[float] = Field(
        default=None,
        description="Long-range exponent sigma in J(r) ~ 1/r^{2+sigma}",
    )
    max_degree: int = Field(
        default=2,
        description="Max degree per site for non-intersecting loop constraint",
    )

    # Traceability
    source_graph_concept: str = Field(description="target_concept_node from the graph")
    compilation_notes: List[str] = Field(
        default_factory=list,
        description="Warnings, ambiguities, or decisions made during compilation",
    )
