"""Skill registry: maps physics model types to the correct module stack.

Each skill defines:
  - Which lattice builder to use
  - Which MC algorithm to use
  - Which observables to measure
  - Known exact results for benchmarking

The compiler/codegen layer queries this registry to auto-select the
right modules for a given model description.
"""

from dataclasses import dataclass, field


@dataclass
class ModelSkill:
    """Complete specification of how to simulate a physics model."""
    name: str
    description: str
    # Module paths (importable)
    lattice_builders: list[str]
    algorithms: list[str]
    observables: list[str]
    analysis: list[str]
    # Detection keywords (for compiler auto-routing)
    keywords: list[str]
    # Known exact results for benchmarking
    benchmarks: dict[str, str] = field(default_factory=dict)
    # Default parameters
    defaults: dict[str, object] = field(default_factory=dict)


SKILL_REGISTRY: dict[str, ModelSkill] = {}


def register_skill(skill: ModelSkill):
    SKILL_REGISTRY[skill.name] = skill


def find_skill(text: str) -> ModelSkill | None:
    """Find the best-matching skill for a text description."""
    text_lower = text.lower()
    best_skill = None
    best_score = 0
    for skill in SKILL_REGISTRY.values():
        score = sum(1 for kw in skill.keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_skill = skill
    return best_skill


# ── Register built-in skills ────────────────────────────────────────────

register_skill(ModelSkill(
    name="ising",
    description="Classical Ising model: H = -J sum s_i s_j, s in {-1,+1}",
    lattice_builders=[
        "papersim.lattice.square:build_square",
        "papersim.lattice.honeycomb:build_honeycomb",
        "papersim.lattice.triangular:build_triangular",
        "papersim.lattice.diamond:build_diamond",
        "papersim.lattice.pyrite:build_pyrite",
    ],
    algorithms=[
        "papersim.algorithms.metropolis:ising_sweep",
        "papersim.algorithms.wolff:wolff_sweep",
    ],
    observables=[
        "papersim.observables.spin_obs:ising_magnetization_density",
        "papersim.observables.spin_obs:binder_cumulant",
        "papersim.observables.spin_obs:susceptibility",
        "papersim.observables.spin_obs:specific_heat",
        "papersim.observables.spin_obs:structure_factor_ising",
    ],
    analysis=[
        "papersim.analysis.error:binning_analysis",
        "papersim.analysis.error:jackknife",
        "papersim.analysis.error:autocorrelation_time",
        "papersim.analysis.fss:crossing_point",
        "papersim.analysis.fss:power_law_fit",
        "papersim.analysis.fss:scaling_collapse",
    ],
    keywords=["ising", "spin-1/2", "binary spin", "z_2", "ferromagnet", "antiferromagnet"],
    benchmarks={
        "square_Tc": "2 / ln(1 + sqrt(2)) = 2.2691853...",
        "square_nu": "1.0 (exact, 2D Ising)",
        "square_beta_mag": "1/8 (exact, 2D Ising)",
        "square_gamma": "7/4 (exact, 2D Ising)",
        "honeycomb_Tc": "2 / ln(2 + sqrt(3)) = 1.5186...",
        "triangular_Tc": "4 / ln(3) = 3.6410...",
        "diamond_Tc": "2.7044 (3D diamond, series expansion)",
    },
    defaults={"J": 1.0, "algorithm": "wolff"},
))

register_skill(ModelSkill(
    name="potts",
    description="q-state Potts model: H = -J sum delta(s_i, s_j), s in {0..q-1}",
    lattice_builders=[
        "papersim.lattice.square:build_square",
        "papersim.lattice.honeycomb:build_honeycomb",
        "papersim.lattice.triangular:build_triangular",
        "papersim.lattice.diamond:build_diamond",
        "papersim.lattice.pyrite:build_pyrite",
    ],
    algorithms=[
        "papersim.algorithms.metropolis:potts_sweep",
    ],
    observables=[
        "papersim.observables.spin_obs:susceptibility",
        "papersim.observables.spin_obs:specific_heat",
        "papersim.observables.spin_obs:binder_cumulant",
    ],
    analysis=[
        "papersim.analysis.error:binning_analysis",
        "papersim.analysis.error:jackknife",
        "papersim.analysis.fss:crossing_point",
        "papersim.analysis.fss:power_law_fit",
    ],
    keywords=["potts", "q-state potts", "z_q symmetric", "kronecker delta"],
    benchmarks={
        "square_q2_Tc": "Same as Ising: 2.2691853... (q=2 Potts = Ising)",
        "square_q3_Tc": "1 / ln(1 + sqrt(3)) = 0.9950...",
        "square_q4_Tc": "1 / ln(1 + sqrt(4)) = 0.9102... (marginal, log corrections)",
    },
    defaults={"J": 1.0, "q": 3},
))

register_skill(ModelSkill(
    name="clock",
    description="q-state clock model: H = -J sum cos(2*pi*(s_i-s_j)/q), s in {0..q-1}",
    lattice_builders=[
        "papersim.lattice.square:build_square",
        "papersim.lattice.honeycomb:build_honeycomb",
        "papersim.lattice.triangular:build_triangular",
        "papersim.lattice.diamond:build_diamond",
        "papersim.lattice.pyrite:build_pyrite",
    ],
    algorithms=[
        "papersim.algorithms.metropolis:clock_sweep",
    ],
    observables=[
        "papersim.observables.spin_obs:susceptibility",
        "papersim.observables.spin_obs:specific_heat",
        "papersim.observables.spin_obs:binder_cumulant",
    ],
    analysis=[
        "papersim.analysis.error:binning_analysis",
        "papersim.analysis.error:jackknife",
        "papersim.analysis.fss:crossing_point",
        "papersim.analysis.fss:power_law_fit",
    ],
    keywords=["clock model", "clock-model", "q-state clock", "z_q",
              "discrete xy", "discrete planar"],
    benchmarks={
        "square_q6_T_BKT1": "0.701 (lower BKT transition, q=6)",
        "square_q6_T_BKT2": "0.898 (upper BKT transition, q=6)",
        "square_q2_Tc": "Same as Ising: 2.2691853... (q=2 clock = Ising)",
        "square_q4_Tc": "Same as Ising pair: two decoupled Ising models",
    },
    defaults={"J": 1.0, "q": 6},
))

register_skill(ModelSkill(
    name="xy",
    description="Classical XY model: H = -J sum cos(theta_i - theta_j), theta in [0, 2pi)",
    lattice_builders=[
        "papersim.lattice.square:build_square",
        "papersim.lattice.honeycomb:build_honeycomb",
        "papersim.lattice.triangular:build_triangular",
        "papersim.lattice.diamond:build_diamond",
        "papersim.lattice.pyrite:build_pyrite",
    ],
    algorithms=[
        "papersim.algorithms.metropolis:xy_sweep",
    ],
    observables=[
        "papersim.observables.spin_obs:xy_magnetization_density",
        "papersim.observables.spin_obs:susceptibility",
        "papersim.observables.spin_obs:specific_heat",
    ],
    analysis=[
        "papersim.analysis.error:binning_analysis",
        "papersim.analysis.error:jackknife",
        "papersim.analysis.fss:crossing_point",
        "papersim.analysis.fss:power_law_fit",
    ],
    keywords=["xy model", "planar rotor", "u(1)", "bkt", "berezinskii-kosterlitz-thouless",
              "vortex", "continuous spin"],
    benchmarks={
        "square_T_BKT": "0.8929(1) (BKT transition)",
    },
    defaults={"J": 1.0, "delta_max": 3.14159},
))

register_skill(ModelSkill(
    name="loop_model",
    description="O(n) loop model: Z = sum x^|A| n^{c(A)} over Eulerian subgraphs",
    lattice_builders=[
        "papersim.lattice.honeycomb:build_honeycomb",
        "papersim.lattice.long_range:build_long_range_lattice",
    ],
    algorithms=[
        "papersim.algorithms.simple_worm:worm_sweep_until_eulerian",
    ],
    observables=[
        "papersim.observables.spin_obs:specific_heat",
    ],
    analysis=[
        "papersim.analysis.error:binning_analysis",
        "papersim.analysis.error:jackknife",
        "papersim.analysis.fss:crossing_point",
        "papersim.analysis.fss:power_law_fit",
    ],
    keywords=["o(n) loop", "loop model", "eulerian subgraph", "fully packed loop",
              "fpl", "worm algorithm", "loop fugacity"],
    benchmarks={
        "honeycomb_n1_X_loop": "5/8 = 0.625 (exact, Coulomb gas)",
        "honeycomb_fpl_bond_density": "2/3 (exact)",
        "honeycomb_n2_n_l0": "1/9 (exact at FPL)",
        "coulomb_gas_relation": "n = -2cos(pi*g/4)",
    },
    defaults={"n": 1.0, "x": 0.5412},
))
