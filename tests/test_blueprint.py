"""
Unit tests for blueprint.py — SimulationBlueprint schema and sub-models.
"""

import json
import unittest

from pydantic import ValidationError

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_lattice(**overrides) -> LatticeSpec:
    defaults = dict(
        geometry=LatticeGeometry.square,
        dimension=2,
        boundary=BoundaryCondition.periodic,
        coordination_number=4,
    )
    defaults.update(overrides)
    return LatticeSpec(**defaults)


def make_spin(**overrides) -> SpinSpec:
    defaults = dict(
        spin_type=SpinType.ising,
        num_components=1,
        state_space="S_i in {-1, +1}",
    )
    defaults.update(overrides)
    return SpinSpec(**defaults)


def make_energy(**overrides) -> EnergySpec:
    defaults = dict(
        hamiltonian_latex=r"H = -J \sum_{\langle ij \rangle} \sigma_i \sigma_j",
        hamiltonian_name="Ising Hamiltonian",
        interaction_type=InteractionType.nearest_neighbor,
        energy_function_pseudocode="E = -J * sum(sigma[i] * sigma[nn] for i, nn in neighbors)",
    )
    defaults.update(overrides)
    return EnergySpec(**defaults)


def make_update_rule(**overrides) -> UpdateRuleSpec:
    defaults = dict(
        algorithm=UpdateAlgorithm.metropolis,
        proposal_description="Pick random site, flip spin, accept with min(1, exp(-beta*dE))",
    )
    defaults.update(overrides)
    return UpdateRuleSpec(**defaults)


def make_observable(**overrides) -> ObservableSpec:
    defaults = dict(
        name="magnetization",
        symbol="M",
        formula_latex=r"M = \frac{1}{N} \sum_i \sigma_i",
        formula_pseudocode="M = np.mean(spins)",
    )
    defaults.update(overrides)
    return ObservableSpec(**defaults)


def make_parameter_sweep(**overrides) -> ParameterSweep:
    defaults = dict(
        parameter_name="temperature",
        sweep_values="np.linspace(0.5, 5.0, 50)",
    )
    defaults.update(overrides)
    return ParameterSweep(**defaults)


def make_blueprint(**overrides) -> SimulationBlueprint:
    defaults = dict(
        model_name="2D Ising Model",
        model_summary="Classical Ising model on a square lattice.",
        lattice=make_lattice(),
        spin=make_spin(),
        energy=make_energy(),
        update_rule=make_update_rule(),
        observables=[make_observable()],
        parameter_sweeps=[make_parameter_sweep()],
        source_graph_concept="2D Ising Model",
    )
    defaults.update(overrides)
    return SimulationBlueprint(**defaults)


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------

class TestEnums(unittest.TestCase):

    def test_spin_type_values(self):
        expected = {"ising", "xy", "heisenberg", "clock", "potts", "custom", "loop_model"}
        actual = {e.value for e in SpinType}
        self.assertEqual(actual, expected)

    def test_lattice_geometry_values(self):
        expected = {"square", "triangular", "honeycomb", "kagome", "cubic", "chain", "custom"}
        actual = {e.value for e in LatticeGeometry}
        self.assertEqual(actual, expected)

    def test_boundary_condition_values(self):
        expected = {"periodic", "open", "mixed"}
        actual = {e.value for e in BoundaryCondition}
        self.assertEqual(actual, expected)

    def test_interaction_type_values(self):
        expected = {"nearest_neighbor", "next_nearest_neighbor", "long_range", "anisotropic_bond"}
        actual = {e.value for e in InteractionType}
        self.assertEqual(actual, expected)

    def test_update_algorithm_values(self):
        expected = {"metropolis", "wolff", "swendsen_wang", "heatbath", "overrelaxation", "parallel_tempering", "hybrid", "worm", "worm_lr"}
        actual = {e.value for e in UpdateAlgorithm}
        self.assertEqual(actual, expected)

    def test_enums_are_str_subclass(self):
        """All enums inherit from str so they serialize as strings."""
        self.assertIsInstance(SpinType.ising, str)
        self.assertIsInstance(LatticeGeometry.square, str)
        self.assertIsInstance(BoundaryCondition.periodic, str)
        self.assertIsInstance(InteractionType.nearest_neighbor, str)
        self.assertIsInstance(UpdateAlgorithm.metropolis, str)


# ---------------------------------------------------------------------------
# LatticeSpec
# ---------------------------------------------------------------------------

class TestLatticeSpec(unittest.TestCase):

    def test_valid_square(self):
        lattice = make_lattice()
        self.assertEqual(lattice.geometry, LatticeGeometry.square)
        self.assertEqual(lattice.dimension, 2)
        self.assertEqual(lattice.boundary, BoundaryCondition.periodic)
        self.assertEqual(lattice.coordination_number, 4)

    def test_defaults(self):
        lattice = LatticeSpec(geometry=LatticeGeometry.chain, dimension=1)
        self.assertEqual(lattice.boundary, BoundaryCondition.periodic)
        self.assertEqual(lattice.sublattices, 1)
        self.assertIsNone(lattice.coordination_number)
        self.assertIsNone(lattice.custom_neighbor_recipe)
        self.assertEqual(lattice.derived_from_conditions, [])
        self.assertEqual(lattice.derived_from_assumptions, [])

    def test_honeycomb_with_sublattices(self):
        lattice = make_lattice(
            geometry=LatticeGeometry.honeycomb,
            coordination_number=3,
            sublattices=2,
        )
        self.assertEqual(lattice.sublattices, 2)
        self.assertEqual(lattice.coordination_number, 3)

    def test_custom_neighbor_recipe(self):
        lattice = make_lattice(
            geometry=LatticeGeometry.custom,
            custom_neighbor_recipe="kagome-like with extra diagonal bonds",
        )
        self.assertIsNotNone(lattice.custom_neighbor_recipe)

    def test_provenance_fields(self):
        lattice = make_lattice(
            derived_from_conditions=["Periodic BC"],
            derived_from_assumptions=["Square lattice geometry"],
        )
        self.assertEqual(lattice.derived_from_conditions, ["Periodic BC"])
        self.assertEqual(lattice.derived_from_assumptions, ["Square lattice geometry"])

    def test_missing_geometry_raises(self):
        with self.assertRaises(ValidationError):
            LatticeSpec(dimension=2)

    def test_missing_dimension_raises(self):
        with self.assertRaises(ValidationError):
            LatticeSpec(geometry=LatticeGeometry.square)


# ---------------------------------------------------------------------------
# SpinSpec
# ---------------------------------------------------------------------------

class TestSpinSpec(unittest.TestCase):

    def test_valid_ising(self):
        spin = make_spin()
        self.assertEqual(spin.spin_type, SpinType.ising)
        self.assertEqual(spin.num_components, 1)
        self.assertEqual(spin.state_space, "S_i in {-1, +1}")

    def test_defaults(self):
        spin = SpinSpec(spin_type=SpinType.xy, num_components=2, state_space="angle")
        self.assertEqual(spin.spin_magnitude, "1")
        self.assertIsNone(spin.q_states)
        self.assertEqual(spin.derived_from_equations, [])

    def test_clock_with_q_states(self):
        spin = make_spin(spin_type=SpinType.clock, num_components=2, q_states=6,
                         state_space="angle theta in {2*pi*k/6}")
        self.assertEqual(spin.q_states, 6)

    def test_potts_with_q_states(self):
        spin = make_spin(spin_type=SpinType.potts, q_states=3,
                         state_space="sigma in {0, 1, 2}")
        self.assertEqual(spin.q_states, 3)

    def test_heisenberg(self):
        spin = make_spin(spin_type=SpinType.heisenberg, num_components=3,
                         state_space="unit vector on S^2")
        self.assertEqual(spin.num_components, 3)

    def test_provenance(self):
        spin = make_spin(derived_from_equations=["Spin definition"])
        self.assertEqual(spin.derived_from_equations, ["Spin definition"])

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            SpinSpec(spin_type=SpinType.ising)


# ---------------------------------------------------------------------------
# CouplingParameter
# ---------------------------------------------------------------------------

class TestCouplingParameter(unittest.TestCase):

    def test_valid(self):
        cp = CouplingParameter(name="J", latex=r"J", role="exchange")
        self.assertEqual(cp.name, "J")
        self.assertEqual(cp.role, "exchange")

    def test_defaults(self):
        cp = CouplingParameter(name="J", latex="J", role="exchange")
        self.assertIsNone(cp.default_value)
        self.assertIsNone(cp.sweep_range)

    def test_with_value_and_range(self):
        cp = CouplingParameter(
            name="J", latex="J", role="exchange",
            default_value="1.0", sweep_range="[0.5, 2.0]",
        )
        self.assertEqual(cp.default_value, "1.0")
        self.assertEqual(cp.sweep_range, "[0.5, 2.0]")

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            CouplingParameter(name="J")


# ---------------------------------------------------------------------------
# EnergySpec
# ---------------------------------------------------------------------------

class TestEnergySpec(unittest.TestCase):

    def test_valid(self):
        energy = make_energy()
        self.assertIn("Ising", energy.hamiltonian_name)
        self.assertEqual(energy.interaction_type, InteractionType.nearest_neighbor)
        self.assertFalse(energy.bond_dependent)

    def test_defaults(self):
        energy = make_energy()
        self.assertFalse(energy.bond_dependent)
        self.assertEqual(energy.coupling_parameters, [])
        self.assertEqual(energy.derived_from_equations, [])
        self.assertEqual(energy.derived_from_assumptions, [])

    def test_with_couplings(self):
        cp = CouplingParameter(name="J", latex="J", role="exchange", default_value="1.0")
        energy = make_energy(coupling_parameters=[cp])
        self.assertEqual(len(energy.coupling_parameters), 1)
        self.assertEqual(energy.coupling_parameters[0].name, "J")

    def test_bond_dependent(self):
        energy = make_energy(
            interaction_type=InteractionType.anisotropic_bond,
            bond_dependent=True,
        )
        self.assertTrue(energy.bond_dependent)
        self.assertEqual(energy.interaction_type, InteractionType.anisotropic_bond)

    def test_provenance(self):
        energy = make_energy(
            derived_from_equations=["Hamiltonian"],
            derived_from_assumptions=["Nearest-neighbor only"],
        )
        self.assertEqual(energy.derived_from_equations, ["Hamiltonian"])

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            EnergySpec(hamiltonian_latex="H=...")


# ---------------------------------------------------------------------------
# UpdateRuleSpec
# ---------------------------------------------------------------------------

class TestUpdateRuleSpec(unittest.TestCase):

    def test_valid_metropolis(self):
        rule = make_update_rule()
        self.assertEqual(rule.algorithm, UpdateAlgorithm.metropolis)

    def test_defaults(self):
        rule = make_update_rule()
        self.assertEqual(rule.acceptance_criterion, "metropolis")
        self.assertFalse(rule.cluster_capable)
        self.assertIsNone(rule.cluster_notes)
        self.assertEqual(rule.derived_from_methods, [])

    def test_wolff_cluster(self):
        rule = make_update_rule(
            algorithm=UpdateAlgorithm.wolff,
            cluster_capable=True,
            cluster_notes="Wolff single-cluster for Z2 symmetry",
        )
        self.assertTrue(rule.cluster_capable)
        self.assertIsNotNone(rule.cluster_notes)

    def test_provenance(self):
        rule = make_update_rule(derived_from_methods=["Monte Carlo simulation"])
        self.assertEqual(rule.derived_from_methods, ["Monte Carlo simulation"])

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            UpdateRuleSpec(algorithm=UpdateAlgorithm.metropolis)


# ---------------------------------------------------------------------------
# ObservableSpec
# ---------------------------------------------------------------------------

class TestObservableSpec(unittest.TestCase):

    def test_valid_primary(self):
        obs = make_observable()
        self.assertEqual(obs.name, "magnetization")
        self.assertEqual(obs.symbol, "M")
        self.assertTrue(obs.is_primary)

    def test_defaults(self):
        obs = make_observable()
        self.assertTrue(obs.is_primary)
        self.assertIsNone(obs.derived_from_observable)
        self.assertEqual(obs.derived_from_equations, [])

    def test_derived_observable(self):
        obs = make_observable(
            name="susceptibility",
            symbol="chi",
            formula_latex=r"\chi = \beta N (\langle M^2 \rangle - \langle M \rangle^2)",
            formula_pseudocode="chi = beta * N * (mean(M**2) - mean(M)**2)",
            is_primary=False,
            derived_from_observable="magnetization",
        )
        self.assertFalse(obs.is_primary)
        self.assertEqual(obs.derived_from_observable, "magnetization")

    def test_provenance(self):
        obs = make_observable(derived_from_equations=["Magnetization definition"])
        self.assertEqual(obs.derived_from_equations, ["Magnetization definition"])

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            ObservableSpec(name="M")


# ---------------------------------------------------------------------------
# ParameterSweep
# ---------------------------------------------------------------------------

class TestParameterSweep(unittest.TestCase):

    def test_valid(self):
        sweep = make_parameter_sweep()
        self.assertEqual(sweep.parameter_name, "temperature")

    def test_defaults(self):
        sweep = make_parameter_sweep()
        self.assertIsNone(sweep.critical_value)
        self.assertEqual(sweep.derived_from_conditions, [])

    def test_with_critical_value(self):
        sweep = make_parameter_sweep(critical_value="T_c = 2.269")
        self.assertEqual(sweep.critical_value, "T_c = 2.269")

    def test_provenance(self):
        sweep = make_parameter_sweep(
            derived_from_conditions=["Critical temperature"],
        )
        self.assertEqual(sweep.derived_from_conditions, ["Critical temperature"])

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            ParameterSweep(parameter_name="T")


# ---------------------------------------------------------------------------
# SimulationParameters
# ---------------------------------------------------------------------------

class TestSimulationParameters(unittest.TestCase):

    def test_defaults(self):
        params = SimulationParameters()
        self.assertEqual(params.system_sizes, [16, 32, 64])
        self.assertEqual(params.equilibration_sweeps, 10000)
        self.assertEqual(params.measurement_sweeps, 50000)
        self.assertEqual(params.num_bins, 10)
        self.assertIsNone(params.random_seed)

    def test_custom_values(self):
        params = SimulationParameters(
            system_sizes=[8, 16],
            equilibration_sweeps=5000,
            measurement_sweeps=20000,
            num_bins=5,
            random_seed=42,
        )
        self.assertEqual(params.system_sizes, [8, 16])
        self.assertEqual(params.random_seed, 42)


# ---------------------------------------------------------------------------
# SimulationBlueprint
# ---------------------------------------------------------------------------

class TestSimulationBlueprint(unittest.TestCase):

    def test_valid_ising(self):
        bp = make_blueprint()
        self.assertEqual(bp.model_name, "2D Ising Model")
        self.assertEqual(bp.source_graph_concept, "2D Ising Model")

    def test_defaults(self):
        bp = make_blueprint()
        self.assertIsInstance(bp.simulation_params, SimulationParameters)
        self.assertEqual(bp.compilation_notes, [])

    def test_with_compilation_notes(self):
        bp = make_blueprint(
            compilation_notes=["No critical value found", "Defaulting to Metropolis"],
        )
        self.assertEqual(len(bp.compilation_notes), 2)

    def test_multiple_observables(self):
        obs = [
            make_observable(),
            make_observable(name="energy", symbol="E",
                            formula_latex="E = H/N",
                            formula_pseudocode="E = total_energy / N"),
        ]
        bp = make_blueprint(observables=obs)
        self.assertEqual(len(bp.observables), 2)

    def test_multiple_sweeps(self):
        sweeps = [
            make_parameter_sweep(),
            make_parameter_sweep(parameter_name="field", sweep_values="np.linspace(-2, 2, 20)"),
        ]
        bp = make_blueprint(parameter_sweeps=sweeps)
        self.assertEqual(len(bp.parameter_sweeps), 2)

    def test_custom_sim_params(self):
        bp = make_blueprint(
            simulation_params=SimulationParameters(system_sizes=[8], equilibration_sweeps=1000),
        )
        self.assertEqual(bp.simulation_params.system_sizes, [8])

    def test_serialization_roundtrip(self):
        bp = make_blueprint()
        json_str = bp.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["model_name"], "2D Ising Model")
        self.assertIn("lattice", parsed)
        self.assertIn("spin", parsed)
        self.assertIn("energy", parsed)
        self.assertIn("update_rule", parsed)
        self.assertIn("observables", parsed)
        self.assertIn("parameter_sweeps", parsed)
        self.assertEqual(parsed["lattice"]["geometry"], "square")
        self.assertEqual(parsed["spin"]["spin_type"], "ising")
        self.assertEqual(parsed["energy"]["interaction_type"], "nearest_neighbor")
        self.assertEqual(parsed["update_rule"]["algorithm"], "metropolis")

    def test_deserialization(self):
        bp = make_blueprint()
        json_str = bp.model_dump_json()
        bp2 = SimulationBlueprint.model_validate_json(json_str)
        self.assertEqual(bp2.model_name, bp.model_name)
        self.assertEqual(bp2.lattice.geometry, bp.lattice.geometry)
        self.assertEqual(bp2.spin.spin_type, bp.spin.spin_type)

    def test_missing_required_raises(self):
        with self.assertRaises(ValidationError):
            SimulationBlueprint(model_name="X")

    def test_xy_model_blueprint(self):
        """Full XY model blueprint validates correctly."""
        bp = make_blueprint(
            model_name="2D XY Model",
            spin=make_spin(spin_type=SpinType.xy, num_components=2,
                           state_space="angle theta in [0, 2*pi)"),
            energy=make_energy(
                hamiltonian_latex=r"H = -J \sum_{\langle ij \rangle} \cos(\theta_i - \theta_j)",
                hamiltonian_name="XY Hamiltonian",
                energy_function_pseudocode="E = -J * sum(cos(theta[i] - theta[nn]) for i, nn)",
            ),
            observables=[
                make_observable(
                    name="magnetization",
                    symbol="M",
                    formula_latex=r"M = |\frac{1}{N} \sum_i e^{i\theta_i}|",
                    formula_pseudocode="M = abs(np.mean(np.exp(1j*theta)))",
                ),
            ],
            source_graph_concept="2D XY Model",
        )
        self.assertEqual(bp.spin.spin_type, SpinType.xy)
        self.assertEqual(bp.spin.num_components, 2)

    def test_kitaev_model_blueprint(self):
        """Bond-dependent Kitaev model validates correctly."""
        bp = make_blueprint(
            model_name="Kitaev Model on Honeycomb",
            lattice=make_lattice(
                geometry=LatticeGeometry.honeycomb,
                coordination_number=3,
                sublattices=2,
            ),
            spin=make_spin(spin_type=SpinType.custom, num_components=3,
                           state_space="unit vector S on S^2"),
            energy=make_energy(
                interaction_type=InteractionType.anisotropic_bond,
                bond_dependent=True,
                hamiltonian_name="Kitaev Hamiltonian",
            ),
            source_graph_concept="Kitaev Model",
        )
        self.assertTrue(bp.energy.bond_dependent)
        self.assertEqual(bp.lattice.sublattices, 2)


if __name__ == "__main__":
    unittest.main()
