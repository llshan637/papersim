"""
Unit tests for compiler.py — deterministic extractors and blueprint compilation.

Tests Phase 1 (deterministic) fully and Phase 2 (LLM) with mocked OpenAI client.
"""

import json
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

# Stub dotenv if not available
if "dotenv" not in sys.modules:
    sys.modules["dotenv"] = types.ModuleType("dotenv")
    sys.modules["dotenv"].load_dotenv = MagicMock()

from physicsrag.extract import (
    EquationNode,
    AssumptionNode,
    ConditionNode,
    MethodNode,
    PhysicsGraphExtraction,
)
from physicsrag.blueprint import (
    SpinType,
    LatticeGeometry,
    BoundaryCondition,
    InteractionType,
    UpdateAlgorithm,
    CouplingParameter,
    ObservableSpec,
    ParameterSweep,
)
from physicsrag.compiler import (
    _collect_text,
    find_hamiltonian,
    extract_lattice,
    extract_spin,
    extract_update_rule,
    extract_critical_values,
    extract_interaction_type,
    serialize_graph_for_prompt,
    _BlueprintLLMOutput,
    compile_blueprint,
)


# ---------------------------------------------------------------------------
# Graph factory helpers
# ---------------------------------------------------------------------------

def make_eq(**overrides) -> EquationNode:
    defaults = dict(
        latex=r"H = -J \sum_{\langle ij \rangle} \sigma_i \sigma_j",
        name="Hamiltonian",
        equation_type="hamiltonian",
    )
    defaults.update(overrides)
    return EquationNode(**defaults)


def make_graph(**overrides) -> PhysicsGraphExtraction:
    defaults = dict(
        target_concept_node="2D Ising Model",
        standard_equations=[make_eq()],
        implicit_assumptions=[
            AssumptionNode(description="Nearest-neighbor interactions only"),
        ],
        required_conditions=[
            ConditionNode(
                description="Periodic boundary conditions",
                condition_type="boundary",
                edge_type="[REQUIRES_BC]",
            ),
            ConditionNode(
                description="Square lattice",
                condition_type="constraint",
                edge_type="[REQUIRES_BC]",
            ),
        ],
        methods=[
            MethodNode(
                name="Monte Carlo simulation",
                method_type="simulation",
                description="Metropolis algorithm for thermal sampling",
            ),
        ],
    )
    defaults.update(overrides)
    return PhysicsGraphExtraction(**defaults)


# ---------------------------------------------------------------------------
# _collect_text
# ---------------------------------------------------------------------------

class TestCollectText(unittest.TestCase):

    def test_includes_target_concept(self):
        graph = make_graph(target_concept_node="XY Model")
        text = _collect_text(graph)
        self.assertIn("xy model", text)

    def test_includes_assumptions(self):
        graph = make_graph()
        text = _collect_text(graph)
        self.assertIn("nearest-neighbor", text)

    def test_includes_conditions(self):
        graph = make_graph()
        text = _collect_text(graph)
        self.assertIn("periodic boundary", text)

    def test_includes_methods(self):
        graph = make_graph()
        text = _collect_text(graph)
        self.assertIn("monte carlo", text)

    def test_includes_equation_names(self):
        graph = make_graph()
        text = _collect_text(graph)
        self.assertIn("hamiltonian", text)

    def test_includes_condition_values(self):
        graph = make_graph(required_conditions=[
            ConditionNode(
                description="Critical temperature",
                condition_type="critical_value",
                value="T_c = 2.269",
                edge_type="[REQUIRES_BC]",
            ),
        ])
        text = _collect_text(graph)
        self.assertIn("t_c = 2.269", text)


# ---------------------------------------------------------------------------
# find_hamiltonian
# ---------------------------------------------------------------------------

class TestFindHamiltonian(unittest.TestCase):

    def test_finds_by_type(self):
        graph = make_graph()
        h = find_hamiltonian(graph)
        self.assertIsNotNone(h)
        self.assertEqual(h.equation_type, "hamiltonian")

    def test_finds_by_name_fallback(self):
        eq = make_eq(name="Ising Hamiltonian", equation_type="derived")
        graph = make_graph(standard_equations=[eq])
        h = find_hamiltonian(graph)
        self.assertIsNotNone(h)
        self.assertIn("Hamiltonian", h.name)

    def test_returns_none_when_missing(self):
        eq = make_eq(name="Energy", equation_type="derived")
        graph = make_graph(standard_equations=[eq])
        h = find_hamiltonian(graph)
        self.assertIsNone(h)

    def test_prefers_type_over_name(self):
        eqs = [
            make_eq(name="Some equation", equation_type="hamiltonian"),
            make_eq(name="Ising Hamiltonian", equation_type="derived"),
        ]
        graph = make_graph(standard_equations=eqs)
        h = find_hamiltonian(graph)
        self.assertEqual(h.equation_type, "hamiltonian")

    def test_empty_equations(self):
        graph = make_graph(standard_equations=[])
        self.assertIsNone(find_hamiltonian(graph))


# ---------------------------------------------------------------------------
# extract_lattice
# ---------------------------------------------------------------------------

class TestExtractLattice(unittest.TestCase):

    def test_square_from_conditions(self):
        graph = make_graph()  # has "Square lattice" condition
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.geometry, LatticeGeometry.square)
        self.assertEqual(lattice.dimension, 2)
        self.assertEqual(lattice.coordination_number, 4)

    def test_honeycomb_from_concept(self):
        graph = make_graph(
            target_concept_node="Kitaev model on honeycomb lattice",
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.geometry, LatticeGeometry.honeycomb)
        self.assertEqual(lattice.coordination_number, 3)
        self.assertEqual(lattice.sublattices, 2)

    def test_triangular_from_assumption(self):
        graph = make_graph(
            target_concept_node="Some model",
            implicit_assumptions=[
                AssumptionNode(description="Triangular lattice geometry"),
            ],
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.geometry, LatticeGeometry.triangular)
        self.assertEqual(lattice.coordination_number, 6)

    def test_defaults_to_square(self):
        graph = make_graph(
            target_concept_node="Generic model",
            implicit_assumptions=[],
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.geometry, LatticeGeometry.square)
        self.assertTrue(any("defaulting" in n.lower() for n in notes))

    def test_periodic_boundary(self):
        graph = make_graph()
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.boundary, BoundaryCondition.periodic)

    def test_open_boundary(self):
        graph = make_graph(required_conditions=[
            ConditionNode(description="Open boundary conditions",
                          condition_type="boundary", edge_type="[REQUIRES_BC]"),
        ])
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.boundary, BoundaryCondition.open)

    def test_dimension_override_3d(self):
        graph = make_graph(
            target_concept_node="3D Ising model on cubic lattice",
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.dimension, 3)

    def test_dimension_override_1d(self):
        graph = make_graph(
            target_concept_node="1D Ising chain",
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.dimension, 1)

    def test_kagome(self):
        graph = make_graph(
            target_concept_node="Kagome antiferromagnet",
            required_conditions=[],
        )
        lattice, notes = extract_lattice(graph)
        self.assertEqual(lattice.geometry, LatticeGeometry.kagome)
        self.assertEqual(lattice.sublattices, 3)

    def test_provenance_bc_conditions(self):
        graph = make_graph()
        lattice, notes = extract_lattice(graph)
        self.assertIn("Periodic boundary conditions", lattice.derived_from_conditions)

    def test_provenance_lattice_assumptions(self):
        graph = make_graph(implicit_assumptions=[
            AssumptionNode(description="Nearest-neighbor interactions only"),
        ])
        lattice, notes = extract_lattice(graph)
        self.assertIn("Nearest-neighbor interactions only", lattice.derived_from_assumptions)


# ---------------------------------------------------------------------------
# extract_spin
# ---------------------------------------------------------------------------

class TestExtractSpin(unittest.TestCase):

    def test_ising_from_concept(self):
        graph = make_graph()  # "2D Ising Model"
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.ising)
        self.assertEqual(spin.num_components, 1)

    def test_xy_from_concept(self):
        graph = make_graph(target_concept_node="XY model on square lattice")
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.xy)
        self.assertEqual(spin.num_components, 2)

    def test_heisenberg_from_concept(self):
        graph = make_graph(target_concept_node="Heisenberg antiferromagnet")
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.heisenberg)
        self.assertEqual(spin.num_components, 3)

    def test_clock_with_q(self):
        graph = make_graph(
            target_concept_node="6-state clock model",
        )
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.clock)
        self.assertEqual(spin.q_states, 6)

    def test_potts_from_keyword(self):
        graph = make_graph(target_concept_node="q-state Potts model")
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.potts)

    def test_ising_from_hamiltonian_latex(self):
        """Falls back to Hamiltonian LaTeX analysis when keywords fail."""
        eq = make_eq(latex=r"H = -J \sum \sigma_i \sigma_j")
        graph = make_graph(
            target_concept_node="Generic spin model",
            standard_equations=[eq],
        )
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.ising)

    def test_xy_from_hamiltonian_latex(self):
        eq = make_eq(latex=r"H = -J \sum \cos(\theta_i - \theta_j)")
        graph = make_graph(
            target_concept_node="Generic planar model",
            standard_equations=[eq],
        )
        spin, notes = extract_spin(graph)
        # "planar" keyword matches XY
        self.assertEqual(spin.spin_type, SpinType.xy)

    def test_defaults_to_ising(self):
        graph = make_graph(
            target_concept_node="Unknown model",
            standard_equations=[make_eq(name="Energy", equation_type="derived",
                                        latex="E = something")],
        )
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.ising)
        self.assertTrue(any("defaulting" in n.lower() for n in notes))

    def test_clock_default_q(self):
        """Clock model without explicit q defaults to 6."""
        graph = make_graph(target_concept_node="clock model system")
        spin, notes = extract_spin(graph)
        self.assertEqual(spin.spin_type, SpinType.clock)
        self.assertEqual(spin.q_states, 6)
        self.assertTrue(any("q=6" in n for n in notes))

    def test_definition_provenance(self):
        eqs = [
            make_eq(),
            make_eq(name="Spin definition", equation_type="definition", latex="S_i in {-1,1}"),
        ]
        graph = make_graph(standard_equations=eqs)
        spin, notes = extract_spin(graph)
        self.assertIn("Spin definition", spin.derived_from_equations)


# ---------------------------------------------------------------------------
# extract_update_rule
# ---------------------------------------------------------------------------

class TestExtractUpdateRule(unittest.TestCase):

    def test_metropolis_from_method(self):
        graph = make_graph()
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.metropolis)

    def test_wolff_from_method(self):
        graph = make_graph(methods=[
            MethodNode(name="Wolff cluster algorithm",
                       method_type="simulation",
                       description="Single-cluster update"),
        ])
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.wolff)

    def test_swendsen_wang(self):
        graph = make_graph(methods=[
            MethodNode(name="Swendsen-Wang algorithm",
                       method_type="simulation",
                       description="Multi-cluster bond percolation"),
        ])
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.swendsen_wang)

    def test_defaults_to_metropolis(self):
        graph = make_graph(methods=[
            MethodNode(name="Exact diagonalization",
                       method_type="numerical",
                       description="Diagonalize H"),
        ])
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.metropolis)
        self.assertTrue(any("defaulting" in n.lower() for n in notes))

    def test_cluster_capable_for_wolff(self):
        graph = make_graph(methods=[
            MethodNode(name="Wolff algorithm",
                       method_type="simulation",
                       description="cluster"),
        ])
        rule, notes = extract_update_rule(graph)
        self.assertTrue(rule.cluster_capable)

    def test_not_cluster_for_metropolis(self):
        graph = make_graph()
        rule, notes = extract_update_rule(graph)
        self.assertFalse(rule.cluster_capable)

    def test_proposal_description_populated(self):
        graph = make_graph()
        rule, notes = extract_update_rule(graph)
        self.assertIn("random site", rule.proposal_description.lower())

    def test_provenance_methods(self):
        graph = make_graph()
        rule, notes = extract_update_rule(graph)
        self.assertIn("Monte Carlo simulation", rule.derived_from_methods)

    def test_no_methods(self):
        graph = make_graph(methods=[])
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.metropolis)

    def test_heat_bath(self):
        graph = make_graph(methods=[
            MethodNode(name="Heat bath sampling",
                       method_type="simulation",
                       description="Sample from local distribution"),
        ])
        rule, notes = extract_update_rule(graph)
        self.assertEqual(rule.algorithm, UpdateAlgorithm.heatbath)


# ---------------------------------------------------------------------------
# extract_critical_values
# ---------------------------------------------------------------------------

class TestExtractCriticalValues(unittest.TestCase):

    def test_finds_critical_value(self):
        graph = make_graph(required_conditions=[
            ConditionNode(description="Critical temperature",
                          condition_type="critical_value",
                          value="T_c = 2.269",
                          edge_type="[REQUIRES_BC]"),
        ])
        cvs = extract_critical_values(graph)
        self.assertEqual(len(cvs), 1)
        self.assertEqual(cvs[0]["value"], "T_c = 2.269")

    def test_no_critical_values(self):
        graph = make_graph(required_conditions=[
            ConditionNode(description="Periodic BC",
                          condition_type="boundary",
                          edge_type="[REQUIRES_BC]"),
        ])
        cvs = extract_critical_values(graph)
        self.assertEqual(len(cvs), 0)

    def test_multiple_critical_values(self):
        graph = make_graph(required_conditions=[
            ConditionNode(description="Critical temperature",
                          condition_type="critical_value",
                          value="T_c = 2.269",
                          edge_type="[REQUIRES_BC]"),
            ConditionNode(description="Critical field",
                          condition_type="critical_value",
                          value="H_c = 0",
                          edge_type="[REQUIRES_BC]"),
        ])
        cvs = extract_critical_values(graph)
        self.assertEqual(len(cvs), 2)


# ---------------------------------------------------------------------------
# extract_interaction_type
# ---------------------------------------------------------------------------

class TestExtractInteractionType(unittest.TestCase):

    def test_nearest_neighbor_from_assumption(self):
        graph = make_graph()
        itype, bond_dep, notes = extract_interaction_type(graph)
        self.assertEqual(itype, InteractionType.nearest_neighbor)
        self.assertFalse(bond_dep)

    def test_next_nearest(self):
        graph = make_graph(implicit_assumptions=[
            AssumptionNode(description="Next-nearest neighbor interactions included"),
        ])
        itype, bond_dep, notes = extract_interaction_type(graph)
        self.assertEqual(itype, InteractionType.next_nearest_neighbor)

    def test_long_range(self):
        graph = make_graph(implicit_assumptions=[
            AssumptionNode(description="Long-range dipolar interactions"),
        ])
        itype, bond_dep, notes = extract_interaction_type(graph)
        self.assertEqual(itype, InteractionType.long_range)

    def test_bond_dependent_kitaev(self):
        eq = make_eq(latex=r"H = \sum K S_i^{\alpha} S_j^{\alpha}")
        graph = make_graph(
            target_concept_node="Kitaev model",
            standard_equations=[eq],
            implicit_assumptions=[],
        )
        itype, bond_dep, notes = extract_interaction_type(graph)
        self.assertEqual(itype, InteractionType.anisotropic_bond)
        self.assertTrue(bond_dep)

    def test_default_nearest_neighbor(self):
        graph = make_graph(
            implicit_assumptions=[AssumptionNode(description="Some unrelated assumption")],
        )
        itype, bond_dep, notes = extract_interaction_type(graph)
        self.assertEqual(itype, InteractionType.nearest_neighbor)


# ---------------------------------------------------------------------------
# serialize_graph_for_prompt
# ---------------------------------------------------------------------------

class TestSerializeGraph(unittest.TestCase):

    def test_contains_target(self):
        graph = make_graph()
        text = serialize_graph_for_prompt(graph)
        self.assertIn("2D Ising Model", text)

    def test_contains_equations(self):
        graph = make_graph()
        text = serialize_graph_for_prompt(graph)
        self.assertIn("EQUATIONS", text)
        self.assertIn("Hamiltonian", text)
        self.assertIn("[hamiltonian]", text)

    def test_contains_assumptions(self):
        graph = make_graph()
        text = serialize_graph_for_prompt(graph)
        self.assertIn("ASSUMPTIONS", text)
        self.assertIn("Nearest-neighbor", text)

    def test_contains_conditions(self):
        graph = make_graph()
        text = serialize_graph_for_prompt(graph)
        self.assertIn("CONDITIONS", text)
        self.assertIn("Periodic boundary", text)

    def test_contains_methods(self):
        graph = make_graph()
        text = serialize_graph_for_prompt(graph)
        self.assertIn("METHODS", text)
        self.assertIn("Monte Carlo", text)

    def test_condition_values_included(self):
        graph = make_graph(required_conditions=[
            ConditionNode(description="T_c", condition_type="critical_value",
                          value="2.269", edge_type="[REQUIRES_BC]"),
        ])
        text = serialize_graph_for_prompt(graph)
        self.assertIn("2.269", text)

    def test_derivation_chain_included(self):
        eqs = [
            make_eq(name="Parent"),
            make_eq(name="Child", equation_type="derived", derived_from=["Parent"],
                    latex="E = derived"),
        ]
        graph = make_graph(standard_equations=eqs)
        text = serialize_graph_for_prompt(graph)
        self.assertIn("Derived from: Parent", text)


# ---------------------------------------------------------------------------
# _BlueprintLLMOutput schema
# ---------------------------------------------------------------------------

class TestBlueprintLLMOutput(unittest.TestCase):

    def test_valid(self):
        output = _BlueprintLLMOutput(
            model_summary="Test model",
            energy_function_pseudocode="E = -J * sum(s[i]*s[j])",
            observables=[
                ObservableSpec(
                    name="magnetization", symbol="M",
                    formula_latex="M = mean(s)",
                    formula_pseudocode="M = np.mean(spins)",
                ),
            ],
            parameter_sweeps=[
                ParameterSweep(
                    parameter_name="temperature",
                    sweep_values="np.linspace(1, 4, 30)",
                ),
            ],
        )
        self.assertEqual(output.model_summary, "Test model")
        self.assertEqual(len(output.observables), 1)

    def test_defaults(self):
        output = _BlueprintLLMOutput(
            model_summary="X",
            energy_function_pseudocode="E = 0",
            observables=[],
            parameter_sweeps=[],
        )
        self.assertEqual(output.coupling_parameters, [])
        self.assertEqual(output.compilation_notes, [])


# ---------------------------------------------------------------------------
# compile_blueprint (integration with mocked LLM)
# ---------------------------------------------------------------------------

class TestCompileBlueprint(unittest.TestCase):

    def _mock_client(self):
        """Create a mock OpenAI client that returns a valid _BlueprintLLMOutput."""
        llm_output = _BlueprintLLMOutput(
            model_summary="The 2D Ising model on a square lattice.",
            energy_function_pseudocode=(
                "E = 0\nfor i in range(N):\n"
                "  for nn in neighbors[i]:\n"
                "    E += -J * sigma[i] * sigma[nn]\nE /= 2"
            ),
            coupling_parameters=[
                CouplingParameter(name="J", latex="J", role="exchange", default_value="1.0"),
            ],
            observables=[
                ObservableSpec(
                    name="magnetization", symbol="M",
                    formula_latex=r"M = \frac{1}{N}\sum_i \sigma_i",
                    formula_pseudocode="M = np.abs(np.mean(spins))",
                ),
                ObservableSpec(
                    name="energy per site", symbol="e",
                    formula_latex=r"e = E/N",
                    formula_pseudocode="e = total_energy / N",
                ),
            ],
            parameter_sweeps=[
                ParameterSweep(
                    parameter_name="temperature",
                    sweep_values="np.linspace(1.0, 4.0, 30)",
                    critical_value="T_c = 2.269",
                ),
            ],
            compilation_notes=["LLM note: using standard Ising conventions"],
        )

        mock_parsed_msg = MagicMock()
        mock_parsed_msg.parsed = llm_output
        mock_parsed_msg.refusal = None

        mock_choice = MagicMock()
        mock_choice.message = mock_parsed_msg

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = mock_response

        return mock_client

    def test_full_compilation(self):
        graph = make_graph()
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)

        self.assertEqual(bp.model_name, "2D Ising Model")
        self.assertEqual(bp.source_graph_concept, "2D Ising Model")

        # Phase 1 results
        self.assertEqual(bp.lattice.geometry, LatticeGeometry.square)
        self.assertEqual(bp.spin.spin_type, SpinType.ising)
        self.assertEqual(bp.update_rule.algorithm, UpdateAlgorithm.metropolis)
        self.assertEqual(bp.energy.interaction_type, InteractionType.nearest_neighbor)

        # Phase 2 results
        self.assertIn("2D Ising", bp.model_summary)
        self.assertIn("sigma", bp.energy.energy_function_pseudocode)
        self.assertEqual(len(bp.observables), 2)
        self.assertEqual(len(bp.parameter_sweeps), 1)
        self.assertEqual(bp.parameter_sweeps[0].critical_value, "T_c = 2.269")

    def test_compilation_notes_accumulated(self):
        graph = make_graph(
            target_concept_node="Unknown model",
            standard_equations=[make_eq(name="Energy", equation_type="derived",
                                        latex="E = stuff")],
            implicit_assumptions=[],
            required_conditions=[],
            methods=[],
        )
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)

        # Should have warnings from Phase 1 defaults + LLM notes
        self.assertTrue(len(bp.compilation_notes) > 0)

    def test_llm_called_once(self):
        graph = make_graph()
        client = self._mock_client()
        compile_blueprint(graph, client=client)
        client.beta.chat.completions.parse.assert_called_once()

    def test_cluster_disabled_for_bond_dependent(self):
        """Bond-dependent interactions should disable cluster algorithms."""
        eq = make_eq(latex=r"H = \sum K S_i^{\alpha} S_j^{\alpha}")
        graph = make_graph(
            target_concept_node="Kitaev model",
            standard_equations=[eq],
            implicit_assumptions=[],
        )
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertFalse(bp.update_rule.cluster_capable)
        self.assertIsNotNone(bp.update_rule.cluster_notes)

    def test_cluster_enabled_for_ising_nn(self):
        """Standard Ising with NN interactions should have cluster_capable=True."""
        graph = make_graph()
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertTrue(bp.update_rule.cluster_capable)

    def test_no_hamiltonian_warning(self):
        graph = make_graph(standard_equations=[
            make_eq(name="Energy", equation_type="derived", latex="E = stuff"),
        ])
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertTrue(any("hamiltonian" in n.lower() for n in bp.compilation_notes))

    def test_energy_provenance(self):
        graph = make_graph()
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertIn("Hamiltonian", bp.energy.derived_from_equations)

    def test_blueprint_serializable(self):
        """The compiled blueprint should be JSON-serializable."""
        graph = make_graph()
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        json_str = bp.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["model_name"], "2D Ising Model")

    def test_xy_model_compilation(self):
        eq = make_eq(
            latex=r"H = -J \sum \cos(\theta_i - \theta_j)",
            name="XY Hamiltonian",
        )
        graph = make_graph(
            target_concept_node="XY model on square lattice",
            standard_equations=[eq],
        )
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertEqual(bp.spin.spin_type, SpinType.xy)
        self.assertEqual(bp.spin.num_components, 2)

    def test_simulation_params_defaults(self):
        graph = make_graph()
        client = self._mock_client()
        bp = compile_blueprint(graph, client=client)
        self.assertEqual(bp.simulation_params.system_sizes, [16, 32, 64])
        self.assertEqual(bp.simulation_params.equilibration_sweeps, 10000)

    def test_compiler_uses_compiler_model(self):
        """Verify the compiler passes COMPILER_MODEL to the OpenAI client."""
        graph = make_graph()
        client = self._mock_client()
        compile_blueprint(graph, client=client)

        from physicsrag.rag.config import COMPILER_MODEL, COMPILER_TEMPERATURE
        call_kwargs = client.beta.chat.completions.parse.call_args
        self.assertEqual(call_kwargs.kwargs.get("model"), COMPILER_MODEL)
        self.assertEqual(call_kwargs.kwargs.get("temperature"), COMPILER_TEMPERATURE)


if __name__ == "__main__":
    unittest.main()
