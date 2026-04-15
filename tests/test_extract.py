"""
Unit tests for extract.py.

llama_index requires Python 3.10+ syntax but this env runs 3.9, so we
stub the external dependencies in sys.modules before importing extract.
"""
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch, mock_open

from pydantic import ValidationError


# ---------------------------------------------------------------------------
# Stub out third-party modules that are incompatible with Python 3.9
# ---------------------------------------------------------------------------

def _make_stub(*names):
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            key = ".".join(parts[:i])
            if key not in sys.modules:
                sys.modules[key] = types.ModuleType(key)


_make_stub(
    "llama_index",
    "llama_index.core",
    "llama_index.core.program",
    "llama_index.llms",
    "llama_index.llms.openai",
    "pyvis",
    "pyvis.network",
    "networkx",
    "dotenv",
)

# Provide the specific names that extract.py imports from those modules
sys.modules["llama_index.core"].Document = MagicMock()
sys.modules["llama_index.llms.openai"].OpenAI = MagicMock()
sys.modules["llama_index.core.program"].LLMTextCompletionProgram = MagicMock()
sys.modules["dotenv"].load_dotenv = MagicMock()

# Stub Network class in pyvis.network
_MockNetwork = MagicMock()
sys.modules["pyvis.network"].Network = _MockNetwork

# Now we can safely import extract
import physicsrag.extract as extract
from physicsrag.extract import (
    EquationNode,
    AssumptionNode,
    ConditionNode,
    MethodNode,
    PhysicsGraphExtraction,
    visualize_graph,
    main,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_sample_equation(**overrides) -> EquationNode:
    defaults = dict(
        latex=r"H = \sum_{ij} J S_i S_j",
        name="Hamiltonian",
        equation_type="hamiltonian",
    )
    defaults.update(overrides)
    return EquationNode(**defaults)


def make_sample_data(**overrides) -> PhysicsGraphExtraction:
    defaults = dict(
        target_concept_node="Gamma Model",
        standard_equations=[
            make_sample_equation(),
            make_sample_equation(latex=r"E = mc^2", name="Energy", equation_type="derived", derived_from=["Hamiltonian"]),
        ],
        implicit_assumptions=[
            AssumptionNode(description="Nearest-neighbour only", edge_type="[ASSUMES]"),
        ],
        required_conditions=[
            ConditionNode(description="Periodic boundary", condition_type="boundary", edge_type="[REQUIRES_BC]"),
        ],
        methods=[
            MethodNode(name="Exact diagonalization", method_type="numerical", description="Diagonalize the Hamiltonian matrix"),
        ],
    )
    defaults.update(overrides)
    return PhysicsGraphExtraction(**defaults)


# ---------------------------------------------------------------------------
# AssumptionNode
# ---------------------------------------------------------------------------

class TestEquationNode(unittest.TestCase):

    def test_valid_node(self):
        node = EquationNode(latex=r"E = mc^2", name="Energy", equation_type="derived")
        self.assertEqual(node.latex, r"E = mc^2")
        self.assertEqual(node.name, "Energy")
        self.assertEqual(node.equation_type, "derived")

    def test_default_derived_from_empty(self):
        node = EquationNode(latex="x=1", name="Test", equation_type="definition")
        self.assertEqual(node.derived_from, [])

    def test_equation_number_optional(self):
        node = EquationNode(latex="x=1", name="Test", equation_type="definition")
        self.assertIsNone(node.equation_number)

    def test_with_equation_number(self):
        node = EquationNode(latex="x=1", name="Test", equation_type="definition", equation_number="3a")
        self.assertEqual(node.equation_number, "3a")

    def test_with_derived_from(self):
        node = EquationNode(latex="x=1", name="Derived", equation_type="derived", derived_from=["Hamiltonian"])
        self.assertEqual(node.derived_from, ["Hamiltonian"])

    def test_missing_required_fields_raises(self):
        with self.assertRaises(ValidationError):
            EquationNode()

    def test_missing_name_raises(self):
        with self.assertRaises(ValidationError):
            EquationNode(latex="x=1", equation_type="derived")


class TestAssumptionNode(unittest.TestCase):

    def test_valid_node(self):
        node = AssumptionNode(description="Linear regime", edge_type="[ASSUMES]")
        self.assertEqual(node.description, "Linear regime")
        self.assertEqual(node.edge_type, "[ASSUMES]")

    def test_default_edge_type(self):
        node = AssumptionNode(description="Some assumption")
        self.assertEqual(node.edge_type, "[ASSUMES]")

    def test_default_assumption_type(self):
        node = AssumptionNode(description="Some assumption")
        self.assertEqual(node.assumption_type, "physical")

    def test_default_applies_to_empty(self):
        node = AssumptionNode(description="Some assumption")
        self.assertEqual(node.applies_to, [])

    def test_with_type_and_applies_to(self):
        node = AssumptionNode(description="Truncation", assumption_type="mathematical", applies_to=["Hamiltonian"])
        self.assertEqual(node.assumption_type, "mathematical")
        self.assertEqual(node.applies_to, ["Hamiltonian"])

    def test_missing_description_raises(self):
        with self.assertRaises(ValidationError):
            AssumptionNode()

    def test_custom_edge_type(self):
        node = AssumptionNode(description="desc", edge_type="[CUSTOM]")
        self.assertEqual(node.edge_type, "[CUSTOM]")


# ---------------------------------------------------------------------------
# ConditionNode
# ---------------------------------------------------------------------------

class TestConditionNode(unittest.TestCase):

    def test_valid_bc(self):
        node = ConditionNode(description="Periodic BC", condition_type="boundary", edge_type="[REQUIRES_BC]")
        self.assertEqual(node.description, "Periodic BC")
        self.assertEqual(node.condition_type, "boundary")
        self.assertEqual(node.edge_type, "[REQUIRES_BC]")

    def test_valid_ic(self):
        node = ConditionNode(description="Zero initial velocity", condition_type="initial", edge_type="[REQUIRES_IC]")
        self.assertEqual(node.edge_type, "[REQUIRES_IC]")

    def test_critical_value_with_value(self):
        node = ConditionNode(description="Critical field", condition_type="critical_value", value="H_c2 = 4*Gamma*S", edge_type="[REQUIRES_BC]")
        self.assertEqual(node.value, "H_c2 = 4*Gamma*S")
        self.assertEqual(node.condition_type, "critical_value")

    def test_value_defaults_to_none(self):
        node = ConditionNode(description="Periodic BC", condition_type="boundary", edge_type="[REQUIRES_BC]")
        self.assertIsNone(node.value)

    def test_missing_both_fields_raises(self):
        with self.assertRaises(ValidationError):
            ConditionNode()

    def test_missing_description_raises(self):
        with self.assertRaises(ValidationError):
            ConditionNode(condition_type="boundary", edge_type="[REQUIRES_BC]")

    def test_missing_edge_type_raises(self):
        with self.assertRaises(ValidationError):
            ConditionNode(description="some condition", condition_type="boundary")

    def test_missing_condition_type_raises(self):
        with self.assertRaises(ValidationError):
            ConditionNode(description="some condition", edge_type="[REQUIRES_BC]")


# ---------------------------------------------------------------------------
# ImplementationPath
# ---------------------------------------------------------------------------

class TestMethodNode(unittest.TestCase):

    def test_valid(self):
        method = MethodNode(
            name="Monte Carlo",
            method_type="simulation",
            description="Classical MC sampling",
        )
        self.assertEqual(method.name, "Monte Carlo")
        self.assertEqual(method.method_type, "simulation")
        self.assertEqual(method.description, "Classical MC sampling")

    def test_missing_fields_raise(self):
        with self.assertRaises(ValidationError):
            MethodNode()

    def test_missing_name_raises(self):
        with self.assertRaises(ValidationError):
            MethodNode(method_type="numerical", description="desc")

    def test_missing_method_type_raises(self):
        with self.assertRaises(ValidationError):
            MethodNode(name="FEM", description="desc")

    def test_missing_description_raises(self):
        with self.assertRaises(ValidationError):
            MethodNode(name="FEM", method_type="numerical")


# ---------------------------------------------------------------------------
# PhysicsGraphExtraction
# ---------------------------------------------------------------------------

class TestPhysicsGraphExtraction(unittest.TestCase):

    def test_valid_model(self):
        data = make_sample_data()
        self.assertEqual(data.target_concept_node, "Gamma Model")
        self.assertEqual(len(data.standard_equations), 2)
        self.assertEqual(len(data.implicit_assumptions), 1)
        self.assertEqual(len(data.required_conditions), 1)
        self.assertEqual(len(data.methods), 1)

    def test_empty_lists_allowed(self):
        data = make_sample_data(standard_equations=[], implicit_assumptions=[], required_conditions=[], methods=[])
        self.assertEqual(data.standard_equations, [])
        self.assertEqual(data.implicit_assumptions, [])
        self.assertEqual(data.required_conditions, [])
        self.assertEqual(data.methods, [])

    def test_multiple_assumptions(self):
        assumptions = [AssumptionNode(description=f"Assumption {i}") for i in range(5)]
        data = make_sample_data(implicit_assumptions=assumptions)
        self.assertEqual(len(data.implicit_assumptions), 5)

    def test_multiple_methods(self):
        methods = [
            MethodNode(name="Monte Carlo", method_type="simulation", description="MC sampling"),
            MethodNode(name="Spin-wave theory", method_type="analytical", description="Linear spin-wave"),
        ]
        data = make_sample_data(methods=methods)
        self.assertEqual(len(data.methods), 2)

    def test_serialization_roundtrip(self):
        data = make_sample_data()
        json_str = data.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["target_concept_node"], "Gamma Model")
        self.assertIn("standard_equations", parsed)
        self.assertIn("implicit_assumptions", parsed)
        self.assertIn("required_conditions", parsed)
        self.assertIn("methods", parsed)
        # Verify equation structure
        eq = parsed["standard_equations"][0]
        self.assertIn("latex", eq)
        self.assertIn("name", eq)
        self.assertIn("equation_type", eq)

    def test_missing_required_fields_raise(self):
        with self.assertRaises(ValidationError):
            PhysicsGraphExtraction(target_concept_node="X")

    def test_assumption_descriptions_preserved(self):
        data = make_sample_data(
            implicit_assumptions=[
                AssumptionNode(description="No friction"),
                AssumptionNode(description="Incompressible flow"),
            ]
        )
        descs = [a.description for a in data.implicit_assumptions]
        self.assertIn("No friction", descs)
        self.assertIn("Incompressible flow", descs)

    def test_equation_derivation_chain(self):
        data = make_sample_data()
        derived_eq = data.standard_equations[1]
        self.assertEqual(derived_eq.derived_from, ["Hamiltonian"])

    def test_methods_nested(self):
        data = make_sample_data()
        self.assertEqual(data.methods[0].name, "Exact diagonalization")
        self.assertEqual(data.methods[0].method_type, "numerical")


# ---------------------------------------------------------------------------
# visualize_graph — tests graph structure via mock Network
# ---------------------------------------------------------------------------

class TestVisualizeGraph(unittest.TestCase):

    def setUp(self):
        self.mock_net = MagicMock()
        extract.Network = MagicMock(return_value=self.mock_net)

    def _run(self, data):
        visualize_graph(data, output_file="test_out.html")

    def test_core_node_added(self):
        data = make_sample_data(target_concept_node="MyCore")
        self._run(data)
        add_node_calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("MyCore" in s for s in add_node_calls))

    def test_equation_nodes_added(self):
        eqs = [
            make_sample_equation(name="Eq A"),
            make_sample_equation(latex="y=2", name="Eq B", equation_type="derived"),
        ]
        data = make_sample_data(standard_equations=eqs)
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Eq_0" in s for s in calls))
        self.assertTrue(any("Eq_1" in s for s in calls))

    def test_governed_by_edges_added(self):
        eqs = [make_sample_equation()]
        data = make_sample_data(standard_equations=eqs)
        self._run(data)
        edge_calls = [str(c) for c in self.mock_net.add_edge.call_args_list]
        self.assertTrue(any("GOVERNED_BY" in s for s in edge_calls))

    def test_assumption_nodes_added(self):
        data = make_sample_data(
            implicit_assumptions=[AssumptionNode(description="Assum A"), AssumptionNode(description="Assum B")]
        )
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Assum_0" in s for s in calls))
        self.assertTrue(any("Assum_1" in s for s in calls))

    def test_condition_nodes_added(self):
        data = make_sample_data(
            required_conditions=[ConditionNode(description="Cond A", condition_type="boundary", edge_type="[REQUIRES_BC]")]
        )
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Cond_0" in s for s in calls))

    def test_method_nodes_added(self):
        data = make_sample_data()
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Method_0" in s for s in calls))

    def test_implemented_via_edge_added(self):
        data = make_sample_data()
        self._run(data)
        edge_calls = [str(c) for c in self.mock_net.add_edge.call_args_list]
        self.assertTrue(any("IMPLEMENTED_VIA" in s for s in edge_calls))

    def test_equation_label_includes_number(self):
        eq = make_sample_equation(equation_number="1")
        data = make_sample_data(standard_equations=[eq])
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("(1) Hamiltonian" in s for s in calls))

    def test_equation_label_without_number(self):
        eq = make_sample_equation()  # no equation_number
        data = make_sample_data(standard_equations=[eq])
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Hamiltonian" in s for s in calls))

    def test_derivation_edges_added(self):
        eq1 = make_sample_equation(name="Parent")
        eq2 = make_sample_equation(latex="y=2", name="Child", equation_type="derived", derived_from=["Parent"])
        data = make_sample_data(standard_equations=[eq1, eq2])
        self._run(data)
        edge_calls = [str(c) for c in self.mock_net.add_edge.call_args_list]
        self.assertTrue(any("DERIVES" in s for s in edge_calls))

    def test_condition_with_value_in_label(self):
        cond = ConditionNode(description="Critical field", condition_type="critical_value", value="H_c=4GS", edge_type="[REQUIRES_BC]")
        data = make_sample_data(required_conditions=[cond])
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("H_c=4GS" in s for s in calls))

    def test_force_atlas_called(self):
        data = make_sample_data()
        self._run(data)
        self.mock_net.force_atlas_2based.assert_called_once()

    def test_show_called_with_output_file(self):
        data = make_sample_data()
        self._run(data)
        self.mock_net.show.assert_called_once_with("test_out.html", notebook=False)

    def test_empty_lists_no_extra_nodes(self):
        data = make_sample_data(standard_equations=[], implicit_assumptions=[], required_conditions=[], methods=[])
        self._run(data)
        # Only core node = 1 add_node call
        self.assertEqual(self.mock_net.add_node.call_count, 1)

    def test_node_count_matches_data(self):
        eqs = [
            make_sample_equation(name="Eq A"),
            make_sample_equation(latex="y=2", name="Eq B", equation_type="derived"),
        ]
        data = make_sample_data(
            standard_equations=eqs,                        # 2 eq nodes
            implicit_assumptions=[AssumptionNode(description="A")],  # 1 assum node
            required_conditions=[ConditionNode(description="C", condition_type="boundary", edge_type="[REQUIRES_BC]")],  # 1 cond node
            methods=[MethodNode(name="MC", method_type="simulation", description="mc")],  # 1 method node
        )
        self._run(data)
        # core + 2 eqs + 1 assum + 1 cond + 1 method = 6
        self.assertEqual(self.mock_net.add_node.call_count, 6)

    def test_assumption_connects_to_equation(self):
        eq = make_sample_equation(name="Hamiltonian")
        assum = AssumptionNode(description="NN only", applies_to=["Hamiltonian"])
        data = make_sample_data(standard_equations=[eq], implicit_assumptions=[assum])
        self._run(data)
        edge_calls = [str(c) for c in self.mock_net.add_edge.call_args_list]
        # Should have an edge from Eq_0 to Assum_0
        self.assertTrue(any("Eq_0" in s and "Assum_0" in s for s in edge_calls))

    def test_multiple_methods_all_added(self):
        methods = [
            MethodNode(name="MC", method_type="simulation", description="mc"),
            MethodNode(name="SWT", method_type="analytical", description="spin-wave"),
        ]
        data = make_sample_data(standard_equations=[], implicit_assumptions=[], required_conditions=[], methods=methods)
        self._run(data)
        calls = [str(c) for c in self.mock_net.add_node.call_args_list]
        self.assertTrue(any("Method_0" in s for s in calls))
        self.assertTrue(any("Method_1" in s for s in calls))


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

class TestMain(unittest.TestCase):

    def test_main_missing_markdown_returns_none(self):
        with patch("physicsrag.extract.os.path.exists", return_value=False), \
             patch("builtins.print"):
            result = main()
            self.assertIsNone(result)

    def test_main_warns_without_api_key(self):
        mock_extracted = make_sample_data()
        with patch("physicsrag.extract.os.path.exists", return_value=True), \
             patch("builtins.open", mock_open(read_data="# paper")), \
             patch.dict(os.environ, {}, clear=True), \
             patch("physicsrag.extract.OpenAI"), \
             patch("physicsrag.extract.LLMTextCompletionProgram") as mock_prog_cls, \
             patch("physicsrag.extract.visualize_graph"), \
             patch("builtins.print") as mock_print:

            mock_program = MagicMock(return_value=mock_extracted)
            mock_prog_cls.from_defaults.return_value = mock_program

            main()

            printed = " ".join(str(c) for c in mock_print.call_args_list)
            self.assertIn("OPENAI_API_KEY", printed)

    def test_main_calls_visualize_graph(self):
        mock_extracted = make_sample_data()
        with patch("physicsrag.extract.os.path.exists", return_value=True), \
             patch("builtins.open", mock_open(read_data="# paper")), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
             patch("physicsrag.extract.OpenAI"), \
             patch("physicsrag.extract.LLMTextCompletionProgram") as mock_prog_cls, \
             patch("physicsrag.extract.visualize_graph") as mock_viz, \
             patch("builtins.print"):

            mock_program = MagicMock(return_value=mock_extracted)
            mock_prog_cls.from_defaults.return_value = mock_program

            main()
            mock_viz.assert_called_once_with(mock_extracted)

    def test_main_uses_llm_program(self):
        mock_extracted = make_sample_data()
        with patch("physicsrag.extract.os.path.exists", return_value=True), \
             patch("builtins.open", mock_open(read_data="# paper")), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
             patch("physicsrag.extract.OpenAI") as mock_openai, \
             patch("physicsrag.extract.LLMTextCompletionProgram") as mock_prog_cls, \
             patch("physicsrag.extract.visualize_graph"), \
             patch("builtins.print"):

            mock_program = MagicMock(return_value=mock_extracted)
            mock_prog_cls.from_defaults.return_value = mock_program

            main()

            mock_openai.assert_called_once()
            mock_prog_cls.from_defaults.assert_called_once()
            mock_program.assert_called_once()

    def test_main_fallback_md_path(self):
        """main() uses the fallback path 'output_dir/paper.md' if primary not found."""
        mock_extracted = make_sample_data()

        def exists_side_effect(path):
            return path == "output_dir/paper.md"

        with patch("physicsrag.extract.os.path.exists", side_effect=exists_side_effect), \
             patch("builtins.open", mock_open(read_data="# paper")), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}), \
             patch("physicsrag.extract.OpenAI"), \
             patch("physicsrag.extract.LLMTextCompletionProgram") as mock_prog_cls, \
             patch("physicsrag.extract.visualize_graph") as mock_viz, \
             patch("builtins.print"):

            mock_program = MagicMock(return_value=mock_extracted)
            mock_prog_cls.from_defaults.return_value = mock_program

            main()
            mock_viz.assert_called_once()


if __name__ == "__main__":
    unittest.main()
