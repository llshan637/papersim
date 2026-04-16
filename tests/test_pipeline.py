"""Unit tests for the multi-agent research pipeline (no LLM calls)."""

import json
import unittest
from unittest.mock import MagicMock, patch

from physicsrag.agents.base import Agent, AgentContext, AgentMessage, AgentRole
from physicsrag.agents.pipeline import (
    GateDecision,
    PipelineStage,
    ResearchPipeline,
    StageResult,
    TasteScore,
)
from physicsrag.agents.roles import ROLE_CONFIGS, create_agent
from physicsrag.agents.registry import SymbolEntry, SymbolRegistry
from physicsrag.agents.tools import AgentToolkit


class TestAgentRole(unittest.TestCase):
    """AgentRole enum has all 8 roles."""

    def test_count(self):
        self.assertEqual(len(AgentRole), 8)

    def test_core_roles(self):
        core = ["researcher", "critic", "coder", "reviewer", "verifier", "recorder"]
        for name in core:
            self.assertIn(name, [r.value for r in AgentRole])

    def test_specialist_roles(self):
        for name in ["cpp-transpiler", "cpp-tester"]:
            self.assertIn(name, [r.value for r in AgentRole])


class TestRoleConfigs(unittest.TestCase):
    """Every role has a config entry with required fields."""

    def test_all_roles_have_configs(self):
        for role in AgentRole:
            self.assertIn(role, ROLE_CONFIGS, f"Missing config for {role.value}")

    def test_config_fields(self):
        for role, cfg in ROLE_CONFIGS.items():
            self.assertIn("prompt", cfg)
            self.assertIn("can_edit_code", cfg)
            self.assertIn("tools", cfg)
            self.assertIsInstance(cfg["prompt"], str)
            self.assertGreater(len(cfg["prompt"]), 50, f"Prompt too short for {role.value}")

    def test_critic_cannot_edit_code(self):
        self.assertFalse(ROLE_CONFIGS[AgentRole.CRITIC]["can_edit_code"])

    def test_coder_can_edit(self):
        self.assertTrue(ROLE_CONFIGS[AgentRole.CODER]["can_edit_code"])

    def test_cpp_transpiler_can_edit(self):
        self.assertTrue(ROLE_CONFIGS[AgentRole.CPP_TRANSPILER]["can_edit_code"])

    def test_researcher_has_web_search(self):
        self.assertIn("web_search", ROLE_CONFIGS[AgentRole.RESEARCHER]["tools"])

    def test_coder_has_codegen_tools(self):
        coder_tools = ROLE_CONFIGS[AgentRole.CODER]["tools"]
        self.assertIn("compile_blueprint", coder_tools)
        self.assertIn("generate_code", coder_tools)

    def test_verifier_has_simulation_tools(self):
        verifier_tools = ROLE_CONFIGS[AgentRole.VERIFIER]["tools"]
        self.assertIn("run_ising", verifier_tools)
        self.assertIn("run_worm", verifier_tools)


class TestAgentContext(unittest.TestCase):
    """AgentContext holds shared state including integration fields."""

    def test_defaults(self):
        ctx = AgentContext()
        self.assertEqual(ctx.hypothesis, "")
        self.assertEqual(ctx.literature, [])
        self.assertEqual(ctx.symbols, {})
        self.assertEqual(ctx.stage_history, [])
        self.assertEqual(ctx.blueprint, {})
        self.assertEqual(ctx.skill_match, {})
        self.assertEqual(ctx.rag_context, "")

    def test_set_fields(self):
        ctx = AgentContext(
            hypothesis="Test O(n) loop model",
            lattice="honeycomb",
            skill_match={"name": "loop_model"},
        )
        self.assertEqual(ctx.hypothesis, "Test O(n) loop model")
        self.assertEqual(ctx.skill_match["name"], "loop_model")


class TestSymbolRegistry(unittest.TestCase):
    """Symbol registry CRUD and context generation."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        self.tmp.close()
        self.registry = SymbolRegistry(path=self.tmp.name)

    def tearDown(self):
        import os
        os.unlink(self.tmp.name)

    def test_register_and_retrieve(self):
        entry = SymbolEntry(
            symbol="n", latex=r"n", meaning="loop fugacity",
            constraints="n >= 0", source_stage="retrieve",
            source_agent="researcher",
        )
        self.registry.register(entry)
        self.assertIn("n", self.registry.symbols)
        self.assertEqual(self.registry.symbols["n"].meaning, "loop fugacity")

    def test_decision_log(self):
        self.registry.add_decision("Use honeycomb lattice", "researcher", "plan")
        self.assertEqual(len(self.registry.decisions), 1)
        self.assertIn("honeycomb", self.registry.decisions[0])

    def test_context_string(self):
        entry = SymbolEntry("x", r"x", "bond weight", "x > 0", "plan", "researcher")
        self.registry.register(entry)
        ctx = self.registry.get_context_string()
        self.assertIn("Symbol Registry", ctx)
        self.assertIn("bond weight", ctx)

    def test_persistence(self):
        entry = SymbolEntry("T", r"T", "temperature", "T > 0", "validate", "verifier")
        self.registry.register(entry)
        reg2 = SymbolRegistry(path=self.tmp.name)
        self.assertIn("T", reg2.symbols)


class TestPipelineStages(unittest.TestCase):

    def test_five_stages(self):
        self.assertEqual(len(PipelineStage), 5)

    def test_order(self):
        expected = ["1_retrieve", "2_plan", "3_generate", "4_validate", "5_iterate"]
        actual = [s.value for s in PipelineStage]
        self.assertEqual(actual, expected)


class TestGateDecision(unittest.TestCase):

    def test_proceed(self):
        gate = GateDecision(proceed=True, reason="All good")
        self.assertTrue(gate.proceed)
        self.assertIsNone(gate.redirect_to)

    def test_redirect(self):
        gate = GateDecision(
            proceed=False,
            redirect_to=PipelineStage.RETRIEVE,
            reason="Sign problem",
        )
        self.assertFalse(gate.proceed)
        self.assertEqual(gate.redirect_to, PipelineStage.RETRIEVE)


class TestAgentToolkit(unittest.TestCase):
    """Toolkit provides real tool dispatch."""

    def test_available_tools(self):
        toolkit = AgentToolkit()
        tools = toolkit.available_tools()
        self.assertIn("rag_query", tools)
        self.assertIn("python_exec", tools)
        self.assertIn("run_ising", tools)
        self.assertIn("find_skill", tools)
        self.assertIn("symbol_registry", tools)
        self.assertIn("web_search", tools)

    def test_find_skill_ising(self):
        toolkit = AgentToolkit()
        result = toolkit.call("find_skill", {"description": "2D Ising model"})
        self.assertIsInstance(result, dict)
        self.assertEqual(result["name"], "ising")
        self.assertIn("square_Tc", result["benchmarks"])

    def test_find_skill_loop(self):
        toolkit = AgentToolkit()
        result = toolkit.call("find_skill", {"description": "O(n) loop model worm"})
        self.assertIsInstance(result, dict)
        self.assertEqual(result["name"], "loop_model")

    def test_unknown_tool(self):
        toolkit = AgentToolkit()
        result = toolkit.call("nonexistent_tool")
        self.assertIn("Unknown tool", result)

    def test_symbol_registry_get(self):
        toolkit = AgentToolkit()
        result = toolkit.call("symbol_registry", {"action": "get"})
        self.assertIn("Symbol Registry", result)

    def test_code_reader(self):
        toolkit = AgentToolkit()
        result = toolkit.call("code_reader", {"file_path": "physicsrag/agents/__init__.py"})
        self.assertIn("Multi-agent", result)

    def test_python_exec(self):
        toolkit = AgentToolkit()
        result = toolkit.call("python_exec", {"code": "print(2+2)"})
        self.assertIn("4", result)

    def test_get_tool_schemas(self):
        toolkit = AgentToolkit()
        schemas = toolkit.get_tool_schemas(["rag_query", "python_exec"])
        self.assertEqual(len(schemas), 2)
        names = [s["function"]["name"] for s in schemas]
        self.assertIn("rag_query", names)
        self.assertIn("python_exec", names)

    def test_get_tool_schemas_web_search(self):
        toolkit = AgentToolkit()
        schemas = toolkit.get_tool_schemas(["web_search"])
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["function"]["name"], "web_search")

    def test_get_tool_schemas_with_alias(self):
        toolkit = AgentToolkit()
        schemas = toolkit.get_tool_schemas(["papersim"])
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["function"]["name"], "find_skill")

    def test_get_tool_schemas_unknown(self):
        toolkit = AgentToolkit()
        schemas = toolkit.get_tool_schemas(["nonexistent_tool"])
        self.assertEqual(len(schemas), 0)


class TestAgentToolCall(unittest.TestCase):
    """Agent.call_tool dispatches through toolkit."""

    def test_agent_with_toolkit(self):
        toolkit = AgentToolkit()
        mock_client = MagicMock()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        agent.toolkit = toolkit
        result = agent.call_tool("rag_query", {"query": "test"})
        self.assertIsInstance(result, str)

    def test_agent_without_toolkit(self):
        mock_client = MagicMock()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        result = agent.call_tool("rag_query")
        self.assertIn("No toolkit", result)

    def test_agent_unauthorized_tool(self):
        toolkit = AgentToolkit()
        mock_client = MagicMock()
        agent = create_agent(AgentRole.CRITIC, client=mock_client)
        agent.toolkit = toolkit
        # Critic doesn't have python_exec
        result = agent.call_tool("python_exec", {"code": "print(1)"})
        self.assertIn("does not have access", result)


class TestAgentFunctionCalling(unittest.TestCase):
    """Agent.run() handles OpenAI function calling correctly."""

    def _mock_text_response(self, content="Test response."):
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = content
        mock_resp.choices[0].message.tool_calls = None
        return mock_resp

    def _mock_tool_call_response(self, tool_name, arguments, content=None):
        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = content
        tc = MagicMock()
        tc.id = "call_test_123"
        tc.function.name = tool_name
        tc.function.arguments = json.dumps(arguments)
        mock_resp.choices[0].message.tool_calls = [tc]
        return mock_resp

    def test_run_without_tools(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_text_response("Hello")
        agent = create_agent(AgentRole.CRITIC, client=mock_client)
        msg = agent.run("test prompt")
        self.assertEqual(msg.content, "Hello")
        call_kwargs = mock_client.chat.completions.create.call_args
        self.assertNotIn("tools", call_kwargs.kwargs)

    def test_run_with_tools_no_calls(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_text_response("Analysis done.")
        toolkit = AgentToolkit()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        agent.toolkit = toolkit
        msg = agent.run("test prompt")
        self.assertEqual(msg.content, "Analysis done.")
        call_kwargs = mock_client.chat.completions.create.call_args
        self.assertIn("tools", call_kwargs.kwargs)

    def test_run_with_tool_calls(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            self._mock_tool_call_response("find_skill", {"description": "Ising model"}),
            self._mock_text_response("Found Ising skill with Wolff algorithm."),
        ]
        toolkit = AgentToolkit()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        agent.toolkit = toolkit
        msg = agent.run("What skills are available for Ising?")
        self.assertEqual(msg.content, "Found Ising skill with Wolff algorithm.")
        self.assertEqual(mock_client.chat.completions.create.call_count, 2)
        self.assertIn("tool_calls", msg.artifacts)
        self.assertEqual(msg.artifacts["tool_calls"][0]["tool"], "find_skill")

    def test_run_max_tool_rounds(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_tool_call_response(
            "rag_query", {"query": "test"},
        )
        toolkit = AgentToolkit()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        agent.toolkit = toolkit
        msg = agent.run("test", max_tool_rounds=2)
        self.assertEqual(mock_client.chat.completions.create.call_count, 3)


def _mock_response(content, tool_calls=None):
    """Helper: create a mock LLM response."""
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock()]
    mock_resp.choices[0].message.content = content
    mock_resp.choices[0].message.tool_calls = tool_calls
    return mock_resp


class TestTasteScore(unittest.TestCase):
    """TasteScore evaluation before pipeline execution."""

    def test_taste_score_defaults(self):
        score = TasteScore()
        self.assertEqual(score.novelty, 0.0)
        self.assertEqual(score.recommendation, "")
        self.assertEqual(score.suggestions, [])

    def test_taste_pursue(self):
        pipeline = self._make_pipeline()
        score = pipeline.evaluate_taste()
        self.assertIsInstance(score, TasteScore)
        self.assertIn(score.recommendation, ["pursue", "refine", "abandon"])

    def test_taste_abandon_stops_pipeline(self):
        pipeline = self._make_pipeline()

        def side_effect(**kwargs):
            if kwargs.get("response_format"):
                return _mock_response(json.dumps({
                    "novelty": 0.1, "tractability": 0.1, "impact": 0.1,
                    "recommendation": "abandon",
                    "reasoning": "Already solved exactly.",
                    "suggestions": [],
                }))
            return _mock_response("Test response.")

        pipeline.client.chat.completions.create.side_effect = side_effect
        results = pipeline.run()
        # Pipeline should stop after taste — no stages run
        self.assertIn("_taste", results)
        self.assertNotIn(PipelineStage.RETRIEVE, results)

    def test_taste_skip(self):
        pipeline = self._make_pipeline()
        results = pipeline.run(skip_taste=True)
        # Taste should not be in results
        self.assertNotIn("_taste", results)
        # But pipeline should still run
        self.assertIn(PipelineStage.RETRIEVE, results)

    def test_taste_in_summary(self):
        pipeline = self._make_pipeline()
        pipeline.run()
        summary = pipeline.summary()
        self.assertIn("taste", summary.lower())

    def _make_pipeline(self):
        mock_client = MagicMock()

        def default_side_effect(**kwargs):
            if kwargs.get("response_format"):
                return _mock_response(json.dumps({
                    "proceed": True, "reason": "All clear",
                    "novelty": 0.7, "tractability": 0.9, "impact": 0.6,
                    "recommendation": "pursue",
                    "reasoning": "Good hypothesis.",
                    "suggestions": [],
                }))
            else:
                return _mock_response("Test response -- all looks good.")

        mock_client.chat.completions.create.side_effect = default_side_effect
        toolkit = AgentToolkit()
        return ResearchPipeline(
            hypothesis="O(n) loop model on honeycomb",
            client=mock_client,
            toolkit=toolkit,
            verbose=False,
        )


class TestPipelineGateLogic(unittest.TestCase):
    """Test the 5-stage pipeline with mocked LLM responses and structured gates."""

    def _make_pipeline(self):
        mock_client = MagicMock()

        def default_side_effect(**kwargs):
            if kwargs.get("response_format"):
                return _mock_response(json.dumps({
                    "proceed": True, "reason": "All clear",
                }))
            else:
                return _mock_response("Test response -- all looks good.")

        mock_client.chat.completions.create.side_effect = default_side_effect
        toolkit = AgentToolkit()
        return ResearchPipeline(
            hypothesis="O(n) loop model on honeycomb",
            client=mock_client,
            toolkit=toolkit,
            verbose=False,
        )

    def test_retrieve_always_proceeds(self):
        pipeline = self._make_pipeline()
        result = pipeline.stage_retrieve()
        self.assertTrue(result.gate.proceed)
        self.assertEqual(result.stage, PipelineStage.RETRIEVE)

    def test_retrieve_populates_rag_context(self):
        pipeline = self._make_pipeline()
        pipeline.stage_retrieve()
        self.assertTrue(len(pipeline.context.rag_context) > 0)

    def test_retrieve_populates_skill_match(self):
        pipeline = self._make_pipeline()
        pipeline.stage_retrieve()
        self.assertIn("name", pipeline.context.skill_match)

    def test_plan_proceeds_on_clean_review(self):
        pipeline = self._make_pipeline()
        result = pipeline.stage_plan()
        self.assertTrue(result.gate.proceed)
        self.assertEqual(result.stage, PipelineStage.PLAN)

    def test_plan_blocks_on_gate_failure(self):
        pipeline = self._make_pipeline()

        def side_effect(**kwargs):
            if kwargs.get("response_format"):
                return _mock_response(json.dumps({
                    "proceed": False,
                    "reason": "Broken symmetry invalidates plan",
                    "issues": ["Broken symmetry"],
                }))
            else:
                return _mock_response("Analysis complete.")

        pipeline.client.chat.completions.create.side_effect = side_effect
        result = pipeline.stage_plan()
        self.assertFalse(result.gate.proceed)
        self.assertEqual(result.gate.redirect_to, PipelineStage.RETRIEVE)

    def test_generate_uses_template_codegen(self):
        pipeline = self._make_pipeline()
        pipeline.context.skill_match = {"name": "ising"}
        pipeline.context.lattice = "square"
        result = pipeline.stage_generate()
        self.assertEqual(result.artifacts.get("code_source"), "template")
        self.assertIn("simulation.py", pipeline.context.code_files)

    def test_generate_falls_back_to_llm(self):
        pipeline = self._make_pipeline()
        # No skill match → skip template codegen
        pipeline.context.skill_match = {}
        # Mock generate_code to fail → forces LLM fallback
        original_call = pipeline.toolkit.call
        def patched_call(name, args=None):
            if name == "generate_code":
                raise RuntimeError("compiler unavailable")
            return original_call(name, args)
        pipeline.toolkit.call = patched_call
        result = pipeline.stage_generate()
        self.assertEqual(result.artifacts.get("code_source"), "llm")

    def test_validate_runs_with_ising_skill(self):
        pipeline = self._make_pipeline()
        pipeline.context.skill_match = {"name": "ising", "benchmarks": {"square_Tc": 2.269}}
        pipeline.context.lattice = "square"
        pipeline.context.code_files["simulation.py"] = "# placeholder"
        result = pipeline.stage_validate()
        self.assertEqual(result.stage, PipelineStage.VALIDATE)
        # Simulation should have been attempted
        self.assertIn("simulation_ran", result.artifacts)

    def test_validate_gate_failure_stores_diagnosis(self):
        pipeline = self._make_pipeline()
        pipeline.context.skill_match = {"name": "ising", "benchmarks": {}}
        pipeline.context.lattice = "square"
        pipeline.context.simulation_results = {}

        def side_effect(**kwargs):
            if kwargs.get("response_format"):
                return _mock_response(json.dumps({
                    "proceed": False,
                    "reason": "Binder cumulant mismatch",
                    "issues": ["U4 = 0.45, expected 0.61"],
                }))
            else:
                return _mock_response("FAIL: Binder mismatch.")

        pipeline.client.chat.completions.create.side_effect = side_effect
        result = pipeline.stage_validate()
        self.assertFalse(result.gate.proceed)
        self.assertIn("_failure_diagnosis", pipeline.context.simulation_results)

    def test_iterate_patches_code(self):
        pipeline = self._make_pipeline()
        pipeline.context.code_files["simulation.py"] = "# broken code"
        pipeline.context.simulation_results = {
            "_failure_diagnosis": "Acceptance ratio has wrong sign",
        }
        result = pipeline.stage_iterate()
        self.assertTrue(result.gate.proceed)
        self.assertEqual(result.stage, PipelineStage.ITERATE)
        # Diagnosis should be cleared
        self.assertNotIn("_failure_diagnosis", pipeline.context.simulation_results)

    def test_full_pipeline_with_mock(self):
        pipeline = self._make_pipeline()
        results = pipeline.run(skip_taste=True)
        # Should have at least RETRIEVE, PLAN, GENERATE, VALIDATE
        self.assertIn(PipelineStage.RETRIEVE, results)
        self.assertIn(PipelineStage.PLAN, results)
        self.assertIn(PipelineStage.GENERATE, results)
        self.assertIn(PipelineStage.VALIDATE, results)

    def test_pipeline_halts_on_plan_failure(self):
        pipeline = self._make_pipeline()

        call_count = [0]

        def side_effect(**kwargs):
            call_count[0] += 1
            if kwargs.get("response_format"):
                # Plan gate fails
                return _mock_response(json.dumps({
                    "proceed": False,
                    "reason": "Fundamental physics error",
                }))
            else:
                return _mock_response("Test response.")

        pipeline.client.chat.completions.create.side_effect = side_effect
        results = pipeline.run(skip_taste=True)
        # Should halt after PLAN (RETRIEVE always proceeds, PLAN gate blocks)
        self.assertIn(PipelineStage.RETRIEVE, results)
        self.assertIn(PipelineStage.PLAN, results)
        self.assertNotIn(PipelineStage.GENERATE, results)

    def test_validation_loop_iterates(self):
        pipeline = self._make_pipeline()

        gate_count = [0]

        def side_effect(**kwargs):
            if kwargs.get("response_format"):
                gate_count[0] += 1
                # Gate 1 = PLAN (pass), Gate 2 = GENERATE (pass),
                # Gate 3 = first VALIDATE (fail), Gate 4 = second VALIDATE (pass)
                if gate_count[0] <= 2:
                    return _mock_response(json.dumps({
                        "proceed": True, "reason": "OK",
                    }))
                elif gate_count[0] == 3:
                    return _mock_response(json.dumps({
                        "proceed": False, "reason": "Binder mismatch",
                    }))
                else:
                    return _mock_response(json.dumps({
                        "proceed": True, "reason": "Fixed",
                    }))
            else:
                return _mock_response("Test response.")

        pipeline.client.chat.completions.create.side_effect = side_effect
        results = pipeline.run(max_iterations=3, skip_taste=True)
        # Should have both VALIDATE and ITERATE
        self.assertIn(PipelineStage.VALIDATE, results)
        self.assertIn(PipelineStage.ITERATE, results)

    def test_pipeline_summary(self):
        pipeline = self._make_pipeline()
        pipeline.run(skip_taste=True)
        summary = pipeline.summary()
        self.assertIn("Research Pipeline Summary", summary)
        self.assertIn("1_retrieve", summary)

    def test_pipeline_toolkit_attached_to_agents(self):
        pipeline = self._make_pipeline()
        agent = pipeline._agent(AgentRole.RESEARCHER)
        self.assertIsNotNone(agent.toolkit)
        self.assertIsInstance(agent.toolkit, AgentToolkit)

    def test_gate_evaluate_returns_structured_decision(self):
        pipeline = self._make_pipeline()
        msg = AgentMessage(sender="critic", content="Found issues with symmetry.")
        gate = pipeline._evaluate_gate(PipelineStage.PLAN, [msg])
        self.assertIsInstance(gate, GateDecision)
        self.assertTrue(gate.proceed)
        self.assertIsNone(gate.redirect_to)

    def test_gate_evaluate_with_redirect(self):
        pipeline = self._make_pipeline()

        def side_effect(**kwargs):
            return _mock_response(json.dumps({
                "proceed": False,
                "reason": "Fundamental error",
            }))

        pipeline.client.chat.completions.create.side_effect = side_effect
        msg = AgentMessage(sender="critic", content="Sign problem.")
        gate = pipeline._evaluate_gate(
            PipelineStage.PLAN, [msg],
            redirect_target=PipelineStage.RETRIEVE,
        )
        self.assertFalse(gate.proceed)
        self.assertEqual(gate.redirect_to, PipelineStage.RETRIEVE)

    def test_cross_verify_runs_when_configured(self):
        pipeline = self._make_pipeline()
        pipeline.cross_verify_model = "gpt-4o-mini"
        pipeline.context.skill_match = {"name": "ising", "benchmarks": {"square_Tc": "2.269"}}
        pipeline.context.lattice = "square"
        result = pipeline.stage_validate()
        self.assertEqual(result.stage, PipelineStage.VALIDATE)
        # Cross-verification should have been attempted
        self.assertTrue(result.artifacts.get("cross_verified", False))

    def test_cross_verify_skipped_when_not_configured(self):
        pipeline = self._make_pipeline()
        # cross_verify_model defaults to None
        pipeline.context.skill_match = {"name": "ising", "benchmarks": {}}
        pipeline.context.lattice = "square"
        result = pipeline.stage_validate()
        self.assertNotIn("cross_verified", result.artifacts)

    def test_gate_evaluate_handles_malformed_json(self):
        pipeline = self._make_pipeline()

        def side_effect(**kwargs):
            return _mock_response("not valid json {{{")

        pipeline.client.chat.completions.create.side_effect = side_effect
        msg = AgentMessage(sender="critic", content="test")
        gate = pipeline._evaluate_gate(PipelineStage.PLAN, [msg])
        self.assertFalse(gate.proceed)  # fail-closed on parse error


class TestCreateAgent(unittest.TestCase):

    def test_create_researcher(self):
        mock_client = MagicMock()
        agent = create_agent(AgentRole.RESEARCHER, client=mock_client)
        self.assertEqual(agent.role, AgentRole.RESEARCHER)
        self.assertFalse(agent.can_edit_code)
        self.assertIn("rag_query", agent.tools)
        self.assertIn("web_search", agent.tools)

    def test_create_coder(self):
        mock_client = MagicMock()
        agent = create_agent(AgentRole.CODER, client=mock_client)
        self.assertTrue(agent.can_edit_code)
        self.assertIn("python_exec", agent.tools)
        self.assertIn("compile_blueprint", agent.tools)

    def test_system_prompt_injection(self):
        mock_client = MagicMock()
        agent = create_agent(AgentRole.CRITIC, client=mock_client)
        ctx = AgentContext(
            hypothesis="test",
            symbols={"n": "loop fugacity, n >= 0"},
            skill_match={"name": "ising", "algorithms": ["wolff"]},
        )
        prompt = agent._build_system(ctx)
        self.assertIn("SYMBOL REGISTRY", prompt)
        self.assertIn("loop fugacity", prompt)
        self.assertIn("PROHIBITED from writing or editing code", prompt)
        self.assertIn("MATCHED SIMULATION SKILL", prompt)
        self.assertIn("ising", prompt)


class TestCodegenTemplates(unittest.TestCase):
    """Template code generation produces valid scripts."""

    def test_generate_ising_square(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "ising"}, "square")
        self.assertIsNotNone(code)
        self.assertIn("Ising", code)
        self.assertIn("build_square", code)
        self.assertIn("def main():", code)

    def test_generate_ising_honeycomb(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "ising"}, "honeycomb")
        self.assertIsNotNone(code)
        self.assertIn("build_honeycomb", code)

    def test_generate_worm_honeycomb(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "loop_model"}, "honeycomb")
        self.assertIsNotNone(code)
        self.assertIn("worm_sweep_until_eulerian", code)

    def test_generate_worm_square_unsupported(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "loop_model"}, "square")
        self.assertIsNone(code)

    def test_generate_potts(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "potts"}, "square", {"q": 4})
        self.assertIsNotNone(code)
        self.assertIn("potts_sweep", code)

    def test_generate_xy(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "xy"}, "square")
        self.assertIsNotNone(code)
        self.assertIn("xy_sweep", code)

    def test_generate_unknown_skill(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "unknown_model"}, "square")
        self.assertIsNone(code)

    def test_generate_clock(self):
        from physicsrag.codegen_templates import generate_from_skill
        code = generate_from_skill({"name": "clock"}, "square", {"q": 6})
        self.assertIsNotNone(code)
        self.assertIn("clock_sweep", code)
        self.assertIn("clock_energy", code)
        self.assertIn("clock_magnetization", code)

    def test_supported_skills(self):
        from physicsrag.codegen_templates import supported_skills
        skills = supported_skills()
        self.assertIn("ising", skills)
        self.assertIn("loop_model", skills)
        self.assertIn("potts", skills)
        self.assertIn("clock", skills)
        self.assertIn("xy", skills)


if __name__ == "__main__":
    unittest.main()
