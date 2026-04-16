"""5-stage research pipeline with structured gates and validation loop.

Stages:
  1. RETRIEVE  — RAG document search + skill registry lookup + web search
  2. PLAN      — blueprint compilation via compiler pipeline
  3. GENERATE  — template codegen → compiler codegen → LLM fallback
  4. VALIDATE  — run simulation + verify against benchmarks + cross-verify
  5. ITERATE   — diagnose failure + patch code (only runs on VALIDATE failure)

Gates (structured JSON evaluation):
  - PLAN gate:     blueprint has fundamental issues → back to RETRIEVE
  - GENERATE gate: code has obvious bugs → stay, reviewer catches them
  - VALIDATE gate: benchmark mismatch → trigger ITERATE

Validation loop:
  VALIDATE ←→ ITERATE cycles up to max_iterations times.
  ITERATE patches code based on the verifier's diagnosis, then re-validates.

Cross-verification (inspired by Schwartz "Vibe Physics", Anthropic 2025):
  When cross_verify_model is set, a second LLM independently reviews the
  verifier's conclusions. Disagreements between the two models are flagged,
  reducing the risk of fabricated verification that a single model might produce.

Integration points:
  - RETRIEVE uses real RAG vectorstore + skill registry + web search
  - PLAN uses compiler pipeline (graph → blueprint)
  - GENERATE uses template codegen (deterministic) before LLM fallback
  - VALIDATE uses papersim to execute actual simulations
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from physicsrag.llm import LLMClient

from .base import Agent, AgentContext, AgentMessage, AgentRole
from .roles import create_agent
from .registry import SymbolRegistry
from .tools import AgentToolkit


class PipelineStage(str, Enum):
    RETRIEVE = "1_retrieve"
    PLAN = "2_plan"
    GENERATE = "3_generate"
    VALIDATE = "4_validate"
    ITERATE = "5_iterate"


@dataclass
class GateDecision:
    """Decision at a stage gate."""
    proceed: bool
    redirect_to: Optional[PipelineStage] = None
    reason: str = ""


@dataclass
class TasteScore:
    """Evaluation of a research hypothesis before pipeline execution.

    Inspired by "AI Can Learn Scientific Taste" (arXiv:2603.14473).
    Scores a hypothesis on three axes before committing compute:
      - novelty: is this question already answered?
      - tractability: can we actually simulate this?
      - impact: would results be scientifically interesting?
    """
    novelty: float = 0.0       # 0-1: how novel is this study?
    tractability: float = 0.0  # 0-1: can we simulate it with available tools?
    impact: float = 0.0        # 0-1: would the results be scientifically useful?
    recommendation: str = ""   # "pursue", "refine", "abandon"
    reasoning: str = ""        # detailed explanation
    suggestions: list[str] = field(default_factory=list)  # how to improve the hypothesis


@dataclass
class StageResult:
    """Output from a pipeline stage."""
    stage: PipelineStage
    messages: list[AgentMessage]
    gate: GateDecision
    duration_sec: float = 0.0
    artifacts: dict[str, Any] = field(default_factory=dict)


TASTE_EVAL_PROMPT = """You are a scientific taste evaluator for computational physics research.

Given a research hypothesis and context (available simulation tools, existing literature),
evaluate whether this study is worth pursuing. You are judging the QUESTION, not the execution.

Score each axis from 0.0 to 1.0:

1. NOVELTY (0 = textbook exercise, 1 = unexplored frontier)
   - Is the critical behavior already known exactly?
   - Has this specific model/lattice/parameter regime been studied?
   - Would the results confirm known results (low) or probe unknown territory (high)?

2. TRACTABILITY (0 = impossible with current tools, 1 = straightforward)
   - Do we have the right algorithm (Metropolis, Wolff, worm)?
   - Is the system size achievable (no sign problem, no critical slowing)?
   - Are there known benchmarks to validate against?

3. IMPACT (0 = nobody would cite this, 1 = resolves an open question)
   - Does it test a theoretical prediction?
   - Does it bridge two fields or extend a known result?
   - Would the community find the results surprising or useful?

Respond ONLY with a JSON object:
{
    "novelty": 0.0-1.0,
    "tractability": 0.0-1.0,
    "impact": 0.0-1.0,
    "recommendation": "pursue" | "refine" | "abandon",
    "reasoning": "2-3 sentence explanation",
    "suggestions": ["list of ways to make the study more impactful"]
}

Guidelines:
- "pursue": combined score > 1.5 AND no axis below 0.3
- "refine": one axis is weak but fixable (e.g., change lattice, add observable)
- "abandon": novelty < 0.2 (already solved) or tractability < 0.2 (can't do it)
- Be honest. A study of the 2D Ising model on a square lattice has novelty ~0.1."""


GATE_EVAL_PROMPT = """You are a pipeline gate evaluator for computational physics research.

Given the outputs from a pipeline stage, decide whether the work is sound and should proceed, or whether there are blocking issues that require redirecting to an earlier stage.

Respond ONLY with a JSON object (no markdown, no explanation outside the JSON):
{
    "proceed": true or false,
    "reason": "one-sentence explanation",
    "issues": ["list of specific issues, if any"]
}

Guidelines:
- BLOCK (proceed=false) for: sign problems, broken symmetries, detailed balance violations, incorrect acceptance ratios, fundamental physics errors, benchmark mismatches > 5 sigma, code that crashes or produces NaN.
- PASS (proceed=true) for: minor style issues, suggestions for improvement, incomplete but correct work, missing optimizations.
- Be conservative: only block for genuine physics or correctness problems."""


class ResearchPipeline:
    """5-stage computational physics research pipeline.

    Integrates: RAG → Skill Registry → Compiler → Template Codegen → papersim Simulation.

    Agents use OpenAI function calling to invoke real tools. Gate decisions
    use structured JSON output. The VALIDATE→ITERATE loop automatically
    diagnoses and patches code when benchmarks fail.

    Usage:
        pipeline = ResearchPipeline(hypothesis="2D Ising model on square lattice")
        results = pipeline.run()
    """

    def __init__(
        self,
        hypothesis: str,
        model_name: str = "",
        lattice: str = "honeycomb",
        client: LLMClient | None = None,
        model: str = "gpt-4o",
        cross_verify_model: str | None = None,
        toolkit: AgentToolkit | None = None,
        verbose: bool = True,
    ):
        self.client = client or LLMClient()
        self.model = model
        self.cross_verify_model = cross_verify_model
        self.verbose = verbose
        self.toolkit = toolkit or AgentToolkit()
        self.registry = SymbolRegistry()

        self.context = AgentContext(
            hypothesis=hypothesis,
            model_name=model_name or hypothesis,
            lattice=lattice,
            symbols=self.registry.to_dict(),
        )

        self.results: dict[PipelineStage, StageResult] = {}
        self._agents_cache: dict[AgentRole, Agent] = {}

    def _agent(self, role: AgentRole) -> Agent:
        """Get or create an agent (cached per role, with toolkit attached)."""
        if role not in self._agents_cache:
            self._agents_cache[role] = create_agent(
                role, client=self.client, model=self.model,
            )
            self._agents_cache[role].toolkit = self.toolkit
        return self._agents_cache[role]

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    def _evaluate_gate(
        self,
        stage: PipelineStage,
        agent_outputs: list[AgentMessage],
        redirect_target: PipelineStage | None = None,
    ) -> GateDecision:
        """Evaluate a gate using structured JSON output from the LLM."""
        output_summary = "\n\n".join(
            f"[{msg.sender}]: {msg.content}" for msg in agent_outputs
        )

        prompt = (
            f"Stage: {stage.value}\n"
            f"Hypothesis: {self.context.hypothesis}\n"
            f"Lattice: {self.context.lattice}\n\n"
            f"Agent outputs:\n{output_summary[:4000]}\n\n"
            f"Should this stage proceed to the next, or are there blocking issues?"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": GATE_EVAL_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            raw = json.loads(response.choices[0].message.content)
            proceed = raw.get("proceed", True)
            reason = raw.get("reason", "")
            issues = raw.get("issues", [])
            if issues:
                reason = f"{reason} Issues: {'; '.join(issues)}"
        except (json.JSONDecodeError, AttributeError, KeyError) as e:
            proceed = False
            raw_content = getattr(response.choices[0].message, "content", "") if "response" in dir() else ""
            reason = f"Gate evaluation failed to parse (blocking by default): {e}"
            self._log(f"  [gate] Parse failure — raw LLM output: {raw_content[:300]}")

        return GateDecision(
            proceed=proceed,
            redirect_to=redirect_target if not proceed else None,
            reason=reason,
        )

    def _cross_verify(
        self,
        verifier_msg: AgentMessage,
        sim_results: dict,
    ) -> AgentMessage | None:
        """Independent review of the verifier's conclusions using a second model.

        A different LLM reviews the same simulation data and the verifier's
        report, looking specifically for:
        - Claims the verifier made without supporting evidence
        - Numerical comparisons that don't match the data
        - Checks the verifier claimed to perform but skipped
        - Disagreements in pass/fail assessment

        Returns a cross-verification message, or None if cross_verify_model is not set.
        """
        if not self.cross_verify_model:
            return None

        cross_prompt = (
            f"You are an independent reviewer. A verifier agent produced the report below "
            f"after checking simulation results. Your job is to audit the verifier's work.\n\n"
            f"VERIFIER REPORT:\n{verifier_msg.content[:2000]}\n\n"
            f"RAW SIMULATION DATA:\n{json.dumps(sim_results, indent=2, default=str)[:2000]}\n\n"
            f"BENCHMARKS:\n{json.dumps(self.context.skill_match.get('benchmarks', {}), default=str)}\n\n"
            f"Check:\n"
            f"1. Did the verifier actually compare numbers, or just claim 'results match'?\n"
            f"2. Are the verifier's numerical claims consistent with the raw data above?\n"
            f"3. Did the verifier skip any checks without saying so?\n"
            f"4. Do you agree with the PASS/FAIL assessment? If not, explain why.\n\n"
            f"Be concise. Format: AGREE/DISAGREE, then specific findings."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.cross_verify_model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": "You are an independent physics simulation auditor. Be precise and quantitative."},
                    {"role": "user", "content": cross_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            return AgentMessage(
                sender="cross-verifier",
                content=content,
                stage=PipelineStage.VALIDATE,
            )
        except Exception as e:
            self._log(f"  [cross-verify] Failed: {e}")
            return None

    # ────────────────────────────────────────────────────────────
    # Taste evaluation (pre-pipeline)
    # ────────────────────────────────────────────────────────────

    def evaluate_taste(self) -> TasteScore:
        """Score the hypothesis on novelty, tractability, and impact.

        Runs before the pipeline commits compute. Uses RAG context and
        skill registry to ground the evaluation in what we can actually do.

        Returns a TasteScore. If recommendation is "abandon", the pipeline
        will not run. If "refine", suggestions are logged.
        """
        self._log("\n=== TASTE EVALUATION ===")
        t0 = time.time()

        # Gather context for grounded evaluation
        rag_context = self.toolkit.call("rag_query", {
            "query": self.context.hypothesis,
            "top_k": 5,
        })

        skill_match = self.toolkit.call("find_skill", {
            "description": self.context.hypothesis,
        })
        skill_info = ""
        if isinstance(skill_match, dict) and skill_match:
            skill_info = (
                f"Available skill: {skill_match.get('name')}\n"
                f"Algorithms: {skill_match.get('algorithms', [])}\n"
                f"Benchmarks: {skill_match.get('benchmarks', {})}\n"
            )

        prompt = (
            f"Hypothesis: {self.context.hypothesis}\n"
            f"Lattice: {self.context.lattice}\n\n"
            f"Available simulation tools:\n{skill_info or 'No matching skill found.'}\n\n"
            f"Related literature:\n{str(rag_context)[:1500]}\n\n"
            f"Evaluate this research hypothesis."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": TASTE_EVAL_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )
            raw = json.loads(response.choices[0].message.content)
            score = TasteScore(
                novelty=float(raw.get("novelty", 0.5)),
                tractability=float(raw.get("tractability", 0.5)),
                impact=float(raw.get("impact", 0.5)),
                recommendation=raw.get("recommendation", "pursue"),
                reasoning=raw.get("reasoning", ""),
                suggestions=raw.get("suggestions", []),
            )
        except (json.JSONDecodeError, AttributeError, KeyError):
            score = TasteScore(
                novelty=0.5, tractability=0.5, impact=0.5,
                recommendation="pursue",
                reasoning="Taste evaluation failed to parse — defaulting to pursue",
            )

        dt = time.time() - t0
        self._log(f"  Novelty:      {score.novelty:.2f}")
        self._log(f"  Tractability: {score.tractability:.2f}")
        self._log(f"  Impact:       {score.impact:.2f}")
        self._log(f"  → {score.recommendation.upper()}: {score.reasoning}")
        if score.suggestions:
            for s in score.suggestions:
                self._log(f"    - {s}")
        self._log(f"  ({dt:.1f}s)")

        return score

    # ────────────────────────────────────────────────────────────
    # Stage 1: RETRIEVE
    # ────────────────────────────────────────────────────────────

    def stage_retrieve(self) -> StageResult:
        """Gather knowledge: RAG search + skill lookup + web search.

        The researcher agent can invoke all three tools via function calling.
        Results are stored in context for downstream stages.
        """
        self._log("\n=== STAGE 1: RETRIEVE ===")
        t0 = time.time()
        artifacts = {}

        # ── Real tool calls (parallel-ready) ──
        rag_context = self.toolkit.call("rag_query", {
            "query": f"{self.context.hypothesis} {self.context.lattice} Monte Carlo",
            "top_k": 10,
        })
        self.context.rag_context = str(rag_context)
        artifacts["rag_chars"] = len(str(rag_context))
        self._log(f"  [RAG] Retrieved {artifacts['rag_chars']} chars")

        skill_match = self.toolkit.call("find_skill", {
            "description": self.context.hypothesis,
        })
        if skill_match and isinstance(skill_match, dict):
            self.context.skill_match = skill_match
            artifacts["skill"] = skill_match.get("name", "none")
            self._log(f"  [Skill] Matched: {artifacts['skill']}")

        # ── Researcher synthesizes with function calling ──
        researcher = self._agent(AgentRole.RESEARCHER)
        research_msg = researcher.run(
            f"Research this hypothesis for a Monte Carlo study:\n\n"
            f"Hypothesis: {self.context.hypothesis}\n"
            f"Lattice: {self.context.lattice}\n\n"
            f"Use your tools to:\n"
            f"1. Search the document library for relevant physics\n"
            f"2. Find available simulation skills\n"
            f"3. Search the web for reference implementations\n\n"
            f"Summarize: symmetry, expected phases, known results, algorithms to use.",
            self.context,
        )
        research_msg.stage = PipelineStage.RETRIEVE
        self._log(f"  [researcher] {research_msg.content[:200]}...")

        if "H =" in research_msg.content or "Z =" in research_msg.content:
            self.context.hamiltonian = research_msg.content

        self.context.stage_history.append(research_msg)

        # RETRIEVE always proceeds (empty context is handled downstream)
        gate = GateDecision(proceed=True, reason="Knowledge gathered")
        return StageResult(
            stage=PipelineStage.RETRIEVE,
            messages=[research_msg],
            gate=gate,
            duration_sec=time.time() - t0,
            artifacts=artifacts,
        )

    # ────────────────────────────────────────────────────────────
    # Stage 2: PLAN
    # ────────────────────────────────────────────────────────────

    def stage_plan(self) -> StageResult:
        """Build a simulation blueprint via the compiler pipeline.

        The researcher designs the simulation plan, then the critic reviews it.
        If a skill match exists, auto-selects algorithm and benchmarks.
        """
        self._log("\n=== STAGE 2: PLAN ===")
        t0 = time.time()
        artifacts = {}

        # ── Try real compiler pipeline ──
        blueprint = None
        try:
            bp_result = self.toolkit.call("compile_blueprint", {
                "model_description": self.context.hypothesis,
            })
            if isinstance(bp_result, dict) and "error" not in str(bp_result).lower()[:50]:
                blueprint = bp_result
                self.context.blueprint = blueprint
                artifacts["blueprint_source"] = "compiler"
                self._log(f"  [Compiler] Blueprint compiled: {list(blueprint.keys())[:5]}")
        except Exception as e:
            self._log(f"  [Compiler] Blueprint failed: {e}")

        # ── Researcher designs simulation plan ──
        researcher = self._agent(AgentRole.RESEARCHER)
        plan_prompt = (
            f"Design a simulation plan for: {self.context.hypothesis}\n"
            f"Lattice: {self.context.lattice}\n"
        )
        if self.context.skill_match:
            sm = self.context.skill_match
            plan_prompt += (
                f"\nMatched skill: {sm.get('name')}\n"
                f"Algorithms: {sm.get('algorithms', [])}\n"
                f"Benchmarks: {sm.get('benchmarks', {})}\n"
            )
            artifacts["skill_algorithms"] = sm.get("algorithms", [])

        plan_prompt += (
            f"\nSpecify:\n"
            f"1. MC algorithm and why\n"
            f"2. System sizes for FSS\n"
            f"3. Parameter ranges to sweep\n"
            f"4. Observables to measure\n"
            f"5. Thermalization + measurement protocol"
        )

        plan_msg = researcher.run(plan_prompt, self.context)
        plan_msg.stage = PipelineStage.PLAN
        self._log(f"  [researcher] {plan_msg.content[:200]}...")

        # ── Critic reviews the plan ──
        critic = self._agent(AgentRole.CRITIC)
        critic_msg = critic.run(
            f"Review this simulation plan:\n\n{plan_msg.content}\n\n"
            f"Hypothesis: {self.context.hypothesis}\n"
            f"Check: symmetry preservation, algorithm choice, parameter coverage.",
            self.context,
        )
        critic_msg.stage = PipelineStage.PLAN
        self._log(f"  [critic] {critic_msg.content[:200]}...")

        self.context.stage_history.extend([plan_msg, critic_msg])

        # Gate: structured evaluation
        gate = self._evaluate_gate(
            PipelineStage.PLAN,
            [plan_msg, critic_msg],
            redirect_target=PipelineStage.RETRIEVE,
        )

        if not blueprint:
            artifacts["blueprint_source"] = "none"

        return StageResult(
            stage=PipelineStage.PLAN,
            messages=[plan_msg, critic_msg],
            gate=gate,
            duration_sec=time.time() - t0,
            artifacts=artifacts,
        )

    # ────────────────────────────────────────────────────────────
    # Stage 3: GENERATE
    # ────────────────────────────────────────────────────────────

    def stage_generate(self) -> StageResult:
        """Generate simulation code: templates → compiler → LLM fallback.

        Priority:
          1. Template codegen (deterministic, tested components)
          2. Compiler pipeline (graph → blueprint → code)
          3. CODER agent writes code via function calling

        If re-entering from ITERATE, the coder patches existing code
        based on the validation failure diagnosis.
        """
        self._log("\n=== STAGE 3: GENERATE ===")
        t0 = time.time()
        artifacts = {}
        generated_code = None

        # Check if we're iterating (have previous code + failure)
        is_iterating = (
            "simulation.py" in self.context.code_files
            and self.context.simulation_results.get("_failure_diagnosis")
        )

        if is_iterating:
            # ── ITERATE MODE: patch existing code ──
            self._log("  [ITERATE] Patching code based on validation failure...")
            coder = self._agent(AgentRole.CODER)
            diagnosis = self.context.simulation_results["_failure_diagnosis"]
            old_code = self.context.code_files["simulation.py"]

            patch_msg = coder.run(
                f"The simulation code below failed validation:\n\n"
                f"DIAGNOSIS: {diagnosis}\n\n"
                f"CODE:\n{old_code[:3000]}\n\n"
                f"Fix the specific bug identified in the diagnosis. "
                f"Apply a minimal surgical fix — do NOT rewrite working code.",
                self.context,
            )
            patch_msg.stage = PipelineStage.ITERATE
            generated_code = patch_msg.content
            # Extract code block if wrapped in markdown
            if "```python" in generated_code:
                generated_code = generated_code.split("```python")[1].split("```")[0]
            elif "```" in generated_code:
                generated_code = generated_code.split("```")[1].split("```")[0]
            self.context.code_files["simulation.py"] = generated_code
            artifacts["code_source"] = "iteration_patch"
            self._log(f"  [coder] Patched {len(generated_code)} chars")
            self.context.stage_history.append(patch_msg)

        else:
            # ── FRESH GENERATION ──

            # 1. Try template codegen
            if self.context.skill_match:
                from physicsrag.codegen_templates import generate_from_skill
                generated_code = generate_from_skill(
                    self.context.skill_match,
                    self.context.lattice,
                )
                if generated_code:
                    self.context.code_files["simulation.py"] = generated_code
                    artifacts["code_source"] = "template"
                    self._log(f"  [Template] Generated {len(generated_code)} chars")

            # 2. Try compiler pipeline
            if generated_code is None:
                try:
                    code_result = self.toolkit.call("generate_code", {
                        "model_description": self.context.hypothesis,
                    })
                    if isinstance(code_result, str) and len(code_result) > 100:
                        generated_code = code_result
                        self.context.code_files["simulation.py"] = generated_code
                        artifacts["code_source"] = "compiler"
                        self._log(f"  [Compiler] Generated {len(generated_code)} chars")
                except Exception as e:
                    self._log(f"  [Compiler] Failed: {e}")

            # 3. LLM fallback
            if generated_code is None:
                coder = self._agent(AgentRole.CODER)
                code_msg = coder.run(
                    f"Write a complete Monte Carlo simulation for: {self.context.hypothesis}\n"
                    f"Lattice: {self.context.lattice}\n"
                    f"Use papersim library components where possible.\n"
                    f"Output a complete, runnable Python script.",
                    self.context,
                )
                code_msg.stage = PipelineStage.GENERATE
                generated_code = code_msg.content
                self.context.code_files["simulation.py"] = generated_code
                artifacts["code_source"] = "llm"
                self._log(f"  [coder] Generated {len(generated_code)} chars (LLM)")
                self.context.stage_history.append(code_msg)

        # ── Reviewer audits the code ──
        reviewer = self._agent(AgentRole.REVIEWER)
        review_msg = reviewer.run(
            f"Review this simulation code for correctness:\n\n"
            f"{generated_code[:3000] if generated_code else 'NO CODE'}\n\n"
            f"Check: detailed balance, indexing, numerical stability, benchmarks.",
            self.context,
        )
        review_msg.stage = PipelineStage.GENERATE
        self._log(f"  [reviewer] {review_msg.content[:200]}...")
        self.context.stage_history.append(review_msg)

        code_msg = AgentMessage(
            sender=artifacts.get("code_source", "unknown"),
            content=(generated_code[:500] + "...") if generated_code and len(generated_code) > 500 else (generated_code or ""),
            stage=PipelineStage.GENERATE,
            artifacts={"code_length": len(generated_code) if generated_code else 0},
        )

        # Gate: structured evaluation of reviewer findings
        gate = self._evaluate_gate(
            PipelineStage.GENERATE,
            [review_msg],
        )

        return StageResult(
            stage=PipelineStage.GENERATE,
            messages=[code_msg, review_msg],
            gate=gate,
            duration_sec=time.time() - t0,
            artifacts=artifacts,
        )

    # ────────────────────────────────────────────────────────────
    # Stage 4: VALIDATE
    # ────────────────────────────────────────────────────────────

    def stage_validate(self) -> StageResult:
        """Run simulation + verify results against benchmarks.

        Uses papersim to execute real simulations. The verifier agent
        compares results to known exact values and produces a
        PASS/FAIL diagnosis.
        """
        self._log("\n=== STAGE 4: VALIDATE ===")
        t0 = time.time()
        artifacts = {}

        # ── Run real simulation via toolkit ──
        sim_results = None
        skill_name = self.context.skill_match.get("name", "") if self.context.skill_match else ""

        if skill_name == "ising":
            self._log("  [papersim] Running Ising simulation...")
            sim_results = self.toolkit.call("run_ising", {
                "lattice": self.context.lattice,
                "L": 16,
                "n_therm": 500,
                "n_measure": 2000,
            })
        elif skill_name == "clock":
            self._log("  [papersim] Running clock model simulation...")
            sim_results = self.toolkit.call("run_clock", {
                "lattice": self.context.lattice,
                "L": 16,
                "n_therm": 1000,
                "n_measure": 3000,
            })
        elif skill_name == "loop_model":
            self._log("  [papersim] Running worm simulation...")
            sim_results = self.toolkit.call("run_worm", {
                "L": 12,
                "n_therm": 2000,
                "n_measure": 5000,
            })

        if isinstance(sim_results, dict) and "error" not in sim_results:
            self.context.simulation_results = sim_results
            artifacts["simulation_ran"] = True
            self._log(f"  [papersim] Complete: {list(sim_results.keys())}")
        else:
            artifacts["simulation_ran"] = False
            self._log(f"  [papersim] No simulation available for '{skill_name}'")

        # ── Verifier checks results ──
        verifier = self._agent(AgentRole.VERIFIER)

        if sim_results and isinstance(sim_results, dict) and "error" not in sim_results:
            verify_prompt = (
                f"Verify these simulation results for: {self.context.hypothesis}\n\n"
                f"Data: {json.dumps(sim_results, indent=2, default=str)[:2000]}\n\n"
                f"Benchmarks from skill: {json.dumps(self.context.skill_match.get('benchmarks', {}), default=str)}\n\n"
                f"Check: observable behavior, Binder crossing, known Tc, anomalies.\n"
                f"Report PASS or FAIL with specific diagnosis."
            )
        else:
            verify_prompt = (
                f"Plan verification for: {self.context.hypothesis}\n"
                f"No simulation data available. Define pass/fail criteria and "
                f"convergence tests for when the simulation runs."
            )

        verify_msg = verifier.run(verify_prompt, self.context)
        verify_msg.stage = PipelineStage.VALIDATE
        self._log(f"  [verifier] {verify_msg.content[:200]}...")
        self.context.stage_history.append(verify_msg)

        all_messages = [verify_msg]

        # ── Cross-verification with a second model ──
        if self.cross_verify_model and sim_results:
            self._log(f"  [cross-verify] Running independent review with {self.cross_verify_model}...")
            cross_msg = self._cross_verify(verify_msg, sim_results)
            if cross_msg:
                cross_msg.stage = PipelineStage.VALIDATE
                all_messages.append(cross_msg)
                artifacts["cross_verified"] = True
                self._log(f"  [cross-verify] {cross_msg.content[:200]}...")

        # Gate: structured evaluation
        gate = self._evaluate_gate(
            PipelineStage.VALIDATE,
            all_messages,
        )

        # If gate fails, store diagnosis for ITERATE
        if not gate.proceed:
            self.context.simulation_results["_failure_diagnosis"] = (
                f"Gate reason: {gate.reason}\n"
                f"Verifier output: {verify_msg.content[:1000]}"
            )

        return StageResult(
            stage=PipelineStage.VALIDATE,
            messages=[verify_msg],
            gate=gate,
            duration_sec=time.time() - t0,
            artifacts=artifacts,
        )

    # ────────────────────────────────────────────────────────────
    # Stage 5: ITERATE (only runs when VALIDATE fails)
    # ────────────────────────────────────────────────────────────

    def stage_iterate(self) -> StageResult:
        """Diagnose validation failure and patch code.

        This stage only runs when VALIDATE fails. The coder reads the
        failure diagnosis and applies a targeted fix to the simulation code.
        After patching, the pipeline loops back to VALIDATE.
        """
        self._log("\n=== STAGE 5: ITERATE ===")
        t0 = time.time()

        diagnosis = self.context.simulation_results.get("_failure_diagnosis", "Unknown failure")
        old_code = self.context.code_files.get("simulation.py", "")

        coder = self._agent(AgentRole.CODER)
        patch_msg = coder.run(
            f"The simulation failed validation:\n\n"
            f"DIAGNOSIS:\n{diagnosis}\n\n"
            f"CURRENT CODE:\n{old_code[:3000]}\n\n"
            f"Apply a minimal fix. Output the corrected complete script.",
            self.context,
        )
        patch_msg.stage = PipelineStage.ITERATE
        self._log(f"  [coder] {patch_msg.content[:200]}...")

        # Extract code from response
        patched = patch_msg.content
        if "```python" in patched:
            patched = patched.split("```python")[1].split("```")[0]
        elif "```" in patched:
            parts = patched.split("```")
            if len(parts) >= 2:
                patched = parts[1]

        self.context.code_files["simulation.py"] = patched
        self.context.stage_history.append(patch_msg)

        # Clear failure diagnosis for fresh validation
        self.context.simulation_results.pop("_failure_diagnosis", None)

        # ITERATE always "proceeds" — pipeline.run() handles the loop back to VALIDATE
        gate = GateDecision(proceed=True, reason="Code patched, ready for re-validation")
        return StageResult(
            stage=PipelineStage.ITERATE,
            messages=[patch_msg],
            gate=gate,
            duration_sec=time.time() - t0,
            artifacts={"patched_length": len(patched)},
        )

    # ────────────────────────────────────────────────────────────
    # Pipeline execution
    # ────────────────────────────────────────────────────────────

    STAGE_METHODS = {
        PipelineStage.RETRIEVE: "stage_retrieve",
        PipelineStage.PLAN: "stage_plan",
        PipelineStage.GENERATE: "stage_generate",
        PipelineStage.VALIDATE: "stage_validate",
        PipelineStage.ITERATE: "stage_iterate",
    }

    def run_stage(self, stage: PipelineStage) -> StageResult:
        """Run a single pipeline stage."""
        method = getattr(self, self.STAGE_METHODS[stage])
        result = method()
        self.results[stage] = result
        return result

    def run(self, max_iterations: int = 3, skip_taste: bool = False) -> dict[PipelineStage, StageResult]:
        """Run the full pipeline with validation loop.

        Flow:
          [TASTE] → RETRIEVE → PLAN → GENERATE → VALIDATE
                                                    ↓ (if fail)
                                                 ITERATE → VALIDATE → ...
                                                 (up to max_iterations)

        Args:
            max_iterations: Max VALIDATE↔ITERATE cycles.
            skip_taste: Skip taste evaluation (useful for known-good hypotheses).
        """
        self._log(f"\n{'='*60}")
        self._log(f"RESEARCH PIPELINE: {self.context.hypothesis}")
        self._log(f"{'='*60}")

        # ── Taste evaluation ──
        if not skip_taste:
            taste = self.evaluate_taste()
            self.results["_taste"] = taste  # store for summary()
            if taste.recommendation == "abandon":
                self._log(f"\n  >>> ABANDONED: {taste.reasoning}")
                return self.results
            if taste.recommendation == "refine":
                self._log(f"\n  >>> PROCEEDING WITH CAUTION (refine recommended)")

        # ── Linear stages: RETRIEVE → PLAN → GENERATE ──
        linear_stages = [PipelineStage.RETRIEVE, PipelineStage.PLAN, PipelineStage.GENERATE]
        for stage in linear_stages:
            result = self.run_stage(stage)
            self._log(f"\n  Gate [{stage.value}]: "
                      f"{'PROCEED' if result.gate.proceed else 'BLOCKED'}"
                      f" — {result.gate.reason} ({result.duration_sec:.1f}s)")

            if not result.gate.proceed:
                self._log(f"\n  >>> PIPELINE HALTED at {stage.value}")
                return self.results

        # ── Validation loop: VALIDATE ←→ ITERATE ──
        for attempt in range(max_iterations):
            val_result = self.run_stage(PipelineStage.VALIDATE)
            self._log(f"\n  Gate [4_validate]: "
                      f"{'PASS' if val_result.gate.proceed else 'FAIL'}"
                      f" — {val_result.gate.reason} ({val_result.duration_sec:.1f}s)")

            if val_result.gate.proceed:
                break  # Validation passed

            if attempt < max_iterations - 1:
                self._log(f"\n  >>> ITERATE (attempt {attempt + 1}/{max_iterations})")
                iter_result = self.run_stage(PipelineStage.ITERATE)
                self._log(f"  [{iter_result.stage.value}] "
                          f"{iter_result.gate.reason} ({iter_result.duration_sec:.1f}s)")
            else:
                self._log(f"\n  >>> Max iterations reached, stopping")

        # ── Record final state ──
        recorder = self._agent(AgentRole.RECORDER)
        recorder.run(
            f"Record the final state:\n"
            f"Hypothesis: {self.context.hypothesis}\n"
            f"Stages: {[s.value for s in self.results if isinstance(s, PipelineStage)]}\n"
            f"Outcome: {'PASS' if val_result.gate.proceed else 'FAIL'}",
            self.context,
        )

        self._log(f"\n{'='*60}")
        self._log(f"PIPELINE COMPLETE — {len(self.results)} stages, "
                  f"{'PASS' if val_result.gate.proceed else 'FAIL'}")
        self._log(f"{'='*60}")

        return self.results

    def summary(self) -> str:
        """Generate a human-readable summary of pipeline results."""
        lines = [f"Research Pipeline Summary: {self.context.hypothesis}\n"]

        # Taste score
        taste = self.results.get("_taste")
        if isinstance(taste, TasteScore):
            lines.append(f"  [taste] {taste.recommendation.upper()}")
            lines.append(f"    novelty={taste.novelty:.2f}  tractability={taste.tractability:.2f}  impact={taste.impact:.2f}")
            lines.append(f"    {taste.reasoning}")
            if taste.suggestions:
                for s in taste.suggestions:
                    lines.append(f"    -> {s}")
            lines.append("")

        for stage, result in self.results.items():
            if stage == "_taste":
                continue
            status = "PASS" if result.gate.proceed else "FAIL"
            lines.append(f"  [{stage.value}] {status} ({result.duration_sec:.1f}s)")
            if result.artifacts:
                for k, v in result.artifacts.items():
                    lines.append(f"    {k}: {v}")
            for msg in result.messages:
                lines.append(f"    {msg.sender}: {msg.content[:100]}...")
        return "\n".join(lines)
