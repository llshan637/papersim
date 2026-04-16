"""Base agent: LLM-powered agent with role, tools, and constraints."""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

from physicsrag.llm import LLMClient


class AgentRole(str, Enum):
    """Consolidated agent roles for the research pipeline.

    Core (6): Used in the main pipeline stages.
    Specialist (2): Available for specific tasks outside the main pipeline.
    """
    # Core pipeline roles
    RESEARCHER = "researcher"           # physics domain expert + literature + analysis
    CRITIC = "critic"                   # adversarial reviewer, no code
    CODER = "coder"                     # writes/patches simulation code + visualization
    REVIEWER = "reviewer"               # code review + correctness audit + benchmarks
    VERIFIER = "verifier"               # checks simulation results against benchmarks
    RECORDER = "recorder"               # symbol registry + decision tracking
    # Specialist roles
    CPP_TRANSPILER = "cpp-transpiler"   # Python → C++ transpilation
    CPP_TESTER = "cpp-tester"           # C++ correctness testing


@dataclass
class AgentMessage:
    """Message passed between agents."""
    sender: str
    content: str
    stage: str = ""
    artifacts: dict[str, Any] = field(default_factory=dict)
    decision: str = ""  # "proceed", "re-ideate", "revisit-design", "fix-code"


@dataclass
class AgentContext:
    """Shared context accessible to all agents in a pipeline run."""
    hypothesis: str = ""
    model_name: str = ""
    lattice: str = ""
    hamiltonian: str = ""
    literature: list[str] = field(default_factory=list)
    feasibility_notes: list[str] = field(default_factory=list)
    code_files: dict[str, str] = field(default_factory=dict)
    simulation_results: dict[str, Any] = field(default_factory=dict)
    review_findings: list[str] = field(default_factory=list)
    symbols: dict[str, str] = field(default_factory=dict)  # from registry
    stage_history: list[AgentMessage] = field(default_factory=list)
    # Integration: filled by real tools
    blueprint: dict[str, Any] = field(default_factory=dict)
    skill_match: dict[str, Any] = field(default_factory=dict)
    rag_context: str = ""


class Agent:
    """Base agent powered by an LLM with a specific role and constraints.

    Each agent has:
    - A system prompt defining its persona and rules
    - Access to specific tools via OpenAI function calling
    - A toolkit providing real tool implementations
    - Constraints on what it can/cannot do

    When an agent has tools and a toolkit, it uses OpenAI function calling:
    the LLM can invoke tools directly, the toolkit executes them, and
    results are fed back to the LLM for continued reasoning.
    """

    def __init__(
        self,
        role: AgentRole,
        system_prompt: str,
        model: str = "gpt-4o",
        temperature: float = 0.3,
        can_edit_code: bool = True,
        tools: list[str] | None = None,
        client: LLMClient | None = None,
        toolkit=None,
    ):
        self.role = role
        self.system_prompt = system_prompt
        self.model = model
        self.temperature = temperature
        self.can_edit_code = can_edit_code
        self.tools = tools or []
        self.client = client or LLMClient()
        self.toolkit = toolkit
        self.history: list[dict] = []

    def run(
        self,
        user_prompt: str,
        context: AgentContext | None = None,
        max_tool_rounds: int = 5,
    ) -> AgentMessage:
        """Execute this agent's task, invoking tools via function calling if available.

        The agent can make up to max_tool_rounds of tool calls before returning.
        Each round: LLM produces tool_calls -> toolkit executes -> results fed back.
        When the LLM produces a text response (no tool_calls), the loop ends.
        """
        system = self._build_system(context)
        messages = [{"role": "system", "content": system}]
        messages.extend(self.history)
        messages.append({"role": "user", "content": user_prompt})

        # Build tool definitions if this agent has tools and a toolkit
        tool_defs = None
        if self.tools and self.toolkit:
            tool_defs = self.toolkit.get_tool_schemas(self.tools)
            if not tool_defs:
                tool_defs = None

        tool_calls_log = []

        for _round in range(max_tool_rounds + 1):
            kwargs = {
                "model": self.model,
                "temperature": self.temperature,
                "messages": messages,
            }
            if tool_defs:
                kwargs["tools"] = tool_defs

            response = self.client.chat.completions.create(**kwargs)
            msg = response.choices[0].message

            # If no tool calls, we have the final response
            if not getattr(msg, "tool_calls", None):
                reply = msg.content or ""
                self.history.append({"role": "user", "content": user_prompt})
                self.history.append({"role": "assistant", "content": reply})
                return AgentMessage(
                    sender=self.role.value,
                    content=reply,
                    artifacts={"tool_calls": tool_calls_log} if tool_calls_log else {},
                )

            # Process tool calls: add assistant message, execute each tool, add results
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })

            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError as e:
                    args = None
                    error_msg = f"Failed to parse arguments for {tc.function.name}: {e}"
                    tool_calls_log.append({
                        "tool": tc.function.name,
                        "args": {},
                        "result_preview": error_msg,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": error_msg,
                    })
                    continue

                result = self.call_tool(tc.function.name, args)
                tool_calls_log.append({
                    "tool": tc.function.name,
                    "args": args,
                    "result_preview": str(result)[:200],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })

        # Exceeded max tool rounds — return whatever content we have
        reply = getattr(msg, "content", None) or "Agent exceeded maximum tool call rounds."
        self.history.append({"role": "user", "content": user_prompt})
        self.history.append({"role": "assistant", "content": reply})
        return AgentMessage(
            sender=self.role.value,
            content=reply,
            artifacts={"tool_calls": tool_calls_log},
        )

    def call_tool(self, tool_name: str, args: dict | None = None) -> str:
        """Invoke a real tool via the toolkit. Returns result as string."""
        if self.toolkit is None:
            return f"No toolkit attached — tool '{tool_name}' not available."
        if tool_name not in self.tools:
            return f"Agent {self.role.value} does not have access to tool '{tool_name}'."
        result = self.toolkit.call(tool_name, args)
        if isinstance(result, dict):
            return json.dumps(result, indent=2, default=str)
        return str(result)

    def _build_system(self, context: AgentContext | None) -> str:
        """Build full system prompt with context injection."""
        parts = [self.system_prompt]

        # Inject RAG context if available
        if context and context.rag_context:
            parts.append("\n## RETRIEVED DOCUMENT CONTEXT")
            parts.append(context.rag_context[:2000])

        # Inject skill match if available
        if context and context.skill_match:
            parts.append("\n## MATCHED SIMULATION SKILL")
            parts.append(json.dumps(context.skill_match, indent=2, default=str))

        # Inject blueprint if available
        if context and context.blueprint:
            bp = context.blueprint
            parts.append("\n## SIMULATION BLUEPRINT")
            for key in ["model_name", "description"]:
                if key in bp:
                    parts.append(f"  {key}: {bp[key]}")

        if context and context.symbols:
            parts.append("\n## SYMBOL REGISTRY (from recorder)")
            for sym, defn in context.symbols.items():
                parts.append(f"  {sym}: {defn}")

        if context and context.stage_history:
            parts.append("\n## PRIOR STAGE OUTPUTS")
            for msg in context.stage_history[-5:]:  # last 5 messages
                parts.append(f"  [{msg.sender} @ {msg.stage}]: {msg.content[:500]}")

        if not self.can_edit_code:
            parts.append(
                "\n## CONSTRAINT: You are PROHIBITED from writing or editing code. "
                "You may only analyze, critique, and report findings."
            )

        # List available tools
        if self.tools:
            parts.append(f"\n## AVAILABLE TOOLS: {', '.join(self.tools)}")

        return "\n".join(parts)

    def reset(self):
        """Clear conversation history."""
        self.history = []
