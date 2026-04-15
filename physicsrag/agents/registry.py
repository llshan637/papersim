"""Symbol registry: persistent notation and context across agent runs.

Maintains a CLAUDE.md-style registry of physical symbols, conventions,
and decisions so sub-agents don't lose context across stages.
"""

import json
import os
from dataclasses import dataclass, field


REGISTRY_PATH = os.path.join(os.path.dirname(__file__), "..", "symbol_registry.json")


@dataclass
class SymbolEntry:
    symbol: str          # e.g., "h", "Gamma", "sigma"
    latex: str           # e.g., r"\mathbf{h}", r"\Gamma"
    meaning: str         # e.g., "magnetic field direction"
    constraints: str     # e.g., "must preserve C3 symmetry for sqrt(3)xsqrt(3) order"
    source_stage: str    # which pipeline stage defined this
    source_agent: str    # which agent defined this


class SymbolRegistry:
    """Persistent registry of physical symbols and conventions.

    Ensures all agents use consistent notation and are aware of
    symmetry constraints, sign conventions, and physical meaning.
    """

    def __init__(self, path: str = REGISTRY_PATH):
        self.path = path
        self.symbols: dict[str, SymbolEntry] = {}
        self.decisions: list[str] = []  # key physics decisions
        self.load()

    def register(self, entry: SymbolEntry):
        """Add or update a symbol."""
        self.symbols[entry.symbol] = entry
        self.save()

    def add_decision(self, decision: str, agent: str, stage: str):
        """Record a physics decision for downstream agents."""
        self.decisions.append(f"[{stage}/{agent}] {decision}")
        self.save()

    def get_context_string(self) -> str:
        """Format registry for injection into agent prompts."""
        lines = ["## Symbol Registry"]
        for sym, entry in self.symbols.items():
            lines.append(
                f"  {entry.latex} ({sym}): {entry.meaning}"
                f"  [constraint: {entry.constraints}]"
            )
        if self.decisions:
            lines.append("\n## Key Decisions")
            for d in self.decisions[-20:]:
                lines.append(f"  - {d}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Export for agent context."""
        return {
            sym: f"{e.latex}: {e.meaning} ({e.constraints})"
            for sym, e in self.symbols.items()
        }

    def save(self):
        data = {
            "symbols": {
                k: {
                    "symbol": v.symbol, "latex": v.latex, "meaning": v.meaning,
                    "constraints": v.constraints, "source_stage": v.source_stage,
                    "source_agent": v.source_agent,
                }
                for k, v in self.symbols.items()
            },
            "decisions": self.decisions,
        }
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path) as f:
            content = f.read().strip()
        if not content:
            return
        data = json.loads(content)
        self.symbols = {
            k: SymbolEntry(**v)
            for k, v in data.get("symbols", {}).items()
        }
        self.decisions = data.get("decisions", [])
