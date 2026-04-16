"""Agent tool implementations — the bridge between agents and real systems.

Each tool name in ROLE_CONFIGS (e.g., "rag_query", "python_exec", "papersim")
maps to a real callable here. When an agent needs to invoke a tool,
the toolkit dispatches to the actual RAG vectorstore, compiler, papersim
simulation engine, or Python subprocess.

This is the integration layer that connects:
  RAG (document retrieval) ←→ Agents ←→ Compiler/Blueprint ←→ papersim (simulation)
"""

import io
import os
import sys
import json
import traceback
import tempfile
import subprocess
from typing import Any, Optional

import numpy as np


class AgentToolkit:
    """Real tool implementations for agent dispatch.

    Usage:
        toolkit = AgentToolkit()
        result = toolkit.call("rag_query", {"query": "Ising critical exponents"})
    """

    def __init__(self, project_root: str | None = None):
        # tools.py lives at physicsrag/agents/tools.py — 3 levels up to repo root
        self.project_root = project_root or os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        self._rag_engine = None
        self._skill_registry = None

    # ── RAG tools ────────────────────────────────────────────────

    @property
    def rag_engine(self):
        if self._rag_engine is None:
            sys.path.insert(0, self.project_root)
            from physicsrag.rag.engine import PhysicsRAGEngine
            self._rag_engine = PhysicsRAGEngine()
        return self._rag_engine

    def rag_query(self, query: str, top_k: int = 8) -> str:
        """Search the RAG vectorstore and return formatted context."""
        chunks = self.rag_engine.store.query(query, top_k=top_k)
        if not chunks:
            return "No relevant documents found."
        lines = []
        for i, chunk in enumerate(chunks, 1):
            src = chunk["metadata"].get("source", "unknown")
            score = chunk.get("score", 0)
            text = chunk["text"][:500]
            lines.append(f"[{i}] ({src}, score={score:.3f})\n{text}")
        return "\n\n".join(lines)

    # ── Compiler / Blueprint tools ───────────────────────────────

    def compile_blueprint(self, model_description: str) -> dict:
        """Build a SimulationBlueprint from a model description.

        Uses the RAG engine's full pipeline: design graph → compile blueprint.
        Returns the blueprint as a dict for agent consumption.
        """
        blueprint = self.rag_engine.build_blueprint(model_description)
        return json.loads(blueprint.model_dump_json())

    def generate_code(self, model_description: str) -> str:
        """Full pipeline: model description → blueprint → runnable code."""
        blueprint, code = self.rag_engine.generate_code_via_blueprint(model_description)
        return code

    # ── Skill registry tools ─────────────────────────────────────

    @property
    def skill_registry(self):
        if self._skill_registry is None:
            from papersim.skills import SKILL_REGISTRY
            self._skill_registry = SKILL_REGISTRY
        return self._skill_registry

    def find_skill(self, description: str) -> dict | None:
        """Look up the best-matching simulation skill for a description."""
        from papersim.skills import find_skill
        skill = find_skill(description)
        if skill is None:
            return None
        return {
            "name": skill.name,
            "description": skill.description,
            "lattice_builders": skill.lattice_builders,
            "algorithms": skill.algorithms,
            "observables": skill.observables,
            "benchmarks": skill.benchmarks,
            "defaults": {k: str(v) for k, v in skill.defaults.items()},
        }

    # ── Python execution tools ───────────────────────────────────

    def python_exec(self, code: str, timeout: int = 300) -> str:
        """Execute Python code in a subprocess and return stdout + stderr."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=self.project_root, delete=False
        ) as f:
            f.write(code)
            script_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True, text=True,
                timeout=timeout,
                cwd=self.project_root,
                env={**os.environ, "PYTHONPATH": self.project_root},
            )
            output = result.stdout
            if result.stderr:
                output += f"\n--- STDERR ---\n{result.stderr}"
            if result.returncode != 0:
                output += f"\n--- EXIT CODE: {result.returncode} ---"
            return output.strip()
        except subprocess.TimeoutExpired:
            return f"TIMEOUT: Script did not complete within {timeout}s"
        finally:
            os.unlink(script_path)

    # ── papersim simulation tools ────────────────────────────────────

    def run_ising(
        self, lattice: str = "square", L: int = 16,
        T_min: float = 1.5, T_max: float = 3.0, n_T: int = 12,
        n_therm: int = 500, n_measure: int = 2000,
        algorithm: str = "wolff",
    ) -> dict:
        """Run an Ising simulation and return observables.

        Returns dict with keys: T_vals, magnetization, binder, susceptibility, energy.
        """
        from papersim.algorithms.metropolis import seed_rng, ising_energy
        from papersim.algorithms.wolff import wolff_step, run_wolff_steps
        from papersim.algorithms.metropolis import run_ising_sweeps
        from papersim.observables.spin_obs import (
            ising_magnetization_density, binder_cumulant,
            susceptibility, specific_heat,
        )

        # Build lattice
        if lattice == "square":
            from papersim.lattice.square import build_square
            lat = build_square(L)
        elif lattice == "honeycomb":
            from papersim.lattice.honeycomb import build_honeycomb
            lat = build_honeycomb(L)
        elif lattice == "triangular":
            from papersim.lattice.triangular import build_triangular
            lat = build_triangular(L)
        elif lattice == "diamond":
            from papersim.lattice.diamond import build_diamond
            lat = build_diamond(L)
        elif lattice == "pyrite":
            from papersim.lattice.pyrite import build_pyrite
            lat = build_pyrite(L)
        else:
            return {"error": f"Unknown lattice: {lattice}"}

        T_vals = np.linspace(T_min, T_max, n_T)
        results = {
            "T_vals": T_vals.tolist(),
            "magnetization": [], "binder": [],
            "susceptibility": [], "energy": [],
        }

        for T in T_vals:
            beta = 1.0 / T
            spins = np.ones(lat.num_sites, dtype=np.int8)
            rng = seed_rng(42)

            if algorithm == "wolff":
                stack = np.empty(lat.num_sites, dtype=np.int32)
                in_cluster = np.empty(lat.num_sites, dtype=np.bool_)
                spins, rng, _ = run_wolff_steps(
                    spins, beta, 1.0, lat.neighbors, lat.num_neighbors,
                    rng, stack, in_cluster, n_therm,
                )

                m_samples, E_samples, m2_samples, m4_samples = [], [], [], []
                for _ in range(n_measure):
                    rng = np.uint64(rng)
                    spins, rng, _ = wolff_step(
                        spins, beta, 1.0, lat.neighbors, lat.num_neighbors,
                        rng, stack, in_cluster,
                    )
                    m = ising_magnetization_density(spins)
                    E = ising_energy(spins, 1.0, lat.neighbors, lat.num_neighbors)
                    m_samples.append(m)
                    E_samples.append(E)
                    m2_samples.append(m ** 2)
                    m4_samples.append(m ** 4)
            else:
                spins, rng, _ = run_ising_sweeps(
                    spins, beta, 1.0, lat.neighbors, lat.num_neighbors,
                    rng, n_therm,
                )
                m_samples, E_samples, m2_samples, m4_samples = [], [], [], []
                for _ in range(n_measure):
                    rng = np.uint64(rng)
                    from papersim.algorithms.metropolis import ising_sweep
                    spins, rng, _ = ising_sweep(
                        spins, beta, 1.0, lat.neighbors, lat.num_neighbors, rng,
                    )
                    m = ising_magnetization_density(spins)
                    E = ising_energy(spins, 1.0, lat.neighbors, lat.num_neighbors)
                    m_samples.append(m)
                    E_samples.append(E)
                    m2_samples.append(m ** 2)
                    m4_samples.append(m ** 4)

            m_arr = np.array(m_samples)
            E_arr = np.array(E_samples)
            results["magnetization"].append(float(np.mean(m_arr)))
            results["binder"].append(float(binder_cumulant(
                np.array(m2_samples), np.array(m4_samples),
            )))
            results["susceptibility"].append(float(susceptibility(m_arr, beta, lat.num_sites)))
            results["energy"].append(float(np.mean(E_arr) / lat.num_sites))

        return results

    def run_worm(
        self, L: int = 12, n: float = 1.0, x: float = 0.5412,
        n_therm: int = 2000, n_measure: int = 10000,
    ) -> dict:
        """Run an O(n) worm simulation on the honeycomb lattice."""
        code = f"""
import sys
sys.path.insert(0, '{self.project_root}')
import numpy as np
from papersim.lattice.honeycomb import build_honeycomb
from papersim.algorithms.simple_worm import worm_sweep_until_eulerian, seed_rng
from papersim.simulation.state import init_state
from papersim.lattice.topology import count_components

lat = build_honeycomb({L})
ec, deg, du, dv, nb = init_state(lat.num_sites, lat.num_edges)
rng = seed_rng(42)
queue = np.empty(lat.num_sites, dtype=np.int32)
visited = np.empty(lat.num_sites, dtype=np.bool_)

# Thermalize
for _ in range({n_therm}):
    ec, deg, du, dv, nb, rng, steps = worm_sweep_until_eulerian(
        ec, deg, du, dv,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        {n}, {x}, 1000000, queue, visited,
    )

bond_counts = []
for _ in range({n_measure}):
    ec, deg, du, dv, nb, rng, steps = worm_sweep_until_eulerian(
        ec, deg, du, dv,
        lat.neighbors, lat.num_neighbors, lat.edge_of, lat.edge_sites,
        {n}, {x}, 1000000, queue, visited,
    )
    bond_counts.append(int(np.sum(ec)))

import json
print(json.dumps({{
    "mean_bonds": float(np.mean(bond_counts)),
    "std_bonds": float(np.std(bond_counts)),
    "bond_density": float(np.mean(bond_counts)) / lat.num_edges,
    "samples": len(bond_counts),
}}))
"""
        output = self.python_exec(code, timeout=600)
        try:
            return json.loads(output.strip().split("\n")[-1])
        except (json.JSONDecodeError, IndexError):
            return {"error": output}

    def run_clock(
        self, lattice: str = "square", L: int = 16, q: int = 6,
        T_min: float = 0.3, T_max: float = 1.5, n_T: int = 15,
        n_therm: int = 1000, n_measure: int = 3000,
    ) -> dict:
        """Run a q-state clock model simulation and return observables."""
        from papersim.algorithms.metropolis import seed_rng, clock_sweep, clock_energy, clock_magnetization
        from papersim.observables.spin_obs import binder_cumulant

        if lattice == "square":
            from papersim.lattice.square import build_square
            lat = build_square(L)
        elif lattice == "honeycomb":
            from papersim.lattice.honeycomb import build_honeycomb
            lat = build_honeycomb(L)
        elif lattice == "triangular":
            from papersim.lattice.triangular import build_triangular
            lat = build_triangular(L)
        elif lattice == "diamond":
            from papersim.lattice.diamond import build_diamond
            lat = build_diamond(L)
        elif lattice == "pyrite":
            from papersim.lattice.pyrite import build_pyrite
            lat = build_pyrite(L)
        else:
            return {"error": f"Unknown lattice: {lattice}"}

        T_vals = np.linspace(T_min, T_max, n_T)
        results = {
            "T_vals": T_vals.tolist(),
            "magnetization": [], "binder": [],
            "energy": [], "specific_heat": [],
        }

        for idx, T in enumerate(T_vals):
            beta = 1.0 / T
            spins = np.zeros(lat.num_sites, dtype=np.int32)
            rng = seed_rng(42 + idx)

            for _ in range(n_therm):
                rng = np.uint64(rng)
                spins, rng, _ = clock_sweep(
                    spins, beta, 1.0, q, lat.neighbors, lat.num_neighbors, rng,
                )

            m_samples, E_samples, m2_samples, m4_samples = [], [], [], []
            for _ in range(n_measure):
                rng = np.uint64(rng)
                spins, rng, _ = clock_sweep(
                    spins, beta, 1.0, q, lat.neighbors, lat.num_neighbors, rng,
                )
                m = clock_magnetization(spins, q)
                E = clock_energy(spins, 1.0, q, lat.neighbors, lat.num_neighbors)
                m_samples.append(m)
                E_samples.append(E / lat.num_sites)
                m2_samples.append(m ** 2)
                m4_samples.append(m ** 4)

            m_arr = np.array(m_samples)
            E_arr = np.array(E_samples)
            results["magnetization"].append(float(np.mean(m_arr)))
            results["binder"].append(float(binder_cumulant(
                np.array(m2_samples), np.array(m4_samples),
            )))
            results["energy"].append(float(np.mean(E_arr)))
            results["specific_heat"].append(float(beta**2 * lat.num_sites * np.var(E_arr)))

        return results

    # ── FSS analysis tools ────────────────────────────────────────

    def fss_analysis(
        self,
        method: str = "crossing",
        L_values: list[int] = None,
        T_arrays: list[list[float]] = None,
        obs_arrays: list[list[float]] = None,
        obs_errors: list[float] = None,
        Tc: float = None,
        nu: float = None,
        Tc_range: list[float] = None,
        x_obs: float = 0.0,
    ) -> dict:
        """Finite-size scaling analysis.

        Methods:
            crossing: Find crossing point of observable curves -> Tc estimate.
            power_law: Fit O(L) ~ L^x at fixed T -> critical exponent.
            collapse: Data collapse with (T-Tc)*L^{1/nu}.
            optimize: Optimize Tc and nu for best collapse.
        """
        from papersim.analysis.fss import (
            crossing_point, power_law_fit, scaling_collapse, optimize_collapse,
        )

        if method == "crossing":
            if not all([T_arrays, obs_arrays, L_values]):
                return {"error": "crossing requires T_arrays, obs_arrays, L_values"}
            return crossing_point(
                [np.array(t) for t in T_arrays],
                [np.array(o) for o in obs_arrays],
                L_values,
            )
        elif method == "power_law":
            if not all([L_values, obs_arrays]):
                return {"error": "power_law requires L_values and obs_arrays (single value per L)"}
            obs_vals = [o[0] if isinstance(o, list) else o for o in obs_arrays]
            return power_law_fit(L_values, obs_vals, obs_errors)
        elif method == "collapse":
            if not all([T_arrays, obs_arrays, L_values, Tc, nu]):
                return {"error": "collapse requires T_arrays, obs_arrays, L_values, Tc, nu"}
            return scaling_collapse(
                [np.array(t) for t in T_arrays],
                [np.array(o) for o in obs_arrays],
                L_values, Tc, nu, x_obs,
            )
        elif method == "optimize":
            if not all([T_arrays, obs_arrays, L_values, Tc_range]):
                return {"error": "optimize requires T_arrays, obs_arrays, L_values, Tc_range"}
            return optimize_collapse(
                [np.array(t) for t in T_arrays],
                [np.array(o) for o in obs_arrays],
                L_values, tuple(Tc_range),
                x_obs=x_obs,
            )
        return {"error": f"Unknown method: {method}. Use crossing/power_law/collapse/optimize."}

    # ── Web search tools ──────────────────────────────────────────

    def web_search(self, query: str, max_results: int = 5) -> str:
        """Search the web for computational physics implementations and methods.

        Uses DuckDuckGo HTML search. Returns titles + snippets.
        """
        import urllib.request
        import urllib.parse
        from html.parser import HTMLParser

        class DDGParser(HTMLParser):
            def __init__(self):
                super().__init__()
                self.results = []
                self._in_result = False
                self._current = ""

            def handle_starttag(self, tag, attrs):
                attrs_dict = dict(attrs)
                if tag == "a" and "result__a" in attrs_dict.get("class", ""):
                    self._in_result = True
                    self._current = ""

            def handle_endtag(self, tag):
                if tag == "a" and self._in_result:
                    self._in_result = False
                    if self._current.strip():
                        self.results.append(self._current.strip())

            def handle_data(self, data):
                if self._in_result:
                    self._current += data

        encoded = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PhysicsRAG/1.0)"}
        req = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="replace")

            parser = DDGParser()
            parser.feed(html)
            results = parser.results[:max_results]

            if not results:
                return f"No results found for: {query}"
            lines = [f"[{i+1}] {r}" for i, r in enumerate(results)]
            return f"Web search: {query}\n" + "\n".join(lines)
        except Exception as e:
            return f"Web search failed: {e}. Query was: {query}"

    # ── Code / file tools ────────────────────────────────────────

    def code_reader(self, file_path: str) -> str:
        """Read a source file and return its contents."""
        full_path = os.path.join(self.project_root, file_path)
        if not os.path.exists(full_path):
            return f"File not found: {file_path}"
        with open(full_path) as f:
            return f.read()

    def file_write(self, file_path: str, content: str) -> str:
        """Write content to a file."""
        full_path = os.path.join(self.project_root, file_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)
        return f"Written {len(content)} bytes to {file_path}"

    def data_reader(self, file_path: str) -> dict:
        """Read simulation output data (npz, json, csv)."""
        full_path = os.path.join(self.project_root, file_path)
        if not os.path.exists(full_path):
            return {"error": f"File not found: {file_path}"}

        if file_path.endswith(".npz"):
            data = np.load(full_path)
            return {key: data[key].tolist() for key in data.files}
        elif file_path.endswith(".json"):
            with open(full_path) as f:
                return json.load(f)
        else:
            with open(full_path) as f:
                return {"content": f.read()[:5000]}

    # ── Symbol registry tools ────────────────────────────────────

    def symbol_registry(self, action: str = "get", **kwargs) -> str:
        """Interact with the symbol registry.

        Actions: "get" (return all symbols), "register" (add symbol), "decide" (log decision).
        """
        from physicsrag.agents.registry import SymbolRegistry, SymbolEntry
        registry = SymbolRegistry()

        if action == "get":
            return registry.get_context_string()
        elif action == "register":
            entry = SymbolEntry(**kwargs)
            registry.register(entry)
            return f"Registered symbol: {entry.symbol}"
        elif action == "decide":
            registry.add_decision(
                kwargs.get("decision", ""),
                kwargs.get("agent", "unknown"),
                kwargs.get("stage", "unknown"),
            )
            return f"Decision logged: {kwargs.get('decision', '')}"
        return f"Unknown action: {action}"

    # ── Tool schemas for OpenAI function calling ─────────────────

    TOOL_SCHEMAS = {
        "web_search": {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for computational physics implementations, reference code, and methods.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query, e.g. 'Wolff cluster algorithm Numba implementation'"},
                        "max_results": {"type": "integer", "description": "Maximum results to return (default: 5)"},
                    },
                    "required": ["query"],
                },
            },
        },
        "rag_query": {
            "type": "function",
            "function": {
                "name": "rag_query",
                "description": "Search the physics document library (papers, textbooks) for relevant passages about a topic.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language search query about physics concepts, methods, or models"},
                        "top_k": {"type": "integer", "description": "Number of results to return (default: 8)"},
                    },
                    "required": ["query"],
                },
            },
        },
        "find_skill": {
            "type": "function",
            "function": {
                "name": "find_skill",
                "description": "Look up the best matching simulation skill (lattice builder, algorithm, observables, benchmarks) for a physics model.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string", "description": "Description of the physics model, e.g. '2D Ising model' or 'O(n) loop model worm'"},
                    },
                    "required": ["description"],
                },
            },
        },
        "compile_blueprint": {
            "type": "function",
            "function": {
                "name": "compile_blueprint",
                "description": "Build a SimulationBlueprint from a model description using the RAG-grounded compiler pipeline.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_description": {"type": "string", "description": "Description of the physics model to compile"},
                    },
                    "required": ["model_description"],
                },
            },
        },
        "generate_code": {
            "type": "function",
            "function": {
                "name": "generate_code",
                "description": "Full pipeline: model description -> knowledge graph -> blueprint -> runnable Python simulation code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "model_description": {"type": "string", "description": "Description of the physics model to generate code for"},
                    },
                    "required": ["model_description"],
                },
            },
        },
        "python_exec": {
            "type": "function",
            "function": {
                "name": "python_exec",
                "description": "Execute Python code in a subprocess and return stdout + stderr. Use for quick computations, exact enumeration, or validation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Python code to execute"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds (default: 300)"},
                    },
                    "required": ["code"],
                },
            },
        },
        "run_ising": {
            "type": "function",
            "function": {
                "name": "run_ising",
                "description": "Run an Ising model Monte Carlo simulation and return observables (magnetization, Binder cumulant, susceptibility, energy) vs temperature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lattice": {"type": "string", "enum": ["square", "honeycomb", "triangular", "diamond", "pyrite"], "description": "Lattice geometry"},
                        "L": {"type": "integer", "description": "Linear system size (default: 16)"},
                        "T_min": {"type": "number", "description": "Minimum temperature (default: 1.5)"},
                        "T_max": {"type": "number", "description": "Maximum temperature (default: 3.0)"},
                        "n_T": {"type": "integer", "description": "Number of temperature points (default: 12)"},
                        "n_therm": {"type": "integer", "description": "Thermalization sweeps (default: 500)"},
                        "n_measure": {"type": "integer", "description": "Measurement sweeps (default: 2000)"},
                        "algorithm": {"type": "string", "enum": ["wolff", "metropolis"], "description": "MC algorithm (default: wolff)"},
                    },
                },
            },
        },
        "run_worm": {
            "type": "function",
            "function": {
                "name": "run_worm",
                "description": "Run an O(n) worm Monte Carlo simulation on the honeycomb lattice. Returns bond count statistics.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "L": {"type": "integer", "description": "Linear system size (default: 12)"},
                        "n": {"type": "number", "description": "Loop fugacity n (default: 1.0)"},
                        "x": {"type": "number", "description": "Bond weight x (default: 0.5412, critical for n=1)"},
                        "n_therm": {"type": "integer", "description": "Thermalization sweeps (default: 2000)"},
                        "n_measure": {"type": "integer", "description": "Measurement sweeps (default: 10000)"},
                    },
                },
            },
        },
        "run_clock": {
            "type": "function",
            "function": {
                "name": "run_clock",
                "description": "Run a q-state clock model Monte Carlo simulation. Returns magnetization, Binder cumulant, energy, and specific heat vs temperature.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lattice": {"type": "string", "enum": ["square", "honeycomb", "triangular", "diamond", "pyrite"], "description": "Lattice geometry"},
                        "L": {"type": "integer", "description": "Linear system size (default: 16)"},
                        "q": {"type": "integer", "description": "Number of clock states (default: 6)"},
                        "T_min": {"type": "number", "description": "Minimum temperature (default: 0.3)"},
                        "T_max": {"type": "number", "description": "Maximum temperature (default: 1.5)"},
                        "n_T": {"type": "integer", "description": "Number of temperature points (default: 15)"},
                        "n_therm": {"type": "integer", "description": "Thermalization sweeps (default: 1000)"},
                        "n_measure": {"type": "integer", "description": "Measurement sweeps (default: 3000)"},
                    },
                },
            },
        },
        "code_reader": {
            "type": "function",
            "function": {
                "name": "code_reader",
                "description": "Read a source file from the project and return its contents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Relative path to the file within the project"},
                    },
                    "required": ["file_path"],
                },
            },
        },
        "file_write": {
            "type": "function",
            "function": {
                "name": "file_write",
                "description": "Write content to a file in the project.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Relative path to the file"},
                        "content": {"type": "string", "description": "Content to write"},
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        "data_reader": {
            "type": "function",
            "function": {
                "name": "data_reader",
                "description": "Read simulation output data (npz, json, csv) and return parsed contents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Relative path to the data file"},
                    },
                    "required": ["file_path"],
                },
            },
        },
        "symbol_registry": {
            "type": "function",
            "function": {
                "name": "symbol_registry",
                "description": "Interact with the physics symbol registry. Actions: 'get' (list all symbols), 'register' (add a symbol), 'decide' (log a decision).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["get", "register", "decide"], "description": "Action to perform"},
                        "symbol": {"type": "string", "description": "Symbol name (for register)"},
                        "latex": {"type": "string", "description": "LaTeX representation (for register)"},
                        "meaning": {"type": "string", "description": "Physical meaning (for register)"},
                        "constraints": {"type": "string", "description": "Constraints on the symbol (for register)"},
                        "source_stage": {"type": "string", "description": "Pipeline stage that defined this symbol (for register)"},
                        "source_agent": {"type": "string", "description": "Agent that defined this symbol (for register)"},
                        "decision": {"type": "string", "description": "Decision text (for decide)"},
                        "agent": {"type": "string", "description": "Agent name (for decide)"},
                        "stage": {"type": "string", "description": "Stage name (for decide)"},
                    },
                    "required": ["action"],
                },
            },
        },
        "fss_analysis": {
            "type": "function",
            "function": {
                "name": "fss_analysis",
                "description": (
                    "Finite-size scaling analysis. Methods: "
                    "'crossing' — find Tc from Binder cumulant crossing of different L curves; "
                    "'power_law' — fit O(L) ~ L^x at fixed T for critical exponent; "
                    "'collapse' — data collapse with (T-Tc)*L^{1/nu}; "
                    "'optimize' — grid search Tc and nu for best collapse."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "method": {
                            "type": "string",
                            "enum": ["crossing", "power_law", "collapse", "optimize"],
                            "description": "FSS method to use",
                        },
                        "L_values": {
                            "type": "array", "items": {"type": "integer"},
                            "description": "System sizes (e.g. [8, 16, 32, 64])",
                        },
                        "T_arrays": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "Temperature arrays, one per system size",
                        },
                        "obs_arrays": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "Observable arrays, one per system size (for crossing/collapse) or single value per L (for power_law)",
                        },
                        "obs_errors": {
                            "type": "array", "items": {"type": "number"},
                            "description": "Error bars for power_law fit (optional)",
                        },
                        "Tc": {"type": "number", "description": "Critical temperature (for collapse)"},
                        "nu": {"type": "number", "description": "Correlation length exponent (for collapse)"},
                        "Tc_range": {
                            "type": "array", "items": {"type": "number"},
                            "description": "[Tc_min, Tc_max] search range (for optimize)",
                        },
                        "x_obs": {"type": "number", "description": "Observable scaling dimension (default 0 for Binder cumulant)"},
                    },
                    "required": ["method"],
                },
            },
        },
    }

    def get_tool_schemas(self, tool_names: list[str]) -> list[dict]:
        """Return OpenAI function-calling tool definitions for the given tool names."""
        schemas = []
        for name in tool_names:
            # Handle aliases
            canonical = self.TOOL_MAP.get(name, name)
            if canonical in self.TOOL_SCHEMAS:
                schemas.append(self.TOOL_SCHEMAS[canonical])
            elif name in self.TOOL_SCHEMAS:
                schemas.append(self.TOOL_SCHEMAS[name])
        return schemas

    # ── Dispatch ─────────────────────────────────────────────────

    TOOL_MAP = {
        "rag_query": "rag_query",
        "web_search": "web_search",
        "compile_blueprint": "compile_blueprint",
        "generate_code": "generate_code",
        "find_skill": "find_skill",
        "python_exec": "python_exec",
        "run_ising": "run_ising",
        "run_worm": "run_worm",
        "run_clock": "run_clock",
        "papersim": "find_skill",  # alias
        "code_reader": "code_reader",
        "file_write": "file_write",
        "data_reader": "data_reader",
        "symbol_registry": "symbol_registry",
        "fss_analysis": "fss_analysis",
    }

    def call(self, tool_name: str, args: dict | None = None) -> Any:
        """Dispatch a tool call by name."""
        method_name = self.TOOL_MAP.get(tool_name)
        if method_name is None:
            return f"Unknown tool: {tool_name}. Available: {list(self.TOOL_MAP.keys())}"
        method = getattr(self, method_name)
        try:
            if args:
                return method(**args)
            return method()
        except Exception as e:
            return f"Tool {tool_name} failed: {type(e).__name__}: {e}"

    def available_tools(self) -> list[str]:
        """List all available tool names."""
        return list(self.TOOL_MAP.keys())
