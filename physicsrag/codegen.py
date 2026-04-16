"""Code generator: translates a SimulationBlueprint into runnable Python MC code.

The LLM acts as a pure code translator — every physics decision has already
been made in the blueprint. The prompt is built section-by-section.
"""

from physicsrag.llm import LLMClient
from dotenv import load_dotenv

from physicsrag.blueprint import SimulationBlueprint
from physicsrag.rag.config import LLM_MODEL

load_dotenv()

CODEGEN_SYSTEM_PROMPT = """You are a Python code generator for Monte Carlo physics simulations.
You translate precise specifications into runnable code.
You do NOT make physics decisions — every physics choice has been made in the specification.

OUTPUT RULES:
1. Output ONLY a complete, self-contained Python script.
2. Use numpy for arrays, matplotlib for plotting, and numba for JIT-compiled hot loops.
3. Import numba at the top: `import numba` and `from numba import njit`.
4. Decorate ALL performance-critical functions with @numba.njit:
   - total_energy(...)
   - delta_energy(...)
   - mc_sweep(...)
   These functions must use only numba-compatible operations (no Python dicts, no np.random.Generator,
   use np.random.randint/np.random.random instead, use explicit for-loops over arrays).
5. Functions that use matplotlib or return dicts (like measure()) must NOT be decorated with @njit.
6. Include a docstring at the top with the model name.
7. Follow the specification EXACTLY — do not change the Hamiltonian, observables, or update algorithm.
8. Use clear variable names and add brief comments referencing specification sections.
9. The main() function should run the full simulation and print/plot results.
"""


def build_codegen_prompt(bp: SimulationBlueprint) -> str:
    """Build the section-by-section code generation prompt from a blueprint."""
    sections = []

    # Section 1: Lattice
    sections.append(f"""## 1. LATTICE
- Type: {bp.lattice.geometry.value}
- Dimension: {bp.lattice.dimension}D
- Boundary: {bp.lattice.boundary.value}
- Coordination number: {bp.lattice.coordination_number}
- Sublattices: {bp.lattice.sublattices}
{f'- Custom neighbor recipe: {bp.lattice.custom_neighbor_recipe}' if bp.lattice.custom_neighbor_recipe else ''}

Generate a function `build_lattice(L)` that returns:
- `num_sites`: total number of sites (L**{bp.lattice.dimension} * {bp.lattice.sublattices})
- `neighbors`: neighbor list array of shape (num_sites, {bp.lattice.coordination_number})
Use {bp.lattice.boundary.value} boundary conditions.""")

    # Section 2: Spin
    sections.append(f"""## 2. SPIN DEGREES OF FREEDOM
- Type: {bp.spin.spin_type.value}
- Components: {bp.spin.num_components}
- State space: {bp.spin.state_space}
- Magnitude: {bp.spin.spin_magnitude}
{f'- q states: {bp.spin.q_states}' if bp.spin.q_states else ''}

Generate a function `init_spins(num_sites)` that returns the initial spin configuration.
For Ising: random +/-1 array of shape (num_sites,).
For XY/clock: random angle array of shape (num_sites,).
For vector models: random unit vectors of shape (num_sites, 3).""")

    # Section 3: Energy (THE CRITICAL SECTION)
    coupling_str = ", ".join(
        f"{p.name}={p.default_value or 'param'}" for p in bp.energy.coupling_parameters
    )
    sections.append(f"""## 3. ENERGY FUNCTION
- Hamiltonian: {bp.energy.hamiltonian_latex}
- Interaction type: {bp.energy.interaction_type.value}
- Bond-dependent: {bp.energy.bond_dependent}
- Coupling parameters: {coupling_str}

### Pseudocode (implement this EXACTLY):
{bp.energy.energy_function_pseudocode}

Generate (both decorated with @numba.njit):
- `total_energy(spins, neighbors, params)` -> float: computes full system energy using explicit loops
- `delta_energy(spins, site, new_spin, neighbors, params)` -> float: energy change for single-site update
Note: `params` should be a plain numpy array or individual float arguments (not a dict) for numba compatibility.""")

    # Section 4: Update rule
    sections.append(f"""## 4. UPDATE ALGORITHM: {bp.update_rule.algorithm.value}
- Proposal: {bp.update_rule.proposal_description}
- Acceptance: {bp.update_rule.acceptance_criterion}

Generate a function `mc_sweep(spins, neighbors, beta, *params)` decorated with @numba.njit
that performs one full MC sweep (one attempted update per site).
Use np.random.randint and np.random.random (not np.random.Generator).
Return the number of accepted moves.""")

    # Section 5: Observables
    obs_lines = []
    for obs in bp.observables:
        obs_lines.append(f"### {obs.name} ({obs.symbol})")
        obs_lines.append(f"Formula: {obs.formula_latex}")
        obs_lines.append(f"Pseudocode: {obs.formula_pseudocode}")
        if not obs.is_primary:
            obs_lines.append(f"Derived from: {obs.derived_from_observable}")
        obs_lines.append("")
    sections.append("## 5. OBSERVABLES\nGenerate a function `measure(spins, neighbors, params)` "
                     "that returns a dict of all observables.\n"
                     "NOTE: Do NOT decorate measure() with @njit — it returns a Python dict.\n\n"
                     + "\n".join(obs_lines))

    # Section 6: Parameter sweeps
    sweep_lines = []
    for sweep in bp.parameter_sweeps:
        sweep_lines.append(f"- {sweep.parameter_name}: {sweep.sweep_values}")
        if sweep.critical_value:
            sweep_lines.append(f"  Known critical value: {sweep.critical_value}")
    sections.append("## 6. PARAMETER SWEEPS\n" + "\n".join(sweep_lines))

    # Section 7: Simulation parameters
    sections.append(f"""## 7. SIMULATION PARAMETERS
- System sizes: {bp.simulation_params.system_sizes}
- Equilibration sweeps: {bp.simulation_params.equilibration_sweeps}
- Measurement sweeps: {bp.simulation_params.measurement_sweeps}
- Bins for error analysis: {bp.simulation_params.num_bins}""")

    # Section 8: Output
    sections.append("""## 8. OUTPUT
- Print a results table: parameter value, energy/site, order parameter, specific heat, susceptibility
- Plot observables vs. sweep parameter with matplotlib
- Mark critical values on plots if known
- Use the smallest system size for faster execution by default
- The script must work with: numpy, matplotlib, numba (all pip-installable)""")

    return "\n\n".join(sections)


def generate_from_blueprint(
    blueprint: SimulationBlueprint,
    client: LLMClient = None,
) -> str:
    """Generate complete Python MC simulation code from a blueprint.

    The LLM is a code translator — every physics decision is in the blueprint.

    Args:
        blueprint: Fully specified simulation blueprint.
        client: Optional LLMClient (for testing/injection).

    Returns:
        Complete, runnable Python simulation code as a string.
    """
    if client is None:
        client = LLMClient()

    prompt = build_codegen_prompt(blueprint)

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.0,  # deterministic code generation
        messages=[
            {"role": "system", "content": CODEGEN_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    code = response.choices[0].message.content

    # Strip markdown code fences
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    elif code.startswith("```"):
        code = code[3:].strip()
    if code.endswith("```"):
        code = code[:-3].strip()

    return code
