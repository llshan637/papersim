import json
import os
from typing import List, Optional
from pydantic import BaseModel, Field
from llama_index.core import Document
from llama_index.llms.openai import OpenAI
from llama_index.core.program import LLMTextCompletionProgram
from pyvis.network import Network
import networkx as nx
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==========================================
# 1. Define the Strict Pydantic Schema (Target JSON Structure)
# ==========================================

class EquationNode(BaseModel):
    latex: str = Field(description="The equation in pure LaTeX format")
    equation_number: Optional[str] = Field(default=None, description="Equation number as labeled in the paper, e.g. '1', '2a'")
    name: str = Field(description="Short descriptive name, e.g. 'Hamiltonian', 'Fluctuation energy'")
    equation_type: str = Field(description="One of: hamiltonian, derived, definition, constraint")
    derived_from: List[str] = Field(default_factory=list, description="Names of equations this is derived from, matching other EquationNode.name values")

class AssumptionNode(BaseModel):
    description: str = Field(description="Description of the implicit assumption")
    assumption_type: str = Field(default="physical", description="One of: physical, mathematical, model_simplification")
    applies_to: List[str] = Field(default_factory=list, description="Names of equations this assumption applies to, matching EquationNode.name values")
    edge_type: str = Field(default="[ASSUMES]", description="Relationship edge name")

class ConditionNode(BaseModel):
    description: str = Field(description="Description of boundary or initial conditions")
    condition_type: str = Field(description="One of: boundary, initial, constraint, critical_value")
    value: Optional[str] = Field(default=None, description="Numerical or symbolic value if applicable, e.g. 'H_c2 = 4*Gamma*S'")
    edge_type: str = Field(description="[REQUIRES_BC] or [REQUIRES_IC]")

class MethodNode(BaseModel):
    name: str = Field(description="Name of the method, e.g. 'Monte Carlo simulation'")
    method_type: str = Field(description="One of: analytical, numerical, simulation")
    description: str = Field(description="Brief description of how the method is applied in this paper")

class PhysicsGraphExtraction(BaseModel):
    target_concept_node: str = Field(description="Core physics concept or equation name addressed in the paper")
    standard_equations: List[EquationNode] = Field(description="All equations extracted from the paper with classification and derivation chains")
    implicit_assumptions: List[AssumptionNode] = Field(description="ALL implicit physical assumptions, mathematical approximations, and model simplifications — not results or conclusions")
    required_conditions: List[ConditionNode] = Field(description="Boundary conditions, initial conditions, constraints, and critical parameter values — not physics results")
    methods: List[MethodNode] = Field(description="All computational, analytical, and simulation methods used in the paper")

# ==========================================
# 4. Generate Visualization with PyVis & NetworkX
# ==========================================
def visualize_graph(data: PhysicsGraphExtraction, output_file="physics_graph.html"):
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", directed=True)

    core_node_id = data.target_concept_node

    # 1. Add core concept node (Red)
    net.add_node(core_node_id, label=core_node_id, color="#ff4d4d", shape="box")

    # 2. Add equation nodes (Blue shades by type)
    eq_type_colors = {
        "hamiltonian": "#ff6666",   # Red-ish for primary
        "derived": "#4da6ff",       # Blue
        "definition": "#66ccff",    # Light blue
        "constraint": "#3366cc",    # Dark blue
    }
    eq_name_to_id = {}
    for i, eq in enumerate(data.standard_equations):
        eq_node_id = f"Eq_{i}"
        eq_name_to_id[eq.name] = eq_node_id
        label_eq = eq.name
        if eq.equation_number:
            label_eq = f"({eq.equation_number}) {eq.name}"
        color = eq_type_colors.get(eq.equation_type, "#4da6ff")
        net.add_node(eq_node_id, label=label_eq, title=eq.latex, color=color, shape="ellipse")
        net.add_edge(core_node_id, eq_node_id, label="[GOVERNED_BY]")

    # 2b. Add derivation edges between equations
    for i, eq in enumerate(data.standard_equations):
        eq_node_id = f"Eq_{i}"
        for parent_name in eq.derived_from:
            parent_id = eq_name_to_id.get(parent_name)
            if parent_id:
                net.add_edge(parent_id, eq_node_id, label="[DERIVES]", color="#888888")

    # 3. Add assumption nodes (Green shades by type)
    assum_type_colors = {
        "physical": "#66cc66",          # Green
        "mathematical": "#99cc33",      # Yellow-green
        "model_simplification": "#339966",  # Teal-green
    }
    for i, assum in enumerate(data.implicit_assumptions):
        assum_id = f"Assum_{i}"
        color = assum_type_colors.get(assum.assumption_type, "#66cc66")
        label = f"[{assum.assumption_type}] {assum.description}" if assum.assumption_type != "physical" else assum.description
        net.add_node(assum_id, label=label, color=color)
        # Connect to specific equations if specified, otherwise to core
        if assum.applies_to:
            for eq_name in assum.applies_to:
                target_id = eq_name_to_id.get(eq_name, core_node_id)
                net.add_edge(target_id, assum_id, label=assum.edge_type)
        else:
            net.add_edge(core_node_id, assum_id, label=assum.edge_type)

    # 4. Add condition nodes (Yellow/Orange shades by type)
    cond_type_colors = {
        "boundary": "#ffcc00",       # Yellow
        "initial": "#ffaa00",        # Orange
        "constraint": "#ff8800",     # Dark orange
        "critical_value": "#ff6600", # Red-orange
    }
    for i, cond in enumerate(data.required_conditions):
        cond_id = f"Cond_{i}"
        color = cond_type_colors.get(cond.condition_type, "#ffcc00")
        label = cond.description
        if cond.value:
            label = f"{cond.description}: {cond.value}"
        net.add_node(cond_id, label=label, color=color)
        net.add_edge(core_node_id, cond_id, label=cond.edge_type)

    # 5. Add method nodes (Purple shades by type)
    method_type_colors = {
        "analytical": "#cc66ff",     # Light purple
        "numerical": "#9933cc",      # Medium purple
        "simulation": "#6600cc",     # Dark purple
    }
    for i, method in enumerate(data.methods):
        method_id = f"Method_{i}"
        color = method_type_colors.get(method.method_type, "#b366ff")
        net.add_node(method_id, label=method.name, title=method.description, color=color, shape="hexagon")
        net.add_edge(core_node_id, method_id, label="[IMPLEMENTED_VIA]")

    # Enable physics engine for automatic layout rendering
    net.force_atlas_2based()
    net.show(output_file, notebook=False)
    print(f"\nVisualization graph generated: {output_file}. Open it in your browser.")


def main():
    # ==========================================
    # 2. Read the Marker-parsed Markdown
    # ==========================================
    # Marker typically generates output in a folder named after the file
    md_path = "output_dir/paper/paper.md"
    
    if not os.path.exists(md_path):
        # Fallback for different marker versions/commands
        if os.path.exists("output_dir/paper.md"):
            md_path = "output_dir/paper.md"
        else:
            print(f"Error: Markdown file not found. Please run Marker parsing first:")
            print("marker_single paper.pdf --output_dir output_dir")
            return

    with open(md_path, "r", encoding="utf-8") as f:
        paper_content = f.read()

    # ==========================================
    # 3. Force JSON Extraction via LlamaIndex
    # ==========================================
    # Ensure OPENAI_API_KEY is available
    if not os.environ.get("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY environment variable is not set. The LLM call will likely fail.")
        
    # Use a highly capable reasoning model (e.g., gpt-4o or claude-3.5-sonnet)
    llm = OpenAI(model="gpt-4o", temperature=0.1) 

    prompt_template_str = """
    You are a top-tier expert in theoretical physics and computational mathematics.
    Read the following academic paper (Markdown converted from PDF) and extract a structured physics knowledge graph.

    ## EXTRACTION RULES

    ### Equations (standard_equations)
    - Extract ALL numbered and significant unnumbered equations.
    - Preserve original LaTeX formatting exactly.
    - Classify each equation:
      - "hamiltonian": The primary Hamiltonian or Lagrangian of the system.
      - "derived": Equations derived or obtained from other equations in the paper.
      - "definition": Definitions of variables, order parameters, or coordinate systems.
      - "constraint": Mathematical constraints (normalization, orthogonality, etc.).
    - For derived equations, specify which equation(s) they are derived from by name.

    ### Assumptions (implicit_assumptions)
    - Extract ALL implicit assumptions the authors make. Be thorough — most papers have 5-15.
    - IMPORTANT: An assumption is something taken as given WITHOUT proof in the paper. Examples:
      - Physical: "nearest-neighbor interactions only", "classical spin limit", "zero temperature"
      - Mathematical: "truncation at quadratic order", "mean-field decoupling"
      - Model simplification: "periodic boundary conditions", "specific lattice geometry"
    - DO NOT include results, conclusions, or findings as assumptions.
    - For each assumption, list which equations it applies to by equation name.

    ### Conditions (required_conditions)
    - Extract boundary conditions, initial conditions, constraints, and critical parameter values.
    - Classify each:
      - "boundary": Boundary conditions (periodic BC, open BC, etc.)
      - "initial": Initial conditions or initial states
      - "constraint": Mathematical constraints (normalization, symmetry requirements)
      - "critical_value": Critical parameter values, phase boundaries (e.g., critical field H_c)
    - Include the symbolic or numerical value when available.
    - DO NOT include physics results or conclusions as conditions.

    ### Methods (methods)
    - Extract ALL analytical, numerical, and simulation methods used. Most papers use 2-5.
    - Examples: Monte Carlo simulation, spin-wave theory, exact diagonalization, mean-field theory,
      Bogoliubov transformation, Holstein-Primakoff expansion, variational minimization.

    Paper Content:
    ---------------------
    {paper_content}
    ---------------------
    """

    program = LLMTextCompletionProgram.from_defaults(
        output_cls=PhysicsGraphExtraction,
        prompt_template_str=prompt_template_str,
        llm=llm,
        verbose=True,
    )

    print("Extracting and building graph data...")
    extracted_data = program(paper_content=paper_content)

    # Convert Pydantic object to JSON string and print
    output_json = extracted_data.model_dump_json(indent=2)
    print("\n=== Extracted JSON Output ===")
    print(output_json)
    
    # Generate visualization
    visualize_graph(extracted_data)


if __name__ == "__main__":
    main()
