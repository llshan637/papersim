#!/usr/bin/env python3
"""Interactive query interface for the PhysicsRAG system.

Usage:
    python rag_query.py extract <paper.pdf or paper.md>
    python rag_query.py design "XY model on square lattice"
    python rag_query.py blueprint "2D Ising model"
    python rag_query.py code "2D Ising model Metropolis"
"""

import argparse
import json
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag.engine import PhysicsRAGEngine
from extract import visualize_graph


def cmd_extract(args, engine):
    """Extract a knowledge graph from a paper."""
    paper_path = args.input

    if paper_path.endswith('.pdf'):
        from rag.ingest import parse_pdf
        print(f"Parsing PDF: {paper_path}...")
        paper_text = parse_pdf(paper_path)
    elif paper_path.endswith('.md') or paper_path.endswith('.txt'):
        with open(paper_path, "r", encoding="utf-8") as f:
            paper_text = f.read()
    else:
        print(f"ERROR: Unsupported file type: {paper_path}")
        return

    print(f"Extracting knowledge graph ({len(paper_text)} chars)...")
    result = engine.extract(paper_text)

    # Print JSON
    output_json = result.model_dump_json(indent=2)
    print("\n=== Extracted Knowledge Graph ===")
    print(output_json)

    # Visualize
    output_html = args.output or "physics_graph.html"
    visualize_graph(result, output_file=output_html)


def cmd_design(args, engine):
    """Design a physics model from document knowledge."""
    model_name = args.input
    print(f"Designing model: {model_name}...")

    result = engine.design(model_name)

    # Print JSON
    output_json = result.model_dump_json(indent=2)
    print("\n=== Designed Model ===")
    print(output_json)

    # Visualize
    output_html = args.output or "physics_graph.html"
    visualize_graph(result, output_file=output_html)


def cmd_blueprint(args, engine):
    """Build a SimulationBlueprint from document knowledge."""
    model_name = args.input
    print(f"Building simulation blueprint for: {model_name}...")

    blueprint = engine.build_blueprint(model_name)

    # Print JSON
    output_json = blueprint.model_dump_json(indent=2)
    print("\n=== Simulation Blueprint ===")
    print(output_json)

    # Save blueprint
    bp_file = args.output or "blueprint.json"
    with open(bp_file, "w", encoding="utf-8") as f:
        f.write(output_json)
    print(f"\nBlueprint saved to: {bp_file}")


def cmd_code(args, engine):
    """Generate MC simulation code via the blueprint pipeline."""
    model_name = args.input
    print(f"Generating simulation code for: {model_name}...")
    print("  Step 1: Designing knowledge graph...")
    print("  Step 2: Compiling simulation blueprint...")
    print("  Step 3: Generating code from blueprint...")

    blueprint, code = engine.generate_code_via_blueprint(model_name)

    # Save blueprint
    bp_json = blueprint.model_dump_json(indent=2)
    bp_file = "blueprint.json"
    with open(bp_file, "w", encoding="utf-8") as f:
        f.write(bp_json)
    print(f"\n  Blueprint saved to: {bp_file}")

    # Save code
    output_file = args.output or f"simulation_{model_name.replace(' ', '_').lower()}.py"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"  Simulation code saved to: {output_file}")
    print(f"\nRun it with: python {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="PhysicsRAG: Document-grounded physics knowledge engine",
    )
    parser.add_argument(
        "mode",
        choices=["extract", "design", "blueprint", "code"],
        help="Operation mode: extract, design, blueprint, or code",
    )
    parser.add_argument(
        "input",
        help="Paper path (extract mode) or model name (design/code mode)",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: physics_graph.html for extract/design, simulation_*.py for code)",
    )

    args = parser.parse_args()

    engine = PhysicsRAGEngine()

    if args.mode == "extract":
        cmd_extract(args, engine)
    elif args.mode == "design":
        cmd_design(args, engine)
    elif args.mode == "blueprint":
        cmd_blueprint(args, engine)
    elif args.mode == "code":
        cmd_code(args, engine)


if __name__ == "__main__":
    main()
