#!/usr/bin/env python3
"""PaperSim

Two-mode terminal interface:
    simulate  — run hypotheses, auto-extend framework on success
    dev       — modify framework code (add lattices, algorithms, models)

Run with:
    python run.py                              # interactive mode
    python run.py "2D Ising model"             # one-shot hypothesis
    python run.py paper.pdf                    # ingest PDF, then simulate
    python run.py --dev                        # start in dev mode
"""

import os
import sys
import json
import glob

from dotenv import load_dotenv
load_dotenv()


def print_banner():
    print("""
 ╔══════════════════════════════════════════════════╗
 ║  A research NoteLLM that can simulate.          ║
 ║                                                 ║
 ║  Upload papers. Ask questions. Run the physics. ║
 ╚══════════════════════════════════════════════════╝
""")


def pick_model():
    """Auto-detect which LLM to use from environment."""
    model = os.environ.get("LLM_MODEL")
    if model:
        return model
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic/claude-sonnet-4-20250514"
    if os.environ.get("OPENAI_API_KEY"):
        return "gpt-4o"
    return "gpt-4o"


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


# ── PDF ingestion ────────────────────────────────────────────────────

def ingest_pdf(pdf_path, model):
    """Ingest a PDF into the RAG store and extract a physics summary."""
    from physicsrag.rag.config import PARSED_DIR, STORAGE_DIR
    from physicsrag.rag.ingest import parse_pdf, chunk_document
    from physicsrag.rag.vectorstore import SimpleVectorStore

    os.makedirs(PARSED_DIR, exist_ok=True)
    os.makedirs(STORAGE_DIR, exist_ok=True)

    basename = os.path.basename(pdf_path)
    print(f"  Parsing: {basename}")
    text = parse_pdf(pdf_path)
    if not text.strip():
        print(f"  ERROR: No text extracted from {basename}")
        return None

    print(f"  Extracted {len(text)} chars")

    chunks = chunk_document(text, source=basename)
    print(f"  Chunked into {len(chunks)} pieces")

    store = SimpleVectorStore(STORAGE_DIR)
    if os.path.exists(os.path.join(STORAGE_DIR, "embeddings.npz")):
        store.load()
    store.build_from_chunks(chunks)
    store.save()
    print(f"  Added to RAG vectorstore ({len(store.chunks)} total chunks)")

    from physicsrag.llm import LLMClient
    client = LLMClient()
    try:
        excerpt = text[:4000]
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": (
                    "You are a computational physics expert. "
                    "Given a paper excerpt, identify: (1) the physics model studied, "
                    "(2) the lattice/geometry, (3) key observables, (4) known results. "
                    "Be concise — 3-5 lines."
                )},
                {"role": "user", "content": f"Paper excerpt:\n\n{excerpt}"},
            ],
        )
        summary = response.choices[0].message.content
        print(f"\n  Paper summary:\n")
        for line in summary.strip().split("\n"):
            print(f"    {line}")
        print()
        return summary
    except Exception as e:
        print(f"  (Could not summarize: {e})")
        return text[:200]


# ── Chat ─────────────────────────────────────────────────────────────

def _load_rag_store():
    """Load the RAG vectorstore if it exists."""
    from physicsrag.rag.config import STORAGE_DIR
    from physicsrag.rag.vectorstore import SimpleVectorStore
    store = SimpleVectorStore(STORAGE_DIR)
    embeddings_path = os.path.join(STORAGE_DIR, "embeddings.npz")
    if os.path.exists(embeddings_path):
        store.load()
        return store
    return None


def _retrieve_context(query, store, top_k=6):
    """Retrieve relevant chunks from RAG and format as context."""
    if store is None or store.embeddings is None:
        return "", []
    results = store.query(query, top_k=top_k)
    if not results:
        return "", []
    context_parts = []
    sources = set()
    for chunk in results:
        source = chunk.get("metadata", {}).get("source", "unknown")
        sources.add(source)
        context_parts.append(
            f"[{source}, score={chunk['score']:.2f}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts), list(sources)


def _skill_context():
    """Summarize registered skills for chat context."""
    from papersim.skills import SKILL_REGISTRY
    lines = []
    for name, skill in SKILL_REGISTRY.items():
        benchmarks = ", ".join(f"{k}={v}" for k, v in skill.benchmarks.items())
        lines.append(f"  {name}: {skill.description}")
        if benchmarks:
            lines.append(f"    benchmarks: {benchmarks}")
    return "\n".join(lines)


def chat_response(user_msg, history, model, rag_store):
    """RAG-grounded conversational response, like NotebookLM."""
    from physicsrag.llm import LLMClient
    client = LLMClient()

    # Retrieve relevant context from uploaded documents
    rag_context, sources = _retrieve_context(user_msg, rag_store)
    skills = _skill_context()

    system = (
        "You are PaperSim, a computational physics research assistant. "
        "You answer questions grounded in the user's uploaded documents and "
        "the framework's built-in knowledge. Cite sources when possible.\n\n"
        "IMPORTANT: Only discuss computational physics, Monte Carlo methods, "
        "statistical mechanics, and related topics. Politely decline unrelated questions.\n\n"
        f"== Registered simulation skills ==\n{skills}\n\n"
        "Available lattices: square, triangular, honeycomb (2D); diamond, pyrite (3D).\n"
        "Algorithms: Metropolis, Wolff cluster.\n"
        "Analysis: finite-size scaling (crossing point, power-law fit, scaling collapse).\n\n"
        "When the user is ready to simulate, suggest: run <hypothesis>\n"
        "Keep answers concise. Ground answers in the retrieved documents below "
        "when relevant — quote key results, equations, and parameter values."
    )

    if rag_context:
        system += (
            f"\n\n== Retrieved from uploaded documents ==\n{rag_context}"
        )

    messages = [{"role": "system", "content": system}] + history
    messages.append({"role": "user", "content": user_msg})

    try:
        response = client.chat.completions.create(
            model=model, temperature=0.3, messages=messages,
        )
        reply = response.choices[0].message.content
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": reply})

        # Show sources if any were used
        if sources:
            reply += f"\n  [sources: {', '.join(sources)}]"
        return reply
    except Exception as e:
        return f"(LLM error: {e})"


# ── Simulate mode ────────────────────────────────────────────────────

def run_pipeline(hypothesis, lattice, model, max_iter, skip_taste):
    from physicsrag.agents.pipeline import ResearchPipeline

    pipeline = ResearchPipeline(
        hypothesis=hypothesis,
        lattice=lattice,
        model=model,
        verbose=True,
    )

    results = pipeline.run(max_iterations=max_iter, skip_taste=skip_taste)
    print("\n" + pipeline.summary())

    # Check if pipeline succeeded and has generated code
    from physicsrag.agents.pipeline import PipelineStage
    val = results.get(PipelineStage.VALIDATE)
    if val and val.gate.proceed and pipeline.context.code_files:
        code = pipeline.context.code_files.get("simulation.py", "")
        if code:
            print("  Pipeline succeeded. Persist this as a new skill?")
            try:
                answer = input("  Save to framework? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "n"
            if answer in ("y", "yes"):
                persist_skill(hypothesis, lattice, code, model)

    return results


def persist_skill(hypothesis, lattice, code, model):
    """Save successful simulation code as a new template."""
    from physicsrag.llm import LLMClient
    client = LLMClient()

    # Ask the LLM to extract a skill name and template from the generated code
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": (
                    "You are a code librarian for a Monte Carlo physics framework. "
                    "Given simulation code that passed validation, extract:\n"
                    "1. A short snake_case skill name (e.g., 'ising_triangular_2d')\n"
                    "2. A one-line description\n"
                    "3. Keywords for matching (comma-separated)\n"
                    "4. The cleaned-up simulation code as a reusable function\n\n"
                    "Respond in this exact format:\n"
                    "NAME: <name>\n"
                    "DESC: <description>\n"
                    "KEYWORDS: <kw1>, <kw2>, ...\n"
                    "```python\n<code>\n```"
                )},
                {"role": "user", "content": (
                    f"Hypothesis: {hypothesis}\n"
                    f"Lattice: {lattice}\n\n"
                    f"Generated code:\n```python\n{code}\n```"
                )},
            ],
        )
        result = response.choices[0].message.content

        # Parse the response
        lines = result.strip().split("\n")
        name = ""
        for line in lines:
            if line.startswith("NAME:"):
                name = line[5:].strip()
                break

        if not name:
            print("  Could not extract skill name, skipping.")
            return

        # Save to output_dir/learned_skills/
        skill_dir = os.path.join(PROJECT_ROOT, "output_dir", "learned_skills")
        os.makedirs(skill_dir, exist_ok=True)
        skill_path = os.path.join(skill_dir, f"{name}.py")

        with open(skill_path, "w") as f:
            f.write(f'"""Auto-generated skill: {hypothesis}"""\n\n')
            # Extract code block
            if "```python" in result:
                code_block = result.split("```python")[1].split("```")[0]
                f.write(code_block.strip())
            else:
                f.write(code)

        print(f"  Saved: {skill_path}")
        print(f"  Skill '{name}' available for future runs.")

    except Exception as e:
        print(f"  Error persisting skill: {e}")


# ── Dev mode ─────────────────────────────────────────────────────────

DEV_TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file from the PaperSim project",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Relative path from project root"}
        }, "required": ["path"]}
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write content to a file in the PaperSim project",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Relative path from project root"},
            "content": {"type": "string", "description": "File content"}
        }, "required": ["path", "content"]}
    }},
    {"type": "function", "function": {
        "name": "run_tests",
        "description": "Run pytest on a test file or directory",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Test file or dir, e.g. tests/test_honeycomb.py"}
        }, "required": ["target"]}
    }},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files matching a glob pattern",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Glob pattern, e.g. papersim/lattice/*.py"}
        }, "required": ["pattern"]}
    }},
    {"type": "function", "function": {
        "name": "done",
        "description": "Signal that the task is complete",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "What was accomplished"}
        }, "required": ["summary"]}
    }},
]

DEV_SYSTEM = f"""You are a developer agent for the PaperSim framework.
Project root: {PROJECT_ROOT}

IMPORTANT: You may ONLY work on computational physics and Monte Carlo simulation topics.
Valid tasks: adding lattice builders, MC algorithms, observables, analysis tools,
skill registrations, physics models, and tests for these components.
If the user asks about anything unrelated to computational physics or this framework,
politely decline and remind them this mode is for physics framework development only.

Project structure:
  papersim/lattice/       — Lattice builders (square, triangular, honeycomb, diamond, pyrite)
  papersim/algorithms/    — MC algorithms (metropolis, wolff)
  papersim/observables/   — Measurement functions (spin_obs)
  papersim/analysis/      — Post-processing (fss, error)
  papersim/skills.py      — Skill registry mapping models to components
  physicsrag/agents/  — Agent pipeline, roles, tools
  tests/              — pytest test suite

Guidelines:
- Follow existing code patterns (look at similar files first)
- Use Numba @njit for hot-path kernels
- Use the LatticeData flat-array pattern for lattice builders
- Always write tests for new code
- Register new models in papersim/skills.py
- Call 'done' when finished with a summary of changes"""


def dev_execute_tool(name, args):
    """Execute a dev agent tool call. Returns (result_str, should_stop)."""
    if name == "read_file":
        path = os.path.join(PROJECT_ROOT, args["path"])
        # Security: must be inside project
        if not os.path.abspath(path).startswith(PROJECT_ROOT):
            return "Error: path must be inside the project directory", False
        try:
            with open(path) as f:
                content = f.read()
            print(f"    [read] {args['path']}")
            return content, False
        except Exception as e:
            return f"Error: {e}", False

    elif name == "write_file":
        path = os.path.join(PROJECT_ROOT, args["path"])
        if not os.path.abspath(path).startswith(PROJECT_ROOT):
            return "Error: path must be inside the project directory", False
        # Confirm with user
        print(f"    [write] {args['path']} ({len(args['content'])} chars)")
        try:
            confirm = input("    Apply this change? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            confirm = "n"
        if confirm in ("n", "no"):
            return "User rejected the write.", False
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(args["content"])
        return f"Written {len(args['content'])} chars to {args['path']}", False

    elif name == "run_tests":
        target = args.get("target", "tests/")
        print(f"    [test] {target}")
        import subprocess
        result = subprocess.run(
            ["python", "-m", "pytest", target, "-v", "--tb=short"],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
        )
        output = result.stdout + result.stderr
        # Show last 30 lines
        lines = output.strip().split("\n")
        tail = "\n".join(lines[-30:])
        return tail, False

    elif name == "list_files":
        pattern = os.path.join(PROJECT_ROOT, args["pattern"])
        files = glob.glob(pattern, recursive=True)
        files = [os.path.relpath(f, PROJECT_ROOT) for f in sorted(files)]
        print(f"    [list] {args['pattern']} -> {len(files)} files")
        return "\n".join(files) if files else "(no matches)", False

    elif name == "done":
        print(f"\n  Done: {args['summary']}")
        return args["summary"], True

    return f"Unknown tool: {name}", False


def dev_agent(instruction, model, history):
    """Run the dev agent: LLM with tool-use loop over framework code."""
    from physicsrag.llm import LLMClient
    client = LLMClient()

    messages = [{"role": "system", "content": DEV_SYSTEM}] + history
    messages.append({"role": "user", "content": instruction})

    max_turns = 25
    for turn in range(max_turns):
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, tools=DEV_TOOLS,
            )
        except Exception as e:
            print(f"  LLM error: {e}")
            break

        msg = response.choices[0].message

        # Collect the message for history
        msg_dict = {"role": "assistant", "content": msg.content or ""}
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(msg_dict)

        # Print any text content
        if msg.content:
            for line in msg.content.strip().split("\n"):
                print(f"  {line}")

        # No tool calls → agent is done talking
        if not hasattr(msg, "tool_calls") or not msg.tool_calls:
            break

        # Execute tool calls
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            result, should_stop = dev_execute_tool(tc.function.name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })
            if should_stop:
                # Update history for continuity
                history.clear()
                history.extend(messages[1:])  # skip system
                return

    # Update history
    history.clear()
    history.extend(messages[1:])  # skip system


# ── REPL ─────────────────────────────────────────────────────────────

def is_question(text):
    """Heuristic: conversational input vs. simulation hypothesis."""
    t = text.lower().strip()
    if t.endswith("?"):
        return True
    starters = (
        "what ", "how ", "why ", "can ", "could ", "does ", "do ",
        "is ", "are ", "tell ", "explain ", "show ", "list ",
        "help me", "i want", "i need", "i'm ", "hi", "hello",
    )
    return any(t.startswith(s) for s in starters)


def interactive():
    """Interactive REPL with simulate and dev modes."""
    print_banner()
    model = pick_model()
    mode = "simulate"
    lattice = "square"
    max_iter = 3
    chat_history = []
    dev_history = []

    # Load RAG store for document-grounded chat
    rag_store = _load_rag_store()
    n_docs = len(rag_store.chunks) if rag_store and rag_store.chunks else 0

    print(f"  LLM: {model}")
    print(f"  Mode: {mode}")
    if n_docs:
        print(f"  RAG: {n_docs} chunks loaded")
    else:
        print(f"  RAG: empty (use 'pdf <file>' to ingest papers)")
    print(f"  Commands:")
    print(f"    mode sim               — simulate mode (run hypotheses)")
    print(f"    mode dev               — dev mode (modify framework)")
    print(f"    run <hypothesis>       — run pipeline")
    print(f"    pdf <file.pdf>         — ingest a paper")
    print(f"    taste <hypothesis>     — score before running")
    print(f"    set model|lattice|maxiter <value>")
    print(f"    help | quit")
    print()

    while True:
        if mode == "simulate":
            prompt = f"papersim [{lattice}]> "
        else:
            prompt = "papersim [dev]> "

        try:
            raw = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not raw:
            continue

        # ── Global commands ──
        if raw.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        if raw.lower() in ("mode sim", "mode simulate"):
            mode = "simulate"
            print(f"  Switched to simulate mode.")
            continue

        if raw.lower() == "mode dev":
            mode = "dev"
            print(f"  Switched to dev mode.")
            print(f"  Describe what to build or modify (physics topics only).")
            continue

        if raw.lower().startswith("set model "):
            model = raw[10:].strip()
            print(f"  Model: {model}")
            continue

        if raw.lower().startswith("set lattice "):
            lattice = raw[12:].strip()
            print(f"  Lattice: {lattice}")
            continue

        if raw.lower().startswith("set maxiter "):
            max_iter = int(raw[12:].strip())
            print(f"  Max iterations: {max_iter}")
            continue

        if raw.lower() == "help":
            if mode == "dev":
                print("  Dev mode — tell the agent what to build:")
                print("    add a kagome lattice builder")
                print("    add BKT transition detection to FSS analysis")
                print("    register a Heisenberg model skill")
                print("    add specific heat observable to Potts model")
                print("    write tests for the diamond lattice Ising benchmark")
            else:
                print("  Simulate mode:")
                print("    <question>             — chat about physics")
                print("    run <hypothesis>       — run pipeline")
                print("    taste <hypothesis>     — score hypothesis")
                print("    pdf <file.pdf>         — ingest paper to RAG")
                print("  Examples:")
                print("    run 2D Ising model on triangular lattice")
                print("    run 6-state clock model BKT transition")
                print("    run 3D Ising model on diamond lattice")
            print("  Global:")
            print("    mode sim / mode dev    — switch mode")
            print("    set model|lattice|maxiter <value>")
            continue

        # ── Dev mode ──
        if mode == "dev":
            print()
            dev_agent(raw, model, dev_history)
            print()
            continue

        # ── Simulate mode ──

        # PDF ingestion
        if raw.lower().startswith("pdf "):
            pdf_path = raw[4:].strip()
            if not os.path.exists(pdf_path):
                print(f"  File not found: {pdf_path}")
                continue
            print(f"\n  Ingesting PDF: {pdf_path}")
            summary = ingest_pdf(pdf_path, model)
            if summary:
                rag_store = _load_rag_store()  # reload with new chunks
                n_docs = len(rag_store.chunks) if rag_store else 0
                print(f"  Paper is now in RAG ({n_docs} total chunks).")
                print("  Chat is now grounded in this paper. Type 'run <hypothesis>' to simulate.")
            continue

        # Taste-only
        if raw.lower().startswith("taste "):
            hypothesis = raw[6:].strip()
            print(f"\n  Evaluating: {hypothesis}")
            from physicsrag.agents.pipeline import ResearchPipeline
            p = ResearchPipeline(hypothesis=hypothesis, lattice=lattice, model=model)
            taste = p.evaluate_taste()
            print()
            continue

        # Explicit run
        if raw.lower().startswith("run "):
            hypothesis = raw[4:].strip()
            print(f"\n  Running pipeline: {hypothesis}")
            print(f"  Lattice: {lattice} | Model: {model} | Max iterations: {max_iter}\n")
            try:
                run_pipeline(hypothesis, lattice, model, max_iter, skip_taste=False)
            except Exception as e:
                print(f"\n  ERROR: {e}")
                import traceback
                traceback.print_exc()
            print()
            continue

        # Auto-detect: question → chat, otherwise → pipeline
        if is_question(raw):
            reply = chat_response(raw, chat_history, model, rag_store)
            print(f"\n  {reply}\n")
        else:
            print(f"\n  Running pipeline: {raw}")
            print(f"  Lattice: {lattice} | Model: {model} | Max iterations: {max_iter}\n")
            try:
                run_pipeline(raw, lattice, model, max_iter, skip_taste=False)
            except Exception as e:
                print(f"\n  ERROR: {e}")
                import traceback
                traceback.print_exc()
            print()


def main():
    if len(sys.argv) > 1:
        arg = " ".join(sys.argv[1:])

        # Dev mode: python run.py --dev
        if arg.strip() == "--dev":
            print_banner()
            model = pick_model()
            print(f"  LLM: {model}")
            print(f"  Starting in dev mode.\n")
            # Switch to interactive with dev mode
            # (reuse interactive but set initial mode)
            interactive_dev(model)
            return

        print_banner()
        model = pick_model()

        # PDF mode: python run.py paper.pdf
        if arg.strip().endswith(".pdf") and os.path.exists(arg.strip()):
            print(f"  LLM: {model}\n")
            summary = ingest_pdf(arg.strip(), model)
            if summary:
                print("  Entering interactive mode — paper is now in RAG.\n")
                interactive()
            return

        # One-shot: python run.py "2D Ising on square lattice"
        hypothesis = arg
        lattice = os.environ.get("PAPERSIM_LATTICE", "square")
        print(f"  LLM: {model}")
        print(f"  Hypothesis: {hypothesis}")
        print(f"  Lattice: {lattice}\n")
        run_pipeline(hypothesis, lattice, model, max_iter=3, skip_taste=False)
    else:
        interactive()


def interactive_dev(model):
    """Shortcut: start interactive() in dev mode."""
    # Just call interactive — it starts in simulate by default,
    # but we can print a hint
    print("  Type 'mode dev' to enter dev mode, or use commands directly.\n")
    interactive()


if __name__ == "__main__":
    main()
