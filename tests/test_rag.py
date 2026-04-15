"""Unit tests for the RAG system (rag/ package).

All tests mock external dependencies (OpenAI API, file I/O) to run without API keys.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch, mock_open

import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from physicsrag.rag.config import CHUNK_SIZE, CHUNK_OVERLAP
from physicsrag.rag.ingest import (
    clean_wiki_text,
    chunk_document,
    _split_into_sections,
    _split_large_text,
    _garbled_ratio,
)
from physicsrag.rag.prompts import (
    GROUNDING_PREAMBLE,
    EXTRACT_SYSTEM_PROMPT,
    DESIGN_SYSTEM_PROMPT,
    CODE_SYSTEM_PROMPT,
    format_retrieved_context,
)


# ---------------------------------------------------------------------------
# Wiki text cleaning
# ---------------------------------------------------------------------------

class TestCleanWikiText(unittest.TestCase):

    def test_displaystyle_converted_to_latex(self):
        text = r"The energy is {\displaystyle E = mc^2} in this model."
        cleaned = clean_wiki_text(text)
        self.assertIn("$E = mc^2$", cleaned)
        self.assertNotIn("displaystyle", cleaned)

    def test_wiki_headers_normalized(self):
        text = "== Introduction ==\nSome text\n=== Details ==="
        cleaned = clean_wiki_text(text)
        self.assertIn("# Introduction", cleaned)
        self.assertIn("## Details", cleaned)
        self.assertNotIn("==", cleaned)

    def test_multiple_blank_lines_collapsed(self):
        text = "Para 1\n\n\n\n\nPara 2"
        cleaned = clean_wiki_text(text)
        self.assertNotIn("\n\n\n", cleaned)
        self.assertIn("Para 1\n\nPara 2", cleaned)

    def test_preserves_normal_text(self):
        text = "The Ising model is a mathematical model of ferromagnetism."
        cleaned = clean_wiki_text(text)
        self.assertEqual(cleaned, text)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class TestChunkDocument(unittest.TestCase):

    def test_basic_chunking(self):
        text = "Paragraph one about physics.\n\nParagraph two about math."
        chunks = chunk_document(text, source="test.txt", chunk_size=500)
        self.assertGreater(len(chunks), 0)

    def test_chunk_has_required_fields(self):
        text = "Some text about the Ising model."
        chunks = chunk_document(text, source="test.txt")
        chunk = chunks[0]
        self.assertIn("chunk_id", chunk)
        self.assertIn("text", chunk)
        self.assertIn("metadata", chunk)
        self.assertIn("source", chunk["metadata"])
        self.assertIn("section", chunk["metadata"])

    def test_source_prefix_in_chunk_text(self):
        text = "The Hamiltonian is H = -J sum S_i S_j."
        chunks = chunk_document(text, source="wiki_ising.txt")
        self.assertTrue(chunks[0]["text"].startswith("[Source: wiki_ising.txt"))

    def test_section_tracking(self):
        text = "# Methods\nMonte Carlo is used.\n\n# Results\nThe critical temperature is found."
        chunks = chunk_document(text, source="paper.txt", chunk_size=500)
        # At least one chunk should reference "Methods" or "Results" section
        sections = [c["metadata"]["section"] for c in chunks]
        self.assertTrue(any("Methods" in s or "Results" in s for s in sections))

    def test_respects_chunk_size(self):
        # Create a long document
        text = "\n\n".join([f"Paragraph {i} with some physics content." for i in range(100)])
        chunks = chunk_document(text, source="test.txt", chunk_size=200, overlap=20)
        for chunk in chunks:
            # Chunk text includes prefix, so allow some overhead
            self.assertLess(len(chunk["text"]), 400)  # generous limit accounting for prefix

    def test_multiple_chunks_produced_for_long_text(self):
        text = "\n\n".join([f"Paragraph {i} about physics concepts." for i in range(50)])
        chunks = chunk_document(text, source="test.txt", chunk_size=200, overlap=20)
        self.assertGreater(len(chunks), 1)

    def test_empty_text_produces_no_chunks(self):
        chunks = chunk_document("", source="empty.txt")
        self.assertEqual(len(chunks), 0)

    def test_chunk_ids_are_unique(self):
        text = "# Section A\nContent A.\n\n# Section B\nContent B."
        chunks = chunk_document(text, source="test.txt")
        ids = [c["chunk_id"] for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))


class TestSplitIntoSections(unittest.TestCase):

    def test_markdown_headers(self):
        text = "# Intro\nText 1\n## Methods\nText 2"
        sections = _split_into_sections(text)
        titles = [s[0] for s in sections]
        self.assertIn("Intro", titles)
        self.assertIn("Methods", titles)

    def test_no_headers(self):
        text = "Just plain text without any headers."
        sections = _split_into_sections(text)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0][0], None)

    def test_section_body_preserved(self):
        text = "# Theory\nThe Hamiltonian is H = -J sum."
        sections = _split_into_sections(text)
        self.assertIn("Hamiltonian", sections[0][1])


class TestSplitLargeText(unittest.TestCase):

    def test_splits_by_sentences(self):
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        parts = _split_large_text(text, max_size=40)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertLessEqual(len(part), 50)  # allow some slack

    def test_single_long_sentence_returns_as_is(self):
        text = "x" * 100
        parts = _split_large_text(text, max_size=50)
        # Can't split a single "sentence", returns it whole
        self.assertEqual(len(parts), 1)


class TestGarbledRatio(unittest.TestCase):

    def test_clean_text(self):
        ratio = _garbled_ratio("Hello world, this is clean text.\n")
        self.assertLess(ratio, 0.01)

    def test_garbled_text(self):
        ratio = _garbled_ratio(b"\xff\xfe\x00\x01\x80\x90".decode("latin-1"))
        self.assertGreater(ratio, 0.5)

    def test_empty_text(self):
        ratio = _garbled_ratio("")
        self.assertEqual(ratio, 1.0)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

class TestPrompts(unittest.TestCase):

    def test_grounding_preamble_in_all_system_prompts(self):
        for prompt in [EXTRACT_SYSTEM_PROMPT, DESIGN_SYSTEM_PROMPT, CODE_SYSTEM_PROMPT]:
            self.assertIn("ONLY use information from the RETRIEVED DOCUMENTS", prompt)

    def test_grounding_preamble_forbids_training_data(self):
        self.assertIn("DO NOT use any physics knowledge from your training data", GROUNDING_PREAMBLE)

    def test_format_retrieved_context_empty(self):
        result = format_retrieved_context([])
        self.assertIn("No relevant documents", result)

    def test_format_retrieved_context_with_chunks(self):
        chunks = [
            {"text": "The Ising model...", "score": 0.95},
            {"text": "Monte Carlo...", "score": 0.80},
        ]
        result = format_retrieved_context(chunks)
        self.assertIn("Ising model", result)
        self.assertIn("Monte Carlo", result)
        self.assertIn("0.950", result)

    def test_extract_user_prompt_has_placeholders(self):
        from physicsrag.rag.prompts import EXTRACT_USER_PROMPT
        self.assertIn("{retrieved_context}", EXTRACT_USER_PROMPT)
        self.assertIn("{paper_content}", EXTRACT_USER_PROMPT)

    def test_design_user_prompt_has_placeholders(self):
        from physicsrag.rag.prompts import DESIGN_USER_PROMPT
        self.assertIn("{retrieved_context}", DESIGN_USER_PROMPT)
        self.assertIn("{model_name}", DESIGN_USER_PROMPT)

    def test_code_user_prompt_has_placeholders(self):
        from physicsrag.rag.prompts import CODE_USER_PROMPT
        self.assertIn("{mc_context}", CODE_USER_PROMPT)
        self.assertIn("{model_context}", CODE_USER_PROMPT)
        self.assertIn("{model_name}", CODE_USER_PROMPT)


# ---------------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------------

class TestSimpleVectorStore(unittest.TestCase):

    def test_save_and_load_roundtrip(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SimpleVectorStore(storage_dir=tmpdir)
            store.chunks = [
                {"chunk_id": "abc", "text": "test chunk", "metadata": {"source": "test.txt", "section": "Intro"}},
            ]
            store.embeddings = np.random.randn(1, 10).astype(np.float32)
            store.save()

            # Load into new instance
            store2 = SimpleVectorStore(storage_dir=tmpdir)
            store2.load()

            self.assertEqual(len(store2.chunks), 1)
            self.assertEqual(store2.chunks[0]["chunk_id"], "abc")
            np.testing.assert_array_almost_equal(store2.embeddings, store.embeddings)

    def test_load_missing_raises(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SimpleVectorStore(storage_dir=tmpdir)
            with self.assertRaises(FileNotFoundError):
                store.load()

    def test_query_with_no_data_returns_empty(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        store = SimpleVectorStore()
        store.chunks = []
        store.embeddings = None
        results = store.query("test query")
        self.assertEqual(results, [])

    def test_query_returns_sorted_by_score(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        store = SimpleVectorStore()
        store.chunks = [
            {"chunk_id": "a", "text": "about magnets", "metadata": {"source": "a.txt", "section": "S"}},
            {"chunk_id": "b", "text": "about gravity", "metadata": {"source": "b.txt", "section": "S"}},
        ]
        # Manually set embeddings
        store.embeddings = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)

        # Mock the _embed_single to return a vector closer to chunk "a"
        store._embed_single = MagicMock(return_value=np.array([0.9, 0.1, 0.0], dtype=np.float32))

        results = store.query("magnets", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["chunk_id"], "a")
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_query_filter_sources(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        store = SimpleVectorStore()
        store.chunks = [
            {"chunk_id": "a", "text": "MC method", "metadata": {"source": "mc.pdf", "section": "S"}},
            {"chunk_id": "b", "text": "Ising model", "metadata": {"source": "ising.txt", "section": "S"}},
        ]
        store.embeddings = np.array([[1, 0], [0.9, 0.1]], dtype=np.float32)
        store._embed_single = MagicMock(return_value=np.array([0.8, 0.2], dtype=np.float32))

        results = store.query("physics", top_k=2, filter_sources=["mc.pdf"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["metadata"]["source"], "mc.pdf")

    def test_index_meta_saved(self):
        from physicsrag.rag.vectorstore import SimpleVectorStore

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SimpleVectorStore(storage_dir=tmpdir)
            store.chunks = [
                {"chunk_id": "a", "text": "test", "metadata": {"source": "test.txt", "section": "S"}},
            ]
            store.embeddings = np.random.randn(1, 5).astype(np.float32)
            store.save()

            meta_path = os.path.join(tmpdir, "index_meta.json")
            self.assertTrue(os.path.exists(meta_path))
            with open(meta_path) as f:
                meta = json.load(f)
            self.assertEqual(meta["num_chunks"], 1)
            self.assertIn("test.txt", meta["sources"])


# ---------------------------------------------------------------------------
# Engine (mocked)
# ---------------------------------------------------------------------------

class TestPhysicsRAGEngine(unittest.TestCase):

    def _make_engine(self):
        """Create an engine with mocked store and client."""
        from physicsrag.rag.engine import PhysicsRAGEngine

        engine = PhysicsRAGEngine.__new__(PhysicsRAGEngine)
        engine.store = MagicMock()
        engine.store.query.return_value = [
            {"chunk_id": "1", "text": "The Ising Hamiltonian is H = -J sum.", "score": 0.9,
             "metadata": {"source": "wiki_ising.txt", "section": "Definition"}},
        ]
        engine._client = MagicMock()
        return engine

    def test_design_uses_multi_query_retrieval(self):
        engine = self._make_engine()
        engine._structured_completion = MagicMock()

        engine.design("Ising model")

        # Should have called store.query multiple times (multi-query)
        self.assertGreater(engine.store.query.call_count, 1)

    def test_design_calls_structured_completion(self):
        engine = self._make_engine()
        engine._structured_completion = MagicMock()

        engine.design("XY model")

        engine._structured_completion.assert_called_once()
        call_args = engine._structured_completion.call_args
        self.assertIn("XY model", call_args[0][1])  # user prompt contains model name

    def test_extract_retrieves_context(self):
        engine = self._make_engine()
        engine._structured_completion = MagicMock()

        engine.extract("A paper about the Ising model...")

        engine.store.query.assert_called_once()
        engine._structured_completion.assert_called_once()

    def test_generate_code_returns_string(self):
        engine = self._make_engine()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "```python\nimport numpy as np\nprint('hello')\n```"
        engine._client.chat.completions.create.return_value = mock_response

        code = engine.generate_code("2D Ising")

        self.assertIsInstance(code, str)
        self.assertIn("numpy", code)
        # Should strip markdown fences
        self.assertNotIn("```", code)

    def test_generate_code_filters_mc_sources(self):
        engine = self._make_engine()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "import numpy"
        engine._client.chat.completions.create.return_value = mock_response

        engine.generate_code("Ising model")

        # Check that one of the store.query calls used filter_sources
        calls = engine.store.query.call_args_list
        filter_calls = [c for c in calls if c.kwargs.get("filter_sources")]
        self.assertGreater(len(filter_calls), 0)


if __name__ == "__main__":
    unittest.main()
