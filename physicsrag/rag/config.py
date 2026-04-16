import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
PARSED_DIR = os.path.join(BASE_DIR, "docs_parsed")
STORAGE_DIR = os.path.join(BASE_DIR, "storage")

# Chunking
CHUNK_SIZE = 1500       # characters per chunk
CHUNK_OVERLAP = 200     # overlap between consecutive chunks

# Embedding
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
EMBEDDING_BATCH_SIZE = 100

# LLM — any litellm-compatible model string
# Examples: "gpt-4o", "anthropic/claude-sonnet-4-20250514", "ollama/llama3"
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")
LLM_TEMPERATURE = 0.1

# Compiler (graph → blueprint) — stronger model for physics reasoning
COMPILER_MODEL = os.environ.get("COMPILER_MODEL", "gpt-4o")
COMPILER_TEMPERATURE = float(os.environ.get("COMPILER_TEMPERATURE", "1.0"))

# Retrieval
TOP_K_DEFAULT = 10
TOP_K_CODE = 15
