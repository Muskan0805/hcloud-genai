import os

# Every machine-specific setting lives here. Override any of them without editing code, e.g.
#   OLLAMA_URL=http://localhost:11434 streamlit run app.py
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://32.197.122.252:11434")
GEN_MODEL = os.getenv("GEN_MODEL", "qwen2.5:1.5b")      # the model all four agents use
EMBED_MODEL = "nomic-embed-text"
CHROMA_DIR = "chroma_db"
COLLECTION = "hcloud_policies"
