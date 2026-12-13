from pathlib import Path
import sys

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MUSKAN_PROJECT = PROJECT_ROOT  # repo root: where config.py, embeddings.py and chroma_db/ live

sys.path.insert(0, str(MUSKAN_PROJECT))

import config
from embeddings import NomicEmbeddings


VALID_DEPARTMENTS = {"hr", "finance", "it"}

embeddings = NomicEmbeddings(
    model=config.EMBED_MODEL,
    base_url=config.OLLAMA_URL,
)

store = Chroma(
    collection_name=config.COLLECTION,
    embedding_function=embeddings,
    persist_directory=str(MUSKAN_PROJECT / config.CHROMA_DIR),
)


def retrieve_policy(query: str, department: str, k: int = 4) -> str:
    department = department.strip().lower()

    if department not in VALID_DEPARTMENTS:
        return ""

    try:
        results = store.similarity_search_with_score(
            query,
            k=k,
            filter={"department": department},
        )

        if not results:
            return ""

        return "\n\n".join(
            f"Department: {department.upper()}\n"
            f"Source: {document.metadata.get('source', 'Unknown')}\n"
            f"Page: {document.metadata.get('page', 'Unknown')}\n"
            f"Policy content:\n{document.page_content}"
            for document, score in results
        )

    except Exception as error:
        print(f"Policy retrieval error ({department}): {error}")
        return ""
