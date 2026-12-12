from embeddings import NomicEmbeddings
import config
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = NomicEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)

# This line opens the database in the chroma_db folder
store = Chroma(
    collection_name=config.COLLECTION,
    embedding_function=embeddings,
    persist_directory=config.CHROMA_DIR,
)

# Search it
VALID_DEPARTMENTS = {"hr", "finance", "it"}

def retrieve(query, department, k=4):
  
    if(department not in VALID_DEPARTMENTS):
      return []

    results = store.similarity_search_with_score(
        query, k=k, filter={"department": department}
    )

    found = []
    for chunk, score in results:
        found.append({
	   "text": chunk.page_content,
           "source": chunk.metadata["source"],
           "department": chunk.metadata["department"],
           "score": score,
	})

    return found


# Test it (this part is just for you; the agents won't use it)
for r in retrieve("Can I claim a 420 dollar hotel?", "finance"):
    print(r["score"], r["source"])


print(retrieve("vacation days", "marketing"))
