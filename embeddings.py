from langchain_ollama import OllamaEmbeddings


class NomicEmbeddings(OllamaEmbeddings):

    def embed_documents(self, texts):
        labelled = ["search_document: " + t for t in texts]
        return super().embed_documents(labelled)

    def embed_query(self, text):
        return super().embed_query("search_query: " + text)
