from embeddings import NomicEmbeddings
import config
import shutil
from pypdf import PdfReader
from pathlib import Path
from langchain_core.documents import Document 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma 


embeddings = NomicEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)
docs = []

DEPARTMENTS = {
    "HR_Policy.pdf": "hr",
    "Travel_Policy.pdf": "finance",
    "Expense_Policy.pdf": "finance",
    "IT_Support_Guide.pdf": "it",
}

for pdf_path in Path("policies").glob("*.pdf"):
    DEPARTMENTS[pdf_path.name]
    department = DEPARTMENTS[pdf_path.name]

    reader = PdfReader(pdf_path)
    
    for page_number, page in enumerate(reader.pages, start=1):
      text = page.extract_text()
      text = text.replace("\x7f", "-")
      docs.append(Document(page_content=text, metadata={"source": pdf_path.name, "department": department, "page": page_number},))
     

splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " "],
)
chunks = splitter.split_documents(docs)

print(len(chunks))

for chunk in chunks:
  print(chunk.metadata["source"], chunk.metadata["department"], len(chunk.page_content))

shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)
Chroma.from_documents(
    chunks,                              # what to store
    embedding=embeddings,                # which model turns them into vectors
    collection_name=config.COLLECTION,   # name of the "drawer" in the database
    persist_directory=config.CHROMA_DIR,       # folder on your laptop where it's saved
)

print("Stored", len(chunks), "chunks")
