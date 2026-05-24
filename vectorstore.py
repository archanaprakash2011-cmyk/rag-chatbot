from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

loader = TextLoader("my_data.txt")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50
)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory="./chroma_db"
)

print(f"Stored {len(chunks)} chunks in ChromaDB")

query = "What is this person's experience with AI?"
results = vectorstore.similarity_search(query, k=2)
print(f"\nTop 2 results for: '{query}'")
for r in results:
    print("\n" + r.page_content[:300])