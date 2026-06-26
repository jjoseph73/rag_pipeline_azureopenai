import glob
import os

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

# ---------------------------------------------------------------------------
# Step 0: Load environment variables
# ---------------------------------------------------------------------------
load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")

missing = [
    k
    for k, v in {
        "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
        "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
        "AZURE_OPENAI_API_VERSION": AZURE_OPENAI_API_VERSION,
        "AZURE_EMBEDDING_DEPLOYMENT": AZURE_EMBEDDING_DEPLOYMENT,
        "AZURE_CHAT_DEPLOYMENT": AZURE_CHAT_DEPLOYMENT,
    }.items()
    if not v
]

if missing:
    raise EnvironmentError(f"Missing environment variables: {missing}")

print("Environment variables loaded successfully.")

# ---------------------------------------------------------------------------
# Step 1: Load PDF documents
# ---------------------------------------------------------------------------
pdf_folder = "pdfs"
pdf_files = glob.glob(f"{pdf_folder}/*.pdf")

if not pdf_files:
    raise FileNotFoundError(
        "No PDF files found in 'pdfs/'. Add 2-3 PDF files and re-run."
    )

documents = []
for pdf_path in pdf_files:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    documents.extend(docs)
    print(f"Loaded: {os.path.basename(pdf_path)}  ({len(docs)} pages)")

print(f"\nTotal pages loaded across all PDFs: {len(documents)}")

# ---------------------------------------------------------------------------
# Step 2: Chunk documents
# ---------------------------------------------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", " ", ""]
)

chunks = text_splitter.split_documents(documents)

print(f"\nTotal chunks created : {len(chunks)}")
print(f"\nSample chunk (first 300 chars):\n{'-'*40}")
print(chunks[0].page_content[:300])

# ---------------------------------------------------------------------------
# Step 3: Generate embeddings with Azure OpenAI
# ---------------------------------------------------------------------------
embeddings = AzureOpenAIEmbeddings(
    azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)

print(f"\nEmbedding client ready  (deployment: {AZURE_EMBEDDING_DEPLOYMENT})")

# ---------------------------------------------------------------------------
# Step 4: Store embeddings in FAISS vectorstore
# ---------------------------------------------------------------------------
print("\nBuilding FAISS vectorstore — embedding all chunks (this may take a moment)...")

vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")

print("FAISS vectorstore created and saved to 'faiss_index/'.")

# ---------------------------------------------------------------------------
# Step 5: Run retrieval query (similarity search)
# ---------------------------------------------------------------------------
query = "What are the key topics covered in these documents?"

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
results = retriever.invoke(query)

print(f"\nQuery: {query}\n")
for i, doc in enumerate(results, 1):
    source = os.path.basename(doc.metadata.get("source", "Unknown"))
    page = doc.metadata.get("page", "?")
    print(f"--- Result {i}  (Source: {source}, Page: {page}) ---")
    print(doc.page_content)
    print()

# ---------------------------------------------------------------------------
# Step 6: Answer question with Azure Chat (RAG)
# ---------------------------------------------------------------------------
llm = AzureChatOpenAI(
    azure_deployment=AZURE_CHAT_DEPLOYMENT,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    temperature=0,
)

context = "\n\n".join([doc.page_content for doc in results])

prompt = ChatPromptTemplate.from_template(
    "You are a helpful assistant. Use only the context below to answer the question.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"context": context, "question": query})

print(f"Question: {query}\n")
print(f"Answer:\n{answer}")

# ---------------------------------------------------------------------------
# Step 7: Chunking metrics
# ---------------------------------------------------------------------------
chunk_sizes = [len(c.page_content) for c in chunks]
total_chunks = len(chunk_sizes)
avg_size = sum(chunk_sizes) / total_chunks
min_size = min(chunk_sizes)
max_size = max(chunk_sizes)

print("\n" + "=" * 40)
print("       CHUNKING METRICS SUMMARY")
print("=" * 40)
print(f"PDFs loaded              : {len(pdf_files)}")
print(f"Total pages              : {len(documents)}")
print(f"Total chunks             : {total_chunks}")
print(f"Average chunk size       : {avg_size:.0f} characters")
print(f"Min chunk size           : {min_size} characters")
print(f"Max chunk size           : {max_size} characters")
print("=" * 40)

# ---------------------------------------------------------------------------
# Step 8: Interactive chat interface
# ---------------------------------------------------------------------------
print("\n" + "=" * 40)
print("  DOCUMENT CHAT  |  type /exit to quit")
print("=" * 40)

while True:
    user_input = input("\nYou: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "/exit":
        print("Exiting chat. Goodbye!")
        break

    chat_results = retriever.invoke(user_input)
    chat_context = "\n\n".join([doc.page_content for doc in chat_results])
    chat_answer = chain.invoke({"context": chat_context, "question": user_input})
    print(f"\nAssistant: {chat_answer}")
