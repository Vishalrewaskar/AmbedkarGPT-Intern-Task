from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


# ----------------------------
# Load all corpus text files
# ----------------------------
def load_documents():
    loader = DirectoryLoader(
        "corpus/",
        glob="*.txt",
        loader_cls=TextLoader,
        show_progress=True
    )
    return loader.load()


# ----------------------------
# Chunk text
# ----------------------------
def chunk_documents(documents):
    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_documents(documents)


# ----------------------------
# Format retrieved docs
# ----------------------------
def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


# ----------------------------
# Create retriever (Chroma + Embeddings)
# ----------------------------
def create_retriever(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True}
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="db/rag_cli"
    )

    return vectordb.as_retriever(search_kwargs={"k": 5})


# ----------------------------
# Build RAG function
# ----------------------------
def build_rag(retriever):
    llm = ChatOllama(model="llama3.2", temperature=0.0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer ONLY using the provided context."),
        ("human",
        "Context:\n{context}\n\nQuestion:\n{question}")
    ])

    def rag_answer(question):
        docs = retriever.invoke(question)
        context = format_docs(docs)

        msg = prompt.invoke({"context": context, "question": question})
        response = llm.invoke(msg)

        return response.content

    return rag_answer


# ----------------------------
# MAIN CLI APP
# ----------------------------
def main():
    print("📚 Loading documents...")
    documents = load_documents()

    print("✂️ Chunking documents...")
    chunks = chunk_documents(documents)

    print("🔍 Building vector store...")
    retriever = create_retriever(chunks)

    rag = build_rag(retriever)

    print("\n🔥 RAG CLI Ready!")
    print("Ask questions about documents.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input(">>> ")

        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        answer = rag(query)
        print("\n📘 Answer:")
        print(answer)
        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
