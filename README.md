# 📚 RAG CLI - Document Question Answering System

A Retrieval-Augmented Generation (RAG) command-line application that allows you to ask questions about documents using local LLMs (Llama 3.2 or Mistral 7B).

## 🌟 Features

- 📄 Load and process multiple text documents
- 🔍 Vector-based semantic search using ChromaDB
- 🤖 Multiple LLM support (Llama 3.2 / Mistral 7B)
- 💬 Interactive CLI interface
- 🎯 Context-aware question answering

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.8+**
2. **Ollama** - [Download and install Ollama](https://ollama.ai/)

### Install Ollama Models

After installing Ollama, pull the required models:

```bash
# Pull Llama 3.2 (default)
ollama pull llama3.2

# Pull Mistral 7B (optional)
ollama pull mistral
```

Verify models are installed:
```bash
ollama list
```

## 📦 Installation

1. **Clone or download this repository**

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
.
├── main.py                 # Main application file
├── requirements.txt        # Python dependencies
├── test_dataset.json      # Sample test questions
├── corpus/                # Place your .txt documents here
│   ├── speech1.txt
│   ├── speech2.txt
│   └── ...
└── db/                    # Vector database (auto-created)
    └── rag_cli/
```

## 🚀 Usage

### 1. Prepare Your Documents

Place all your `.txt` documents in the `corpus/` directory:

```bash
mkdir -p corpus
# Add your text files to corpus/
```

### 2. Run the Application

```bash
python main.py
```

You'll see the startup sequence:
```
📚 Loading documents...
✂️ Chunking documents...
🔍 Building vector store...
🤖 Loading LLM...

🔥 RAG CLI Ready!
Ask questions about Ambedkar documents.
Type 'exit' to quit.

>>>
```

### 3. Ask Questions

```
>>> What is the real remedy for caste system according to Document 1?

📘 Answer:
According to the provided context, the real remedy for the caste system is to 
destroy the belief in the sanctity of the shastras.

--------------------------------------------------

>>> exit
👋 Goodbye!
```

## 🔄 Switching Between LLMs

To use Mistral 7B instead of Llama 3.2, simply change the model name in `main.py`:

Open `main.py` and find this line (around line 75):
```python
llm = ChatOllama(model="llama3.2", temperature=0.0)
```

Change it to:
```python
llm = ChatOllama(model="mistral", temperature=0.0)
```

That's it! The application will now use Mistral 7B instead of Llama 3.2.

## ⚙️ Configuration

### Chunk Size and Overlap

Modify in `main.py`:
```python
def chunk_documents(documents):
    splitter = CharacterTextSplitter(
        chunk_size=500,      # Adjust chunk size
        chunk_overlap=100    # Adjust overlap
    )
    return splitter.split_documents(documents)
```

### Number of Retrieved Documents

Modify in `main.py`:
```python
return vectordb.as_retriever(search_kwargs={"k": 5})  # Change k value
```

### LLM Temperature

Modify in `main.py`:
```python
llm = ChatOllama(model="llama3.2", temperature=0.0)  # Adjust temperature
```

## 🧪 Testing

A test dataset is provided in `test_dataset.json` with 25 sample questions covering:
- Factual questions
- Comparative questions
- Conceptual questions
- Unanswerable questions

You can use these to evaluate your RAG system's performance.

## 📊 How It Works

1. **Document Loading**: Loads all `.txt` files from the `corpus/` directory
2. **Chunking**: Splits documents into smaller chunks (500 chars with 100 char overlap)
3. **Embedding**: Converts chunks to vectors using `sentence-transformers/all-MiniLM-L6-v2`
4. **Storage**: Stores vectors in ChromaDB for fast retrieval
5. **Query Processing**: 
   - User asks a question
   - System retrieves top 5 relevant chunks
   - LLM generates answer based on retrieved context

## 🐛 Troubleshooting

### "Ollama model not found"
```bash
ollama pull llama3.2
ollama pull mistral
```

### "ChromaDB error"
Delete the `db/` directory and restart:
```bash
rm -rf db/
python main.py
```

### "No documents found"
Ensure your `.txt` files are in the `corpus/` directory:
```bash
ls corpus/*.txt
```

### Slow responses
- Try using a smaller model
- Reduce chunk size
- Reduce number of retrieved documents (k value)

## 📝 Requirements

See `requirements.txt` for full dependencies:
- langchain
- langchain-community
- langchain-ollama
- chromadb
- sentence-transformers
- And more...

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- Built with LangChain
- Embeddings by HuggingFace
- Vector store by ChromaDB
- LLMs by Ollama (Llama 3.2 / Mistral 7B)

---

**Happy Querying! 🎉**
