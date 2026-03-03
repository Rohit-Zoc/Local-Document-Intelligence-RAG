# Local PDF Chatbot

A Streamlit-based chatbot that answers questions from a .NET/Dotnet PDF document using local LLMs via Ollama, LangChain, and ChromaDB.

## Features

- **Local-first**: Runs entirely on your machine using Ollama (no API keys required)
- **RAG pipeline**: Loads PDF, creates embeddings, stores in ChromaDB vector store
- **Streamlit UI**: Simple web interface for asking questions
- **Persistent vector store**: Embeddings cached in `chroma_db/` for faster startup after first run

## Prerequisites

1. **Python 3.10+**
2. **Ollama** – [Install Ollama](https://ollama.ai/) and ensure it's running
3. **Required Ollama models** (pull before first run):
   ```bash
   ollama pull mxbai-embed-large
   ollama pull llama3.2
   ```

## Setup

1. **Clone and enter the project**
   ```bash
   cd Local_pdf_chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # or: source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add your PDF**
   - Place your PDF file at `data/Dotnet.pdf`
   - Or create the `data` folder and add any PDF; update `PDF_PATH` in `app.py` if using a different path/name

## Usage

1. **Start Ollama** (if not already running)
   ```bash
   ollama serve
   ```

2. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

3. Open the URL shown (typically http://localhost:8501) and ask questions about the PDF content.

## Project Structure

```
Local_pdf_chatbot/
├── app.py              # Main Streamlit application
├── main.ipynb          # Jupyter notebook (optional exploration)
├── requirements.txt    # Python dependencies
├── data/               # Place your PDF here (e.g. Dotnet.pdf)
├── chroma_db/          # Vector store (auto-created on first run)
└── README.md
```

## Configuration

Edit `app.py` to customize:

- `PDF_PATH` – Path to your PDF file
- `EMBEDDING_MODEL` – Ollama embedding model (default: `mxbai-embed-large`)
- `LLM_MODEL` – Ollama chat model (default: `llama3.2`; alternatives: `phi3`, `mistral`)

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "PDF not found" | Ensure `data/Dotnet.pdf` exists |
| "Connection refused" / Ollama errors | Run `ollama serve` and pull models |
| Slow first run | First run creates embeddings; subsequent runs use cached `chroma_db/` |

## License

MIT
