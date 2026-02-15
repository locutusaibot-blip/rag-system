# RAG System - Retrieval-Augmented Generation

Document Q&A system using ChromaDB and sentence embeddings.

## Features

- 📄 **PDF & Markdown support** - Add any document
- 🔍 **Semantic search** - Find relevant chunks
- 💾 **Persistent storage** - ChromaDB saves everything
- 🎯 **Easy to use** - Simple CLI interface

## Installation

Already installed with:
- ChromaDB (vector database)
- sentence-transformers (embeddings)
- PyPDF2 (PDF extraction)
- langchain (optional, for advanced features)

## Usage

### Add Documents

```bash
cd /home/ubuntu/.openclaw/workspace/rag-system
source venv/bin/activate
./rag.py add /path/to/document.pdf
./rag.py add /path/to/notes.md
```

### Query Documents

```bash
./rag.py query "What is the main topic?"
./rag.py query "Explain section 3" --results 10
```

### List Documents

```bash
./rag.py list
```

## Examples

```bash
# Add a PDF
./rag.py add ~/Documents/manual.pdf

# Add markdown notes
./rag.py add ~/notes/project-docs.md

# Ask questions
./rag.py query "How do I configure the system?"
./rag.py query "What are the requirements?"

# List what's indexed
./rag.py list
```

## How It Works

1. **Document ingestion**:
   - Extract text from PDF/Markdown
   - Split into chunks (default: 500 words)
   
2. **Embedding generation**:
   - Convert text to vectors using `all-MiniLM-L6-v2`
   - Store in ChromaDB
   
3. **Query processing**:
   - Convert question to vector
   - Find similar chunks (semantic search)
   - Return top N results

## Storage

Documents are stored in: `./chroma_db/`

## Advanced Options

```bash
# Custom chunk size
./rag.py add document.pdf --chunk-size 1000

# More results
./rag.py query "question" --results 10
```

## Use Cases

- **Documentation search** - Index technical docs
- **Note taking** - Search your markdown notes
- **Research** - Query research papers
- **Knowledge base** - Build searchable knowledge base

## Next Steps

Want to:
- Add web UI?
- Connect to OpenClaw as a skill?
- Integrate with LLM for full Q&A?
- Add more document types (DOCX, HTML)?

Let me know! 🚀
