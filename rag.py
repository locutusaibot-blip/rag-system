#!/usr/bin/env python3
"""
RAG System - Document Q&A with ChromaDB
Upload PDFs/Markdown and ask questions
"""

import os
import sys
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader

class RAGSystem:
    def __init__(self, persist_dir="./chroma_db"):
        """Initialize RAG system with ChromaDB"""
        self.persist_dir = persist_dir
        self.client = chromadb.Client(Settings(
            persist_directory=persist_dir,
            anonymized_telemetry=False
        ))
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"description": "Document embeddings for RAG"}
        )
        
        # Load embedding model
        print("Loading embedding model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"✓ RAG system initialized (DB: {persist_dir})")
    
    def add_document(self, file_path, chunk_size=500):
        """Add a document to the RAG system"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            print(f"✗ File not found: {file_path}")
            return False
        
        print(f"Processing: {file_path.name}")
        
        # Extract text
        if file_path.suffix.lower() == '.pdf':
            text = self._extract_pdf(file_path)
        elif file_path.suffix.lower() in ['.md', '.txt']:
            text = file_path.read_text(encoding='utf-8')
        else:
            print(f"✗ Unsupported file type: {file_path.suffix}")
            return False
        
        # Split into chunks
        chunks = self._chunk_text(text, chunk_size)
        print(f"  Split into {len(chunks)} chunks")
        
        # Generate embeddings and store
        doc_id = file_path.stem
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            embedding = self.model.encode(chunk).tolist()
            
            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "source": str(file_path),
                    "chunk": i,
                    "total_chunks": len(chunks)
                }]
            )
        
        print(f"✓ Added {len(chunks)} chunks from {file_path.name}")
        return True
    
    def query(self, question, n_results=5):
        """Query the RAG system"""
        print(f"\n🔍 Query: {question}\n")
        
        # Generate query embedding
        query_embedding = self.model.encode(question).tolist()
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        if not results['documents'][0]:
            print("No results found.")
            return []
        
        # Display results
        print(f"Found {len(results['documents'][0])} relevant chunks:\n")
        
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            source = Path(metadata['source']).name
            chunk_num = metadata['chunk']
            print(f"{i+1}. [{source} - Chunk {chunk_num}]")
            print(f"   {doc[:200]}..." if len(doc) > 200 else f"   {doc}")
            print()
        
        return results
    
    def list_documents(self):
        """List all documents in the system"""
        data = self.collection.get()
        
        if not data['ids']:
            print("No documents in the system.")
            return
        
        # Get unique sources
        sources = set()
        for metadata in data['metadatas']:
            sources.add(Path(metadata['source']).name)
        
        print(f"\n📚 Documents in RAG system ({len(sources)} files, {len(data['ids'])} chunks):\n")
        for source in sorted(sources):
            print(f"  • {source}")
        print()
    
    def _extract_pdf(self, pdf_path):
        """Extract text from PDF"""
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def _chunk_text(self, text, chunk_size):
        """Split text into chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size):
            chunk = ' '.join(words[i:i+chunk_size])
            chunks.append(chunk)
        
        return chunks


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='RAG System - Document Q&A')
    parser.add_argument('action', choices=['add', 'query', 'list'], help='Action to perform')
    parser.add_argument('input', nargs='?', help='File path (for add) or question (for query)')
    parser.add_argument('--chunk-size', type=int, default=500, help='Chunk size in words')
    parser.add_argument('--results', type=int, default=5, help='Number of results to return')
    
    args = parser.parse_args()
    
    # Initialize RAG system
    rag = RAGSystem()
    
    if args.action == 'add':
        if not args.input:
            print("Error: Please provide a file path")
            sys.exit(1)
        rag.add_document(args.input, chunk_size=args.chunk_size)
    
    elif args.action == 'query':
        if not args.input:
            print("Error: Please provide a question")
            sys.exit(1)
        rag.query(args.input, n_results=args.results)
    
    elif args.action == 'list':
        rag.list_documents()


if __name__ == '__main__':
    main()
