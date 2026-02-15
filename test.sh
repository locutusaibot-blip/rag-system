#!/bin/bash
# Quick RAG test script

cd /home/ubuntu/.openclaw/workspace/rag-system
source venv/bin/activate

echo "Testing RAG system..."
echo ""

# Create sample document
cat > sample.md << 'EOF'
# Sample Document

This is a test document for the RAG system.

## Section 1: Introduction
The RAG (Retrieval-Augmented Generation) system allows you to index documents and ask questions about them.

## Section 2: Features
- Semantic search
- PDF and Markdown support
- Vector database storage
- Easy CLI interface

## Section 3: Use Cases
You can use this for documentation search, note-taking, research, and building knowledge bases.
EOF

echo "✓ Created sample.md"
echo ""

# Add to RAG
python3 rag.py add sample.md

echo ""
echo "Now try: ./rag.py query 'What are the features?'"
