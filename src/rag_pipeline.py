import os
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker import HierarchicalChunker
from hierarchical.postprocessor import ResultPostprocessor
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Resolve the absolute path of the local PDF in the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(BASE_DIR, "AtliqAI_HR_Policies.pdf")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-safeguard-20b"
SYSTEM_PROMPT = """You are a helpful HR assistant.
Answer the user's question using ONLY the context provided below.
If the context does not contain enough information, say so — do not make things up.
Always cite the section name when referencing specific information."""

_embedder = None
_groq_client = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder

def get_groq_client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq()
    return _groq_client

def load_document(source: str = SOURCE):
    """Parse a local PDF using Docling and process it with ResultPostprocessor."""
    converter = DocumentConverter()
    result = converter.convert(source)
    ResultPostprocessor(result).process()
    return result.document

def convert_chunk(doc_chunk) -> dict:
    """Convert a Docling DocChunk into a plain dict."""
    headings = doc_chunk.meta.headings or []
    content = doc_chunk.text.strip()
    breadcrumb = " > ".join(headings)
    chunk_text = f"{breadcrumb}\n\n{content}" if breadcrumb else content
    return {
        "headings": headings,
        "content": content,
        "chunk_text": chunk_text,
    }

def chunk_document(doc):
    """Chunk the parsed document hierarchically."""
    chunker = HierarchicalChunker()
    doc_chunks = list(chunker.chunk(doc))
    return [convert_chunk(c) for c in doc_chunks]

def get_qdrant_client(qdrant_path: str = None):
    """Get initialized Qdrant Client (persisting to workspace)."""
    if qdrant_path is None:
        qdrant_path = os.path.join(BASE_DIR, ".qdrant")
    return QdrantClient(path=qdrant_path)

def index_chunks(chunks, qdrant_path: str = None, collection_name: str = "docs"):
    """Embed chunks and index them into Qdrant."""
    embedder = get_embedder()
    client = get_qdrant_client(qdrant_path)
    dim = embedder.get_sentence_embedding_dimension()

    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=dim,
            distance=Distance.COSINE,
        ),
    )

    chunk_texts = [c["chunk_text"] for c in chunks]
    embeddings = embedder.encode(chunk_texts, show_progress_bar=False)

    points = [
        PointStruct(
            id=idx,
            vector=embedding.tolist(),
            payload={
                "headings": chunk["headings"],
                "content": chunk["content"],
                "chunk_text": chunk["chunk_text"],
            },
        )
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    result = client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )
    return result

def retrieve(query: str, qdrant_path: str = None, collection_name: str = "docs", top_k: int = 5) -> list[dict]:
    """Retrieve top_k matching chunks for a query from Qdrant."""
    embedder = get_embedder()
    client = get_qdrant_client(qdrant_path)
    query_vector = embedder.encode(query).tolist()

    hits = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    return [{**hit.payload, "score": round(hit.score, 4)} for hit in hits.points]

def generate_answer(question: str, context: str) -> str:
    """Generate an answer using Groq LLM based on context."""
    groq_client = get_groq_client()
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()

def rag(query: str, qdrant_path: str = None, collection_name: str = "docs", top_k: int = 5) -> tuple[str, str]:
    """Complete RAG pipeline execution."""
    retrieved_chunks = retrieve(query, qdrant_path=qdrant_path, collection_name=collection_name, top_k=top_k)
    if not retrieved_chunks:
        return "No relevant content found.", ""
    context = "\n\n---\n\n" + "\n\n".join([c["content"] for c in retrieved_chunks])
    answer = generate_answer(query, context)
    return answer, context
