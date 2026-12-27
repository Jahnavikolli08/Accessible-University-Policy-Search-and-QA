from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer # type: ignore
except ImportError:  # Optional semantic upgrade
    SentenceTransformer = None


@dataclass
class Chunk:
    doc_name: str
    page: int
    chunk_id: int
    text: str


def extract_pdf_pages(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract (page_number, cleaned_text) preserving line breaks for bullets & headings."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        # Keep line breaks for clean sentence splitting, collapse only extra spaces/tabs
        cleaned = re.sub(r"[ \t]+", " ", raw)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 0) -> List[str]:
    """Split text into chunks at word boundaries without duplicate overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            split_at = text.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


class DocumentSearchEngine:
    def __init__(self, semantic_model: Optional[str] = None) -> None:
        self.chunks: List[Chunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = None

        self.embedder: Optional[object] = None
        self.embeddings: Optional[np.ndarray] = None
        if semantic_model:
            if SentenceTransformer is None:
                raise RuntimeError(
                    "Install 'sentence-transformers' to enable semantic search."
                )
            self.embedder = SentenceTransformer(semantic_model)

    def index_pdfs(self, pdf_paths: Iterable[Path]) -> None:
        new_chunks: List[Chunk] = []
        for path in pdf_paths:
            pdf_path = Path(path)
            for page_num, text in extract_pdf_pages(pdf_path):
                for i, piece in enumerate(chunk_text(text)):
                    new_chunks.append(
                        Chunk(
                            doc_name=pdf_path.name,
                            page=page_num,
                            chunk_id=i,
                            text=piece,
                        )
                    )

        if not new_chunks:
            raise ValueError("No extractable text found in the provided PDFs.")

        self.chunks = new_chunks
        corpus = [c.text for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

        if self.embedder is not None:
            self.embeddings = self.embedder.encode(
                corpus, normalize_embeddings=True, show_progress_bar=False
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.5,
    ) -> List[dict]:
        """
        mode: 'tfidf' | 'semantic' | 'hybrid'
        alpha: weight for semantic similarity in hybrid mode (0 = pure TF-IDF, 1 = pure semantic)
        """
        if not self.chunks or self.tfidf_matrix is None:
            raise RuntimeError("Index documents first using index_pdfs().")
        if mode not in {"tfidf", "semantic", "hybrid"}:
            raise ValueError(f"Unsupported search mode: {mode}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0.0 and 1.0.")

        tfidf_scores = cosine_similarity(
            self.vectorizer.transform([query]), self.tfidf_matrix
        ).ravel()

        if mode == "tfidf":
            scores = tfidf_scores
        else:
            if self.embedder is None or self.embeddings is None:
                raise RuntimeError(
                    f"Mode '{mode}' requires a semantic_model passed to DocumentSearchEngine."
                )
            q_emb = self.embedder.encode(
                [query], normalize_embeddings=True, show_progress_bar=False
            )
            sem_scores = (q_emb @ self.embeddings.T).ravel()
            if mode == "semantic":
                scores = sem_scores
            else:
                scores = (1.0 - alpha) * tfidf_scores + alpha * sem_scores

        k = min(max(1, top_k), len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
        results: List[dict] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "score": round(float(scores[int(idx)]), 4),
                    "doc_name": chunk.doc_name,
                    "page": chunk.page,
                    "excerpt": chunk.text,
                }
            )
        return results

    def answer_retrieval(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        alpha: float = 0.5,
    ) -> dict:
        """Return top passages plus a clean, accurate, deduplicated answer."""
        hits = self.search(query=query, top_k=top_k, mode=mode, alpha=alpha)
        if not hits:
            return {
                "query": query,
                "answer_draft": "No relevant passage found.",
                "citations": [],
                "matches": [],
            }

        # Ignore common question words so TF-IDF focuses on real keywords
        stop = {
            "what", "whats", "when", "where", "which", "who", "how",
            "the", "is", "are", "for", "and", "with", "from"
        }
        query_terms = {
            t for t in re.findall(r"\w+", query.lower())
            if len(t) > 2 and t not in stop
        }

        scored_sentences: List[Tuple[int, float, str, str, int]] = []
        seen_normalized = set()

        for hit in hits:
            base_score = float(hit["score"])
            text = hit["excerpt"]
            text = re.sub(r"Website retrieval note:.*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"Source note:.*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"Avanthi Institute\s*\|\s*.*?Page\s*\d+", "", text, flags=re.IGNORECASE)

            # Split on new lines, bullets, or sentence endings
            parts = re.split(r"\n+|•\s*|(?<=[.!?])\s+", text)
            for sentence in parts:
                clean_sentence = re.sub(r"\s+", " ", sentence).strip(" -•|")
                if len(clean_sentence) < 20:
                    continue

                norm = re.sub(r"\W+", "", clean_sentence.lower())
                if norm in seen_normalized or any(norm in s or s in norm for s in seen_normalized):
                    continue

                s_terms = set(re.findall(r"\w+", clean_sentence.lower()))
                overlap = len(query_terms & s_terms)
                # Boost sentences containing numbers/percentages (e.g., 75%, 40%, 65%)
                has_numbers = 1 if re.search(
                    r"\d+%|\d+\s*(marks|credits|weeks|cgpa)", clean_sentence.lower()
                ) else 0

                if overlap:
                    seen_normalized.add(norm)
                    scored_sentences.append(
                        (
                            overlap * 2 + has_numbers,
                            base_score,
                            clean_sentence,
                            hit["doc_name"],
                            hit["page"],
                        )
                    )

        scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_sentences = scored_sentences[:3]

        if top_sentences:
            summary = "\n".join(f"• {item[2]}" for item in top_sentences)
            citations = sorted({f"{item[3]} p.{item[4]}" for item in top_sentences})
        else:
            fallback = re.sub(r"\s+", " ", hits[0]["excerpt"]).strip()
            summary = f"• {fallback}"
            citations = [f"{hits[0]['doc_name']} p.{hits[0]['page']}"]

        return {
            "query": query,
            "answer_draft": summary,
            "citations": citations,
            "matches": hits,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Search and retrieve answers from PDFs.")
    parser.add_argument("pdfs", nargs="+", type=Path, help="Paths to PDF files")
    parser.add_argument("--query", required=True, help="Search question or keywords")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--mode",
        choices=["tfidf", "semantic", "hybrid"],
        default="tfidf",
        help="Use 'tfidf' for offline search or 'semantic'/'hybrid' with --model",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Semantic weight in hybrid mode (0.0 to 1.0)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional sentence-transformers model (e.g. all-MiniLM-L6-v2)",
    )
    args = parser.parse_args()

    if args.mode in {"semantic", "hybrid"} and not args.model:
        parser.error(f"--mode {args.mode} requires --model (or use --mode tfidf).")

    engine = DocumentSearchEngine(semantic_model=args.model)
    engine.index_pdfs(args.pdfs)
    payload = engine.answer_retrieval(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        alpha=args.alpha,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
