from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DocumentSearchEngine:
    def __init__(self, chunk_size: int = 120, overlap: int = 25) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: List[Dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._indexed_signature: Tuple[Tuple[str, float, int], ...] = ()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\x00", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _split_into_chunks(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= self.chunk_size:
            return [" ".join(words)]

        chunks: List[str] = []
        step = max(1, self.chunk_size - self.overlap)
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + self.chunk_size]).strip()
            if chunk:
                chunks.append(chunk)
            if start + self.chunk_size >= len(words):
                break
        return chunks

    def index_pdfs(self, pdf_files: Iterable[Path]) -> None:
        paths = sorted(Path(p) for p in pdf_files if Path(p).exists())
        signature = tuple(
            (str(p), p.stat().st_mtime, p.stat().st_size) for p in paths
        )

        # Skip re-indexing if the exact same PDFs are already indexed
        if signature == self._indexed_signature and self.chunks:
            return

        new_chunks: List[Dict] = []
        for pdf_path in paths:
            try:
                reader = PdfReader(str(pdf_path))
                for page_idx, page in enumerate(reader.pages, start=1):
                    raw_text = page.extract_text() or ""
                    cleaned = self._clean_text(raw_text)
                    if not cleaned:
                        continue
                    for chunk in self._split_into_chunks(cleaned):
                        new_chunks.append(
                            {
                                "text": chunk,
                                "filename": pdf_path.name,
                                "page": page_idx,
                                "citation": f"{pdf_path.name} (Page {page_idx})",
                            }
                        )
            except Exception:
                continue

        self.chunks = new_chunks
        self._indexed_signature = signature

        if self.chunks:
            corpus = [c["text"] for c in self.chunks]
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.vectorizer = None
            self.tfidf_matrix = None

    def answer_retrieval(
        self, query: str, top_k: int = 3, mode: str = "tfidf"
    ) -> Dict:
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return {
                "answer_draft": "No readable text found in uploaded PDFs.",
                "matches": [],
                "citations": [],
            }

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        # Slight boost for chunks containing numbers/percentages/marks
        for i, chunk in enumerate(self.chunks):
            if scores[i] > 0 and re.search(
                r"\b\d+\s*(%|percent|marks|credits|cgpa|days|hours)\b",
                chunk["text"],
                flags=re.IGNORECASE,
            ):
                scores[i] *= 1.15

        top_indices = np.argsort(scores)[::-1]
        matches: List[Dict] = []
        citations: List[str] = []
        seen_texts = set()

        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                break
            item = self.chunks[idx]
            norm_text = item["text"].lower()
            if norm_text in seen_texts:
                continue
            seen_texts.add(norm_text)

            matches.append(
                {
                    "text": item["text"],
                    "filename": item["filename"],
                    "page": item["page"],
                    "score": round(score, 4),
                    "citation": item["citation"],
                }
            )
            if item["citation"] not in citations:
                citations.append(item["citation"])

            if len(matches) >= top_k:
                break

        if not matches:
            return {
                "answer_draft": "No relevant policy section found for your question.",
                "matches": [],
                "citations": [],
            }

        answer_draft = "\n\n".join(f"• {m['text']}" for m in matches)
        return {
            "answer_draft": answer_draft,
            "matches": matches,
            "citations": citations,
        }
