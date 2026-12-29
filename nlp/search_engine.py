from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

STOP_TERMS = {
    "what", "is", "are", "the", "a", "an", "for", "of", "in", "to", "and",
    "or", "on", "by", "with", "about", "how", "can", "will", "this", "that",
    "say", "tell", "me", "give", "rule", "rules", "requirement", "requirements",
    "minimum", "maximum",
}


class DocumentSearchEngine:
    def __init__(self, min_score: float = 0.14) -> None:
        self.min_score = min_score
        self.sentences: List[Dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self._indexed_signature: Tuple[Tuple[str, float, int], ...] = ()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\x00", " ")
        text = re.sub(r"Website retrieval note:.*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"Source note:.*", "", text, flags=re.IGNORECASE)
        text = re.sub(
            r"Do not combine this document with other regulations.*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _split_into_sentences(self, text: str) -> List[str]:
        raw_parts = re.split(r"(?:\s*[•●▪]\s+|\.\s+)", text)
        result: List[str] = []
        for part in raw_parts:
            s = part.strip(" .•●▪-:")
            if re.search(
                r"(do not combine|infer rules not stated|website retrieval)",
                s,
                flags=re.IGNORECASE,
            ):
                continue
            if 45 <= len(s) <= 320:
                result.append(s)
        return result

    @staticmethod
    def _format_snippet(text: str) -> str:
        text = re.sub(r"\s+\d{1,2}$", "", text.strip())
        text = re.sub(r"^[—–\-]\s*", "", text)
        text = re.sub(
            r"\s+(Holidays\s*[—–\-]\s*AY\s*\d{4}[-–]\d{2})",
            r"\n  \1",
            text,
        )
        text = re.sub(
            r"\s+(Dussehra Holidays|Pongal Holidays|Summer Holidays)",
            r"\n  - \1",
            text,
        )
        text = re.sub(
            r"\s+(II Year to III Year|III Year to IV Year|I Year to II Year)",
            r"\n  - \1",
            text,
        )
        return text.strip()

    @staticmethod
    def _topic_keywords(query: str) -> List[str]:
        words = re.findall(r"[a-zA-Z]+", query.lower())
        return [w for w in words if len(w) > 2 and w not in STOP_TERMS]

    def index_pdfs(self, pdf_files: Iterable[Path]) -> None:
        paths = sorted(Path(p) for p in pdf_files if Path(p).exists())
        signature = tuple(
            (str(p), p.stat().st_mtime, p.stat().st_size) for p in paths
        )

        if signature == self._indexed_signature and self.sentences:
            return

        new_sentences: List[Dict] = []
        for pdf_path in paths:
            try:
                reader = PdfReader(str(pdf_path))
                for page_idx, page in enumerate(reader.pages, start=1):
                    raw_text = page.extract_text() or ""
                    cleaned = self._clean_text(raw_text)
                    if not cleaned:
                        continue
                    for sent in self._split_into_sentences(cleaned):
                        new_sentences.append(
                            {
                                "text": sent,
                                "filename": pdf_path.name,
                                "page": page_idx,
                                "citation": f"{pdf_path.name} (Page {page_idx})",
                            }
                        )
            except Exception:
                continue

        self.sentences = new_sentences
        self._indexed_signature = signature

        if self.sentences:
            corpus = [s["text"] for s in self.sentences]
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
        self, query: str, top_k: int = 4, mode: str = "tfidf"
    ) -> Dict:
        if not self.sentences or self.vectorizer is None or self.tfidf_matrix is None:
            return {
                "answer_draft": "No readable text found in the uploaded policy PDF(s).",
                "matches": [],
                "citations": [],
            }

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        topic_words = self._topic_keywords(query)

        # Boost ONLY sentences that match the user's main topic word(s)
        for i, item in enumerate(self.sentences):
            if scores[i] <= 0:
                continue
            text_low = item["text"].lower()
            topic_hits = sum(1 for w in topic_words if w in text_low)

            if topic_words and topic_hits == 0:
                scores[i] *= 0.25  # Push unrelated sentences down
                continue

            if topic_hits > 0:
                scores[i] *= 1.0 + (0.4 * topic_hits)

            # Strong boost for exact numeric rules (%, marks, credits, CGPA)
            if re.search(
                r"\b\d+\s*(%|percent|marks|credits|cgpa|days|hours)\b",
                text_low,
            ):
                scores[i] *= 1.8
            elif "as per college norms" in text_low:
                scores[i] *= 0.5

        top_indices = np.argsort(scores)[::-1]
        matches: List[Dict] = []
        citations: List[str] = []
        seen_norms = set()

        for idx in top_indices:
            score = float(scores[idx])
            if score < self.min_score:
                break

            item = self.sentences[idx]
            norm_text = re.sub(r"[^a-z0-9]", "", item["text"].lower())[:60]
            if norm_text in seen_norms:
                continue
            seen_norms.add(norm_text)

            formatted_text = self._format_snippet(item["text"])
            matches.append(
                {
                    "text": formatted_text,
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
                "answer_draft": (
                    "The requested information is not available in the provided policy PDF(s). "
                    "Please check your question or upload the relevant document."
                ),
                "matches": [],
                "citations": [],
            }

        answer_draft = "\n\n".join(f"• {m['text']}" for m in matches)
        return {
            "answer_draft": answer_draft,
            "matches": matches,
            "citations": citations,
        }
