from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    language: str = "en"


@dataclass
class SearchResult:
    doc_id: str
    title: str
    score: float
    snippet: str
    answer_language: str
    use_romanized: bool


# Common Romanized (English-letters) indicators for Indic languages
ROMAN_TELUGU_MARKERS = {
    "naku", "meeru", "emiti", "ela", "ekkada", "enduku", "cheppandi",
    "ivvali", "undhi", "undi", "kaavali", "kavali", "manam", "naa", "mee",
    "chala", "pani", "bhasha", "prashna", "javabu", "enti", "chesi",
}

ROMAN_HINDI_MARKERS = {
    "kya", "kaise", "kyun", "kahan", "mujhe", "aap", "hai", "hain",
    "nahi", "karna", "batao", "bataiye", "chahiye", "mera", "tumhara",
    "kuch", "bahut", "samajh", "jankari",
}

# Basic Telugu -> Romanized (English letters) mapping for fallback transliteration
TELUGU_TO_ROMAN = {
    "అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "oo",
    "ఋ": "ru", "ఎ": "e", "ఏ": "ae", "ఐ": "ai", "ఒ": "o", "ఓ": "oa", "ఔ": "au",
    "క": "ka", "ఖ": "kha", "గ": "ga", "ఘ": "gha", "ఙ": "nga",
    "చ": "cha", "ఛ": "chha", "జ": "ja", "ఝ": "jha", "ఞ": "nya",
    "ట": "ta", "ఠ": "tha", "డ": "da", "ఢ": "dha", "ణ": "na",
    "త": "tha", "థ": "thha", "ద": "da", "ధ": "dha", "న": "na",
    "ప": "pa", "ఫ": "pha", "బ": "ba", "భ": "bha", "మ": "ma",
    "య": "ya", "ర": "ra", "ల": "la", "వ": "va", "శ": "sha", "ష": "shha",
    "స": "sa", "హ": "ha", "ళ": "la", "క్ష": "ksha", "ఱ": "rra",
    "ా": "aa", "ి": "i", "ী": "ee", "ు": "u", "ూ": "oo", "ృ": "ru",
    "ె": "e", "ే": "ae", "ై": "ai", "ొ": "o", "ో": "oa", "ౌ": "au",
    "ం": "m", "ః": "h", "్": "",
}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\u0c00-\u0c7f\u0900-\u097f]+", text.lower())


def detect_language_and_script(query: str) -> Tuple[str, bool]:
    """
    Returns (language_code, use_romanized).
    - language_code: 'te', 'hi', 'en'
    - use_romanized: True if answer should be in English letters (Latin script)
    """
    if re.search(r"[\u0c00-\u0c7f]", query):
        return "te", True  # Native Telugu input -> answer in Romanized Telugu
    if re.search(r"[\u0900-\u097f]", query):
        return "hi", True  # Native Hindi input -> answer in Romanized Hindi

    tokens = set(_tokenize(query))
    te_hits = len(tokens & ROMAN_TELUGU_MARKERS)
    hi_hits = len(tokens & ROMAN_HINDI_MARKERS)

    if te_hits > hi_hits and te_hits >= 1:
        return "te", True
    if hi_hits > te_hits and hi_hits >= 1:
        return "hi", True

    return "en", False


def transliterate_telugu_to_latin(text: str) -> str:
    """Lightweight fallback transliterator for Telugu script to English letters."""
    return "".join(TELUGU_TO_ROMAN.get(ch, ch) for ch in text)


class MultilingualSearchEngine:
    def __init__(self, documents: Optional[Iterable[Document]] = None) -> None:
        self.documents: List[Document] = list(documents) if documents else []

    def add_documents(self, documents: Iterable[Document]) -> None:
        self.documents.extend(documents)

    def _score_document(self, query_tokens: List[str], doc: Document) -> float:
        if not query_tokens:
            return 0.0
        doc_tokens = _tokenize(f"{doc.title} {doc.text}")
        if not doc_tokens:
            return 0.0
        doc_set = set(doc_tokens)
        overlap = sum(1 for tok in query_tokens if tok in doc_set)
        return overlap / len(set(query_tokens))

    def search(self, query: str, top_k: int = 3) -> List[SearchResult]:
        lang, use_romanized = detect_language_and_script(query)
        q_tokens = _tokenize(query)

        ranked: List[Tuple[float, Document]] = []
        for doc in self.documents:
            score = self._score_document(q_tokens, doc)
            if score > 0:
                ranked.append((score, doc))

        ranked.sort(key=lambda item: item[0], reverse=True)
        results: List[SearchResult] = []

        for score, doc in ranked[:top_k]:
            snippet = doc.text[:220].strip()
            if lang == "te" and use_romanized and re.search(r"[\u0c00-\u0c7f]", snippet):
                snippet = transliterate_telugu_to_latin(snippet)

            results.append(
                SearchResult(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    score=round(score, 3),
                    snippet=snippet,
                    answer_language=lang,
                    use_romanized=use_romanized,
                )
            )
        return results

    def build_answer_prompt(self, query: str, results: List[SearchResult]) -> str:
        """Prompt you can pass to your LLM so the final answer obeys language + script rules."""
        lang, use_romanized = detect_language_and_script(query)
        context_block = "\n".join(
            f"- [{r.title}] {r.snippet}" for r in results
        ) or "No matching documents found."

        if lang == "te" and use_romanized:
            script_rule = (
                "Respond strictly in Telugu language, written ONLY in English letters "
                "(Romanized/Tanglish, NO Telugu script)."
            )
        elif lang == "hi" and use_romanized:
            script_rule = (
                "Respond strictly in Hindi language, written ONLY in English letters "
                "(Hinglish, NO Devanagari script)."
            )
        else:
            script_rule = "Respond in clear English."

        return (
            f"User query: {query}\n"
            f"Language rule: {script_rule}\n"
            f"Context:\n{context_block}\n"
            "Give a concise, accurate answer based on the context."
        )


if __name__ == "__main__":
    engine = MultilingualSearchEngine(
        [
            Document(
                doc_id="1",
                title="Python Search Engine",
                text="TF-IDF, BM25, and embeddings help rank documents accurately.",
            ),
            Document(
                doc_id="2",
                title="Transliteration Guide",
                text="Romanized Telugu uses Latin alphabets to write Telugu words.",
            ),
        ]
    )

    q = "naku search engine ela pani chestundo cheppandi"
    hits = engine.search(q)
    print(engine.build_answer_prompt(q, hits))