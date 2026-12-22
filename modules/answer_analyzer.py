import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from modules.semantic_analyzer import SemanticAnalyzer


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# WORD COUNT
# ============================================================

def count_words(text):

    words = text.split()

    return len(words)


# ============================================================
# TF-IDF SIMILARITY
# ============================================================

def calculate_similarity(
    question,
    answer
):

    question = clean_text(question)
    answer = clean_text(answer)

    if not question or not answer:
        return 0.0

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform([
        question,
        answer
    ])

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return float(similarity)


# ============================================================
# KEYWORD EXTRACTION
# ============================================================

def extract_keywords(text):

    text = clean_text(text)

    words = text.split()

    stopwords = {
        "the",
        "is",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "what",
        "why",
        "how",
        "are",
        "was",
        "were",
        "it",
        "this",
        "that"
    }

    keywords = [
        word
        for word in words
        if word not in stopwords
        and len(word) > 2
    ]

    return list(
        dict.fromkeys(keywords)
    )


# ============================================================
# KEYWORD COVERAGE
# ============================================================

def calculate_keyword_coverage(
    question,
    answer
):

    question_keywords = extract_keywords(
        question
    )

    answer_words = set(
        extract_keywords(answer)
    )

    if not question_keywords:
        return 0.0

    matched = [
        word
        for word in question_keywords
        if word in answer_words
    ]

    coverage = (
        len(matched)
        /
        len(question_keywords)
    )

    return float(coverage)


# ============================================================
# COMPLETE ANSWER ANALYSIS
# ============================================================

def analyze_answer(
    question,
    answer,
    semantic_analyzer=None
):

    similarity = calculate_similarity(
        question,
        answer
    )

    keyword_coverage = (
        calculate_keyword_coverage(
            question,
            answer
        )
    )

    word_count = count_words(
        answer
    )

    result = {

        "question": question,

        "answer": answer,

        "word_count": word_count,

        "tfidf_similarity": round(
            similarity,
            4
        ),

        "keyword_coverage": round(
            keyword_coverage,
            4
        )
    }

    if semantic_analyzer is not None:

        semantic_result = (
            semantic_analyzer.analyze(
                question,
                answer
            )
        )

        result.update(
            semantic_result
        )

    return result