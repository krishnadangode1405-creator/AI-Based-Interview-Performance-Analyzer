from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# SEMANTIC ANALYZER
# ============================================================

class SemanticAnalyzer:

    def __init__(
        self,
        model_name="all-MiniLM-L6-v2"
    ):

        print("=" * 60)
        print("Loading Semantic Model...")
        print("=" * 60)

        self.model = SentenceTransformer(
            model_name
        )

        print(
            "Semantic model loaded successfully."
        )


    # ========================================================
    # CALCULATE SEMANTIC SIMILARITY
    # ========================================================

    def calculate_similarity(
        self,
        question,
        answer
    ):

        question_embedding = (
            self.model.encode(
                [question]
            )
        )

        answer_embedding = (
            self.model.encode(
                [answer]
            )
        )

        similarity = cosine_similarity(
            question_embedding,
            answer_embedding
        )[0][0]

        return float(similarity)


    # ========================================================
    # COMPLETE ANALYSIS
    # ========================================================

    def analyze(
        self,
        question,
        answer
    ):

        similarity = (
            self.calculate_similarity(
                question,
                answer
            )
        )

        return {
            "semantic_similarity": round(
                similarity,
                4
            )
        }