from answer_analyzer import analyze_answer
from semantic_analyzer import SemanticAnalyzer


# ============================================================
# QUESTION
# ============================================================

question = (
    "What is a primary key in SQL?"
)


# ============================================================
# ANSWER
# ============================================================

answer = (
    "A primary key uniquely identifies "
    "each record in a database table. "
    "It does not allow duplicate values."
)


# ============================================================
# LOAD SEMANTIC MODEL
# ============================================================

semantic_analyzer = SemanticAnalyzer()


# ============================================================
# COMPLETE ANALYSIS
# ============================================================

result = analyze_answer(
    question,
    answer,
    semantic_analyzer
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 60)
print("COMPLETE ANSWER ANALYSIS")
print("=" * 60)

for key, value in result.items():

    print(
        f"{key}: {value}"
    )