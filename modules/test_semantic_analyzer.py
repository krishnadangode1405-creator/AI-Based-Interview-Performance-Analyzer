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
    "each record in a database table."
)


# ============================================================
# LOAD MODEL
# ============================================================

analyzer = SemanticAnalyzer()


# ============================================================
# ANALYZE
# ============================================================

result = analyzer.analyze(
    question,
    answer
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("SEMANTIC ANALYSIS")
print("=" * 60)

for key, value in result.items():

    print(
        f"{key}: {value}"
    )