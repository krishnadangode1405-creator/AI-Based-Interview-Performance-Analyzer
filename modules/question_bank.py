"""
Curated Question Bank for the AI Multimodal Interview Evaluator.
Ultra-simple, conversational questions any candidate can answer comfortably.
"""

# ============================================================
# ROLE-SPECIFIC QUESTION SETS
# 5 very simple questions per role:
#   Q1 - Introduce yourself
#   Q2 - Why this role / what do you like about it
#   Q3 - One thing you have done or made
#   Q4 - How you work with others
#   Q5 - What you want to do next / your goal
# ============================================================

_ROLE_QUESTIONS = {

    # ─────────────────────────────────────────────────────────
    "Software Engineer": [
        {
            "id": "se_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "study", "work", "interest", "hobby", "like"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "se_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "Why do you want to work as a software engineer?",
            "expected_keywords": ["enjoy", "like", "love", "coding", "build", "create", "solve", "problem", "passion"],
            "ideal_summary": "Candidate explains simply why they enjoy software engineering."
        },
        {
            "id": "se_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Tell me about one project or program you have built.",
            "expected_keywords": ["project", "built", "made", "created", "app", "program", "website", "tool"],
            "ideal_summary": "Candidate describes any project they have worked on."
        },
        {
            "id": "se_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Teamwork", "difficulty": "Easy",
            "question": "Have you ever worked on something with a team? How did it go?",
            "expected_keywords": ["team", "work", "together", "helped", "communicate", "group", "collaborate"],
            "ideal_summary": "Candidate shares a simple teamwork experience."
        },
        {
            "id": "se_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What would you like to learn or improve in the next year?",
            "expected_keywords": ["learn", "improve", "skill", "goal", "grow", "study", "practice", "better"],
            "ideal_summary": "Candidate shares a simple, genuine goal."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "Data Scientist / ML Engineer": [
        {
            "id": "ds_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "study", "work", "interest", "data", "like"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "ds_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "Why are you interested in data science or machine learning?",
            "expected_keywords": ["data", "interested", "patterns", "insights", "predict", "curious", "love", "enjoy"],
            "ideal_summary": "Candidate explains simply what draws them to data/ML."
        },
        {
            "id": "ds_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Have you worked with any data before? Tell me about it.",
            "expected_keywords": ["data", "analysis", "spreadsheet", "project", "numbers", "charts", "Python", "Excel"],
            "ideal_summary": "Candidate describes any data work they have done."
        },
        {
            "id": "ds_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Challenge", "difficulty": "Easy",
            "question": "What is the most difficult thing about working with data, in your view?",
            "expected_keywords": ["messy", "missing", "cleaning", "difficult", "understand", "organize", "handle"],
            "ideal_summary": "Candidate shares a genuine challenge they see in data work."
        },
        {
            "id": "ds_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What topic in data or AI excites you the most right now?",
            "expected_keywords": ["excited", "interested", "AI", "machine learning", "NLP", "vision", "explore", "topic"],
            "ideal_summary": "Candidate shares a genuine area of interest."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "Backend Developer": [
        {
            "id": "be_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "study", "work", "interest", "coding", "server"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "be_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "What do you enjoy most about backend development?",
            "expected_keywords": ["enjoy", "like", "logic", "server", "API", "database", "systems", "problem"],
            "ideal_summary": "Candidate explains simply what they enjoy about backend work."
        },
        {
            "id": "be_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Tell me about something you have built on the backend side.",
            "expected_keywords": ["built", "API", "server", "database", "service", "endpoint", "application"],
            "ideal_summary": "Candidate describes any backend work or project."
        },
        {
            "id": "be_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Challenge", "difficulty": "Easy",
            "question": "Tell me about a problem you ran into while coding and how you solved it.",
            "expected_keywords": ["problem", "bug", "error", "fix", "solved", "figured out", "issue", "worked"],
            "ideal_summary": "Candidate shares a simple coding problem they solved."
        },
        {
            "id": "be_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What backend technology or skill do you want to get better at?",
            "expected_keywords": ["learn", "improve", "skill", "cloud", "Docker", "database", "scale", "goal"],
            "ideal_summary": "Candidate shares a simple backend learning goal."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "Frontend Developer": [
        {
            "id": "fe_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "study", "design", "web", "CSS", "JavaScript", "creative"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "fe_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "What made you interested in building websites or user interfaces?",
            "expected_keywords": ["visual", "design", "user", "interface", "HTML", "CSS", "creative", "look"],
            "ideal_summary": "Candidate explains what drew them to frontend/UI work."
        },
        {
            "id": "fe_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Tell me about a website or app screen you built or designed.",
            "expected_keywords": ["website", "page", "app", "built", "designed", "layout", "component", "screen"],
            "ideal_summary": "Candidate describes a real frontend project or screen they made."
        },
        {
            "id": "fe_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Challenge", "difficulty": "Easy",
            "question": "Have you ever had trouble getting something to look right on screen? How did you fix it?",
            "expected_keywords": ["CSS", "layout", "fix", "responsive", "browser", "styling", "adjust", "solved"],
            "ideal_summary": "Candidate shares a real frontend styling or layout challenge."
        },
        {
            "id": "fe_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What frontend skill or tool do you most want to learn next?",
            "expected_keywords": ["learn", "TypeScript", "animation", "React", "performance", "goal", "improve", "next"],
            "ideal_summary": "Candidate shares a genuine frontend learning goal."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "Product Manager": [
        {
            "id": "pm_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "study", "work", "interest", "product", "team"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "pm_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "Why do you want to work in product management?",
            "expected_keywords": ["users", "product", "build", "team", "strategy", "impact", "problem", "enjoy"],
            "ideal_summary": "Candidate explains why they are drawn to product management."
        },
        {
            "id": "pm_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Tell me about a product or project you helped organize or plan.",
            "expected_keywords": ["plan", "organize", "team", "launch", "feature", "manage", "product", "outcome"],
            "ideal_summary": "Candidate describes any planning or product-related experience."
        },
        {
            "id": "pm_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Teamwork", "difficulty": "Easy",
            "question": "How do you usually handle disagreements in a team?",
            "expected_keywords": ["listen", "discuss", "communicate", "agree", "resolve", "respect", "team", "feedback"],
            "ideal_summary": "Candidate shares a simple approach to handling team disagreements."
        },
        {
            "id": "pm_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What kind of product or industry would you love to work on?",
            "expected_keywords": ["product", "industry", "love", "excited", "impact", "users", "build", "interested"],
            "ideal_summary": "Candidate shares genuine product interests."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "UI/UX Designer": [
        {
            "id": "ux_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "design", "creative", "visual", "art", "interested", "like"],
            "ideal_summary": "Candidate gives a brief, friendly self-introduction."
        },
        {
            "id": "ux_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Motivation", "difficulty": "Easy",
            "question": "What got you into design? What do you enjoy about it?",
            "expected_keywords": ["creative", "visual", "user", "enjoy", "design", "beautiful", "problem", "helpful"],
            "ideal_summary": "Candidate explains simply what drew them to design."
        },
        {
            "id": "ux_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Experience", "difficulty": "Easy",
            "question": "Tell me about a design you made that you are proud of.",
            "expected_keywords": ["design", "proud", "made", "created", "project", "app", "screen", "interface"],
            "ideal_summary": "Candidate describes a design they are happy with."
        },
        {
            "id": "ux_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Process", "difficulty": "Easy",
            "question": "How do you make sure your design is easy for people to use?",
            "expected_keywords": ["test", "feedback", "user", "simple", "clear", "intuitive", "iterate", "check"],
            "ideal_summary": "Candidate describes how they think about usability."
        },
        {
            "id": "ux_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What design skill or tool do you want to get better at?",
            "expected_keywords": ["Figma", "learn", "improve", "motion", "prototype", "skill", "goal", "explore"],
            "ideal_summary": "Candidate shares a genuine design learning goal."
        },
    ],

    # ─────────────────────────────────────────────────────────
    "General / Other": [
        {
            "id": "gen_q1", "order": 1,
            "step_name": "Question 1 of 5",
            "category": "Introduction", "difficulty": "Easy",
            "question": "Tell me a little about yourself.",
            "expected_keywords": ["name", "background", "interest", "study", "work", "hobby", "passion"],
            "ideal_summary": "A clear, confident self-introduction."
        },
        {
            "id": "gen_q2", "order": 2,
            "step_name": "Question 2 of 5",
            "category": "Strengths", "difficulty": "Easy",
            "question": "What is one thing you are really good at?",
            "expected_keywords": ["good at", "strength", "skill", "communication", "organize", "creative", "quick learner"],
            "ideal_summary": "Candidate names one genuine strength simply."
        },
        {
            "id": "gen_q3", "order": 3,
            "step_name": "Question 3 of 5",
            "category": "Teamwork", "difficulty": "Easy",
            "question": "Tell me about a time you worked with others to get something done.",
            "expected_keywords": ["team", "together", "helped", "communicate", "group", "worked", "result", "goal"],
            "ideal_summary": "Candidate shares a simple teamwork story."
        },
        {
            "id": "gen_q4", "order": 4,
            "step_name": "Question 4 of 5",
            "category": "Challenge", "difficulty": "Easy",
            "question": "Tell me about a time something did not go as planned. How did you handle it?",
            "expected_keywords": ["difficult", "challenge", "problem", "handled", "solution", "learned", "overcame", "tried"],
            "ideal_summary": "Candidate shares a simple challenge and how they responded."
        },
        {
            "id": "gen_q5", "order": 5,
            "step_name": "Question 5 of 5",
            "category": "Goals", "difficulty": "Easy",
            "question": "What is one goal you have for yourself in the next year?",
            "expected_keywords": ["goal", "learn", "improve", "achieve", "grow", "year", "plan", "better"],
            "ideal_summary": "Candidate shares one simple, genuine goal."
        },
    ],
}

# ============================================================
# FLAT QUESTION BANK (for category browsing)
# ============================================================
QUESTION_BANK = []
for _role_qs in _ROLE_QUESTIONS.values():
    for _q in _role_qs:
        QUESTION_BANK.append(_q)


# ============================================================
# HELPERS
# ============================================================

def get_all_roles():
    """Returns the list of all supported roles."""
    return list(_ROLE_QUESTIONS.keys())


def get_all_categories():
    categories = sorted(list(set(q["category"] for q in QUESTION_BANK)))
    return categories


def get_questions_by_category(category):
    if not category or category == "All":
        return QUESTION_BANK
    return [q for q in QUESTION_BANK if q["category"] == category]


def get_question_by_id(question_id):
    for q in QUESTION_BANK:
        if q["id"] == question_id:
            return q
    return None


def get_5_question_interview_set(role="General / Other"):
    """
    Returns 5 simple, role-specific interview questions.
    Falls back to General questions if the role is not recognised.
    """
    # Exact match (case-insensitive)
    for key in _ROLE_QUESTIONS:
        if role.strip().lower() == key.lower():
            return _ROLE_QUESTIONS[key]

    # Partial match — e.g. "Data Scientist" matches "Data Scientist / ML Engineer"
    role_lower = role.strip().lower()
    for key in _ROLE_QUESTIONS:
        if role_lower in key.lower() or key.lower().split("/")[0].strip() in role_lower:
            return _ROLE_QUESTIONS[key]

    # Fallback
    return _ROLE_QUESTIONS["General / Other"]
