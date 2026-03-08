"""Learning library for the AI Calculation Engine.

Provides structured concepts, quizzes, and glossary for AI/ML topics.
"""

from .concepts import get_concept, search_concepts, list_by_category, all_categories
from .quizzes import get_questions, get_random_quiz, check_answer
from .glossary import lookup, search_glossary, terms_by_letter

__all__ = [
    "get_concept",
    "search_concepts",
    "list_by_category",
    "all_categories",
    "get_questions",
    "get_random_quiz",
    "check_answer",
    "lookup",
    "search_glossary",
    "terms_by_letter",
]
