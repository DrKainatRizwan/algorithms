"""Regular-expression engines built from scratch.

Thompson NFAs, subset construction, Hopcroft/Moore DFA minimisation, Brzozowski
derivatives (with intersection and complement) and a backtracking baseline.
"""
from .backtrack import Backtracker, StepLimitExceeded
from .charset import Alphabet, CharSet
from .derivatives import derive, matches as derivative_matches, to_dfa as derivative_dfa
from .dfa import DFA
from .engine import Regex, compile, language_size
from .nfa import NFA, UnsupportedOperator, thompson
from .parser import RegexSyntaxError, parse

__all__ = [
    "Alphabet", "Backtracker", "CharSet", "DFA", "NFA", "Regex", "RegexSyntaxError",
    "StepLimitExceeded", "UnsupportedOperator", "compile", "derivative_dfa",
    "derivative_matches", "derive", "language_size", "parse", "thompson",
]
