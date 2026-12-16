"""Recursive-descent parser for a small regular-expression dialect.

Grammar (lowest to highest precedence)::

    alt     := inter ('|' inter)*
    inter   := concat ('&' concat)*          # intersection (extended)
    concat  := unary*
    unary   := '~' unary | postfix            # complement (extended)
    postfix := atom ('*' | '+' | '?' | '{m}' | '{m,}' | '{m,n}')*
    atom    := '(' alt ')' | '[' '^'? items ']' | '.' | '\\' escape | literal

Matching is always anchored (whole-string); ``.`` matches any character
except a newline.
"""
from __future__ import annotations

from . import ast
from .charset import CharSet

DIGIT = CharSet.span("0", "9")
WORD = CharSet([(48, 57), (65, 90), (97, 122), (95, 95)])
SPACE = CharSet.of(" \t\n\r\f\v")
DOT = CharSet.of("\n").complement()
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "0": "\0"}
_CLASS_ESC = {"d": DIGIT, "w": WORD, "s": SPACE,
              "D": DIGIT.complement(), "W": WORD.complement(), "S": SPACE.complement()}
_META = set("|&~()[]{}*+?.\\")


class RegexSyntaxError(ValueError):
    """Raised for malformed patterns."""


class _Parser:
    def __init__(self, text: str) -> None:
        self.s = text
        self.i = 0

    def peek(self) -> str | None:
        return self.s[self.i] if self.i < len(self.s) else None

    def eat(self, ch: str) -> bool:
        if self.peek() == ch:
            self.i += 1
            return True
        return False

    def parse(self) -> ast.Node:
        node = self.alt()
        if self.i != len(self.s):
            raise RegexSyntaxError(f"unexpected {self.s[self.i]!r} at {self.i}")
        return node

    def alt(self) -> ast.Node:
        parts = [self.inter()]
        while self.eat("|"):
            parts.append(self.inter())
        return ast.alt(*parts)

    def inter(self) -> ast.Node:
        parts = [self.concat()]
        while self.eat("&"):
            parts.append(self.concat())
        return parts[0] if len(parts) == 1 else ast.inter(*parts)

    def concat(self) -> ast.Node:
        parts: list[ast.Node] = []
        while self.peek() is not None and self.peek() not in "|&)":
            parts.append(self.unary())
        return ast.cat_all(parts)

    def unary(self) -> ast.Node:
        if self.eat("~"):
            return ast.neg(self.unary())
        return self.postfix()

    def postfix(self) -> ast.Node:
        node = self.atom()
        while True:
            c = self.peek()
            if c == "*":
                self.i += 1
                node = ast.star(node)
            elif c == "+":
                self.i += 1
                node = ast.plus(node)
            elif c == "?":
                self.i += 1
                node = ast.optional(node)
            elif c == "{":
                node = self.bounds(node)
            else:
                return node

    def number(self) -> int | None:
        j = self.i
        while self.i < len(self.s) and self.s[self.i].isdigit():
            self.i += 1
        return int(self.s[j:self.i]) if j != self.i else None

    def bounds(self, node: ast.Node) -> ast.Node:
        self.i += 1
        lo = self.number()
        if lo is None:
            raise RegexSyntaxError("repetition needs a lower bound")
        hi: int | None = lo
        if self.eat(","):
            hi = self.number()
        if not self.eat("}"):
            raise RegexSyntaxError("unterminated repetition")
        try:
            return ast.repeat(node, lo, hi)
        except ValueError as exc:
            raise RegexSyntaxError(str(exc)) from None

    def escape(self) -> CharSet:
        c = self.peek()
        if c is None:
            raise RegexSyntaxError("dangling backslash")
        self.i += 1
        if c in _CLASS_ESC:
            return _CLASS_ESC[c]
        return CharSet.single(_ESCAPES.get(c, c))

    def atom(self) -> ast.Node:
        c = self.peek()
        if c is None:
            raise RegexSyntaxError("unexpected end of pattern")
        self.i += 1
        if c == "(":
            node = self.alt()
            if not self.eat(")"):
                raise RegexSyntaxError("missing ')'")
            return node
        if c == "[":
            return ast.chars(self.char_class())
        if c == ".":
            return ast.chars(DOT)
        if c == "\\":
            return ast.chars(self.escape())
        if c in "*+?{})]":
            raise RegexSyntaxError(f"nothing to repeat / unbalanced {c!r} at {self.i - 1}")
        return ast.literal(c)

    def char_class(self) -> CharSet:
        negate = self.eat("^")
        out = CharSet()
        first = True
        while True:
            c = self.peek()
            if c is None:
                raise RegexSyntaxError("unterminated character class")
            if c == "]" and not first:
                self.i += 1
                break
            first = False
            self.i += 1
            if c == "\\":
                item = self.escape()
                if len(item.ranges) == 1 and item.ranges[0][0] == item.ranges[0][1]:
                    lo_ch = chr(item.ranges[0][0])
                else:
                    out = out.union(item)
                    continue
            else:
                lo_ch = c
            if self.peek() == "-" and self.i + 1 < len(self.s) and self.s[self.i + 1] != "]":
                self.i += 1
                hi_ch = self.s[self.i]
                self.i += 1
                if hi_ch == "\\":
                    esc = self.escape()
                    hi_ch = chr(esc.min_code())
                if ord(hi_ch) < ord(lo_ch):
                    raise RegexSyntaxError("reversed range in class")
                out = out.union(CharSet.span(lo_ch, hi_ch))
            else:
                out = out.union(CharSet.single(lo_ch))
        return out.complement() if negate else out


def parse(pattern: str) -> ast.Node:
    """Parse ``pattern`` into a normalised syntax tree."""
    return _Parser(pattern).parse()
