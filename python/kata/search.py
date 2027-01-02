"""Find entries of a catalog by what one wants to do with them."""

import difflib
import functools
import itertools
import json
import math
import re
import textwrap
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

# What a word is worth in the name of an entry and in its summary, and, where neither has it, in a passage of its text.
_HEAD, _PASSAGE = 2.0, 0.5
# What another word for the same thing is worth, and a match of parts of words, as lash in eyelash, with the least
# length of a part at the start and the end.
_OTHER_WORD = 0.7
_PART_WORD = 0.4
_START_LETTERS = 3
_END_LETTERS = 4
# The share of a question that the best entry has to answer, or none clearly does. When some words are unknown, the
# best entry must either strongly match in its name/summary (> _KNOWN_HEAD) or match there while at least _KNOWN_WORDS
# of the question is known.
_ANSWERED = 0.3
_KNOWN_HEAD = 0.4
_KNOWN_WORDS = 0.75
# The share of the best score that more than a few others need.
_KEPT_SHARE = 0.5
_LEAST_FOUND = 3
_MOST_FOUND = 6
_NEAR_WORDS = 3
_PASSAGE_LETTERS = 200
_ENDINGS = (
    ("ions", "", False),
    ("ion", "", False),
    ("ies", "", False),
    ("ied", "", False),
    ("ing", "", True),
    ("ed", "", True),
    ("es", "", False),
    ("s", "", False),
    ("y", "", False),
    ("e", "", False),
)
_STEM_LETTERS = 3
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")

_ROOT = Path(__file__).resolve().parents[1]
_ASSET = Path("assets/search_words.json")
# `common` words say nothing about what is wanted, the words of each group under `alike` say the same thing, and each
# line of `absent` says what Kata does not do.
_WORDS = json.loads(((_ROOT if (_ROOT / _ASSET).is_file() else _ROOT.parent) / _ASSET).read_text(encoding="utf-8"))
_COMMON = frozenset(_WORDS["common"])


def suggestions(name: str, ids: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, ids)
    return f" Did you mean {', '.join(map(repr, close))}?" if close else ""


@functools.cache
def words(text: str) -> tuple[str, ...]:
    """The lower-case words of a text; camelCase names such as OpenUSD or MaterialX give both the whole and parts."""
    found: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9]+", text):
        parts = _CAMEL.split(raw)
        if len(parts) > 1:
            found.append(raw.lower())
            found.extend(part.lower() for part in parts)
        else:
            found.append(raw.lower())
    return tuple(found)


@functools.cache
def stem(word: str) -> str:
    """A word without its ending, alike for lash, lashes and for clip, clipping."""
    for ending, instead, dedup in _ENDINGS:
        if ending == "s" and word.endswith(("ss", "is", "us")):
            continue
        if word.endswith(ending) and len(word) - len(ending) >= _STEM_LETTERS:
            word = word.removesuffix(ending) + instead
            if dedup and len(word) > _STEM_LETTERS and word[-1] == word[-2]:
                word = word[:-1]
            break
    return word.removesuffix("e") if len(word) > _STEM_LETTERS else word


@functools.cache
def _stems(text: str) -> frozenset[str]:
    return frozenset(map(stem, words(text)))


def _others(groups: Iterable[Iterable[str]]) -> dict[str, frozenset[str]]:
    others: dict[str, frozenset[str]] = {}
    for group in groups:
        alike = frozenset(map(stem, group))
        others |= {word: others.get(word, frozenset()) | (alike - {word}) for word in alike}
    return others


_OTHER_WORDS = _others(_WORDS["alike"])


@functools.cache
def passages(doc: str) -> tuple[str, ...]:
    """The paragraphs, list items and table rows below the summary of a docstring, without its examples."""
    blocks = re.split(r"\n\s*\n", doc.partition("\n")[2].strip("\n"))
    prose = [block for block in blocks if not block.startswith((">>>", "    "))]
    parts = [part for block in prose for part in re.split(r"\n(?=\s*- |\|)", block)]
    return tuple(text for part in parts if len(words(text := " ".join(part.split()))) > 1)


@dataclass(frozen=True)
class Entry:
    """What is known of one tool: its name, the line that says what it is for, and its docstring."""

    name: str
    summary: str
    doc: str


@dataclass(frozen=True)
class Found:
    """The keys of entries, best first, each with the passage that answers a question where one is needed.

    `answered` is false if they only share some words with it. `absent` says what Kata does not do, if that answers
    better than any entry. `unknown` maps the words that nothing has to the nearest known.
    """

    best: dict[str, str | None]
    answered: bool
    absent: str | None
    unknown: dict[str, list[str]]


@dataclass(frozen=True)
class _Word:
    # The stems that answer the word, with what each is worth.
    meaning: Mapping[str, float]
    rarity: float

    def met(self, found: frozenset[str]) -> float:
        return max((worth for stem, worth in self.meaning.items() if stem in found), default=0.0)


@dataclass(frozen=True)
class _Answer:
    score: float
    head: float
    share: float
    passage: str | None


def _query_words(question: str, known: frozenset[str]) -> list[str]:
    """Query terms without inventing unknown joined tokens for camelCase words whose parts are separate."""
    found: list[str] = []
    for raw in re.findall(r"[A-Za-z0-9]+", question):
        parts = _CAMEL.split(raw)
        if len(parts) > 1:
            joined = raw.lower()
            if stem(joined) in known or not known.isdisjoint(_OTHER_WORDS.get(stem(joined), ())):
                found.append(joined)
            else:
                found.extend(part.lower() for part in parts)
        else:
            found.append(raw.lower())
    return list(dict.fromkeys(word for word in found if word not in _COMMON and not word.isdigit()))


def wanted(question: str) -> list[str]:
    """The words of a question that say what is wanted."""
    return list(dict.fromkeys(word for word in words(question) if word not in _COMMON and not word.isdigit()))


def rank(question: str, entries: Mapping[str, Entry]) -> Found:
    """Order entries by how well each answers the question as a whole.

    A rare word counts more than a common one, and one in a name or summary more than one in a text. Of the text only
    the best passage counts, so that a long one has no advantage.
    """
    absent = [Entry("", line, line) for line in _WORDS["absent"]]
    asked = _asked(question, [_stems(f"{entry.name} {entry.doc}") for entry in (*entries.values(), *absent)])
    answers = {key: _answer(entry, asked) for key, entry in entries.items()}
    order = sorted((key for key in answers if answers[key].score), key=lambda key: (-round(answers[key].score, 9), key))
    count = sum(answers[key].score >= _KEPT_SHARE * answers[order[0]].score for key in order)
    best = order[: min(max(count, _LEAST_FOUND), _MOST_FOUND)]
    entry_texts = [f"{entry.name} {entry.doc}" for entry in entries.values()]
    unknown = _unknown(question, entry_texts)
    first = answers[order[0]] if order else _Answer(0.0, 0.0, 0.0, None)
    missing = max(absent, key=lambda entry: _answer(entry, asked).score)
    absent_msg = missing.summary if _is_about(missing, asked) and _answer(missing, asked).score > first.score else None
    entry_stems = frozenset(itertools.chain.from_iterable(map(_stems, entry_texts)))
    total_words = len(_query_words(question, entry_stems)) + sum(not word.isascii() for word in unknown)
    known_ratio = (total_words - len(unknown)) / max(1, total_words)
    answered = first.share >= _ANSWERED and (
        not unknown or first.head > _KNOWN_HEAD or (first.head > 0 and known_ratio >= _KNOWN_WORDS)
    )
    reported_unknown = _unknown(question, [*entry_texts, *(entry.doc for entry in absent)]) if absent_msg else unknown
    return Found(
        best={key: _excerpt(text, asked) if (text := answers[key].passage) else None for key in best},
        answered=answered,
        absent=absent_msg,
        unknown=reported_unknown,
    )


def _passage_focus(passage: str, asked: Mapping[str, _Word]) -> tuple[float, float]:
    """Prefer passages that name a queried term in backticks or a heading, and shorter focused items on ties."""
    labels = " ".join(
        group
        for match in re.finditer(r"`([^`]+)`|^\s*-\s*([^:]{1,80}):|\*\*([^*]+)\*\*", passage)
        for group in match.groups()
        if group
    )
    named = _share(asked, _stems(labels)) if labels else 0.0
    tokens = words(passage)
    hits = sum(word.meaning.get(s, 0.0) for s in map(stem, tokens) for word in asked.values())
    return named, hits / max(1, len(tokens))


def closest_passages(question: str, doc: str) -> list[str]:
    """The passages of a docstring that answer a question best."""
    parts = passages(doc)
    asked = _asked(question, [_stems(part) for part in parts])
    score = {part: _share(asked, _stems(part)) for part in parts}
    most = max(score.values(), default=0.0)
    kept = [part for part in parts if score[part] > most / 2]
    return sorted(kept, key=lambda part: (-round(score[part], 9), *(-v for v in _passage_focus(part, asked))))[
        :_MOST_FOUND
    ]


def _asked(question: str, texts: Collection[frozenset[str]]) -> dict[str, _Word]:
    """The stems of a question with their meaning. How rare one is goes by the word itself where a text has it."""
    known = frozenset(itertools.chain.from_iterable(texts))
    oov_cap = math.log(1 + math.sqrt(len(texts)))
    asked = {}
    for word in map(stem, _query_words(question, known)):
        others = _OTHER_WORDS.get(word, ())
        meaning = dict.fromkeys(others, _OTHER_WORD) | {word: 1.0}
        is_unknown = word not in known and known.isdisjoint(others)
        if word not in known:
            meaning = {part: _PART_WORD for part in known if _is_part(word, part)} | meaning
        count = sum(word in text for text in texts) or sum(not text.isdisjoint(meaning) for text in texts)
        rarity = math.log(1 + len(texts) / count) if count else oov_cap
        if is_unknown:
            rarity = min(rarity, oov_cap)
        asked[word] = _Word(meaning, rarity)
    return asked


def _is_about(missing: Entry, asked: Mapping[str, _Word]) -> bool:
    """Whether a question shares two words with what Kata leaves out, or is all about it. One can be by chance."""
    said = _stems(missing.summary)
    shared = {stem for word in asked.values() for stem in word.meaning if stem in said}
    return len(shared) > 1 or all(word.met(said) for word in asked.values())


def _is_part(first: str, second: str) -> bool:
    short, long = sorted((first, second), key=len)
    starts = len(short) >= _START_LETTERS and long.startswith(short)
    return starts or (len(short) >= _END_LETTERS and long.endswith(short))


def _share(asked: Mapping[str, _Word], found: frozenset[str]) -> float:
    return sum(word.rarity * word.met(found) for word in asked.values())


def _answer(entry: Entry, asked: Mapping[str, _Word]) -> _Answer:
    """What an entry has for a question: a score, the share it answers, and the passage it needs for that."""
    name, summary = _stems(entry.name), _stems(entry.summary)
    head = {stem: _HEAD * (word.met(name) + word.met(summary)) for stem, word in asked.items()}

    def gain(passage: str) -> float:
        found = _stems(passage)
        return sum(word.rarity * max(0.0, _PASSAGE * word.met(found) - head[stem]) for stem, word in asked.items())

    passage = max(passages(entry.doc), key=gain, default="")
    added = gain(passage)
    whole = sum(word.rarity for word in asked.values())
    said = _share(asked, name | summary)
    share = (said + added) / whole
    score = (sum(word.rarity * head[stem] for stem, word in asked.items()) + added) * share
    return _Answer(score, said / whole, share, passage if added else None)


def _excerpt(passage: str, asked: Mapping[str, _Word]) -> str:
    """The part of a passage that answers best, after the parameter that the passage is about."""
    if len(passage) <= _PASSAGE_LETTERS:
        return passage
    about = match[0] if (match := re.match(r"- [^:.]{1,80}: ", passage)) else ""
    sentences = re.split(r"(?<=[.;]) (?=[A-Z`])", passage.removeprefix(about))
    parts = [part for text in sentences for part in textwrap.wrap(text, _PASSAGE_LETTERS, break_long_words=False)]
    return about + max(parts, key=lambda part: _share(asked, _stems(part)))


def _unknown(question: str, texts: Iterable[str]) -> dict[str, list[str]]:
    known = sorted(frozenset(itertools.chain.from_iterable(map(words, texts))))
    stems = frozenset(map(stem, known))
    near: dict[str, list[str]] = {}
    for word in _query_words(question, stems):
        if stem(word) not in stems and stems.isdisjoint(_OTHER_WORDS.get(stem(word), ())):
            close = difflib.get_close_matches(word, known, n=_NEAR_WORDS, cutoff=0.7)
            parts = [other for other in known if _is_part(stem(word), stem(other))]
            near[word] = list(dict.fromkeys([*close, *parts]))[:_NEAR_WORDS]
    return near | {word: [] for word in re.findall(r"[^\W\d_]+", question) if not word.isascii()}
