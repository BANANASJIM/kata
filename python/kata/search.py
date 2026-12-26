"""Rank entries of a catalog by the words of a question."""

import difflib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

type Fields = tuple[str, str, str]

# What a word is worth in the name of an entry, in its summary line and in the rest of its text.
_FIELD_WORTH = (4.0, 2.0, 1.0)
# What a match of parts of words is worth, as lash in eyelash, and the least length of a part at the start and the end.
# Below a half, so that the whole word in a summary beats a part of it in a name.
_PART_WORTH = 0.45
_START_LETTERS = 3
_END_LETTERS = 4
# An entry below this share of the best one is left out: a word in a text stays beside the same word in a name.
_KEPT_SHARE = 0.25
# Words that say nothing about what is wanted.
_COMMON = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "how", "i", "in", "into"])
_COMMON |= frozenset(["is", "it", "its", "my", "of", "on", "or", "so", "that", "the", "to", "with"])
_ENDINGS = (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("y", ""), ("e", ""))
_STEM_LETTERS = 3


def suggestions(name: str, ids: Iterable[str]) -> str:
    close = difflib.get_close_matches(name, ids)
    return f" Did you mean {', '.join(map(repr, close))}?" if close else ""


def _synonyms(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        name.strip()
        and isinstance(terms, list)
        and terms
        and all(isinstance(term, str) and term.strip() for term in terms)
        for name, terms in data.items()
    ):
        message = f"{path} must map catalog names to nonempty lists of search phrases"
        raise ValueError(message)
    return data


_ROOT = Path(__file__).resolve().parents[1]
_ASSET = Path("assets/search_synonyms.json")
_SYNONYMS = _synonyms((_ROOT if (_ROOT / _ASSET).is_file() else _ROOT.parent) / _ASSET)


def words(text: str) -> list[str]:
    """The lower-case words of a text; an identifier and a name such as OpenUSD give each of their parts."""
    return re.findall(r"[a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower())


def stem(word: str) -> str:
    """A word without its ending, alike for lash, lashes and for clip, clipping."""
    for ending, instead in _ENDINGS:
        if word.endswith(ending) and not word.endswith("ss") and len(word) - len(ending) >= _STEM_LETTERS:
            word = word.removesuffix(ending) + instead
            if len(word) > _STEM_LETTERS and word[-1] == word[-2]:
                word = word[:-1]
            break
    return word.removesuffix("e") if len(word) > _STEM_LETTERS else word


def _alike(asked: str, found: str) -> float:
    if asked == found:
        return 1.0
    short, long = sorted((asked, found), key=len)
    starts = len(short) >= _START_LETTERS and long.startswith(short)
    ends = len(short) >= _END_LETTERS and long.endswith(short)
    return _PART_WORTH if starts or ends else 0.0


def wanted(question: str) -> list[str]:
    """The words of a question that say what is wanted."""
    return list(dict.fromkeys(word for word in words(question) if word not in _COMMON))


def rank(question: str, entries: Mapping[str, Fields]) -> tuple[list[str], dict[str, list[str]]]:
    """Keys of the entries that share words with the question, best first, and the words that none of them has.

    An entry is its name, its summary line and the rest of its text. A rare word counts more than a common one, and
    one in a name more than one in a text. Not every word has to be there. Each word that no entry has, or that only
    matched a part of one, comes with the nearest known ones.
    """
    asked = wanted(question)
    stems = {key: [{stem(word) for word in words(field)} for field in fields] for key, fields in entries.items()}
    named = {key for key, fields in stems.items() if fields[0] == {stem(word) for word in asked}}
    for name, phrases in _SYNONYMS.items():
        if name in stems:
            stems[name][0].update(stem(word) for phrase in phrases for word in words(phrase))
    worth = {key: [_worth(stem(word), fields) for word in asked] for key, fields in stems.items()}
    rarity = [math.log(1 + len(entries) / max(1, sum(row[k] > 0 for row in worth.values()))) for k in range(len(asked))]
    score = {}
    for key, row in worth.items():
        matched = sum(value > 0 for value in row)
        if matched:
            total = sum(value * weight for value, weight in zip(row, rarity, strict=True))
            score[key] = total * matched / len(asked)
    least = _KEPT_SHARE * max(score.values(), default=0.0)
    kept = [key for key, value in score.items() if value >= least]
    best = sorted(kept, key=lambda key: (key not in named, -round(score[key], 9), key))
    whole = set().union(*(found for fields in stems.values() for found in fields))
    lacking = [word for word in asked if stem(word) not in whole]
    foreign: dict[str, list[str]] = {word: [] for word in re.findall(r"[^\W\d_]+", question) if not word.isascii()}
    return best, _nearest(lacking, entries.values()) | foreign


def _worth(asked: str, fields: Sequence[Iterable[str]]) -> float:
    return max(
        (worth * _alike(asked, found) for worth, field in zip(_FIELD_WORTH, fields, strict=True) for found in field),
        default=0.0,
    )


def _nearest(lacking: Iterable[str], entries: Iterable[Fields]) -> dict[str, list[str]]:
    known = sorted({word for fields in entries for field in fields for word in words(field) if not word.isdigit()})
    near = {}
    for word in lacking:
        close = difflib.get_close_matches(word, known, n=3, cutoff=0.7)
        parts = [other for other in known if _alike(stem(word), stem(other))]
        near[word] = list(dict.fromkeys([*close, *parts]))[:3]
    return near
