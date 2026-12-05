"""Regex-based extraction of explicit, persistent user facts.

Extracted facts are injected into every LLM prompt, so precision matters far
more than recall: when in doubt, extract nothing.

Design notes:
- Trigger phrases ("my name is", "I am", ...) are matched case-insensitively
  using scoped inline flags ``(?i:...)``; captured values are matched with the
  pattern's own case rules (some captures *require* a capital letter in the
  original text, e.g. "I'm Vrush").
- Captured spans never cross punctuation and are cut at the first
  conjunction / preposition / filler word, then capped at a few words.
- Values that look like common non-names ("going", "fine", "a", "the", ...)
  are rejected outright.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Fact:
    topic: str
    value: str


# ---------------------------------------------------------------------------
# Word lists
# ---------------------------------------------------------------------------

# Words that end a captured value span (lowercase).
_CONJUNCTIONS = {
    "and", "but", "so", "or", "nor", "yet", "because", "cause", "cuz", "since",
    "though", "although", "while", "whereas", "unless", "if", "then", "than",
    "when", "where", "who", "whom", "whose", "which", "that", "as",
}
_PREPOSITIONS = {
    "at", "in", "on", "for", "with", "from", "to", "of", "by", "near", "about",
    "into", "onto", "over", "under", "after", "before", "during", "around",
    "until", "till", "via", "without", "within", "like",
}
_FILLERS = {
    "now", "currently", "today", "tonight", "tomorrow", "yesterday", "anymore",
    "too", "also", "though", "btw", "lol", "haha", "please", "thanks", "right",
    "here", "there", "these", "those", "this", "please", "ok", "okay", "i",
    "i'm", "im", "you", "we", "they", "he", "she", "it", "is", "am", "are",
    "was", "were", "be", "been", "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "just", "really", "very",
}
_SPAN_STOP = _CONJUNCTIONS | _PREPOSITIONS | _FILLERS

# Words that can never be (part of) a person's / pet's name (lowercase).
_NOT_NAMES = _SPAN_STOP | {
    # articles / determiners / pronouns
    "a", "an", "the", "my", "your", "his", "her", "its", "our", "their",
    "me", "him", "us", "them", "myself", "yourself", "what", "whatever",
    "someone", "somebody", "anyone", "anybody", "everyone", "everybody",
    "nobody", "nothing", "something", "anything", "everything", "all", "one",
    "some", "any", "no", "not", "never", "none", "yes", "yeah", "yep", "nope",
    # adverbs / hedges
    "always", "almost", "already", "again", "ever", "still", "only", "even",
    "actually", "basically", "literally", "totally", "definitely", "probably",
    "maybe", "perhaps", "kinda", "sorta", "pretty", "quite", "rather",
    "fairly", "so", "much", "more", "most", "less", "least", "bit", "little",
    "lot", "later", "soon", "early", "late", "back", "home", "away", "out",
    "up", "down", "off", "over", "gonna", "gotta", "wanna", "trying",
    # states / adjectives
    "going", "doing", "coming", "leaving", "working", "looking", "thinking",
    "feeling", "learning", "getting", "having", "making", "talking", "using",
    "fine", "good", "great", "well", "bad", "sorry", "sure", "glad", "happy",
    "sad", "tired", "bored", "busy", "hungry", "thirsty", "sick", "ill",
    "alright", "ready", "done", "finished", "new", "old", "young", "free",
    "afraid", "scared", "worried", "excited", "confused", "lost", "stuck",
    "curious", "interested", "serious", "kidding", "joking", "aware", "able",
    "unable", "available", "alone", "awake", "asleep", "wrong", "correct",
    "cold", "hot", "warm", "online", "offline", "here", "there", "fan",
    "big", "huge", "real", "true", "false", "human", "bot", "robot", "ai",
    "male", "female", "married", "single", "pregnant", "vegan", "vegetarian",
    "nice", "cool", "awesome", "fantastic", "amazing", "grateful", "thankful",
    "angry", "mad", "upset", "stressed", "nervous", "calm", "relaxed",
    "hey", "hi", "hello", "thanks", "thank", "welcome", "god", "lord",
    "mr", "mrs", "ms", "dr", "sir", "madam", "dude", "bro", "man", "guy",
    "girl", "boy", "woman", "person", "user", "boss", "buddy", "friend",
    # nationalities / languages / religions (often "I am Indian")
    "indian", "american", "british", "english", "canadian", "australian",
    "german", "french", "spanish", "italian", "chinese", "japanese",
    "korean", "russian", "african", "european", "asian", "mexican",
    "brazilian", "pakistani", "bangladeshi", "nepali", "marathi", "hindi",
    "gujarati", "punjabi", "tamil", "telugu", "bengali", "christian",
    "muslim", "hindu", "jewish", "buddhist", "sikh", "jain", "atheist",
    # days / months / times
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "morning", "afternoon", "evening", "night", "week", "weekend",
}

# Locations: first word must not be one of these (lowercase).
_NOT_PLACES = (_NOT_NAMES - {"new", "old", "north", "south", "east", "west"}) | {
    "fear", "hope", "peace", "denial", "harmony", "luxury", "poverty",
    "debt", "pain", "constant", "hostel", "dorm", "apartment", "flat",
    "house", "room", "city", "town", "village", "country", "area",
    "same", "different", "other", "another", "each", "every", "small",
    "large", "nice", "rented", "shared",
}

# For "I am a X": occupational word endings and explicit occupations.
_OCCUPATION_SUFFIX = re.compile(
    r"(?:er|or|ist|ian|ant|ent|eer|ect|ive|yst|man)$"
)
_OCCUPATIONS = {
    "nurse", "chef", "cook", "pilot", "mechanic", "judge", "surgeon",
    "dentist", "student", "barista", "clerk", "cashier", "plumber",
    "electrician", "carpenter", "architect", "freelancer", "intern",
    "pharmacist", "therapist", "scientist", "artist", "journalist",
    "analyst", "attorney", "medic", "paramedic", "vet", "tailor", "maid",
    "nanny", "guide", "coach", "monk", "priest", "soldier", "cop",
    "firefighter", "farmer", "model", "actress", "dev", "sde", "ceo", "cto",
}
_NOT_OCCUPATIONS = {
    "beginner", "believer", "lover", "fan", "loser", "winner", "member",
    "customer", "fighter", "newcomer", "foreigner", "stranger", "parent",
    "vegetarian", "civilian", "human", "person", "man", "woman", "gentleman",
    "number", "monster", "killer", "sucker", "quitter", "talker", "thinker",
    "dreamer", "leader", "follower", "worrier", "warrior", "survivor",
    "visitor", "elephant", "giant", "rebel", "genius", "idiot", "fool",
    "mess", "bit", "little", "lot", "night", "morning", "brother", "sister",
    "mother", "father", "daughter", "grandfather", "grandmother", "partner",
    "neighbor", "neighbour", "user", "player", "gamer", "listener", "reader",
    "viewer", "subscriber", "supporter", "owner", "native", "resident",
    "patient", "client", "together", "forever", "fever", "learner",
    "worker", "teenager", "perfectionist", "sinner", "smoker", "drinker",
    "sleeper", "eater", "introvert", "extrovert", "optimist", "pessimist",
    "realist", "idealist", "romantic", "introvert", "people", "cat", "dog",
}

_MAX_NAME_WORDS = 2
_MAX_VALUE_WORDS = 4

# A single "word" (no punctuation besides inner apostrophes / hyphens).
_W = r"[A-Za-z][A-Za-z'\-]*"


def _span(max_words: int, word: str = _W) -> str:
    """Up to ``max_words`` words separated by spaces/tabs (never punctuation)."""
    return rf"{word}(?:[ \t]+{word}){{0,{max_words - 1}}}"


# Capitalised word, case-sensitive: "Vrush", "Mary-Jane", "O'Neil".
_CAP_W = r"[A-Z][a-z][A-Za-z'\-]*"
# Trigger prefixes (case-insensitive) anchored to a word boundary.
_I_AM = r"(?<![\w'])(?i:i[ \t]+am|i'm)"
# Company names in "I work at X" must be Capitalised in the original text.
_COMPANY_W = r"[A-Z][A-Za-z0-9&'\-]*"


# ---------------------------------------------------------------------------
# Value cleaners — return the cleaned value or None to reject
# ---------------------------------------------------------------------------

def _words_until_stop(span: str, stop: set[str], max_words: int) -> list[str]:
    words: list[str] = []
    for w in span.split():
        if w.lower() in stop:
            break
        words.append(w)
        if len(words) >= max_words:
            break
    return words


def _titlecase_if_lower(word: str) -> str:
    return word[:1].upper() + word[1:] if word.islower() else word


def _looks_like_non_name(word: str) -> bool:
    lw = word.lower().strip("'-")
    if not lw or lw in _NOT_NAMES:
        return True
    # gerunds / -ing states ("Going", "Trying", "Starving")
    if lw.endswith("ing") and len(lw) >= 5:
        return True
    if lw.endswith(("'s", "n't", "'m", "'re", "'ll", "'ve", "'d")):
        return True
    return False


def _clean_name(span: str) -> Optional[str]:
    words = _words_until_stop(span, _SPAN_STOP, _MAX_NAME_WORDS)
    if not words or _looks_like_non_name(words[0]):
        return None
    kept = [words[0]]
    for w in words[1:]:
        if _looks_like_non_name(w):
            break
        kept.append(w)
    value = " ".join(_titlecase_if_lower(w) for w in kept)
    return value if len(value) > 1 else None


def _clean_location(span: str) -> Optional[str]:
    words = _words_until_stop(span, _SPAN_STOP, 3)
    if not words or words[0].lower() in _NOT_PLACES:
        return None
    value = " ".join(_titlecase_if_lower(w) for w in words)
    return value if len(value) > 1 else None


def _clean_occupation(span: str) -> Optional[str]:
    """For 'I am a X' -- keep only spans ending in an occupational word."""
    words = _words_until_stop(span, _SPAN_STOP, 3)
    last_job = -1
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in _NOT_OCCUPATIONS:
            break
        if i == 0 and lw in _NOT_NAMES and lw not in _OCCUPATIONS:
            # "I'm a little tired", "I'm a big fan", "I'm a Christian"
            break
        if lw in _OCCUPATIONS or (len(lw) >= 5 and _OCCUPATION_SUFFIX.search(lw)):
            last_job = i
    if last_job < 0:
        return None
    return " ".join(w.lower() for w in words[: last_job + 1])


def _clean_trusted_role(span: str) -> Optional[str]:
    """For 'I work as a X' — the phrase itself signals an occupation."""
    words = _words_until_stop(span, _SPAN_STOP, 3)
    if not words or words[0].lower() in _NOT_NAMES:
        return None
    value = " ".join(w.lower() for w in words)
    return value if len(value) > 1 else None


def _clean_company(span: str) -> Optional[str]:
    words = _words_until_stop(span, _SPAN_STOP, 3)
    if not words or words[0].lower() in _NOT_PLACES:
        return None
    return "works at " + " ".join(words)


_FAVORITE_STOP = _CONJUNCTIONS - {"that"} | {"now", "currently", "too", "though", "btw", "lol"}
_FAVORITE_REJECT = {
    "not", "no", "none", "nothing", "probably", "maybe", "hard", "difficult",
    "changing", "whatever", "um", "uh", "like", "kind", "sort", "a", "an",
    "really", "definitely", "obviously", "also", "still", "always",
}


def _clean_favorite(span: str) -> Optional[str]:
    words = _words_until_stop(span, _FAVORITE_STOP, _MAX_VALUE_WORDS)
    if not words or words[0].lower() in _FAVORITE_REJECT:
        return None
    value = " ".join(words)
    return value if len(value) > 1 else None


def _clean_age(span: str) -> Optional[str]:
    try:
        age = int(span)
    except ValueError:
        return None
    return str(age) if 1 <= age <= 120 else None


# ---------------------------------------------------------------------------
# Pattern table
# ---------------------------------------------------------------------------

_TOPIC_ALIASES = {"colour": "color", "film": "movie", "tv": "show"}


@dataclass(frozen=True)
class _Rule:
    regex: re.Pattern[str]
    cleaner: Callable[[str], Optional[str]]
    topic: Optional[str] = None             # static topic
    topic_fmt: Optional[str] = None         # e.g. "{}_name" using group "kind"


def _rule(
    pattern: str,
    cleaner: Callable[[str], Optional[str]],
    topic: Optional[str] = None,
    topic_fmt: Optional[str] = None,
) -> _Rule:
    return _Rule(re.compile(pattern), cleaner, topic, topic_fmt)


_PETS = r"(?P<kind>(?i:dog|cat|pet|bird|fish|puppy|kitten|parrot|hamster|rabbit|bunny))"
_FAV_KINDS = (
    r"(?P<kind>(?i:colou?r|food|movie|film|book|game|song|band|sport|animal"
    r"|drink|show|tv[ \t]+show|artist|singer|actor|actress|team|fruit|dish|place|city))"
)

_RULES: list[_Rule] = [
    # --- Name: explicit phrasings, value matched case-insensitively ---------
    _rule(rf"(?<![\w'])(?i:my[ \t]+name[ \t]+is|call[ \t]+me|you[ \t]+can[ \t]+call[ \t]+me)"
          rf"[ \t]+(?P<value>{_span(3)})", _clean_name, topic="user_name"),
    # --- Name: "I am X" / "I'm X" — X must be Capitalised in the original ----
    _rule(rf"{_I_AM}[ \t]+(?P<value>{_span(_MAX_NAME_WORDS, _CAP_W)})(?![\w'])",
          _clean_name, topic="user_name"),
    # --- Age ----------------------------------------------------------------
    _rule(rf"{_I_AM}[ \t]+(?P<value>\d{{1,3}})[ \t]*(?i:years?[ \t]+old|yrs?[ \t]+old|y/?o\b)",
          _clean_age, topic="user_age"),
    # --- Pets ---------------------------------------------------------------
    _rule(rf"(?<![\w'])(?i:my)[ \t]+{_PETS}"
          rf"(?i:'s[ \t]+name[ \t]+is|[ \t]+is[ \t]+named|[ \t]+is[ \t]+called"
          rf"|[ \t]+name[ \t]+is|[ \t]+named|[ \t]+called)"
          rf"[ \t]+(?P<value>{_span(3)})", _clean_name, topic_fmt="{}_name"),
    _rule(rf"(?<![\w'])(?i:i[ \t]+have[ \t]+an?)[ \t]+{_PETS}[ \t]+(?i:named|called)"
          rf"[ \t]+(?P<value>{_span(3)})", _clean_name, topic_fmt="{}_name"),
    # --- Location -----------------------------------------------------------
    _rule(rf"(?<![\w'])(?i:i[ \t]+live[ \t]+in|i[ \t]+am[ \t]+from|i'm[ \t]+from"
          rf"|i[ \t]+come[ \t]+from|i'm[ \t]+based[ \t]+in|i[ \t]+am[ \t]+based[ \t]+in)"
          rf"[ \t]+(?P<value>{_span(4)})", _clean_location, topic="location"),
    # --- Occupation ---------------------------------------------------------
    _rule(rf"(?<![\w'])(?i:i[ \t]+work[ \t]+as[ \t]+an?)[ \t]+(?P<value>{_span(4)})",
          _clean_trusted_role, topic="occupation"),
    _rule(rf"{_I_AM}[ \t]+(?i:an?)[ \t]+(?P<value>{_span(4)})",
          _clean_occupation, topic="occupation"),
    _rule(rf"(?<![\w'])(?i:i[ \t]+work[ \t]+(?:at|for))[ \t]+"
          rf"(?P<value>{_span(4, _COMPANY_W)})",
          _clean_company, topic="occupation"),
    # --- Favorites ----------------------------------------------------------
    _rule(rf"(?<![\w'])(?i:my[ \t]+(?:all[ \t]+time[ \t]+)?favou?rite)[ \t]+{_FAV_KINDS}"
          rf"[ \t]+(?i:is|are|would[ \t]+be)[ \t]+(?P<value>{_span(_MAX_VALUE_WORDS + 2)})",
          _clean_favorite, topic_fmt="favorite_{}"),
]


class FactExtractor:
    """Extracts explicit user facts from conversation turns using regex patterns.

    This avoids the cost and latency of making an LLM call for every turn,
    while reliably capturing common persistent facts. It is deliberately
    conservative: a missed fact is cheap, a wrong fact pollutes every prompt.
    """

    def __init__(self) -> None:
        self.rules = _RULES

    def extract_facts(self, user_input: str, agent_response: str = "") -> List[Fact]:
        """Extract facts from the user input.

        Args:
            user_input: The text the user entered.
            agent_response: Optional context on how the agent replied (unused).

        Returns:
            List of Fact objects found (at most one per topic; first match wins).
        """
        if not user_input:
            return []
        text = user_input.replace("’", "'").replace("‘", "'").strip()

        facts: list[Fact] = []
        seen: set[str] = set()
        for rule in self.rules:
            try:
                for match in rule.regex.finditer(text):
                    value = rule.cleaner(match.group("value"))
                    if not value:
                        continue
                    if rule.topic_fmt:
                        kind = re.sub(r"\s+", "_", match.group("kind").lower())
                        kind = _TOPIC_ALIASES.get(kind, kind)
                        topic = rule.topic_fmt.format(kind)
                    else:
                        topic = rule.topic or ""
                    if not topic or topic in seen:
                        continue
                    seen.add(topic)
                    facts.append(Fact(topic=topic, value=value))
                    logger.debug("Extracted fact: %s = %s", topic, value)
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Fact extraction error on %s: %s", rule.regex.pattern, e)

        return facts
