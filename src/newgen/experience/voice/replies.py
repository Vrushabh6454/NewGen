"""Reading short spoken replies: answers to an approval prompt, and "that's all" after a reply.

This is a closed set of choices, like a dialog's buttons ("yes" / "no" / "always"), not
intent detection: anything that isn't clearly one of them returns None and the caller asks
again or leaves it to the on-screen buttons. A "no" word anywhere wins, so "yes, but don't"
or "no, don't do that" never approves.
"""

from __future__ import annotations

import re

_YES = {
    "yes", "yeah", "yep", "yup", "ya", "yah", "sure", "ok", "okay", "allow", "approve", "approved",
    "proceed", "confirm", "confirmed", "correct", "affirmative", "absolutely", "definitely", "fine",
}
_YES_PHRASES = ("go ahead", "do it", "of course", "sounds good", "please do", "go for it", "that's fine",
                "you can", "you may", "all right", "alright")
_NO = {"no", "nope", "nah", "deny", "denied", "don't", "dont", "stop", "cancel", "negative", "wait",
       "not", "never", "abort", "reject"}
_NO_PHRASES = ("never mind", "nevermind", "hold on", "do not")
_ALWAYS_PHRASES = ("always", "for this session", "don't ask again", "dont ask again", "stop asking",
                   "allow all", "every time")

_DONE = {"stop", "cancel", "nothing", "bye", "goodbye", "done", "quit", "exit"}
_DONE_PHRASES = ("that's all", "thats all", "that is all", "never mind", "nevermind", "no thanks",
                 "no thank you", "i'm done", "im done", "i'm good", "im good", "that's it", "thats it",
                 "nothing else", "go to sleep", "stop listening")
_FILLERS = {"um", "uh", "hmm", "hm", "mm", "ah", "er", "oh", "huh"}

MAX_REPLY_WORDS = 10


def _words(text: str) -> tuple[str, list[str]]:
    norm = re.sub(r"[^a-z' ]+", " ", text.lower().replace("’", "'"))
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm, norm.split()


def classify_reply(text: str) -> str | None:
    """'yes', 'no', 'always' or None for a spoken answer to "Can I ...?"."""
    norm, words = _words(text)
    if not words or len(words) > MAX_REPLY_WORDS:
        return None
    always = any(p in norm for p in _ALWAYS_PHRASES)
    rest = norm
    for p in _ALWAYS_PHRASES:
        rest = rest.replace(p, " ")  # "don't ask again" is not a "no"
    rest_words = set(rest.split())
    if rest_words & _NO or any(p in rest for p in _NO_PHRASES):
        return "no"
    if always:
        return "always"
    if rest_words & _YES or any(p in norm for p in _YES_PHRASES):
        return "yes"
    return None


# "NewGen" as speech recognition writes it. Parakeet heard Kokoro voices say "Hey NewGen" as
# "Hey Nujen", "Hainu Gen", "Inugen", "Ainu Gen", "Hei Nu Jen", "Knu Jan", "Hey Nu Jem",
# "He new gen", "Hainujen"... so match the sound, with the words squashed together:
# an optional greeting, then "nu/new", then "gen/jen/jan" (soft g).
_GREETING = r"(?:o?k(?:ay)?|h?[aeiy]{1,3}h?|hi)?"  # hey, hi, hay, a, eh, okay
# "gen" as g/j, or (heard from the user's voice) "sian"/"zen": an s/z sound needs vowel + n after it,
# so "Hey, news" doesn't count.
_NAME = (r"k?n(?:e?w|e|eu|u|yu|oo)"
         r"(?:(?:g|j|dj|zh)(?:e|a|i|ia|ie|ea)?(?:n|m|nt)?|(?:s|z)(?:i|ia|ie|e)(?:n|m))")
_WAKE_SQUASHED = re.compile(rf"{_GREETING}{_NAME}")
_NAME_SQUASHED = re.compile(_NAME)
# After "shut down" / "sleep" the name may also lose its "n" ("Shut down, Eugen."): accepted there
# only, where the command word already makes the meaning clear (the wake phrase stays strict).
_NAME_AFTER_COMMAND = re.compile(rf"{_GREETING}(?:k?n)?(?:e?w|e|eu|u|yu|oo)(?:g|j|dj|zh)(?:e|a|i|ia|ie|ea)?(?:n|m|nt)?")
_SLEEP_WORDS = ("go to sleep", "sleep")
_SHUTDOWN_WORDS = ("shut down", "shutdown", "turn off", "switch off", "quit", "exit")


def _squash(words: list[str]) -> str:
    return "".join(re.sub(r"[^a-z]", "", w) for w in words)


def _wake_words(words: list[str]) -> int:
    """How many leading words are "Hey NewGen" (0 if the text doesn't start with it)."""
    for k in range(1, min(4, len(words)) + 1):
        if _WAKE_SQUASHED.fullmatch(_squash(words[:k])):
            return k
    return 0


# Looser: how speech recognition heard the user's own "Hey NewGen" (log, 2026-10-25): "Any engine",
# "And Eugene", "And using", "Eh Nugen", "Hey Nusian". Only for a whole, short utterance (2-3 words,
# under 1.8 s): said alone like that, these are a wake attempt, not part of a sentence.
_LOOSE_WAKE = re.compile(
    r"(?:h?[aeiy]{1,3}h?|an|and|any)"               # greeting: hey / eh / a / an / and / any
    r"n?(?:e?w|e|eu|u|yu|oo|i)?n?"                  # "new" (may lose its n)
    r"(?:(?:g|j|dj|zh)(?:e|a|i|ia|ie|ea)?(?:n|m|nt|ng)?(?:e|y)?"  # soft g + "en"/"ine"
    r"|(?:s|z)(?:i|ia|ie|e|u)(?:n|ng|m)(?:e|y)?)")                 # "sian"/"sing": not a bare "s"


def is_loose_wake(text: str, seconds: float) -> bool:
    """True for a short whole utterance that is most likely a misheard "Hey NewGen"."""
    words = [w for w in re.sub(r"[^a-z ]", " ", text.lower()).split() if w]
    if not 2 <= len(words) <= 3 or seconds > 1.8:
        return False
    squashed = _squash(words)
    soft_g = re.search(r"(?:g|j|dj|zh|s|z)", squashed)
    # an "n" must come before the soft g ("Hey Jen", "yes" are not the name)
    return bool(_LOOSE_WAKE.fullmatch(squashed) and soft_g and "n" in squashed[: soft_g.start()])


def strip_wake_phrase(text: str) -> str:
    """'Hey NewGen, open Notepad' → 'open Notepad' (the wake phrase isn't part of the command).
    Text that doesn't start with the wake phrase comes back unchanged."""
    words = text.split()
    k = _wake_words([w.lower() for w in words])
    return " ".join(words[k:]).lstrip(" ,.!?:;") if k else text


def system_phrase(text: str) -> str | None:
    """'sleep' or 'shutdown' when the whole utterance is "Sleep NewGen" / "Shutdown NewGen"."""
    norm, words = _words(text)
    if not words or len(words) > 6:
        return None
    for kind, verbs in (("sleep", _SLEEP_WORDS), ("shutdown", _SHUTDOWN_WORDS)):
        for verb in verbs:
            if norm.startswith(verb + " ") or (norm.startswith("hey " + verb + " ")):
                rest = norm.split(verb, 1)[1].split()
                if rest and _NAME_AFTER_COMMAND.fullmatch(_squash(rest)):  # "a new gen", "Eugen"
                    return kind
    return None


_STOP_REQUESTS = {"stop", "cancel", "abort", "stop it", "cancel it", "stop that", "cancel that", "never mind",
                  "nevermind", "stop the task", "cancel the task", "stop working", "please stop", "stop please",
                  "stop now", "forget it"}


def is_stop_request(text: str) -> bool:
    """The whole utterance asks to stop what NewGen is doing ("stop", "cancel that", "never mind")."""
    norm, words = _words(strip_wake_phrase(text))
    return bool(words) and len(words) <= 4 and norm in _STOP_REQUESTS


_ACKS = {"thanks", "thank", "you", "ok", "okay", "cool", "great", "nice", "got", "it", "alright", "perfect",
         "awesome", "good"}


def is_dismissal(text: str, after_question: bool = False) -> bool:
    """True when a follow-up utterance just ends the conversation ("that's all", "stop", "um").

    A bare acknowledgement ("ok", "thanks") ends it too, unless NewGen's reply asked a
    question: then "ok" is the answer and goes to the agent.
    """
    norm, words = _words(text)
    if not words or all(w in _FILLERS for w in words):
        return True
    if len(words) > 6:
        return False
    if any(p in norm for p in _DONE_PHRASES):
        return True
    meaningful = [w for w in words if w not in _FILLERS]
    if all(w in _DONE for w in meaningful):
        return True
    return not after_question and all(w in _ACKS or w in _DONE for w in meaningful)
