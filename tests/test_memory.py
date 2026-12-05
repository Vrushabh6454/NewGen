"""Tests for the memory layer: FactExtractor, FactMemory, ConversationStore."""

from __future__ import annotations

import pytest

from newgen.memory.conversation_store import ConversationStore
from newgen.memory.fact_extractor import Fact, FactExtractor
from newgen.memory.fact_memory import FactMemory


def facts_of(text: str) -> dict[str, str]:
    return {f.topic: f.value for f in FactExtractor().extract_facts(text)}


# ---------------------------------------------------------------------------
# FactExtractor — false positives must not produce facts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "I am going home",
    "I'm going home",
    "I'm Going home",
    "I'm a developer",
    "I am fine",
    "I'm Fine, thanks",
    "I am Sorry",
    "I'm here",
    "I am back",
    "I'm not sure",
    "I'm tired",
    "I am Indian",
    "I'm Learning Python",
    "i am vrush",                 # lowercase after "I am" is too ambiguous
    "call me back later",
    "call me when you're done",
    "can you call me a taxi",
    "my name is not important",
    "my name is the same as yours",
    "",
])
def test_no_false_positive_user_name(text: str) -> None:
    assert "user_name" not in facts_of(text)


@pytest.mark.parametrize("text", [
    "I'm a big fan of pizza",
    "I'm a little tired",
    "I'm a people person",
    "I am a Christian",
    "I work at home",
    "I work at night",
])
def test_no_false_positive_occupation(text: str) -> None:
    assert "occupation" not in facts_of(text)


@pytest.mark.parametrize("text", [
    "I live in a small house",
    "I live in fear of spiders",
    "my favorite food is not pizza",
])
def test_no_false_positive_misc(text: str) -> None:
    assert facts_of(text) == {}


def test_im_a_developer_is_occupation_only() -> None:
    assert facts_of("I'm a developer") == {"occupation": "developer"}


# ---------------------------------------------------------------------------
# FactExtractor — positives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("my name is Vrush", "Vrush"),
    ("my name is vrush", "Vrush"),
    ("My Name Is Vrush Patel", "Vrush Patel"),
    ("my name is Vrush and I like tea", "Vrush"),
    ("my name is Vrush, nice to meet you", "Vrush"),
    ("Hey, call me John.", "John"),
    ("you can call me Jo but not today", "Jo"),
    ("I am Vrush", "Vrush"),
    ("Hi, I'm Vrush.", "Vrush"),
    ("I'm Vrush Patel and I live in Pune", "Vrush Patel"),
    ("i'm Vrush", "Vrush"),
    ("I’m Vrush", "Vrush"),
])
def test_user_name(text: str, expected: str) -> None:
    assert facts_of(text).get("user_name") == expected


def test_explicit_name_wins_over_i_am() -> None:
    facts = FactExtractor().extract_facts("My name is Vrush. I am Bob")
    names = [f.value for f in facts if f.topic == "user_name"]
    assert names == ["Vrush"]


@pytest.mark.parametrize("text,expected", [
    ("I am 25 years old", "25"),
    ("i'm 30 yrs old", "30"),
    ("I'm 7 year old", "7"),
])
def test_user_age(text: str, expected: str) -> None:
    assert facts_of(text).get("user_age") == expected


def test_age_out_of_range_rejected() -> None:
    assert "user_age" not in facts_of("I am 999 years old")


@pytest.mark.parametrize("text,topic,expected", [
    ("my dog's name is Max", "dog_name", "Max"),
    ("my dog is named Rocky", "dog_name", "Rocky"),
    ("My cat is called Luna and she is cute", "cat_name", "Luna"),
    ("I have a cat named luna", "cat_name", "Luna"),
    ("I have a bird named Tweety Pie", "bird_name", "Tweety Pie"),
    ("my pet's name is Bubbles.", "pet_name", "Bubbles"),
    ("I have a fish named Nemo", "fish_name", "Nemo"),
])
def test_pets(text: str, topic: str, expected: str) -> None:
    assert facts_of(text).get(topic) == expected


@pytest.mark.parametrize("text,expected", [
    ("I live in Pune", "Pune"),
    ("I live in Pune, India", "Pune"),
    ("i live in new york now", "New York"),
    ("I am from Mumbai and I love it", "Mumbai"),
    ("I'm from San Francisco.", "San Francisco"),
])
def test_location(text: str, expected: str) -> None:
    assert facts_of(text).get("location") == expected


@pytest.mark.parametrize("text,expected", [
    ("I work as a teacher", "teacher"),
    ("I work as a teacher at a school", "teacher"),
    ("I'm a developer", "developer"),
    ("I am a software engineer at Microsoft", "software engineer"),
    ("I'm a nurse and I love it", "nurse"),
    ("I work at Google", "works at Google"),
])
def test_occupation(text: str, expected: str) -> None:
    assert facts_of(text).get("occupation") == expected


@pytest.mark.parametrize("text,topic,expected", [
    ("my favorite color is blue", "favorite_color", "blue"),
    ("My favourite colour is green because it's calm", "favorite_color", "green"),
    ("my favorite food is pizza and pasta", "favorite_food", "pizza"),
    ("my favorite movie is The Dark Knight.", "favorite_movie", "The Dark Knight"),
    ("my favorite band is Linkin Park", "favorite_band", "Linkin Park"),
])
def test_favorites(text: str, topic: str, expected: str) -> None:
    assert facts_of(text).get(topic) == expected


def test_values_are_short() -> None:
    text = ("my favorite song is one that I heard on the radio last summer "
            "while driving to the beach with friends")
    for f in FactExtractor().extract_facts(text):
        assert len(f.value.split()) <= 4


def test_combined_sentence() -> None:
    facts = facts_of("Hi, my name is Vrush, I am 25 years old and I live in Pune.")
    assert facts == {"user_name": "Vrush", "user_age": "25", "location": "Pune"}


def test_api_shape() -> None:
    result = FactExtractor().extract_facts("my name is Vrush", agent_response="Hi Vrush!")
    assert result == [Fact(topic="user_name", value="Vrush")]


# ---------------------------------------------------------------------------
# FactMemory
# ---------------------------------------------------------------------------

def test_fact_memory_set_get(tmp_path) -> None:
    mem = FactMemory(db_path=str(tmp_path / "f.db"))
    assert mem.get_fact("user_name") is None
    mem.set_fact("user_name", "Vrush")
    assert mem.get_fact("user_name") == "Vrush"
    assert mem.get_fact("USER_NAME") == "Vrush"  # topics are case-insensitive


def test_fact_memory_upsert(tmp_path) -> None:
    mem = FactMemory(db_path=str(tmp_path / "f.db"))
    mem.set_fact("location", "Pune")
    mem.set_fact("location", "Mumbai")
    assert mem.get_fact("location") == "Mumbai"
    assert mem.get_all_facts() == {"location": "Mumbai"}


def test_fact_memory_confidence_filter_and_clear(tmp_path) -> None:
    mem = FactMemory(db_path=str(tmp_path / "f.db"))
    mem.set_fact("user_name", "Vrush")
    mem.set_fact("maybe_fact", "dubious", confidence=0.2)
    assert mem.get_all_facts() == {"user_name": "Vrush"}
    mem.clear_all()
    assert mem.get_all_facts() == {}


def test_fact_memory_persists_across_instances(tmp_path) -> None:
    path = str(tmp_path / "f.db")
    FactMemory(db_path=path).set_fact("user_age", "25")
    assert FactMemory(db_path=path).get_fact("user_age") == "25"


# ---------------------------------------------------------------------------
# ConversationStore
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _monotonic_store_clock(monkeypatch):
    """Coarse Windows clocks can give identical timestamps; make ordering deterministic."""
    import itertools
    from types import SimpleNamespace

    import newgen.memory.conversation_store as cs

    counter = itertools.count(1_700_000_000, 1)
    monkeypatch.setattr(cs, "time", SimpleNamespace(time=lambda: float(next(counter))))

def test_conversation_store_turns_and_summary(tmp_path) -> None:
    store = ConversationStore(db_path=str(tmp_path / "c.db"))
    assert store.get_last_session_summary() == ""

    sid = store.start_session()
    store.save_turn(sid, "open notepad", "Opened Notepad.")
    store.save_turn(sid, "what's the weather", "It's sunny.")

    turns = store.get_recent_turns(limit=10)
    assert [t["role"] for t in turns] == ["user", "agent", "user", "agent"]
    assert turns[0]["content"] == "open notepad"
    assert turns[-1]["content"] == "It's sunny."

    # Not ended yet -> no summary
    assert store.get_last_session_summary() == ""

    store.end_session(sid)
    summary = store.get_last_session_summary()
    assert summary.startswith("Discussed:")
    assert "open notepad" in summary
    assert "what's the weather" in summary


def test_conversation_store_empty_session_has_no_summary(tmp_path) -> None:
    store = ConversationStore(db_path=str(tmp_path / "c.db"))
    sid = store.start_session()
    store.end_session(sid)
    assert store.get_last_session_summary() == ""


def test_conversation_store_recent_turns_limit(tmp_path) -> None:
    store = ConversationStore(db_path=str(tmp_path / "c.db"))
    sid = store.start_session()
    for i in range(5):
        store.save_turn(sid, f"q{i}", f"a{i}")
    turns = store.get_recent_turns(limit=2)
    assert len(turns) == 4
    assert turns[0]["role"] == "user"
