import re

import pytest

from rag import (
    NO_ANSWER,
    Chunk,
    Hit,
    answer,
    build_index,
    build_prompt,
    chunk_text,
    cosine,
    retrieve,
)


class FakeEmbed:
    """Returns [1, 0] for every query and records what it was asked to embed."""

    def __init__(self):
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return [1.0, 0.0]


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return "model reply"


def chunk(name, vector=(1.0, 0.0)):
    return Chunk(f"{name}.txt", f"text {name}", list(vector))


# chunk_text
def test_neighbouring_chunks_share_overlap():
    assert chunk_text("abcdefgh", 4, 2) == ["abcd", "cdef", "efgh"]


def test_no_chunk_lies_inside_previous():
    assert chunk_text("abcdefg", 4, 2) == ["abcd", "cdef", "efg"]


def test_empty_text_gives_empty_list():
    assert chunk_text("", 4, 1) == []


def test_size_one_is_valid():
    assert chunk_text("ab", 1, 0) == ["a", "b"]


@pytest.mark.parametrize("size, overlap, message", [
    (0, 0, "size must be positive"),
    (4, -1, "overlap must not be negative"),
    (4, 4, "overlap must be smaller than size"),
])
def test_invalid_arguments(size, overlap, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        chunk_text("abc", size, overlap)


# cosine
def test_cosine_of_non_unit_vectors():
    assert cosine([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [3.0, 4.0]) == pytest.approx(0.6)


@pytest.mark.parametrize("a, b", [([0.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [0.0, 0.0])])
def test_cosine_zero_vector(a, b):
    assert cosine(a, b) == 0.0


def test_cosine_rejects_different_lengths():
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])


# build_index
def test_build_index_keeps_source_text_and_vector():
    embed = FakeEmbed()
    index = build_index({"a.txt": "abcd"}, embed, 3, 1)
    assert index == [Chunk("a.txt", "abc", [1.0, 0.0]), Chunk("a.txt", "cd", [1.0, 0.0])]
    assert embed.calls == ["abc", "cd"]


# retrieve
def test_retrieve_embeds_query_and_returns_full_hit():
    embed = FakeEmbed()
    assert retrieve("my query", [chunk("a")], embed) == [Hit("a.txt", "text a", 1.0)]
    assert embed.calls == ["my query"]


def test_retrieve_best_first():
    index = [chunk("low", (0.6, 0.8)), chunk("high"), chunk("mid", (0.8, 0.6))]
    sources = [h.source for h in retrieve("q", index, FakeEmbed())]
    assert sources == ["high.txt", "mid.txt", "low.txt"]


def test_retrieve_ties_keep_document_order():
    index = [chunk("z"), chunk("a"), chunk("m")]
    assert [h.source for h in retrieve("q", index, FakeEmbed())] == ["z.txt", "a.txt", "m.txt"]


def test_retrieve_default_k_is_three():
    assert len(retrieve("q", [chunk(n) for n in "abcd"], FakeEmbed())) == 3


def test_retrieve_k_one():
    assert len(retrieve("q", [chunk("a"), chunk("b")], FakeEmbed(), k=1)) == 1


def test_retrieve_k_zero_does_no_work():
    embed = FakeEmbed()
    assert retrieve("q", [chunk("a")], embed, k=0) == []
    assert embed.calls == []


def test_retrieve_includes_score_equal_to_min_score():
    index = [chunk("edge", (0.6, 0.8))]
    assert len(retrieve("q", index, FakeEmbed(), min_score=0.6)) == 1


def test_retrieve_default_min_score():
    index = [chunk("below", (0.29, 0.957)), chunk("above", (0.31, 0.9507))]
    assert [h.source for h in retrieve("q", index, FakeEmbed())] == ["above.txt"]


# build_prompt
def test_prompt_exact_format():
    hits = [Hit("a.txt", "alpha", 1.0), Hit("b.txt", "beta", 0.5)]
    assert build_prompt("why?", hits) == (
        "Answer the question using only the chunks below. "
        "If they do not contain the answer, reply \"I don't know\".\n\n"
        "[Source: a.txt]\nalpha\n\n[Source: b.txt]\nbeta\n\n"
        "Question: why?\nAnswer:"
    )


# answer
def test_answer_sends_grounded_prompt_and_lists_sources_once():
    llm, embed = FakeLLM(), FakeEmbed()
    index = [chunk("a"), chunk("a"), chunk("b")]
    result = answer("why?", index, embed, llm)
    assert result.text == "model reply"
    assert result.sources == ["a.txt", "b.txt"]
    assert embed.calls == ["why?"]
    assert llm.prompts == [build_prompt("why?", retrieve("why?", index, FakeEmbed()))]


def test_answer_refuses_without_calling_model():
    llm = FakeLLM()
    result = answer("q", [chunk("a", (0.0, 1.0))], FakeEmbed(), llm)
    assert result.text == NO_ANSWER == "I don't know"
    assert result.sources == []
    assert llm.prompts == []


def test_answer_default_k_is_three():
    assert len(answer("q", [chunk(n) for n in "abcd"], FakeEmbed(), FakeLLM()).sources) == 3


def test_answer_default_min_score():
    index = [chunk("below", (0.29, 0.957)), chunk("above", (0.31, 0.9507))]
    assert answer("q", index, FakeEmbed(), FakeLLM()).sources == ["above.txt"]


def test_answer_passes_k_and_min_score_on():
    index = [chunk("weak", (0.6, 0.8)), chunk("a"), chunk("b")]
    assert answer("q", index, FakeEmbed(), FakeLLM(), k=1).sources == ["a.txt"]
    result = answer("q", index[:1], FakeEmbed(), FakeLLM(), min_score=0.7)
    assert result.sources == []
