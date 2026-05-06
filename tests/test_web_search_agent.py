"""Unit tests for the web search agent."""
from __future__ import annotations

import pytest

from agent.web_search.agent import WebSearchAgent
from agent.web_search.search_client import SearchResult
from agent.web_search.synthesizer import AnswerSynthesizer


@pytest.fixture
def sample_results():
    return [
        SearchResult(title="MacBook Pro M4", url="https://example.com/m4", snippet="M4 chip details", score=0.9),
        SearchResult(title="Apple silicon", url="https://example.com/silicon", snippet="Apple silicon overview", score=0.7),
    ]


def test_agent_rejects_empty_query(fake_search_client, fake_llm):
    agent = WebSearchAgent(fake_search_client, AnswerSynthesizer(fake_llm))
    with pytest.raises(ValueError):
        agent.answer("")


def test_agent_returns_answer_with_sources(fake_llm, sample_results):
    from tests.conftest import FakeSearchClient

    client = FakeSearchClient(results=sample_results)
    agent = WebSearchAgent(client, AnswerSynthesizer(fake_llm))
    result = agent.answer("latest macbook specs")

    assert "Grounded" in result.answer or result.answer
    assert result.summary
    assert len(result.sources) == 2
    assert result.sources[0]["index"] == 1
    assert result.sources[0]["url"].startswith("https://")
    assert client.calls == ["latest macbook specs"]


def test_agent_handles_no_results(fake_llm):
    from tests.conftest import FakeSearchClient

    agent = WebSearchAgent(FakeSearchClient([]), AnswerSynthesizer(fake_llm))
    result = agent.answer("obscure query")
    assert result.sources == []
    assert "couldn't find" in result.answer.lower() or "no relevant" in result.answer.lower()


def test_synthesizer_parses_answer_summary_format(fake_llm):
    fake_llm.response = "ANSWER:\nMain answer body [1].\n\nSUMMARY:\nOne-line summary."
    syn = AnswerSynthesizer(fake_llm)
    out = syn.synthesize("q", [SearchResult("t", "https://u", "s")])
    assert "Main answer body" in out.answer
    assert out.summary == "One-line summary."


def test_synthesizer_falls_back_when_format_missing(fake_llm):
    fake_llm.response = "Just a plain answer with no markers."
    syn = AnswerSynthesizer(fake_llm)
    out = syn.synthesize("q", [SearchResult("t", "https://u", "s")])
    assert out.answer
    assert out.summary
