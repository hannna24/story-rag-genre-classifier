"""
Unit tests for the LLM router (src/chatbot/llm_router.py) — no model, no GPU.

A FakeLLM returns scripted JSON per question, so these test the router's own
logic: that it follows the LLM's reading of a question, that every value it
uses is confirmed by the database (an invented id or title is dropped), that a
broken (or absent) LLM degrades to a DETAIL search instead of crashing, that the
rule baseline still runs, and that database-answered questions never reach
embedding or vector search.

    python -m unittest discover -s tests -v
Needs the built index at artifacts/index_shift (stories.db); skipped otherwise.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "chatbot"), str(ROOT / "src" / "retrieval")]
INDEX = ROOT / "artifacts" / "index_shift"


def J(route, wants=None, ids=(), title=None, genre=None, names=(), followup=False) -> str:
    return json.dumps({"route": route, "wants": wants, "story_ids": list(ids), "title": title,
                       "genre": genre, "names": list(names), "followup": followup})


class FakeLLM:
    """Answers the router prompt from a {question: output} script; counts calls."""
    name = "fake"

    def __init__(self, script: dict[str, str] | None = None, fail: bool = False):
        self.script, self.fail, self.calls = script or {}, fail, 0

    def generate(self, messages, max_new_tokens=80):
        self.calls += 1
        if self.fail:
            raise RuntimeError("model crashed")
        q = messages[-1]["content"].removeprefix("Q: ")
        return self.script.get(q, "I am not sure.")


@unittest.skipUnless((INDEX / "stories.db").exists(), "needs artifacts/index_shift")
class LLMRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from search import SearchIndex
        cls.ix = SearchIndex(INDEX, load_vectors=False)

    def router(self, script=None, fail=False):
        from llm_router import LLMRouter
        llm = FakeLLM(script, fail)
        return LLMRouter(self.ix, llm), llm

    # ---- follows the LLM's reading ------------------------------------------------ #
    def test_count_goes_to_metadata(self):
        q = "How many Fantasy stories are there?"
        r, llm = self.router({q: J("metadata", "count", genre="Fantasy")})
        it = r.route(q)
        self.assertEqual((it.route, it.wants, it.genre, it.decided_by), ("metadata", "count", "Fantasy", "llm"))
        self.assertEqual(llm.calls, 1)

    def test_how_many_children_is_detail_not_count(self):
        q = "How many children do the Winstons have?"
        r, _ = self.router({q: J("detail", names=["Winstons"])})
        it = r.route(q)
        self.assertEqual(it.route, "detail")
        self.assertIn(523790, it.candidate_ids)  # the Winstons occur in one story: preferred

    def test_genre_overview(self):
        q = "Tell me about the Science Fiction stories"
        r, _ = self.router({q: J("metadata", "genre_overview", genre="Science Fiction")})
        it = r.route(q)
        self.assertEqual((it.route, it.wants, it.genre), ("metadata", "genre_overview", "Science Fiction"))

    def test_indirect_id_without_the_word_id(self):
        q = "What is 457580 about?"
        r, _ = self.router({q: J("story", "summary", ids=[457580])})
        it = r.route(q)
        self.assertEqual((it.route, it.story_ids), ("story", [457580]))

    def test_topic_count_goes_to_theme(self):
        q = "How many stories are about dragons?"
        r, _ = self.router({q: J("theme", "theme")})
        self.assertEqual(r.route(q).wants, "count_topic")

    # ---- the database confirms every value ---------------------------------------- #
    def test_invented_id_is_dropped(self):
        q = "Who is the villain in the space story?"
        r, _ = self.router({q: J("detail", ids=[457580])})  # 457580 is real but not in the question
        self.assertEqual(r.route(q).story_ids, [])

    def test_invented_title_is_dropped(self):
        q = "What happens in the glass lighthouse story?"
        r, _ = self.router({q: J("story", "summary", title="The Glass Lighthouse of Veymar")})
        it = r.route(q)
        self.assertEqual(it.story_ids, [])
        self.assertEqual(it.route, "detail")

    def test_missing_id_is_reported_whatever_the_llm_says(self):
        q = "What is story 523 about?"
        r, _ = self.router({q: J("story", "summary", ids=[523])})
        it = r.route(q)
        self.assertEqual((it.route, it.wants, it.missing_id), ("metadata", "missing_id", 523))

    def test_shared_title_asks_which(self):
        q = "Summarize The Voyage of the Sea Serpent"
        r, _ = self.router({q: J("story", "summary", title="The Voyage of the Sea Serpent")})
        it = r.route(q)
        self.assertEqual(it.route, "clarify")
        self.assertEqual(sorted(it.story_ids), [623181, 735471])

    def test_common_name_asks_which(self):
        q = "Who is Sarah?"
        r, _ = self.router({q: J("detail", names=["Sarah"])})
        self.assertEqual(r.route(q).route, "clarify")

    def test_unknown_genre_is_dropped(self):
        q = "How many Romance stories are there?"
        r, _ = self.router({q: J("metadata", "count", genre="Romance")})  # no genre is called exactly that
        it = r.route(q)
        self.assertEqual((it.route, it.genre), ("metadata", None))

    def test_followup_uses_the_last_story(self):
        q = "Why did he do that?"
        r, _ = self.router({q: J("detail", followup=True)})
        it = r.route(q, session_story=297904)
        self.assertEqual((it.story_ids, it.from_session), ([297904], True))

    # ---- failures degrade, never crash -------------------------------------------- #
    def test_unreadable_output_falls_back_to_detail(self):
        q = "Who betrays the hero?"
        r, _ = self.router({q: "Sure! I think this is a detail question."})
        it = r.route(q)
        self.assertEqual((it.route, it.decided_by), ("detail", "llm-fallback"))

    def test_llm_exception_falls_back_and_keeps_db_facts(self):
        r, _ = self.router(fail=True)
        it = r.route("What did Thorn's grandfather do in 'Eldoria's Enchanted Whispers'?")
        self.assertEqual((it.route, it.decided_by, it.story_ids), ("detail", "llm-fallback", [297904]))
        it = r.route("What is the story with ID 523?")
        self.assertEqual((it.wants, it.missing_id), ("missing_id", 523))

    def test_invalid_route_falls_back(self):
        q = "What is this?"
        r, _ = self.router({q: J("banana")})
        self.assertEqual(r.route(q).decided_by, "llm-fallback")


@unittest.skipUnless((INDEX / "stories.db").exists(), "needs artifacts/index_shift")
class NoLLMTests(unittest.TestCase):
    """Without an LLM (`--llm none`) there is no rule router to fall back on: every
    question becomes a DETAIL search, still scoped by what the database confirms."""

    @classmethod
    def setUpClass(cls):
        from search import SearchIndex
        cls.ix = SearchIndex(INDEX, load_vectors=False)

    def test_no_llm_searches_with_db_scope(self):
        from llm import NoLLM
        from llm_router import LLMRouter
        r = LLMRouter(self.ix, NoLLM())
        it = r.route("What did Thorn's grandfather do in 'Eldoria's Enchanted Whispers'?")
        self.assertEqual((it.route, it.decided_by, it.story_ids), ("detail", "llm-fallback", [297904]))
        it = r.route("How many Fantasy stories are there?")
        self.assertEqual((it.route, it.story_ids), ("detail", []))

    def test_no_llm_still_reports_a_missing_id(self):
        from llm import NoLLM
        from llm_router import LLMRouter
        it = LLMRouter(self.ix, NoLLM()).route("What is the story with ID 523?")
        self.assertEqual((it.wants, it.missing_id), ("missing_id", 523))


@unittest.skipUnless((INDEX / "stories.db").exists(), "needs artifacts/index_shift")
class RuleBaselineTests(unittest.TestCase):
    """The rule router is an evaluation baseline only (src/eval/rule_router.py); this
    checks it still runs, so the rules-vs-LLM comparison can be repeated."""

    def test_baseline_routes(self):
        sys.path.insert(0, str(ROOT / "src" / "eval"))
        from rule_router import RuleRouter
        from search import SearchIndex
        r = RuleRouter(SearchIndex(INDEX, load_vectors=False))
        it = r.route("How many Fantasy stories are there?")
        self.assertEqual((it.route, it.wants, it.genre, it.decided_by), ("metadata", "count", "Fantasy", "rules"))
        self.assertEqual(r.route("What is the story with ID 523?").missing_id, 523)


@unittest.skipUnless((INDEX / "stories.db").exists(), "needs artifacts/index_shift")
class ChatbotIntegrationTests(unittest.TestCase):
    def bot(self, script):
        from chatbot import Chatbot
        from llm_router import LLMRouter
        b = Chatbot(str(INDEX), llm="none", rerank=None)
        fake = FakeLLM(script)
        b.llm, b.router = fake, LLMRouter(b.ix, fake)
        return b, fake

    def test_chatbot_routes_with_the_llm_router(self):
        from chatbot import Chatbot
        from llm_router import LLMRouter
        b = Chatbot(str(INDEX), llm="none", rerank=None)
        self.assertIsInstance(b.router, LLMRouter)
        self.assertEqual(b.router_name, "LLMRouter")

    def test_database_routes_never_touch_embeddings(self):
        qs = {"How many Fantasy stories are there?": J("metadata", "count", genre="Fantasy"),
              "What is the title of story 457580?": J("metadata", "title_of", ids=[457580]),
              "What is the story with ID 523?": J("metadata", "title_of", ids=[523]),
              "Who is Sarah?": J("detail", names=["Sarah"]),
              "Tell me about the Horror stories": J("metadata", "genre_overview", genre="Horror")}
        b, fake = self.bot(qs)

        def boom(*a, **k):
            raise AssertionError("embedding / vector search called on a database route")
        b.ix.embed_query = b.ix.dense = b.ix.story_search = b.ix.hybrid = b.ix.rerank = boom
        answers = {q: b.ask(q) for q in qs}
        self.assertEqual(fake.calls, len(qs))  # one router call each, no answer generation
        self.assertIn("9 Fantasy", answers["How many Fantasy stories are there?"].text)
        self.assertIn("The Chronicles of the Cosmic Rift", answers["What is the title of story 457580?"].text)
        self.assertIn("No story has id 523", answers["What is the story with ID 523?"].text)
        self.assertEqual(answers["Who is Sarah?"].intent.route, "clarify")


if __name__ == "__main__":
    unittest.main()
