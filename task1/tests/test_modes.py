"""Lookup / Summarize modes (src/chatbot/modes.py) against the real index, no model loaded.

Run: python -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src/chatbot", "src/retrieval"):
    sys.path.insert(0, str(ROOT / p))
INDEX = ROOT / "artifacts" / "index_shift"


@unittest.skipUnless((INDEX / "stories.db").exists(), "index not built")
class ModesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from chatbot import Chatbot
        cls.bot = Chatbot(str(INDEX), "none", rerank=None)

    def lookup(self, q):
        from modes import lookup
        return lookup(self.bot, q)

    def test_lookup_uses_no_model(self):
        for q in ("457580", "Science Fiction", "Eldoria's Enchanted Whispers", "nothing like this"):
            self.lookup(q)
        self.assertIsNone(self.bot.ix._encode, "Lookup must not load the embedder")
        self.assertIsNone(getattr(self.bot.ix, "_reranker", None), "Lookup must not load the reranker")

    def test_id(self):
        a = self.lookup("457580")
        self.assertIn("The Chronicles of the Cosmic Rift", a.text)
        self.assertEqual([s["story_id"] for s in a.sources], [457580])
        self.assertIn("Cosmic Rift", self.lookup("id 457580").text)

    def test_missing_and_invalid_id(self):
        self.assertIn("No story has id 523", self.lookup("523").text)
        self.assertIn("not a story", self.lookup("308506").text)

    def test_genre(self):
        a = self.lookup("science fiction")
        self.assertTrue(a.text.startswith("10 Science Fiction stories"))
        self.assertEqual(len(a.sources), 10)
        self.assertEqual(len(self.lookup("Historical Adventure").sources), 20)

    def test_partial_genre(self):
        a = self.lookup("Romance")
        self.assertIn("No genre is called exactly that", a.text)
        self.assertIn("Historical Romance", a.text)

    def test_title_and_duplicate_title(self):
        a = self.lookup("Eldoria's Enchanted Whispers")
        self.assertEqual([s["story_id"] for s in a.sources], [297904])
        a = self.lookup("The Voyage of the Sea Serpent")
        self.assertEqual(sorted(s["story_id"] for s in a.sources), [623181, 735471])
        self.assertIn("share the title", a.text)

    def test_nothing(self):
        self.assertIn("Nothing matches", self.lookup("qqqq zzzz xxxx").text)

    def test_summarize_cache_and_ambiguity(self):
        from modes import SummaryCache, summarize

        class FakeLLM:  # counts calls; the real model is not needed to test the cache
            name, calls = "fake", 0

            def generate(self, messages, max_new_tokens=200):
                FakeLLM.calls += 1
                return "A summary."
        real, self.bot.llm = self.bot.llm, FakeLLM()
        self.addCleanup(setattr, self.bot, "llm", real)
        with tempfile.TemporaryDirectory() as d:
            cache = SummaryCache(Path(d) / "s.db")
            a1 = summarize(self.bot, "297904", cache)
            self.assertEqual(a1.intent.route, "story")
            self.assertIn("llm", a1.timings)          # first time: the LLM call
            a2 = summarize(self.bot, "Eldoria's Enchanted Whispers", cache)
            self.assertIn("cache", a2.timings)        # second time: from the cache
            self.assertEqual(a1.text, a2.text)
            self.assertEqual(FakeLLM.calls, 1)        # the repeat cost no LLM call
            amb = summarize(self.bot, "The Voyage of the Sea Serpent", cache)
            self.assertTrue(amb.text.startswith("Summarize needs exactly one story"))
            self.assertIn("No story has id 523", summarize(self.bot, "523", cache).text)
            cache.db.close()


    def test_stream_answer(self):
        """app.stream_answer: partial text grows piece by piece, then the final Answer; errors are
        reported, and the bot's token hook is always reset."""
        from app import stream_answer
        from modes import summarize

        class StreamingLLM:  # mimics LlamaServerLLM: streams when given on_token
            name = "fake-stream"

            def _generate_stream(self, payload, on_token):  # presence = "can stream"
                raise NotImplementedError

            def generate(self, messages, max_new_tokens=200, on_token=None):
                words = ["The ", "story ", "ends ", "well."]
                for w in words:
                    if on_token:
                        on_token(w)
                return "".join(words)
        real, self.bot.llm = self.bot.llm, StreamingLLM()
        self.addCleanup(setattr, self.bot, "llm", real)
        events = list(stream_answer(self.bot, lambda: summarize(self.bot, "297904", None)))
        partial = [v for k, v in events if k == "partial"]
        self.assertEqual(partial, ["The ", "The story ", "The story ends ", "The story ends well."])
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1].text, "The story ends well.")
        self.assertIsNone(self.bot.on_token)

        def boom():
            raise RuntimeError("server down")
        events = list(stream_answer(self.bot, boom))
        self.assertEqual(events[-1][0], "error")
        self.assertIn("server down", events[-1][1])
        self.assertIsNone(self.bot.on_token)
        # Lookup never streams: one "done" event
        from modes import lookup
        events = list(stream_answer(self.bot, lambda: lookup(self.bot, "457580")))
        self.assertEqual([k for k, _ in events], ["done"])


if __name__ == "__main__":
    unittest.main()
