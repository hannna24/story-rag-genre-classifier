#!/usr/bin/env python3
"""
app.py — a web UI for the story chatbot (Gradio)
================================================

    # GPU machine (Kaggle / Colab): full answers, public link printed
    python src/chatbot/app.py --index artifacts/index_shift --share

    # laptop without the LLM: routing, database answers and retrieved passages only
    python src/chatbot/app.py --llm none --rerank none

    # inside a notebook, reusing an already-loaded Chatbot (no second model load):
    from app import build_ui; build_ui(bot).launch(share=True)

A mode selector sits under the input (Task 3, modes.py): Chat (default) is the Task 1
pipeline unchanged; Lookup answers an id / genre / title straight from SQLite with no
model; Summarize reads one story from SQLite and has the LLM summarize it, cached.

    # CPU deployment (Task 3): three llama-servers already running
    python src/chatbot/app.py --llm llamacpp:http://127.0.0.1:8092 \
        --embedder llamacpp:http://127.0.0.1:8094 --rerank llamacpp:http://127.0.0.1:8095 \
        --rerank-depth 20 --k 2 --window 1

The answer streams into the chat word by word (stream_answer below).

Left: the conversation. Right: what happened behind each answer — the route the
router chose and why, the sources with chunk ids, the time per step, and
(optionally) the exact passages the LLM was given, so an answer can be checked
against the text it came from.

One Chatbot instance holds the models and is shared; what belongs to a
conversation (the story the last answer was about, and the previous question and
answer used for follow-ups) is kept per browser session and swapped in around
each call. Requests are queued one at a time, so two users never interleave on
the shared instance.
"""
from __future__ import annotations

import argparse
import html
import queue
import sys
import threading
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

EXAMPLES = [
    "What is the story with ID 523?",
    "How many Fantasy stories are there?",
    "What is the most common genre?",
    "Who is the Reaper?",
    "What did Thorn's grandfather do in 'Eldoria's Enchanted Whispers'?",
    "Why did he do that?",
    "How many children do the Winstons have?",
    "Is there a story about a haunted house?",
    "Who is Sarah?",
    "What genre is Eldoria's Enchanted Whispers?",
]

CSS = """
#details {font-size: 0.92em}
#details table {font-size: 0.95em}
.passages pre {white-space: pre-wrap; max-height: 420px; overflow-y: auto}
"""


def _details_md(answer, show_passages: bool) -> str:
    """The right-hand panel: route, sources, timings, passages."""
    it = answer.intent
    lines = [f"### Route: `{it.route.upper()}`" + (f" · {it.wants}" if it.wants else "")
             + f"  <small>(decided by: {getattr(it, 'decided_by', 'llm')})</small>"]
    if it.reason:
        lines.append(f"_{html.escape(it.reason)}_")
    scope = []
    if it.story_ids:
        scope.append(f"stories {it.story_ids}")
    if getattr(it, "candidate_ids", None):
        scope.append(f"preferred {it.candidate_ids[:6]}")
    if it.genre:
        scope.append(f"genre {it.genre}")
    if it.entities:
        scope.append(f"names {it.entities[:4]}")
    if it.from_session:
        scope.append("continues the last story")
    if scope:
        lines.append("**Scope:** " + " · ".join(scope))
    if answer.timings:
        lines.append("**Time:** " + " · ".join(f"{k} {v:,.0f} ms" for k, v in answer.timings.items()))
    if answer.sources:
        lines += ["", "| Story | Id | Section | Chunks |", "|---|---|---|---|"]
        for s in answer.sources[:10]:
            chunks = ", ".join(s.get("chunk_ids", []) or []) or "—"
            lines.append(f"| {html.escape(s['title'])} | {s['story_id']} | "
                         f"{html.escape(s.get('section') or '—')} | {chunks} |")
    if show_passages and answer.context:
        lines += ["", "<details class='passages'><summary><b>Passages given to the model</b></summary>",
                  f"<pre>{html.escape(answer.context)}</pre></details>"]
    return "\n".join(lines)


MODES = ["Chat", "Lookup", "Summarize"]
PLACEHOLDER = {"Chat": "e.g. Who is the Reaper?", "Lookup": "a story id, a genre or a title — e.g. 457580",
               "Summarize": "a story id or title — e.g. Eldoria's Enchanted Whispers"}


def stream_answer(bot, run):
    """Run `run()` (one bot call) in a worker thread and yield what the user should see while it
    works: ("partial", text so far) for every streamed LLM piece, then ("done", Answer) or
    ("error", traceback text). The pieces arrive through `bot.on_token` (llama.cpp backend, Task 3
    step 5d); calls with no answer generation (Lookup, metadata, clarify) yield only "done".
    The final Answer text replaces the partial one, because the chatbot tidies citations after
    generation. The bot is shared, so the UI queue runs one request at a time (it does)."""
    pieces: queue.Queue = queue.Queue()
    out: dict = {}

    def work():
        try:
            out["answer"] = run()
        except Exception:  # a UI should report, not die
            out["error"] = traceback.format_exc()
        finally:
            pieces.put(None)

    bot.on_token = pieces.put
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    text = ""
    try:
        while (piece := pieces.get()) is not None:
            text += piece
            yield "partial", text
    finally:
        worker.join()
        bot.on_token = None
    yield ("error", out["error"]) if "error" in out else ("done", out["answer"])


def build_ui(bot, summary_cache=None):
    """Build the Gradio app around an existing Chatbot (models already loaded)."""
    import gradio as gr
    from modes import lookup, summarize

    def respond(message, history, show_passages, session, mode="Chat"):
        """A generator: Gradio re-renders the chat on every yield, so the answer appears word by
        word while the LLM writes it (on CPU the first word comes ~7–19 s before the last)."""
        message = (message or "").strip()
        history = list(history or [])
        if not message:
            yield history, gr.update(), session, ""
            return
        # swap this browser session's conversation state into the shared bot
        bot.session_story = session.get("story")
        bot.last_turn = session.get("last_turn")
        if mode == "Lookup":
            run = lambda: lookup(bot, message)                    # SQLite only  # noqa: E731
        elif mode == "Summarize":
            run = lambda: summarize(bot, message, summary_cache)  # SQLite → LLM, cached  # noqa: E731
        else:
            run = lambda: bot.ask(message)                        # Task 1 pipeline, unchanged  # noqa: E731
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": "…"}]
        yield history, "Working…", session, ""
        for kind, val in stream_answer(bot, run):
            if kind == "partial":
                history[-1]["content"] = val + " ▌"
                yield history, gr.update(), session, ""
            elif kind == "done":
                history[-1]["content"] = val.text
                session = {"story": bot.session_story, "last_turn": bot.last_turn}
                yield history, _details_md(val, show_passages), session, ""
            else:
                history[-1]["content"] = "Something went wrong while answering — details on the right."
                yield history, f"```\n{val[-2000:]}\n```", session, ""

    def clear():
        return [], "Ask a question to see how it was answered.", {"story": None, "last_turn": None}, ""

    gradio6 = int(gr.__version__.split(".")[0]) >= 6  # Gradio 6 moved `css` from Blocks to launch()
    with gr.Blocks(title="Story chatbot", **({} if gradio6 else {"css": CSS})) as demo:
        gr.Markdown("## Story chatbot — 999 stories\n"
                    "Ask about any story: plot, characters, genre, id, title, themes. "
                    "Answers come only from the stories, with the sources on the right.")
        session = gr.State({"story": None, "last_turn": None})
        with gr.Row():
            with gr.Column(scale=3):
                try:
                    chat = gr.Chatbot(type="messages", height=520, label="Conversation")
                except TypeError:  # newer Gradio: messages are the only format
                    chat = gr.Chatbot(height=520, label="Conversation")
                box = gr.Textbox(placeholder=PLACEHOLDER["Chat"], label="Your question", lines=1)
                mode = gr.Radio(MODES, value="Chat", label="Mode",
                                info="Chat: any question · Lookup: id / genre / title, no model · "
                                     "Summarize: one story by id or title")
                with gr.Row():
                    send = gr.Button("Ask", variant="primary")
                    reset = gr.Button("New conversation")
                gr.Examples(EXAMPLES, inputs=box, label="Try one")
            with gr.Column(scale=2):
                show = gr.Checkbox(value=False, label="Show the passages given to the model")
                details = gr.Markdown("Ask a question to see how it was answered.", elem_id="details")

        send.click(respond, [box, chat, show, session, mode], [chat, details, session, box])
        box.submit(respond, [box, chat, show, session, mode], [chat, details, session, box])
        mode.change(lambda m: gr.update(placeholder=PLACEHOLDER[m]), mode, box)
        reset.click(clear, None, [chat, details, session, box])
    demo.queue(default_concurrency_limit=1)
    if gradio6:  # so `build_ui(bot).launch(...)` keeps the styling on either version
        import functools
        demo.launch = functools.partial(demo.launch, css=CSS)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="artifacts/index_shift")
    ap.add_argument("--llm", default="hf:Qwen/Qwen3.5-4B", help="hf:<hub id>, or 'none' for retrieval only")
    ap.add_argument("--rerank", default=None, help="reranker spec (default: gte-reranker-modernbert-base; the CPU stack passes its own llamacpp:<url> bge reranker), or 'none'")
    ap.add_argument("--share", action="store_true", help="public link (needed on Kaggle / Colab)")
    ap.add_argument("--port", type=int, default=7860)
    # Task 3 (CPU) — defaults keep the Task 1 GPU behaviour
    ap.add_argument("--embedder", default=None, help="query embedder override, e.g. llamacpp:<url>")
    ap.add_argument("--rerank-depth", type=int, default=None, help="rerank only the hybrid top N (CPU: 20)")
    ap.add_argument("--k", type=int, default=4, help="chunks given to the answer model (CPU: 2)")
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--summary-cache", default="artifacts/cache/summaries.db",
                    help="SQLite file for Summarize-mode results")
    args = ap.parse_args()

    from chatbot import Chatbot
    from search import DEFAULT_RERANKER

    rerank = None if args.rerank == "none" else (args.rerank or DEFAULT_RERANKER)
    bot = Chatbot(args.index, args.llm, rerank=rerank, embedder=args.embedder, rerank_depth=args.rerank_depth,
                  k=args.k, window=args.window)
    from modes import SummaryCache
    build_ui(bot, SummaryCache(args.summary_cache)).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
