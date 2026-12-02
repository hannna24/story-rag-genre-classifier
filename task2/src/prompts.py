"""
prompts.py — the one prompt used for genre classification, in every stage
========================================================================

Zero-shot evaluation (2_zero_shot.py), QLoRA training (3_train_qlora.py) and
evaluation of the trained adapter all build their input here, so the "before"
and "after" numbers differ only in the weights, never in the wording.

- System: the task and the 99 genres, one per line, sorted. Identical for every
  story, so a CPU deployment can cache it (Task 3).
- User: the story text only, no title — the brief asks for genre "from the story
  text", and titles often name the genre outright.
- The answer is the genre name exactly as listed, then <|im_end|>.
"""
from __future__ import annotations

SYSTEM = """You are a literary expert. You classify short stories by genre.
Choose exactly one genre from this list:
{genres}

Answer with the genre name only, exactly as written in the list."""

USER = """Story:
{story}

Which one genre from the list fits this story best?"""

END_TOKEN = "<|im_end|>"


def system_prompt(labels: list[str]) -> str:
    return SYSTEM.format(genres="\n".join(labels))


def messages(system: str, story: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": USER.format(story=story)}]


def prompt_text(tok, system: str, story: str) -> str:
    """The chat-formatted prompt, ending where the assistant's answer starts (thinking off)."""
    return tok.apply_chat_template(messages(system, story), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
