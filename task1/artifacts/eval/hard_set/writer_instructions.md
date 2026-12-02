# Writing test questions for a story search engine

You are writing test questions for a search engine over a collection of 999 short stories. The
questions measure whether the engine still finds the right passage when the person asking does not
use the story's own words or its names. Many of the 999 stories resemble each other (same genres,
same kinds of plot, and common first names such as Sarah or Jack appear in dozens of stories), so a
vague question fits many stories. Accuracy matters more than speed: a careless question corrupts
the test.

## Input
A JSON file with 10 items. Each item has:
- `item` — its id
- `title`, `genre`, `story_note`
- `story_paragraphs` — the whole story, one paragraph per entry, each starting with its number `[n]`
- `gold_paragraph_index`, `gold_paragraph` — the paragraph the questions must be answered by
- `original_question` — an existing test question that the gold paragraph answers
- `names_in_paragraph`, `names_in_story` — proper names found automatically (may be incomplete)
- `title_words` — the main words of the title
- `write_false_premise` — true or false

Read the whole story before writing anything for an item.

## What to write for every item

### 1. `reworded`
One question about the SAME fact as `original_question`, answered by the gold paragraph, asked in
different words.
- Use exactly ONE proper name: the name of a character who appears in the gold paragraph (if the
  paragraph names no character, a character of the story). Spell it as the story does and copy it
  into `reworded_name`.
- No other proper name of any kind: no second character, no place, no organisation, no ship, no
  nationality, no era, and never the title.
- Apart from that one name, do not reuse the gold paragraph's nouns, verbs or adjectives. Use
  synonyms or describe things differently ("the old wizard" -> "the elderly spellcaster").
- Never copy more than three consecutive words from the story.
- Prefer other words than those in `title_words`.

### 2. `no_name`
The same question, as asked by someone who remembers what happened but not a single name.
- No proper name at all: no people, places, organisations, ships, artefacts, invented terms,
  nationalities or eras; nothing from `names_in_story`; never the title. Rule of thumb that will be
  checked by a script: after the first word of the question, NO word starts with a capital letter.
- Refer to people and things by role or description ("the lighthouse keeper's daughter", "the
  rebel pilot", "the cursed amulet").
- Because the names are gone, the question must carry enough concrete detail to point to THIS story
  and THIS moment: at least two specific details (who is involved, described by role; where or
  when; what distinctive thing happens). "How does the hero defeat the villain?" is useless: it
  fits a hundred stories.
- Same wording rules as above: your own words, never more than three consecutive words from the
  story, prefer other words than those in `title_words`.

### 3. `false_premise` — only when `write_false_premise` is true (otherwise null)
A question that sounds reasonable for this story but assumes something that does NOT happen in it.
- Use exactly ONE proper name: a real character of this story (copy it into `false_premise_name`).
  No title, no other proper name.
- The assumption must be clearly false for the whole story: an event that never happens, a
  relationship that does not exist, or an outcome opposite to the real one (for example, asking
  why a character betrayed the group when nobody betrays anyone, or how a character died when the
  character survives). It must be plausible for the genre, not absurd.
- Not acceptable: a detail the story merely does not mention but that could be true (the colour of
  a coat, a character's age); something partly true; something that happens to another character.
- `why_false`: one sentence saying what the story says instead.

## Rules for every question
- One sentence, ending with a question mark, at most 40 words, natural English that a reader would
  type.
- Never mention "the paragraph", "the passage", "the text" or "the title". Ask about what happens
  in the story, not about the writing.
- If `original_question` is not really answered by the gold paragraph, ask about the main fact of
  the gold paragraph instead and say so in `note`.

## Before you write the file
Re-read every question against its rules: number of names, capital letters in `no_name`, the
three-consecutive-words rule, the question mark. Fix what breaks a rule.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per item, in
the same order as the input:

    {"item": "...", "reworded": "...?", "reworded_name": "...", "no_name": "...?",
     "false_premise": "...?" or null, "false_premise_name": "..." or null,
     "why_false": "..." or null, "note": ""}

Then reply with the number of items written and the ids of any items where you could not fully
satisfy a rule (one line each, saying which rule).
