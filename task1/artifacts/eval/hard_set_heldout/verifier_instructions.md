# Checking test questions for a story search engine

You are checking test questions before they are used to measure a search engine. Someone else
wrote them. Be strict: a wrong question corrupts the measurement, and rejecting a doubtful one costs
nothing. Judge each check on its own; do not assume the questions are good.

## Input
A JSON file: a list of checks. Each check has `qid`, `kind`, `question` and either `paragraph`
(kinds `reworded` and `no_name`) or `story_paragraphs` (kind `false_premise`).

## What to decide

### kind `reworded` or `no_name` — you see ONE paragraph of a story
- `answerable`: "yes" if this paragraph alone contains the answer to the question. "no" if the
  answer is not in the paragraph, is only partly there, or the question assumes something the
  paragraph does not say.
- `specific`: "yes" if the question contains enough concrete detail that it clearly points to one
  particular story and situation. "no" if it is generic and would fit many stories of the same
  kind (for example "How does the hero overcome the final obstacle?").

### kind `false_premise` — you see the WHOLE story
The question is supposed to assume something that does not happen in the story.
- `premise`: "false" if the story clearly does not contain, or contradicts, what the question
  assumes. "true" if the story supports the assumption, even partly. "unclear" if the story is
  merely silent and the assumption could still be true, or you are not sure.

### always
- `reason`: a few words explaining the decision.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per check, in
the same order as the input:

    {"qid": "...", "answerable": "yes" | "no" | null, "specific": "yes" | "no" | null,
     "premise": "false" | "true" | "unclear" | null, "reason": "..."}

Use null for the fields that do not apply to the kind. Then reply with how many checks you wrote and
how many you rejected of each kind.
