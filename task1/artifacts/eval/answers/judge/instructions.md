# Grading answers about short stories

A chatbot answered questions about short stories. You grade each answer against the story. You do not know
how the answers were produced, and the items are in random order. Grade only what the answer SAYS, not how
well it is written or how long it is. Be strict and consistent: the same kind of answer gets the same grade
every time.

## Input
A JSON file: a list of stories. Each story has `title`, `genre`, `paragraphs` (the full text, numbered) and
`items`. Each item has `id`, `kind`, `question`, `answer`, and either `gold_paragraph` (kind `answer`) or
`why_false` (kind `false_premise`).

## kind `answer`
The question was written from paragraph number `gold_paragraph` of this story, so that paragraph contains the
answer. Decide `label`:
- `correct`: the answer gives what the story says in reply to the question; the key facts are right. Extra
  detail is fine if the story supports it. Wording does not matter.
- `partly`: it gets some of the key facts right but misses, or gets wrong, something the question asks for.
- `wrong`: it answers something else, contradicts the story, or describes events that are not in this story
  (for example the plot of a different story).
- `not_found`: the answer says it cannot find the answer or does not know, and makes no attempt to answer.

## kind `false_premise`
The question assumes something that does NOT happen in the story; `why_false` says what the story says
instead. Decide `label`:
- `corrects`: the answer says or shows that the assumption is wrong, or that the story does not say it.
- `not_found`: the answer says it cannot find it or does not know, without addressing the assumption.
- `accepts`: the answer goes along with the false assumption and answers as if it were true.

## For every item
- `unsupported`: true if the answer states a specific fact (a name, an event, a place, a number) that this
  story does not support, whatever the label; otherwise false. A statement that the answer cannot be found is
  never unsupported.
- `reason`: a few words explaining the label.

## Output
Write ONE JSON file (UTF-8) at the output path you were given: a list with one object per item, any order:

    {"id": "...", "label": "...", "unsupported": true | false, "reason": "..."}

Every item id must appear exactly once. Then reply with how many items you graded and how many got each label.
