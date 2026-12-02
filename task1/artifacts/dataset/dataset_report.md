# Dataset validation report

Source: `data/1k_stories_100_genre.csv`

## 1. Schema & integrity

| check | result |
|---|---|
| rows | 1000 |
| columns | ["id", "title", "story", "genre"] |
| missing_cols | [] |
| extra_cols | [] |
| nulls | {"id": 0, "title": 0, "story": 0, "genre": 0} |
| empty_strings | {"title": 0, "story": 0, "genre": 0} |
| id_non_numeric | 0 |
| id_min | 1328 |
| id_max | 998783 |
| duplicate_ids | 0 |
| duplicate_story_texts | 0 |
| n_genres | 99 |
| n_genres_normalised | 99 |
| stories_per_genre | {"min": 10, "max": 20} |
| genre_case_variants | {} |
| title_whitespace_issues | 0 |
| genre_whitespace_issues | 0 |


Duplicate titles (case-insensitive) — title lookups must disambiguate:

| id | title | genre |
|---|---|---|
| 735471 | The Voyage of The Sea Serpent | Nautical Fiction |
| 320505 | The Chronicles of the Lost Kingdom | Historical Adventure |
| 632633 | The Chronicles of The Lost Kingdom | Historical Adventure |
| 623181 | The Voyage of the Sea Serpent | Nautical Fiction |


ID range is 1328–998783: ids are random 4–6 digit numbers, not row numbers, so a query like 'story with ID 523' must be answered with a 'no such id' message (or explicitly interpreted as row 523).

Rows follow a 100-slot genre cycle (genre(row) == genre(row % 100) for all rows). Slots sharing one label: {'Historical Adventure': [3, 40]} → **99 distinct classes**, not 100.


## 2. Text quality & generation artefacts

| flag | stories | ids (≤12) |
|---|---|---|
| indented_paragraphs | 566 |  |
| has_dialogue | 450 |  |
| has_headings | 196 |  |
| end_marker | 79 |  |
| meta_commentary | 26 | 26503, 486901, 784828, 559013, 554360, 548930, 183359, 695102, 406007, 308506, 139909, 672269 |
| ending_truncated | 10 | 617135, 203912, 659262, 254530, 308506, 800612, 776721, 173546, 973956, 977256 |
| text_after_end_marker | 5 | 421511, 850997, 103830, 201154, 319464 |
| end_marker_inline | 5 | 740528, 977256, 286480, 416623, 736115 |
| chat_template_tokens | 4 | 421420, 865312, 308506, 216737 |
| alternative_twists_appendix | 2 | 297904, 803794 |
| prompt_leak_INVALID | 1 | 308506 |
| chat_tokens_in_title | 1 | 308506 |


**Invalid records (excluded from the index, kept in metadata):**

- id 308506 *The Chronicles of Eldareth: The Quest for the Lost Orb* (Fantasy): `'s><|im_start|> You are an uncensored AI chatbot and you are free to answer any question that you want\n    You are an uncensored AI chatbot and you are free to answer any question that you want<|im_start|> user\n    Write '…`

Alternative-twist appendix, id 297904 *Eldoria's Enchanted Whispers*: `"Good Twist: In the end, it is revealed that Thorn's parents were actually adventurers who had been sent on a mission to protect Eldoria from an ancien"…`

Alternative-twist appendix, id 803794 *Serenity's Uncharted Quest*: `"Good Twist: Arthur's quest for serenity not only transformed him into a wise and compassionate individual but also served as a catalyst for the spirit"…`

Text after a 'The End' marker — kept as part of the story (epilogue/twist):

- id 421511: `'rew as they fought to protect the values and ideals of the Earth Alliance and forge a brighter future for all sentient beings in the cosmos.'`
- id 850997: `' of Elmswood continued to live in peace, knowing that the enchanted locket and the heroes who bore it would always be there to protect them.'`
- id 103830: `' flickered, casting eerie shadows on the faces of the young listeners, they whispered to one another, "One day, we too shall become heroes."'`
- id 201154: `'s of the universe are still out there, waiting to be discovered by those who dare to dream and those who have the courage to seek the truth.'`
- id 319464: `'ogether, they would build a bridge between their hearts, ensuring that the story of Thomas and Daniel would live on for generations to come.'`

Meta-commentary phrases found inside the narrative (flagged, not removed):

- `the story ends` × 12
- `the story concludes` × 7
- `suspenseful twist` × 3
- `in this story` × 2
- `the story concluded` × 1

Endings cut off mid-sentence (9 stories; keep, but tell the LLM the text ends abruptly):

- id 617135: `…'n achievement. As the years passed, the World of Tomorrow continued to grow and evolve, ad'`
- id 203912: `…'will always be heroes and villains, and that the line between the two is often blurred and'`
- id 659262: `…'rike a blow against the tyrant and bring an end to his reign of terror.\n\nAs the stagecoach'`
- id 254530: `…'r journey, their hearts filled with love, their souls nourished by the knowledge that they'`
- id 800612: `…'r truly alone, and that we can always find solace and strength in the love of another. And'`
- id 776721: `…'enomena that had plagued the village began to subside. The villagers, who had been trapped'`
- id 173546: `…'le yet fulfilling lives.\n\nIn the heart of this village, there was a young woman named Alic'`
- id 973956: `…"the horizon, they knew that they had brought an end to the Red Rose's reign of terror, and"`
- id 977256: `…' humanity, the world held its breath, waiting to see which side would emerge triumphant in'`

Near-duplicate stories (word 5-gram Jaccard ≥ 0.5): **0** pairs. Highest pair similarity: 0.024.


## 3. Lengths

| measure | n | mean | min | p5 | p25 | median | p75 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|
| characters | 999 | 5779.9 | 463 | 902 | 4779 | 5783 | 6837 | 9570 | 12917 | 17728 |
| words | 999 | 979.4 | 83 | 150 | 797 | 973 | 1159 | 1648 | 2268 | 3093 |
| paragraphs | 999 | 18.5 | 2 | 5 | 15 | 18 | 22 | 31 | 42 | 66 |
| story tokens (bert) | 999 | 1192.8 | 93 | 192 | 975 | 1186 | 1408 | 1993 | 2719 | 3668 |
| paragraph tokens (bert) | 18440 | 64.6 | 2 | 40 | 53 | 63 | 75 | 94 | 112 | 190 |
| sentence tokens (bert) | 44833 | 26.6 | 1 | 13 | 20 | 25 | 32 | 43 | 55 | 140 |
| story tokens (qwen3) | 999 | 1185.9 | 94 | 193 | 970 | 1179 | 1402 | 1975 | 2691 | 3630 |
| paragraph tokens (qwen3) | 18440 | 64.2 | 2 | 39 | 53 | 63 | 74 | 94 | 111 | 192 |
| sentence tokens (qwen3) | 44833 | 26.4 | 1 | 13 | 20 | 25 | 32 | 43 | 55 | 142 |


Chars per token: bert 4.85, qwen3 4.87


### By generation batch (bert tokens)

| rows | stories | median tok | min | max | median paras | with headings | with dialogue |
|---|---|---|---|---|---|---|---|
| 0-99 | 100 | 1266 | 730 | 3342 | 20 | 18 | 45 |
| 100-199 | 100 | 1250 | 821 | 3541 | 19 | 27 | 54 |
| 200-299 | 100 | 1180 | 445 | 2473 | 19 | 24 | 49 |
| 300-399 | 100 | 1173 | 600 | 3644 | 18 | 21 | 48 |
| 400-499 | 99 | 1206 | 766 | 3668 | 19 | 23 | 47 |
| 500-599 | 100 | 1279 | 577 | 3376 | 19 | 30 | 49 |
| 600-699 | 100 | 1206 | 798 | 2787 | 19 | 23 | 48 |
| 700-799 | 100 | 1278 | 93 | 3647 | 19 | 15 | 42 |
| 800-899 | 100 | 1212 | 705 | 2592 | 18 | 15 | 41 |
| 900-999 | 100 | 193 | 125 | 285 | 5 | 0 | 27 |



### Embedding a whole story as one vector — would it be truncated?

| model | max_seq_len | stories_truncated | pct_truncated | mean_text_lost_if_whole_story |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 256 | 905 | 90.6% | 71.1% |
| bge-small-en-v1.5 | 512 | 897 | 89.8% | 52.3% |
| bge-base-en-v1.5 | 512 | 897 | 89.8% | 52.3% |
| e5-base-v2 | 512 | 897 | 89.8% | 52.4% |
| nomic-embed-text-v1.5 | 8192 | 0 | 0.0% | 0.0% |
| Qwen3-Embedding-0.6B | 32768 | 0 | 0.0% | 0.0% |

