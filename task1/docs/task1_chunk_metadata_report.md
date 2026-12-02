# Chunk metadata report

Chunks: `artifacts/chunks_shift/chunks.jsonl` · stories: `artifacts/dataset/stories_clean.jsonl`

7037 chunks from 999 stories. Consistency checks: PASSED.

## Field summary

| field | values |
|---|---|
| position | middle 5138, beginning 898, end 898, whole 101, appendix 2 |
| story_type | full_story 6937, flash_fiction 100 |
| has_dialogue | 961 chunks (13.7%) |
| overlap_chars > 0 | 4958 chunks, median 164 chars |
| ends_mid_sentence | 10 chunks ['617135_20', '203912_06', '659262_02', '254530_18', '800612_20', '776721_18', '216737_05', '173546_00', '973956_21', '977256_08'] |
| story_ending_truncated | 122 chunks |
| story_has_alternative_endings | 13 chunks |
| n_words (median / max) | 160 / 248 |
| n_sentences (median / max) | 7 / 19 |
| entities per chunk (median / p95 / max) | 4 / 8 / 19; 6948 chunks (98.7%) have at least one |
| entities per story (median / max) | 9 / 31 |
| first_mentions | 3586 main-text chunks introduce a new entity |


## Names shared by many stories

The same names recur across these generated stories, so a name alone often does not identify a story — retrieval should combine names with title/genre and the question's other words.

| name | stories |
|---|---|
| Sarah | 138 |
| Thomas | 117 |
| Emily | 116 |
| Earth | 115 |
| Jack | 112 |
| Alex | 82 |
| Willowbrook | 63 |
| New York | 62 |
| Lily | 58 |
| Victor | 49 |
| Elara | 47 |
| Amelia | 46 |
| Luna | 41 |
| James | 39 |
| Thompson | 39 |
| AI | 35 |
| John | 34 |
| Lila | 33 |
| Shadow | 33 |
| Michael | 32 |


## Examples

- **The Chronicles of the Cosmic Rift** (Science Fiction): Enigma ×21, Excelsior ×13, Dr. Hart ×6, Captain Reynolds ×5, Shadowbeast ×5, Earth ×4, Dr. Simmons ×4, CREA ×3, SS Excelsior ×3, Luna ×2, Dr. Turner ×2, United Earth Government ×1
- **Eldoria's Enchanted Whispers** (Fantasy): Thorn ×28, Eldoria ×13, Shadow Beast ×10, Sword of Eldoria ×9, Ollivia ×3
- **Echoes of Whispered Shadows** (Mystery): Johnathan ×13, Thomas ×8, Whispering Shadows ×5
- **Cosmic Leap into the Unknown** (Science Fiction): Earth ×3, Dr. Alva ×3

One chunk's added fields:

```json
{
 "chunk_id": "513427_02",
 "story_id": 513427,
 "row": 4,
 "title": "The Shadows of St. Augustine",
 "genre": "Thriller",
 "chunk_index": 2,
 "n_chunks": 7,
 "section": null,
 "is_appendix": false,
 "para_start": 5,
 "para_end": 8,
 "tokens_bert": 234,
 "tokens_qwen3": 234,
 "prev_chunk_id": "513427_01",
 "next_chunk_id": "513427_03",
 "position": "middle",
 "relative_position": 0.333,
 "n_story_chunks": 7,
 "overlap_chars": 133,
 "story_type": "full_story",
 "story_n_paragraphs": 21,
 "story_tokens_qwen3": 1299,
 "story_ending_truncated": false,
 "story_has_alternative_endings": false,
 "n_words": 182,
 "n_sentences": 7,
 "has_dialogue": true,
 "ends_mid_sentence": false,
 "entities": [
  "The Reaper"
 ],
 "first_mentions": [
  "The Reaper"
 ]
}
```

