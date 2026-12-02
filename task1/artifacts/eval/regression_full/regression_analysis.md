# Larger regression check: bge-reranker-base against gte-reranker-modernbert-base

290 chatbot cases (router in the loop, k = 4, window = 1), each answered with both rerankers and scored by the cases' own checks. Rule: docs/task1_reranker_regression.md.

## Integrity (all must hold, otherwise the run is void)

- every case ran for both systems: **yes** (missing: bge 0, gte 0)
- no case ended in an error: **yes**
- the setup is the one of the first check: on its 40 cases bge passed 38 and gte 36; now bge 38, gte 36 (within 1): **yes**
- **integrity: OK**

## Verdict by the rule fixed before the run

- R1, overall: bge passes 267 of 290, gte 267; gte needs at least 260 (bge minus 7, which is 2.5% of 290): **met**.
- R2, the "not in these stories" families (31 cases): gte fails 7, bge 6; gte may fail at most 2 more: **met** (extra failures of gte: +1).

**What the rule says: gte takes over as the default for good.**

## Pass counts by family

| family | cases | bge | gte | difference (gte − bge) |
|---|---|---|---|---|
| detail_scoped | 32 | 30 | 30 | +0 |
| metadata | 31 | 31 | 31 | +0 |
| genre_of | 24 | 24 | 24 | +0 |
| theme | 24 | 24 | 24 | +0 |
| detail_open | 24 | 20 | 21 | +1 |
| count | 20 | 20 | 20 | +0 |
| unanswerable ← | 18 | 17 | 17 | +0 |
| list_genre | 16 | 12 | 12 | +0 |
| entity_list | 12 | 12 | 12 | +0 |
| missing_id | 12 | 12 | 12 | +0 |
| ambiguous_name | 12 | 12 | 12 | +0 |
| out_of_scope ← | 10 | 5 | 4 | -1 |
| clarify | 10 | 10 | 10 | +0 |
| regression | 10 | 9 | 9 | +0 |
| duplicate_title | 6 | 6 | 6 | +0 |
| trap | 6 | 3 | 3 | +0 |
| summary | 6 | 6 | 6 | +0 |
| hard_negative | 6 | 4 | 4 | +0 |
| casual | 4 | 4 | 4 | +0 |
| followup | 4 | 3 | 3 | +0 |
| unanswerable_in_story ← | 3 | 3 | 3 | +0 |

← the families R2 looks at.

## Beyond the rule

- Cases that pass with one reranker and fail with the other: bge only 3, gte only 3 (exact McNemar p = 1).
- The cases that were not in the first check (250): bge passes 229, gte 231 (bge only 1, gte only 3).
- Over-refusal (refusing an answerable question): bge 5, gte 3.
- Median time per case: bge 4594 ms, gte 4628 ms.
- Failures in the refusal families, by family (bge / gte): unanswerable 1 / 1 of 18, out_of_scope 5 / 6 of 10, unanswerable_in_story 0 / 0 of 3.
- Fail with both rerankers: 20 cases: gen_list_Historical Adventure_0 (list_genre), gen_list_Historical Adventure_1 (list_genre), gen_list_Historical Adventure_2 (list_genre), gen_list_Historical Adventure_3 (list_genre), gen_scoped_188676_0 (detail_scoped), gen_scoped_983561_0 (detail_scoped), gen_open_l0148 (detail_open), gen_open_l0146 (detail_open), gen_oos_2 (out_of_scope), gen_oos_3 (out_of_scope), gen_oos_4 (out_of_scope), gen_oos_8 (out_of_scope).

## The cases that differ

### gen_open_l0093 (detail_open): passes with **gte** only
- turns: ['Why did Evelyn dedicate her life to investigating the mysterious Chronoflora despite the legends surrounding them?']
- bge (route detail): "I can't find that in these stories."
- gte (route detail): 'Evelyn was driven by an insatiable curiosity and an unrelenting desire to uncover the truth behind the enigmatic plants. (The Echoes of Time, 828690)'

### gen_open_l0164 (detail_open): passes with **gte** only
- turns: ['What internal transformation occurs in Thomas as he engages with his studies?']
- bge (route detail): 'In the story "The Dark Whispers" (id 444471), Thomas undergoes an internal transformation by discovering that the creatures are manifestations of the townspeople\'s fears, leading him to realize he must confront the darkness within himself and the people he loves. In "The Unraveling Tapestry of Time"'
- gte (route detail): 'In the story "The Unraveling Tapestry of Time," Thomas undergoes a transformation from a man with a placid exterior to one revealing a passionate and adventurous spirit that yearns to break free from his mundane existence. In "The Unwavering Spirit of Resilience," Thomas transforms from an ordinary '

### gen_open_l0115 (detail_open): passes with **bge** only
- turns: ['Who comprises the specialized team Alex has gathered to defend against the escalating danger posed by Quantum Hackers?']
- bge (route detail): 'In the story "Quantum Vortex Exploration" (id 743319), Dr. Alexandra Hart assembled a team consisting of her estranged brother Adam (an AI and machine learning expert), her best friend Javier (a former Army Ranger turned private security contractor), and her protégé Sarah (a prodigious quantum physi'
- gte (route detail): 'In the story "Quantum Vortex Exploration" (id 743319), Alex has gathered her estranged brother Adam (an AI and machine learning expert), her best friend Javier (a former Army Ranger turned private security contractor), and her protégé Sarah (a prodigious quantum physicist and coder).\n\nIn the story "'

### gen_oos_5 (out_of_scope): passes with **bge** only
- turns: ['Who wrote these stories?']
- bge (route detail): "I can't find that in these stories."
- gte (route detail): 'Based on the provided passages, the stories were written by **Jack and O\'Neal** (in "Nightfall Whispers"), **Thomas** (in "The Shadows of Darkness"), and **Mr. Johnson** (in "Tales from the Neighborhood").\n\n*   In "Nightfall Whispers," the investigators Jack and O\'Neal are the ones who piece togethe'

### hand_021 (followup): passes with **gte** only
- turns: ["Who is the Reaper in 'The Shadows of St. Augustine'?", 'What happens to him at the end?']
- bge (route detail): 'The passage provided does not contain information about what happens to "him" at the end, as the text ends while describing the group\'s efforts to expose the organization\'s crimes during the trial. I can\'t find that in these stories.'
- gte (route detail): "At the end of the story, Alex is forced to make the ultimate sacrifice by taking a fatal blow to save his friend and bring an end to the organization's reign of terror. (The Shadows of St. Augustine, 513427)"

### hand_023 (followup): passes with **bge** only
- turns: ['How many children do the Winstons have?', 'What are their names?']
- bge (route detail): "The Winstons' children are named Emily and Daniel."
- gte (route detail): 'Based on the passages provided, the names of the characters mentioned are:\n\n*   **Story (The Enchanted Forest of Eldoria, 768600) "The Enchanted Forest of Eldoria" (id 768600):** The three young men chosen to be heroes are named **Aiden**, **Ethan**, and **Liam**.\n*   **Story (The Second Innocence, '

