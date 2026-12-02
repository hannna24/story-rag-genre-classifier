# Task: write synthetic training stories for a genre classifier

I am training a model that reads a short story and names its genre, choosing one of 99 genres.
I need **new stories, written by you**, to add to my training data. The attached file
`train_stories.jsonl` holds my 699 real training stories (fields: `story_id`, `genre`, `title`, `text`).
Use them only to learn the style. Never copy their plots, names or sentences.

## How the original stories were written

The dataset was generated with this prompt (recovered from the dataset itself):

> Write a very long story of genre {GENRE}, story must contain at least 5000 words. Make sure the
> stories seem real, have heroes and villians in them, and end with either a good, bad, or
> suspenseful twist. dont use complicated words, give it a title, and make sure use simple words

The real stories are much shorter than 5,000 words. There are two kinds:
- **full**: a typical story is about 900 words (~1,200 tokens), often split into chapters with headings like "Chapter 1: …". The longest is about 2,800 words.
- **flash**: about 100–220 words, with no chapters.

## The prompt to follow for every story

```
Write a story of genre {GENRE}, about {LENGTH} words.
Make sure the story seems real, has heroes and villains in it, and ends with
either a good, bad, or suspenseful twist. Don't use complicated words; use simple
words. Give it a title.

The story must be clearly {GENRE} and not {NEAR_GENRES}: use the plot, setting
and tone that set {GENRE} apart from them, but never name the genre in the text.
Use new character names and places; do not copy the training stories.
```

- `{LENGTH}`: about 900 for a full story, about 180 for a flash story.
- `{NEAR_GENRES}`: the genres listed next to it in the table below. If a genre has none listed, leave out the "and not …" part.
- Before you write, read 1–2 training stories of the same genre for the style.

## How many to write

For each genre, write **2 full stories and 1 flash story**. For the genres marked **★**, which my
model confuses most, write **4 full stories and 1 flash story**.

Go through the genres in batches of about 5 genres per reply. I will say "continue" between batches.

## Output format (strict)

Output **JSON Lines only**, one story per line, with no other text before or after:

```
{"genre": "Family Drama", "kind": "full", "title": "The House on Maple Lane", "text": "Chapter 1: ...\n\n..."}
```

- `genre`: copied exactly from the table, with the same spelling and capitals.
- `kind`: `"full"` or `"flash"`.
- `text`: the story body only, without the title and without "The End". Separate paragraphs with `\n\n`.
- The genre name must not appear anywhere in `title` or `text`.

## The 99 genres and the genres they get confused with

| Genre | Keep it distinct from |
|---|---|
| Adventure | Historical Adventure, Disaster |
| Alternate Dimension | Multiverse, Alternate Reality |
| Alternate History | Historical Fiction |
| Alternate Reality ★ | Steampunk Fantasy, Survival, Alternate Dimension |
| Animal Fantasy | Fairy Tale, Animal Fiction |
| Animal Fiction | Animal Fantasy, Humor |
| Anthology | Slice of Life |
| Apocalyptic | Post-Apocalyptic |
| Apocalyptic Comedy | Apocalyptic, Comedy |
| Artificial Intelligence | Techno-Thriller, Science Fiction |
| Artistic Drama | Mystery Thriller |
| Biographical | Historical Fiction, Inspirational |
| Comedy ★ | Humor, Satire |
| Coming-of-Age | Philosophical Fiction |
| Coming-of-Middle-Age | Inspirational, Existential Drama |
| Crime | Thriller, Noir |
| Cyberpunk | Techno-Thriller |
| Detective Fiction | Mystery, Crime |
| Disaster | Survival, Adventure |
| Domestic Fiction ★ | Family Drama, Suburban Drama |
| Dreamlike | Magical Realism, Folklore, Fairy Tale |
| Dystopian | Futuristic |
| Environmental | Disaster |
| Espionage ★ | Spy Fiction |
| Evolutionary Fiction ★ | Experimental |
| Existential Drama | Coming-of-Middle-Age, Philosophical Fiction |
| Experimental ★ | Evolutionary Fiction, Philosophical Comedy, Adventure |
| Fairy Tale | Fantasy, Dreamlike |
| Family Drama ★ | Domestic Fiction |
| Fantasy | Magical Realism, Mythology |
| Folklore | Dreamlike, Mythology |
| Futuristic ★ | Dystopian, Space Opera, Soft Science Fiction |
| Generation Gap | Family Drama |
| Gothic | Supernatural Drama, Horror |
| Hard Science Fiction | Space Thriller, Techno-Thriller, Quantum Fiction |
| Historical Adventure | Adventure, Historical Fiction |
| Historical Fiction | Historical Adventure, Fairy Tale |
| Historical Romance | Regency Romance |
| Horror | Paranormal, Psychological Horror |
| Humor ★ | Comedy, Satire, Animal Fiction |
| Inspirational | Coming-of-Middle-Age |
| Legal Drama | Political Drama |
| Magical Girl | Superhero, Fantasy |
| Magical Realism | Dreamlike, Fantasy |
| Medical Drama | Medical Mystery |
| Medical Mystery | Medical Drama |
| Military Fiction | War |
| Multiverse | Alternate Dimension |
| Mystery | Mystery Thriller |
| Mystery Comedy | Mystery, Comedy |
| Mystery Thriller ★ | Thriller, Mystery, Artistic Drama |
| Mythic Fiction | Fantasy, Mythology |
| Mythology ★ | Fantasy, Mystery, Mythic Fiction |
| Nautical Fiction | Adventure |
| Noir | Thriller, Crime |
| Noir Comedy | Noir, Comedy |
| Paranormal | Horror |
| Philosophical Comedy | Experimental, Philosophical Fiction |
| Philosophical Fiction | Coming-of-Age |
| Political Drama | Political Satire |
| Political Satire | Satire, Political Drama |
| Post-Apocalyptic | Apocalyptic |
| Psychological Horror ★ | Horror |
| Psychological Thriller | Horror, Thriller |
| Quantum Fiction | Hard Science Fiction |
| Regency Romance | Historical Romance |
| Religious Fiction | Mythic Fiction |
| Romantic Fantasy | Steampunk Fantasy |
| Satire ★ | Humor, Comedy |
| Science Fiction ★ | Space Opera, Hard Science Fiction |
| Slice of Life | Anthology |
| Social Commentary | Satire |
| Soft Science Fiction ★ | Futuristic, Space Exploration |
| Space Exploration | Space Opera |
| Space Opera | Space Thriller, Space Exploration |
| Space Thriller | Space Opera |
| Space Western | Western, Space Opera |
| Sports | Inspirational |
| Spy Fiction ★ | Espionage |
| Steampunk | Steampunk Fantasy |
| Steampunk Fantasy | Steampunk |
| Suburban Drama | Domestic Fiction |
| Superhero | Magical Girl |
| Supernatural Comedy | Supernatural Drama, Comedy |
| Supernatural Drama | Urban Fantasy, Horror |
| Survival | Disaster |
| Techno-Mystery ★ | Techno-Thriller |
| Techno-Thriller | Cyberpunk, Technological Thriller |
| Technological Thriller ★ | Techno-Thriller |
| Thriller | Mystery Thriller |
| Time Travel | Time-Loop |
| Time-Loop | Time Travel |
| Urban Fantasy | Supernatural Drama |
| Utopian | Dystopian |
| Virtual Reality | Cyberpunk |
| War | Military Fiction |
| War Comedy | War, Comedy |
| Western | Space Western |
| Workplace Drama | Slice of Life |

Total: 81 genres × 3 + 18 ★ genres × 5 = **333 stories**.

Start with the first 5 genres in the table.
