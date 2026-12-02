# Task 2 — current classifier on the generated stories (T2-4, step 1)

Model: Qwen3.5-4B + adapter `task2/artifacts/qlora_3ep/adapters/epoch_3`. Same prompt and constrained decoder as `2_zero_shot.py`; story text only. Script: `task2/src/6_check_synthetic.py`.

| Metric | Value |
|---|---|
| Generated stories | 333 |
| Accuracy | 0.541 |
| For comparison: real test stories (200) | 0.715 |
| Genres never predicted | 16 of 99 |

| Kind | Stories | Accuracy |
|---|---|---|
| full | 234 | 0.547 |
| flash | 99 | 0.525 |

The 18 genres written with 4 full stories (the ones the model confuses most): 90 stories, accuracy 0.322.

Genres where none of the generated stories was labelled correctly: 20 — Alternate Dimension, Animal Fantasy, Apocalyptic, Comedy, Crime, Experimental, Fantasy, Hard Science Fiction, Mystery, Mystery Comedy, Mystery Thriller, Mythic Fiction, Nautical Fiction, Philosophical Fiction, Psychological Horror, Romantic Fantasy, Science Fiction, Soft Science Fiction, Suburban Drama, Supernatural Drama

## Disagreements (153), most confident first

A confident disagreement is the most worth reading; it is not proof that the story is wrong.

| synth_id | Kind | Written as | Model says | Confidence (log-prob) | Title |
|---|---|---|---|---|---|
| 240 | full | Slice of Life | Coming-of-Age | -0.00 | The Last Week Before Moving |
| 26 | flash | Apocalyptic | Disaster | -0.01 | The Last Ferry |
| 224 | full | Religious Fiction | Social Commentary | -0.01 | The Imam's Lantern |
| 137 | full | Humor | Workplace Drama | -0.02 | The Great Office Fridge War |
| 230 | full | Satire | Workplace Drama | -0.02 | The Most Important Meeting in the World |
| 210 | full | Psychological Horror | Psychological Thriller | -0.03 | The Man Who Wasn't There |
| 328 | full | Western | Historical Fiction | -0.06 | The Schoolteacher of Copper Creek |
| 309 | flash | Time Travel | Time-Loop | -0.07 | Five Minutes Back |
| 40 | full | Comedy | Humor | -0.07 | Grandpa's Teeth and the Great Pie Contest |
| 205 | flash | Political Satire | Satire | -0.07 | The Ministry of Waiting |
| 165 | flash | Mystery | Mystery Comedy | -0.07 | The Cookie Jar Thief |
| 11 | full | Alternate Reality | Psychological Thriller | -0.08 | The Town Where Everyone Could Hear |
| 164 | full | Mystery | Mystery Comedy | -0.08 | The Poisoned Orchid |
| 53 | full | Cyberpunk | Dystopian | -0.09 | Chrome Lungs |
| 171 | full | Mystery Thriller | Thriller | -0.09 | Room 417 |
| 315 | flash | Urban Fantasy | Paranormal | -0.09 | The Ghost Taxi |
| 90 | full | Experimental | Thriller | -0.10 | Backward From the Fire |
| 209 | full | Psychological Horror | Psychological Thriller | -0.10 | The Voice in the Baby Monitor |
| 1 | full | Adventure | Thriller | -0.11 | The Compass of Black Pine Mountain |
| 88 | flash | Existential Drama | Coming-of-Middle-Age | -0.12 | The Man Who Counted Days |
| 85 | flash | Evolutionary Fiction | Medical Mystery | -0.12 | The Germ That Learned |
| 199 | flash | Philosophical Fiction | Philosophical Comedy | -0.13 | The Clockmaker's Question |
| 93 | flash | Experimental | Coming-of-Age | -0.13 | Things To Do Today |
| 268 | full | Spy Fiction | Espionage | -0.13 | The Tea Merchant of Istanbul |
| 169 | full | Mystery Thriller | Thriller | -0.15 | The Fourth Name on the List |
| 159 | flash | Military Fiction | War Comedy | -0.15 | The Cook of Company B |
| 5 | full | Alternate Dimension | Alternate Reality | -0.15 | The Folded Side |
| 285 | full | Supernatural Drama | Psychological Thriller | -0.16 | The Letters My Mother Writes After Midnight |
| 238 | flash | Science Fiction | Artificial Intelligence | -0.17 | The Robot That Learned to Lie |
| 13 | full | Alternate Reality | Dystopian | -0.18 | The City With No Night |
| 163 | full | Mystery | Mystery Comedy | -0.19 | The Missing Bell of St. Wendell's |
| 20 | flash | Animal Fiction | Humor | -0.19 | The Cat of the Fish Market |
| 170 | full | Mystery Thriller | Thriller | -0.19 | The Night Ferry |
| 173 | flash | Mystery Thriller | Thriller | -0.21 | The Last Train Passenger |
| 216 | flash | Psychological Thriller | Thriller | -0.22 | The Babysitter's Rules |
| 254 | full | Space Opera | Space Western | -0.22 | The Starship Called Mercy |
| 172 | full | Mystery Thriller | Thriller | -0.22 | Seven Days of Silence |
| 213 | flash | Psychological Horror | Psychological Thriller | -0.22 | The Extra Step |
| 39 | full | Comedy | Humor | -0.24 | The Wrong Wedding |
| 25 | full | Apocalyptic | Environmental | -0.24 | The Gray Blight |
| 50 | full | Crime | Thriller | -0.24 | The Basement Under Sorrell's Bakery |
| 236 | full | Science Fiction | Alternate Reality | -0.25 | Second Earth |
| 232 | full | Satire | Political Satire | -0.26 | The Influencer Who Ran for President |
| 176 | flash | Mythic Fiction | Supernatural Comedy | -0.28 | The Trickster at the Bus Stop |
| 300 | full | Technological Thriller | Artificial Intelligence | -0.28 | The House That Locked Its Doors |
| 275 | flash | Steampunk Fantasy | Steampunk | -0.29 | The Ghost in the Steam Engine |
| 194 | full | Philosophical Comedy | Satire | -0.30 | The Man Who Asked Why |
| 134 | full | Humor | Coming-of-Middle-Age | -0.31 | My Uncle Bernard Goes on a Diet |
| 119 | full | Hard Science Fiction | Space Thriller | -0.34 | Ninety Minutes of Oxygen |
| 278 | flash | Suburban Drama | Social Commentary | -0.36 | The Neighbor's Fence |
| 24 | full | Apocalyptic | Disaster | -0.36 | Eleven Days Before Impact |
| 133 | flash | Horror | Thriller | -0.37 | The Lake Swimmer |
| 80 | flash | Espionage | Thriller | -0.37 | The Photocopier |
| 301 | full | Technological Thriller | Techno-Thriller | -0.38 | The Update |
| 52 | flash | Crime | Thriller | -0.38 | The Night Clerk |
| 97 | full | Family Drama | Coming-of-Middle-Age | -0.38 | The Will Read on Sunday |
| 42 | full | Comedy | Humor | -0.39 | The Moving Day Disaster |
| 229 | full | Satire | Political Satire | -0.39 | The Happiness Index |
| 19 | full | Animal Fiction | Environmental | -0.40 | The Long Walk to the River |
| 226 | full | Romantic Fantasy | Gothic | -0.40 | The Witch of the Thornwood |
| 302 | full | Technological Thriller | Techno-Thriller | -0.40 | The App That Knew |
| 51 | full | Crime | Noir Comedy | -0.42 | Uncle Vic's Garage |
| 41 | full | Comedy | Humor | -0.43 | Two Kevins and a Diamond |
| 291 | full | Techno-Mystery | Techno-Thriller | -0.44 | The Missing Hour |
| 168 | flash | Mystery Comedy | Noir Comedy | -0.44 | The Detective Who Was Allergic to Clues |
| 16 | full | Animal Fantasy | Animal Fiction | -0.44 | The Otter and the River Song |
| 17 | flash | Animal Fantasy | Animal Fiction | -0.44 | Sir Bramblewhisk and the Crow King |
| 247 | full | Soft Science Fiction | Psychological Thriller | -0.44 | The Town Where Nobody Forgets |
| 180 | full | Mythology | Nautical Fiction | -0.45 | Why the Sea Is Never Still |
| 265 | full | Spy Fiction | Espionage | -0.46 | The Diplomat's Daughter |
| 317 | full | Utopian | Political Satire | -0.46 | The Island Where Everyone Was Heard |
| 35 | flash | Artistic Drama | Social Commentary | -0.47 | The Last Bowl |
| 234 | full | Science Fiction | Space Thriller | -0.47 | The Last Message From Proxima |
| 237 | full | Science Fiction | Space Thriller | -0.48 | The Repair Robot of Kepler Station |
| 92 | full | Experimental | Thriller | -0.50 | Seven Voicemails for My Sister |
| 276 | full | Suburban Drama | Social Commentary | -0.50 | The Perfect Lawn on Maple Court |
| 91 | full | Experimental | Thriller | -0.51 | You Are the Night Guard |
| 181 | flash | Mythology | Folklore | -0.52 | Why the Owl Watches at Night |
| 150 | flash | Magical Realism | Satire | -0.52 | The Town Where It Rained Letters |
| 197 | full | Philosophical Fiction | Slice of Life | -0.53 | The Lighthouse at the End of the Map |
| 330 | flash | Western | Historical Fiction | -0.53 | The Widow's Well |
| 318 | flash | Utopian | Social Commentary | -0.54 | The Garden City |
| 139 | full | Inspirational | Social Commentary | -0.55 | The Library on Wheels |
| 102 | full | Fantasy | Magical Realism | -0.55 | The Salt Mage of Korrin |
| 174 | full | Mythic Fiction | Paranormal | -0.56 | The Ferryman Drives a Taxi |
| 303 | flash | Technological Thriller | Techno-Thriller | -0.56 | The Voice Assistant |
| 295 | flash | Techno-Mystery | Thriller | -0.57 | The Deleted Photo |
| 251 | full | Space Exploration | Space Thriller | -0.57 | Lost Signal From Titan |
| 204 | full | Political Satire | Satire | -0.58 | The Great Election of Pickleton |
| 89 | full | Experimental | Thriller | -0.58 | Twelve Receipts From the Corner Shop |
| 192 | full | Paranormal | Psychological Thriller | -0.61 | The Night Nurse of Ward Seven |
| 118 | flash | Gothic | Thriller | -0.62 | The Portrait in the Locked Room |
| 286 | full | Supernatural Drama | Horror | -0.62 | The House That Kept My Brother |
| 129 | full | Historical Romance | Historical Fiction | -0.63 | Letters From Alexandria, 1924 |
| 283 | full | Supernatural Comedy | Noir Comedy | -0.64 | The Vampire Who Couldn't Stand Blood |
| 222 | flash | Regency Romance | Historical Romance | -0.64 | The Wrong Letter |
| 255 | flash | Space Opera | Space Thriller | -0.64 | The Pilot Who Wouldn't Fire |
| 183 | full | Nautical Fiction | Historical Fiction | -0.66 | Fog on the Grand Banks |
| 15 | full | Animal Fantasy | Animal Fiction | -0.66 | The Hedgehog Who Mapped the Bramble Kingdom |
| 110 | full | Futuristic | Sports | -0.67 | Racing the Mag-Line |
| 109 | full | Futuristic | Dystopian | -0.67 | Water From the Air |
| 27 | full | Apocalyptic Comedy | Humor | -0.68 | The World Ends at Three O'Clock |
| 131 | full | Horror | Thriller | -0.69 | The Thing in Shaft Nine |
| 140 | full | Inspirational | Coming-of-Middle-Age | -0.69 | Learning to Read at Seventy |
| 200 | full | Political Drama | Political Satire | -0.69 | The Senator's Daughter |
| 277 | full | Suburban Drama | Satire | -0.70 | The Bake Sale Money |
| 227 | full | Romantic Fantasy | Dreamlike | -0.70 | The Starlight Weaver |
| 121 | flash | Hard Science Fiction | Space Thriller | -0.70 | The Slingshot |
| 77 | full | Espionage | Techno-Thriller | -0.71 | Seventeen Pages |
| 79 | full | Espionage | Spy Fiction | -0.72 | The Ordinary Clerk |
| 292 | full | Techno-Mystery | Techno-Thriller | -0.74 | What the House Remembered |
| 167 | full | Mystery Comedy | Humor | -0.74 | The Case of the Haunted Hot Tub |
| 56 | full | Detective Fiction | Mystery Comedy | -0.74 | The Poisoned Birthday Cake |
| 246 | full | Soft Science Fiction | Dystopian | -0.75 | The Year of the Long Sleep |
| 184 | flash | Nautical Fiction | Historical Fiction | -0.75 | The Lighthouse Keeper's Daughter |
| 106 | full | Folklore | Horror | -0.76 | The Lantern Man of Greywater Marsh |
| 256 | full | Space Thriller | Thriller | -0.76 | Oxygen Count |
| 70 | full | Dystopian | Satire | -0.77 | The Smile Law |
| 161 | full | Multiverse | Alternate Reality | -0.78 | Theo and the Thousand Theos |
| 63 | full | Domestic Fiction | Thriller | -0.80 | The Lodger in the Back Room |
| 280 | full | Superhero | Coming-of-Middle-Age | -0.83 | Captain Ordinary |
| 4 | full | Alternate Dimension | Experimental | -0.84 | The Door in Garage Number Nine |
| 6 | flash | Alternate Dimension | Dreamlike | -0.84 | The Elevator to Floor Zero |
| 75 | flash | Environmental | Social Commentary | -0.85 | The Old Oak on Fern Street |
| 117 | full | Gothic | Mystery Thriller | -0.89 | The Heir of Ravenscar |
| 294 | full | Techno-Mystery | Thriller | -0.90 | The Alibi on Her Wrist |
| 228 | flash | Romantic Fantasy | Fairy Tale | -0.92 | The Dragon's Librarian |
| 269 | flash | Spy Fiction | Espionage | -0.92 | The Chess Player |
| 103 | full | Fantasy | Fairy Tale | -0.94 | The Dragon Who Guarded the Bridge |
| 267 | full | Spy Fiction | Historical Fiction | -0.95 | The Ice Cream Seller of Berlin |
| 212 | full | Psychological Horror | Psychological Thriller | -0.95 | The Perfect Neighbors |
| 314 | full | Urban Fantasy | Supernatural Comedy | -0.95 | Night Shift on the Seven Line |
| 211 | full | Psychological Horror | Paranormal | -1.01 | Room 9 Is Always Empty |
| 182 | full | Nautical Fiction | Historical Adventure | -1.03 | The Last Voyage of the Margaret Hale |
| 104 | flash | Fantasy | Steampunk Fantasy | -1.04 | The Lantern Thief of Myrr |
| 54 | full | Cyberpunk | Virtual Reality | -1.07 | The Memory Market |
| 252 | flash | Space Exploration | Space Thriller | -1.07 | The Comet Rider |
| 281 | flash | Superhero | Coming-of-Age | -1.10 | The Invisible Girl |
| 166 | full | Mystery Comedy | Humor | -1.10 | Inspector Pemberton and the Stolen Cheese |
| 43 | flash | Comedy | Workplace Drama | -1.10 | Locked Out in a Towel |
| 198 | full | Philosophical Fiction | Existential Drama | -1.14 | The Collector of Last Words |
| 87 | full | Existential Drama | Experimental | -1.18 | The Last Speaker of Velo |
| 219 | flash | Quantum Fiction | Techno-Mystery | -1.19 | The Box on the Bus |
| 136 | full | Humor | Noir Comedy | -1.22 | How Grandma Won the Neighborhood Watch |
| 249 | flash | Soft Science Fiction | Futuristic | -1.24 | The Weather Seller |
| 235 | full | Science Fiction | Dystopian | -1.42 | Memory Tax |
| 248 | full | Soft Science Fiction | Techno-Thriller | -1.42 | Granddad's Robot |
| 120 | full | Hard Science Fiction | Space Thriller | -1.47 | Under the Ice of Europa |
| 146 | full | Magical Girl | Experimental | -1.51 | The Moonpetal Guardians |
| 175 | full | Mythic Fiction | Folklore | -1.60 | The Three Sisters of Elm Street |
| 245 | full | Soft Science Fiction | Techno-Thriller | -1.72 | The Empathy Chip |
| 287 | flash | Supernatural Drama | Supernatural Comedy | -1.81 | The Chair by the Window |
| 14 | flash | Alternate Reality | Techno-Thriller | -1.90 | When Lies Turn Blue |

## Run

| | |
|---|---|
| Model | Qwen/Qwen3.5-4B (auto), thinking off, adapter `task2/artifacts/qlora_3ep/adapters/epoch_3` |
| Hardware | Tesla T4, Tesla T4 |
| Wall time, this run (s) | 1984.4 |
| Peak VRAM (GB) | 6.48 + 3.81 |
| Seconds per story | median 6.82, max 8.78 |
