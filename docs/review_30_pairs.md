# Week 1 Day 4 — 30 Reviewed Training Pairs

Sampled strictly from `train_pairs.jsonl` (test split untouched). Includes negation, quantities, prefix completions, authentic telegraphic AAC inputs, and CommonGen concept sets.

| # | Origin | Task | Model Input | Target Sentence | Neg? | Qty? |
|---:|---|---|---|---|---|---|
| 1 | `aac_prefix` | `complete_prefix` | complete sentence: Haha, not | Haha, not quite! Just trying to keep up with all the chores around here. | yes | yes |
| 2 | `aac_extracted_kw` | `expand_keywords` | expand keywords: sophie eats not fair | Sophie eats! Not fair! | yes | no |
| 3 | `aac_extracted_kw` | `expand_keywords` | expand keywords: want something different not same | I want something different. Not the same old stuff. | yes | no |
| 4 | `aac_extracted_kw` | `expand_keywords` | expand keywords: why not hungry | Why not? I'm hungry! | yes | no |
| 5 | `aac_extracted_kw` | `expand_keywords` | expand keywords: not yet want later | Not yet. Want to later. | yes | no |
| 6 | `aac_extracted_kw` | `expand_keywords` | expand keywords: not life predictable same teams | Not life. Too predictable. Same teams. | yes | no |
| 7 | `aac_extracted_kw` | `expand_keywords` | expand keywords: no okay | No, it's okay. | yes | no |
| 8 | `aac_extracted_kw` | `expand_keywords` | expand keywords: great idea can't wait see | Great idea! I can't wait to see how his new adventure unfolds. | yes | no |
| 9 | `aac_extracted_kw` | `expand_keywords` | expand keywords: need more rest tonight | Need more rest tonight. | no | yes |
| 10 | `aac_extracted_kw` | `expand_keywords` | expand keywords: think brushing help lot | I think brushing would help a lot. | no | yes |
| 11 | `aac_extracted_kw` | `expand_keywords` | expand keywords: want more | I want more like this. | no | yes |
| 12 | `aac_prefix` | `complete_prefix` | complete sentence: Absolutely! I believe that | Absolutely! I believe that embracing our differences can lead to a more inclusive community. | no | yes |
| 13 | `aac_extracted_kw` | `expand_keywords` | expand keywords: nkosazana eats more vegetables | Nkosazana eats more vegetables. | no | yes |
| 14 | `aac_prefix` | `complete_prefix` | complete sentence: Food and | Food and friends, best combo. | no | no |
| 15 | `aac_prefix` | `complete_prefix` | complete sentence: Amanda is | Amanda is aggressive. Very hungry. | no | no |
| 16 | `aac_prefix` | `complete_prefix` | complete sentence: Exactly. Communication is | Exactly. Communication is key in any relationship. I really hope they can find a way back to understanding each other. | no | yes |
| 17 | `aac_prefix` | `complete_prefix` | complete sentence: I have been | I have been feeling like something is off between us lately. | no | no |
| 18 | `aac_telegraphic` | `expand_keywords` | expand keywords: superhero films | I like superhero films. | no | no |
| 19 | `aac_telegraphic` | `expand_keywords` | expand keywords: join festival fun | I like to join cultural festivals and have fun. | no | no |
| 20 | `aac_telegraphic` | `expand_keywords` | expand keywords: can we meet 3pm today | Can we meet at 3pm today? | no | no |
| 21 | `aac_telegraphic` | `expand_keywords` | expand keywords: like home | This place feels like home. | no | no |
| 22 | `aac_telegraphic` | `expand_keywords` | expand keywords: 123 high street | The destination address is 123 High Street. | no | yes |
| 23 | `commongen_concepts` | `expand_keywords` | expand keywords: field day highway | highway through grassy fields on a sunny day | no | no |
| 24 | `commongen_concepts` | `expand_keywords` | expand keywords: row day tree | row of trees in autumn colours on a sunny day | no | no |
| 25 | `commongen_concepts` | `expand_keywords` | expand keywords: come flight land | a flight comes into land | no | no |
| 26 | `commongen_concepts` | `expand_keywords` | expand keywords: icon arrow circle | flat arrow up icon in a circle . | no | no |
| 27 | `commongen_concepts` | `expand_keywords` | expand keywords: roof tile temple | green tiles on the roof of the temple | no | no |
