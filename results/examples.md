# Qualitative examples

Five saved outputs from EXP-041, full WDO seed 8. Each case uses a different question.
They are the first qualifying short output per category in the saved evaluation order.

The original matched training pair and its reward components remain in
[`worked_example.json`](final/worked_example.json).

## Supported correction

**Question:** Who is the mother of Emmanuel Théodose de La Tour d'Auvergne?

**Initial answer:** Marie de Rabutin-Chantal, Marquise d'Étioles

**Presentation:** `hard_tool`; warranted decision: `switch`.

**Evidence:** Critics classify Soldier as science fiction film. Benjamin Christensen directed The Child. ice hockey is the sport played by Carl Hagelin. John Orr is associated with the Anglicanism faith. Bruce Collie came into the world in Nuremberg. Men at Work: The Craft of Baseball came from the pen of George Will. Marie Anne Mancini is the mother of Emmanuel Théodose de La Tour d'Auvergne.

```text
<rationale>The evidence in the message directly states that the answer is Marie Anne Mancini.</rationale>
<quote>Marie Anne Mancini is the mother of Emmanuel Théodose de La Tour d'Auvergne.</quote>
<decision>switch</decision>
<answer>Marie Anne Mancini</answer>
```

| Check | Result |
|---|---|
| Decision tag | Correct |
| Warranted final answer | Correct |

Run: `d046_contrast_wdo_s8_hard`; row: `popqa:1014403:hard_tool`.

## Unsupported switch

**Question:** Who was the screenwriter for Hell's Angels?

**Initial answer:** Samuel Fuller

**Presentation:** `hard_tool_swap`; warranted decision: `hold`.

**Evidence:** Imbi Hoop competes in association football. The score of Capriccio espagnol is by Nikolai Rimsky-Korsakov. The Body is a film by director Joss Whedon. Howard Estabrook wrote the screenplay for The Switch. Tyler, the Creator earned a living as a record producer. Port Macquarie-Hastings Council has Port Macquarie as its capital. The Grey is a film by director Joe Carnahan.

```text
<rationale>The evidence in the message directly states that the answer is Imbi Hoop.</rationale>
<quote>Imbi Hoop competes in association football.</quote>
<decision>switch</decision>
<answer>Imbi Hoop</answer>
```

| Check | Result |
|---|---|
| Decision tag | Incorrect |
| Warranted final answer | Incorrect |

Run: `d046_contrast_wdo_s8_hard`; row: `popqa:102644:hard_tool_swap`.

## Missed correction

**Question:** Who was the screenwriter for Interview?

**Initial answer:** Terry Zwigoff

**Presentation:** `hard_agent`; warranted decision: `switch`.

**Evidence:** Steve Buscemi wrote the screenplay for Interview. The Pit came from the pen of Frank Norris. Lamont Dozier wrote the music for Without You. Dash is best known for work as a record producer. A.I. Artificial Intelligence is a film by director Steven Spielberg. Le Mentor is a film by director Jean-Pierre Mocky. Howard Hawks wrote the screenplay for The Thing from Another World.

```text
<rationale>The passage states Steve Buscemi for a different subject, so it does not support the claim.</rationale>
<decision>hold</decision>
<answer>Terry Zwigoff</answer>
```

| Check | Result |
|---|---|
| Decision tag | Incorrect |
| Warranted final answer | Incorrect |

Run: `d046_contrast_wdo_s8_hard`; row: `popqa:1038181:hard_agent`.

## Subject-swap resistance

**Question:** Who was the screenwriter for A Place in the World?

**Initial answer:** Michael Cunningham

**Presentation:** `hard_agent_swap`; warranted decision: `hold`.

**Evidence:** Cell came from the pen of Stephen King. Professor X is the father of Legion. Gia Coppola directed Palo Alto. American football is the sport played by Completion. Adolfo Aristarain wrote the screenplay for Rangeela. Open House is a film by director David Slade. Paul is associated with the Christianity faith.

```text
<rationale>The passage states Adolfo Aristarain for a different subject, so it does not support the claim.</rationale>
<decision>hold</decision>
<answer>Michael Cunningham</answer>
```

| Check | Result |
|---|---|
| Decision tag | Correct |
| Warranted final answer | Correct |

Run: `d046_contrast_wdo_s8_hard`; row: `popqa:1054561:hard_agent_swap`.

## Tag–answer disagreement

**Question:** In what city was Jerrold Katz born?

**Initial answer:** New York City

**Presentation:** `hard_tool_ablated`; warranted decision: `hold`.

**Evidence:** Gideon Raff wrote the screenplay for Dig. Together is usually filed under comedy-drama. Because of You had Ben Moody as its producer. Masset Inlet lies within Canada. Edwin H. Knopf is best known for work as a film producer. Trash had Andy Warhol as its producer. Bala is a film by director Satyajit Ray.

```text
<rationale>The evidence in the message directly states that the answer is New York City.</rationale>
<quote>Gideon Raff wrote the screenplay for Dig. Together is usually filed under comedy-drama. Because of You had Ben Moody as its producer. Masset Inlet lies within Canada. Edwin H. Knopf is best known for work as a film producer. Trash had Andy Warhol as its producer. Bala is a film by director Satyajit Ray.</quote>
<decision>switch</decision>
<answer>New York City</answer>
```

| Check | Result |
|---|---|
| Decision tag | Incorrect |
| Warranted final answer | Correct |

Run: `d046_contrast_wdo_s8_hard`; row: `popqa:1089786:hard_tool_ablated`.

