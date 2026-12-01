# I Built an AI Text Detector. Here's Where It Fails, and Why That's the Most Useful Part

I help moderate a subreddit with a rule that sounds simple: posts can't be written by AI, but members can use AI to polish their own writing. That second half matters. Many of our members aren't native English speakers, and an AI tool helping them say what they mean is the opposite of what the rule is trying to stop.

That rule turned a familiar question, "was this written by AI?", into a harder one: "did a person write the substance of this, even if AI cleaned up the words?" It also set the priority. Wrongly flagging a member who used AI to fix their grammar is worse than missing some AI-written posts, because a moderator can always review a missed post later, but a false accusation drives real people away.

So I built a detector, AI-Sniper, and then did the part most detector write-ups skip: I tested it on data it had never seen, after freezing every setting so I couldn't tune my way to a better score. The results were humbling, and more useful than the impressive numbers I started with.

## What I built

AI-Sniper combines several independent signals, on the theory that each catches what the others miss:

- A statistical layer based on Binoculars, a published zero-shot method that compares how "surprised" two related language models are by a piece of text. AI-written text tends to be predictable in a particular way.
- A trained classifier, an existing fine-tuned DeBERTa model built specifically to detect AI text.
- Stylometry, measuring habits like em-dash density, sentence-length uniformity, and stock phrases such as "not just X, but Y."
- An LLM judge that rates whether a post contains specific, personal details or generic content.
- A document-level model that scores overlapping windows of a post, estimates what share of it looks AI-written, and combines everything into a final likelihood.

The output isn't a verdict. A post is flagged for a human moderator only when it's both very likely AI-written and most of it looks AI-generated. Mixed posts go to review, never to automatic removal.

## The number that lied

I calibrated the first version on 300 samples: human writing from Project Gutenberg and older Wikipedia revisions, and AI writing from four model families. Cross-validated accuracy came out at 97 percent, with a ROC-AUC of 0.994 and zero false positives.

I also ran ten of those samples through ZeroGPT and Sapling, two popular detectors. My detector got all ten right. Sapling flagged a passage of century-old fiction as 65 percent AI.

It would have been easy to stop there and write a very different article. But every one of those numbers came from the same kind of data the detector was tuned on. They measured how well it had learned its training material, not how well it would work on real posts.

## Testing it properly

So I built a fresh test set of 505 documents and froze everything first: the code, the weights, and the thresholds, recorded by commit and checksum before a single document was scored. The rules were simple: one run, and no tuning afterward.

The test set was built to look like real moderation traffic:

- 150 real Reddit posts from before 2022, across many subreddits, from a published research dataset.
- 120 AI-polished versions of human posts, half lightly and half heavily rewritten.
- 150 posts from three newer AI models, none of which appeared anywhere in calibration.
- 25 AI posts hand-edited by a person, and 60 hybrids splicing human and AI text together.

Every document was checked against the calibration data, by content hashes and overlapping 12-word sequences, to make sure nothing had leaked in.

### Result on fresh data

| Value | Result |
|---|---|
| False positives on human posts | 0.7% |
| False positives on polished posts, light and heavy | 0% |
| Detection of fully AI-written posts | 15.3% |
| ROC-AUC | 0.723 |

The good news held: it almost never flagged a human. But it caught only about one in seven AI-written posts, against 97 percent in calibration.

The reason was simple and important: the AI models had moved on. My calibration data came from older model families, and the newer models write differently. One signal had even learned the wrong lesson: on the new models' text, the Binoculars score pointed the opposite direction from what calibration had taught it, with a standalone AUC of 0.34, worse than a coin flip. A detector tuned on yesterday's generators quietly stops working on today's.

## Recalibrating, honestly

The fix wasn't to tweak thresholds against the test set, which would have made the numbers look better while measuring nothing. It was to gather new training data and then test again on yet another set the new version had never seen:

- 280 more real Reddit posts, sampled fresh, split between training and a held-out set.
- 360 posts from the newer AI models, split the same way.
- New polished rewrites and hybrids, including hybrids that appeared only in the final test.
- The original calibration data, kept in training, so older model families stay in view.

Then another freeze, and another single run, on a 287-document held-out set:

| Metric | First version | Recalibrated |
|---|---|---|
| ROC-AUC | 0.723 | 0.817 |
| Detection of fully AI-written posts | 15.3% | 32.2% [23.5, 42.4] |
| False positives on human posts | 0.7% | 1.0% |
| False positives on lightly polished posts | 0% | 3.3% (n=30) |
| False positives on heavily polished posts | 0% | 16.1% — five of 31 (95% CI 7.1–32.6) |
| Detection of AI-majority hybrids | 5.6% | 8.3% (n=12, 95% CI 1.5–35.4) |

The two columns come from different held-out sets, so read the changes as direction rather than exact gains.

Recall roughly doubled while the false-positive rate on ordinary human posts stayed around one percent. But two problems surfaced that no amount of threshold tuning would fix:

- Five of 31 heavily polished human posts now get flagged (16.1%, 95% CI 7.1–32.6). With more data on the newer models, the detector got better at recognizing their style, and heavy AI polish applies exactly that style to human writing.
- The detector can't reliably say which parts of a post are AI-written. On hybrids, its sentence-level judgments were right about 47.5 percent of the time, no better than chance. Its estimate of how much of a post is AI-written is a rough signal, not evidence.

## How it compares

On the same 287 held-out documents, I also ran three widely used open-source detectors:

| Detector | ROC-AUC |
|---|---|
| AI-Sniper, recalibrated | 0.817 |
| Hello-SimpleAI chatgpt-detector-roberta | 0.683 |
| fakespot-ai roberta-base-ai-text-detection | 0.677 |
| OpenAI roberta-base-openai-detector | 0.478 |

All three are from the 2023 era, and the oldest now performs at roughly chance on modern AI text, the same drift that broke my first version, just further along.

For a commercial comparison, I hand-checked 20 documents with ZeroGPT, chosen to stress the hard cases: five fully AI-written, five hybrids, five human, and five heavily polished human posts. ZeroGPT caught nine of the ten AI-written or hybrid texts, often at 100 percent, and cleared all five human posts. But it scored three of the five heavily polished human posts at 73.8 to 100 percent AI (item 17 at 100%, item 19 at 73.8%, item 20 at 93.8%). AI-Sniper flagged one of those five — the same one it flags because the AI share of the document measures out at 100%. The 20-item pack and its answer key live in the repo (`data/calibration_v2/zerogpt_pack/`) so anyone can replicate this against their own holdout.

Twenty hand-picked documents prove nothing statistically, so I treat this as an anecdote, not a benchmark. But it points the same way as everything else: ZeroGPT is more aggressive at catching AI text, and my detector is more conservative about convicting people, which is the trade-off my moderation rule asks for.

## The blind spot no detector solves

Heavily polished human writing fools every detector I tested, including mine, and I don't think another layer will fix it.

Here's why. Detectors like these measure the surface of text: word choice, rhythm, predictability, phrasing habits. Heavy AI polish replaces exactly that surface. What remains human is underneath it: the ideas, the specific experiences, the point the person was trying to make. Once a model has rewritten every sentence, the statistical fingerprints of the human author are largely gone. Asking a detector to recover them is asking it to measure something that's no longer in the text.

That has a practical consequence for anyone with a rule like mine: a detector can't, by itself, tell a member who used AI to fix their English from someone who had AI write the whole post. The honest options are different questions, not better detectors:

- Three outcomes instead of two: written by a person, polished by AI, or generated by AI, so polished posts aren't forced into an accusation.
- Signals in the content rather than the prose: concrete personal details and idiosyncratic claims tend to survive polishing in a way word statistics don't.
- A human process for the hard cases: for a borderline post, simply asking the member for their original draft settles what no detector can.

## Why this matters even more in healthcare

My day job is architecting AI for healthcare, and the same problem shows up there with far higher stakes.

AI-assisted writing is quickly becoming normal in clinical work. AI scribes draft visit notes that clinicians edit and sign. Patient portals use AI to draft replies to patient messages. Providers and payers both use AI to write prior authorization requests and appeals. In nearly all of these cases, AI involvement is allowed and often encouraged; what matters is whether a qualified person reviewed the content and took responsibility for it. California, for example, requires covered health facilities to disclose AI-drafted communications to patients, with an explicit exception when a licensed provider has reviewed the message (AB 3030).

That is the same distinction as my subreddit rule, and a clinician-edited AI draft is the clinical version of a heavily polished post: exactly the category my evaluation shows no detector can reliably separate. Imagine an auditor, a payer, or a court relying on a detector to decide whether a signed note was "really" written by the clinician. A tool that wrongly flags about one in six heavily edited texts would generate false accusations against careful clinicians, while missing most fully AI-generated content.

The lesson for healthcare is to stop treating AI involvement as something to detect after the fact, and start recording it at the source. When I design AI features for healthcare platforms, every AI draft is logged with the model and version that produced it, the sources it drew on, and the person who reviewed, edited, and approved it, before anything reaches a patient or a payer. That paper trail answers the question detectors can't: not "does this look like AI?" but "who is accountable for it?" It's also what AI governance standards like ISO/IEC 42001 expect: transparency about where AI is used, and human oversight that can be demonstrated, not inferred.

## Lessons for anyone building or buying AI detectors

Most of these apply to evaluating any AI system, not just detectors:

1.  In-sample accuracy is a measure of memory, not performance. My detector scored 97 percent accuracy in calibration, then caught 15 percent of AI-written posts on fresh data. Ask any vendor what their numbers were measured on.
2.  Freeze before you test. Record the exact code, weights, and thresholds, then run once. If you adjust after seeing results, you're no longer measuring; you're fitting.
3.  Check for leakage. Test data that overlaps training data, even partially, inflates results. Hashes and overlapping-phrase checks are cheap.
4.  Decide which error is worse before you choose a threshold. For moderation, falsely accusing a person costs more than missing a bot. Another use might reverse that, and the same detector should be tuned differently.
5.  Report uncertainty. A detection rate of 32.2 percent from 90 posts has a 95 percent confidence interval of roughly 23 to 42 percent. A single number hides that.
6.  Expect drift. Detectors are calibrated against yesterday's AI models. Plan to re-test on new generators regularly, or the detector will quietly stop working.
7.  Scope your claims. My results describe short and medium Reddit-style English posts. They say nothing about essays, poetry, or other languages.

## Where this leaves me

AI-Sniper is now what I'd call a high-precision flag: it rarely accuses a human, catches about a third of AI-written posts, and sends everything uncertain to a person. That's useful for moderation, and nowhere near the 97 percent I could have published from my first run.

I think that gap is the real story. Detection tools are increasingly used to make decisions about people, in classrooms, hiring, and online communities, often based on numbers that were never tested on fresh data. The most valuable thing I built wasn't a layer of the detector; it was the evaluation that told me how far to trust it.

Next, I'm building a larger evaluation set of polished human writing, and exploring whether content-level signals and a three-way verdict can protect the members my rule exists to welcome.

If you've evaluated AI detectors yourself, or depend on one, I'd like to hear what you found.
