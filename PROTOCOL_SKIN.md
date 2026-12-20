# Frozen protocol: brain plus skin, tested on new people

Written 20 December 2026. Frozen by the commit that contains this file. `skin_test.py open` refuses to run with uncommitted code, and refuses to run twice.

## Question
On Munich, a finger skin sensor followed felt pain about as well as six EEG sensors, and both together did better. We found that after opening the data, so it needs a fresh test. Three things to learn:
1. Does the EEG readout work again on new people?
2. Does EEG carry something the skin sensor does not?
3. Is the readout following pain, or only what the person expected?

## Why not ds008349 (the 125-person set)
It does have skin data (76 people), but it cannot test this model. Each person gets only 9 heat periods, each lasting most of a minute and rated continuously. Our model reads a brief pulse. It stays useful for a different project on slow, lasting pain.

## Data
| | Main test: `osf.io/jw8rv` | Back-up: `osf.io/bsv86`, combined block |
|---|---|---|
| People | 48 | 51 |
| Laser pulses per person | about 160, two strengths | 60, three strengths |
| Same pulse has EEG, skin and rating | yes | yes |
| Extra | a cue before each pulse says "probably strong" or "probably weak" | reaction time to each pulse |
| Weak point | same lab as Munich | same lab; people speak the rating 1-3 s after the pulse, inside the skin window |
| Size | about 30 GB | 4.5 GB |
| Papers | Nickel et al. 2022, PNAS | Tiemann et al. 2018, Nature Communications |

The two sets are scored separately and never merged. Both come from the lab that recorded Munich, so this tests **new people and new experiments, not a new lab**. The EEG model was never trained on any data from that lab, but the skin rule below was chosen on Munich.

## Frozen before opening
- **EEG model:** unchanged, `frozen/net.pt`, six sensors. No retraining.
- **Skin value:** highest value 1-4 s after the pulse minus the mean of the second before it.
- **Combination:** each signal divided by its own spread over the pulses so far, then added with equal weight. It uses no ratings and nothing from the future. On Munich it scored 0.282; the other seven live versions scored 0.266-0.279 (`fusion_design.py`).
- **Calibration:** the first 10 pulses of the first run, never scored. Later runs of the same person continue without a new calibration.
- **Same pulses for every score.** A pulse counts only if it has a rating, a known strength and both signals. A person needs at least 20 such pulses. No pulse is removed for bad signal.
- **No one is removed for a flat skin signal** (mean rise below 0.05 uS over the 10 calibration pulses). The original authors removed 17 of 48 for this. A real device cannot, so the main result keeps everyone. The result without them is reported beside it.

## Score
As before: per person, correlation of prediction and rating after removing laser strength and pulse number; 95% interval from resampling people. In `jw8rv`, the cue and the run are removed as well: each of the four strength-cue combinations gets its own average.

## Pass marks
Chance of passing is estimated from Munich first sessions, drawing 48 people at a time.

| | Claim, on `jw8rv` | Pass if | Chance if people are like Munich's |
|---|---|---|---|
| **S1 (main)** | EEG follows felt pain beyond laser strength and cue | mean >= 0.10 and lower bound > 0.05 | about 99% |
| **S2 (main)** | EEG still follows pain after the skin signal is removed | lower bound > 0.05 | about 99% |
| S3 | EEG + skin beats EEG | lower bound of the difference > 0 | about 97% |
| S4 | EEG + skin beats skin | lower bound of the difference > 0 | **about 26%** |

S4 matters to anyone building a product, but 48 people are too few to settle it. The expected gain is only 0.025. We report the number and its interval, and a miss will not be read as "EEG adds nothing".

The chances ignore two differences that pull in opposite directions: twice as many pulses per person (easier), and two strengths plus a cue to remove (harder).

## Reported without a pass mark
1. **Expectation:** for equal laser strength, how much does the "probably strong" cue move the rating, the EEG score and the skin score?
2. **Alertness (`bsv86`):** S1 again after also removing reaction time. If the score collapses, it was mostly alertness.
3. S1-S4 repeated on `bsv86`, with the speaking problem stated next to every number.
4. Shuffled ratings (should be about 0), equal-strength pairs, blinks removed.
5. People with a flat skin signal, judged on the first 10 pulses. On Munich that was 31% of sessions, with EEG 0.17, skin 0.14 and both 0.18.

## What I have already seen
From `jw8rv`: the documentation, one event list (`sub-01`, run 1) and one rating in it. From `bsv86`: the trigger table and three marker lists for `vp40`, with ratings hidden. Plus the averages printed in both papers. Signals without ratings: four recordings while testing the extraction, then the quality check on everyone.

## Checked before opening
- `skin_test.py rehearse` runs the same code on Munich session 1 and gives the numbers the plan was based on (EEG 0.215, skin 0.271, both 0.297).
- The cue and reaction-time parts were run on four trial recordings with invented ratings.
- `skin_test.py quality` reads signals only. Its output is in `results/skin_quality.txt`.

## Terms
`jw8rv` is CC BY-NC-SA: non-commercial only, shared under the same terms. Its authors ask to be emailed before any publication that uses it. `bsv86` is public and the paper points to it, but it states **no licence**. We can analyse it, but we should not republish its recordings or a replay of one person, and should ask the authors before using it beyond a portfolio.
