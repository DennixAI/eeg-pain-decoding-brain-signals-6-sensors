# Frozen protocol: one test on the Munich pain data

Written 20 December 2026. At this point no Munich signal has been related to any rating.
What I have seen from Munich: the README, the questionnaire table header, and one recording's header and event list (`sub-159`, session 1, including its ratings).
Signals and ratings are extracted into separate files. The ratings stay closed until this file is committed.

## Question
Two laser pulses have the same strength, but one hurts more. Can six EEG sensors tell which, in a lab and on people the model has never seen?

## Frozen before the test
- **Training data:** nine open experiments (548 people, 23,468 pulses, ratings 0-10). Nothing from Munich.
- **Sensors:** Fz, Cz, Pz, Oz, T7, T8, re-referenced to their own average. Chosen on the training experiments; four six-sensor sets containing Cz, T7 and T8 scored within 0.004 of each other.
- **Input:** 2.5 s buffer around the pulse (`signal_steps.py`), so an answer exists 1.5 s after the pulse.
- **Calibration:** the first 10 pulses of each session, without their ratings. They set the timing shift, the offset and one gain. They are never scored.
- **Main model:** a compact convolution + transformer network (`net.py`, 32,065 parameters, average of 5 runs, `frozen/net.pt`). On the training experiments, tested on unseen lab groups, it scored 0.289 against 0.258 for the linear model.
- **Baseline:** ridge regression on the same six sensors (`model.py`, `frozen/linear.npz`). It is also used for H2, H3, H5 and the sensor map, because it can be refitted for every sensor set.
- **No cleaning and no exclusions for bad signal.** Munich is raw EEG, as a headset would deliver it. A session is scored if it has at least 20 rated pulses after calibration. If a sensor is missing, the session is dropped and counted.

## Score
Per session: correlation between prediction and rating after removing laser strength (4 levels) and pulse number from both. Average a person's sessions, then average people. 95% interval from resampling people (5,000 times).

## Pass marks
| | Claim | Pass if |
|---|---|---|
| **H1 (main)** | The transformer on six sensors follows felt pain beyond laser strength | mean >= 0.10 and lower bound > 0.05 |
| H2 | Six sensors are as good as 27 | lower bound of (six - 27) > -0.03 |
| H3 | Timing calibration from 10 unrated pulses helps | lower bound of (with - without) > 0 |
| H4 | The compact transformer beats the linear model | lower bound of (transformer - linear) > 0 |
| H5 | A person's own rated session helps one month later | lower bound of (own - shared) > 0 **and** of (own - someone else's) > 0 |

H1 decides the project. H2-H5 are separate answers and are reported whatever they say. They are not corrected for multiple testing.
H3 can fail for a good reason: if Munich's triggers are already well timed, there is nothing to correct.

H5 details: session 1 ratings (divided by 10) nudge the shared weights with strength 1000, chosen on the training experiments. Scored on session 2 only. "Someone else" is the next person in the list.

## Controls, always reported
1. Ratings shuffled within each session and laser strength (20 times): should be about 0. In the training data this holds for people with up to 4 laser levels (-0.003), but not for the 29 people in experiment 9 with 12-15 levels (+0.065), where laser strength is not fully removed. Munich has 4 levels.
2. Blinks: also remove the size of the signal at the forehead (log peak-to-peak of Fp1 and Fp2).
3. Skin: also remove the skin response (highest value 1-8 s after the pulse minus the mean of the second before). Report the skin response's own score too.
4. Same-laser pairs: how often the more painful of two equal-strength pulses is ranked higher (chance 50%).
5. "Not sure": refuse a pulse if any of the six sensors swings more than 150 uV between -0.2 and 1 s. Report how many are refused and the score of the rest.
6. Sensor map: the same score for every sensor set in `model.SETS`.

## Known limits
Healthy adults, brief laser pulses, one hand. Pain cannot be separated from surprise or attention in this data. The score is about ups and downs within one person, not about who hurts more.
