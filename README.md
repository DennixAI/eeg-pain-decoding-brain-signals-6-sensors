# Pain readout from six EEG sensors

**Two laser pulses have the same strength, but one hurts more. Can six EEG sensors tell which, on people and in a lab the model has never seen?**

**Yes, modestly.** On 165 new people the model ranked the more painful of two equal pulses higher **58%** of the time (chance is 50%). The link with felt pain, once laser strength is removed, was **0.217 [0.194, 0.241]**. The pass mark was 0.10. A second locked test on 99 more people gave 62% and 58%, and showed that **EEG plus a finger skin sensor beats either one alone**.

![Munich test](results/fig1_munich.png)

## The test
The model, the rules and the pass marks were committed (`5428481`) before any Munich rating was opened. The test ran once (`results/MUNICH_OPENED`).

| Claim | Result | Verdict |
|---|---|---|
| **H1** Six sensors follow felt pain beyond laser strength | 0.217 [0.194, 0.241] | **pass** |
| H2 Six sensors are as good as 27 (linear model) | -0.006 [-0.017, 0.005] | pass |
| H3 Timing alignment helps (linear model) | +0.048 [0.032, 0.065] | pass, but see below |
| H4 The transformer beats the linear model | +0.038 [0.028, 0.049] | pass |
| H5 A person's own rated session helps a month later | +0.001 [-0.011, 0.012] | **fail** |

Controls: shuffled ratings 0.000; blinks also removed 0.199; skin response also removed 0.177; session 1 0.215, session 2 0.218; 90% of people above zero.

## What I learned
1. **Where the sensors sit matters more than how many.** Fz, Cz, Pz, Oz and the two temples match 27 electrodes. Six on the sides of the head, as in glasses, drop from 0.179 to 0.049.
2. **A finger sensor does as well as EEG, and both together do best.** Skin response scored 0.249, EEG 0.217, both 0.290. I noticed this after opening the results, so I tested it again on new people (next section).
3. **H3 passed for a different reason than I expected.** The gain came from lining up the *training* labs, whose triggers differ by up to 0.1 s. Calibrating on the new person added nothing in Munich (-0.002 [-0.015, 0.012], checked afterwards), where timing was already right.
4. **Nothing personal carried over a month.** The shared model was as good as one nudged with the person's own ratings.

![Sensor sets](results/fig2_sensors.png)

## Second test: EEG plus skin
Rules, pass marks and code were committed (`84523b5`) before opening the ratings ([PROTOCOL_SKIN.md](PROTOCOL_SKIN.md)). The EEG model is unchanged. Skin is added with one fixed formula.

![EEG, skin and both](results/fig3_skin.png)

| Claim | 48 people (decides) | 51 people (back-up) |
|---|---|---|
| **S1** EEG follows felt pain beyond laser strength (and cue) | 0.335 [0.278, 0.393] pass | 0.198 [0.151, 0.245] pass |
| **S2** EEG still does once skin is removed | 0.274 [0.222, 0.327] pass | 0.171 [0.125, 0.217] pass |
| S3 Both minus EEG | +0.051 [0.023, 0.078] pass | +0.070 [0.032, 0.108] pass |
| S4 Both minus skin | +0.079 [0.048, 0.111] pass | +0.064 [0.024, 0.106] pass |
| Equal-strength pairs: EEG / skin / both | 62% / 61% / 64% | 58% / 58% / 60% |

- **Not just expectation.** A "probably strong" cue raised ratings by 0.29 of a person's own spread at equal laser strength. The EEG score moved 0.04 [-0.01, 0.08] and skin 0.12 [0.08, 0.17]. So the EEG score also misses the part of the rating that the cue adds.
- **Partly alertness.** In the back-up study, reaction time alone tracked pain at 0.33, better than EEG on the same pulses (0.19). With reaction time removed, EEG kept 0.14.
- **Controls:** shuffled ratings 0.00 in both. Removing slow drifts changes little (0.334 and 0.184, checked afterwards).
- **Weak points:** same lab as Munich. In the back-up study people said the rating 1-3 s after the pulse, inside the skin window. The EEG score there also follows the *next* pulse's rating (0.15). Ratings are not attached to the wrong pulse: they do not follow the previous pulse's laser strength (-0.03). I have no tested explanation.
- **Saving error:** the test printed and logged every number, then crashed while writing the JSON file. `skin_posthoc.py` rewrote it and checks that it is identical to `results/skin_log.txt`.

## Why the score is modest
Checked after both tests (`diagnose.py`), on the training experiments with the tested lab held out. Average of three runs each.

| Change | Score | Difference from the current model (0.288) |
|---|---|---|
| EEGNet, 1,081 parameters | 0.292 | +0.005 [-0.003, 0.012] |
| CNN without transformer, 23,585 | 0.292 | +0.005 [-0.003, 0.012] |
| Transformer 22 times bigger, 712,705 | 0.290 | +0.003 [-0.004, 0.010] |
| Trained only on what laser strength does not explain | 0.252 | -0.035 [-0.048, -0.024] |
| Munich's 165 people added to training | 0.296 | +0.008 [-0.004, 0.020] |
| Trained on other people from the same labs | 0.304 | +0.017 [0.008, 0.025] |
| 10% / 25% / 50% of the people | 0.242 / 0.251 / 0.265 | -0.045 / -0.037 / -0.023 |

The design hardly matters, and more data of the same kind adds little. Every design saw the same input (six sensors, 1 s, 1-30 Hz), so this says nothing about other inputs.

## Method
- **Training:** seven open laser-pain experiments, 548 people, 23,468 rated pulses. People whose recording and ratings did not match were left out. Nine experiments were loaded, but two (ds005284, ds005289) have at most 16 rated pulses per person, under the minimum of 18, so nobody from them was used. The frozen protocol says nine; that was my mistake and changes no score.
- **Test:** PainLabMunich, 165 people, 327 sessions about a month apart, 22,867 scored pulses. Raw EEG, with no cleaning and nothing excluded for bad signal.
- **Input:** 2.5 s around each pulse, 1-30 Hz, six sensors referenced to their own average. The first 10 pulses, without their ratings, set timing, offset and gain. They are never scored.
- **Model:** two convolutions and a two-layer transformer, 32,065 parameters, average of five runs. Baseline: ridge regression.
- **Score:** per session, correlation of prediction and rating after removing laser strength and pulse number; averaged per person, then over people. Intervals resample people.
- **Choices made on training data only:** nine sensor sets plus three close variants of the chosen one, one network design, and six strengths for H5. Development scores with the test lab held out: transformer 0.289, linear 0.258.

## What this does not show
- It is not a pain meter. It follows one person's ups and downs, not who hurts more.
- Part of it is alertness (see the second test). Surprise is not ruled out.
- All three test studies come from one lab. Training used none of its data.
- Healthy adults and brief laser pulses only. No patients, children or lasting pain.
- It has to be told when a pulse happens. It does not detect pain on its own.
- The six sensors came from a lab cap with gel. A dry headset was not tested.
- The link between EEG and pain within a person was [already known](https://pmc.ncbi.nlm.nih.gov/articles/PMC13475984/). This work adds few sensors, unseen labs and a live readout.

## Run it
```bash
python prep_train.py                   # training data -> data/train.npz (set PAIN_DATA to the OpenNeuro folder)
python develop.py; python freeze.py    # development scores, linear weights
python net.py                          # transformer (written for a Kaggle GPU, 5 minutes)
python munich_extract.py               # downloads 79 GB piece by piece (written for Kaggle, 34 minutes)
python munich_test.py quality          # signals only
python munich_test.py open             # the test; refuses to run twice
python skin_extract.py                 # second test: downloads 35 GB piece by piece (written for Kaggle)
python skin_test.py quality; python skin_test.py open; python skin_posthoc.py
python posthoc.py; python figures.py; python build_page.py
python check_live.py                   # live readout = offline result
```
`live.py` is the streaming version: push samples, mark a pulse, get an answer 1.5 s later (about 4 ms of computing). `results/report.html` replays one person.

Needs numpy, scipy, torch, pandas (training data) and matplotlib (figures).

## Data and licences
Training and replay: OpenNeuro ds005280, 284, 285, 286, 289, 291, 292, 293, 473 (CC0).
Test: [OSF z2h86](https://osf.io/z2h86), Tiemann et al., [doi](https://doi.org/10.1097/j.pain.0000000000003571). Its licence file says CC BY-NC-ND 4.0 while its description file says CC BY 4.0. I followed the stricter one, so no Munich signals are in this repo.
Second test: [OSF jw8rv](https://osf.io/jw8rv/), Nickel et al. 2022 (CC BY-NC-SA; the authors ask for an email before publication), and [OSF bsv86](https://osf.io/bsv86/), Tiemann et al. 2018 (no licence stated). No signals from either are in this repo.
