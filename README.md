# Decoding felt pain from EEG brain signals with six sensors

**Question:** two laser pulses have the same strength, but one hurts more. Can six EEG sensors tell which, in people and a lab the model has never seen?

**Answer: yes, but the signal is weak.** It picks the more painful pulse about **60%** of the time (chance is 50%). The result held in three pre-registered tests on 264 new people. Adding a finger skin sensor (skin conductance) does better than either signal alone.

![Munich test](results/fig1_munich.png)

## How it works
- **Input:** six scalp sensors (Fz, Cz, Pz, Oz, T7, T8), 1 s of EEG after each laser pulse, filtered to 1-30 Hz.
- **Calibration:** the first 10 pulses, without ratings, adjust for each person's timing and signal level. They are never scored.
- **Model:** two convolution layers + a two-layer transformer, 32,065 parameters, averaged over 5 runs ([net.py](net.py), weights in [frozen/](frozen/)).
- **Training:** 548 people from seven public OpenNeuro laser-pain experiments. About 5 minutes on one GPU.
- **Live use:** [live.py](live.py) streams samples and returns a score 1.5 s after each pulse.

## Results
The model and rules were committed before each test's ratings were opened, and each test ran once ([PROTOCOL.md](PROTOCOL.md), [PROTOCOL_SKIN.md](PROTOCOL_SKIN.md)).

| Test (new people) | Link with felt pain* | Picks the more painful of two equal pulses |
|---|---|---|
| Munich, 165 people | 0.22 [0.19, 0.24] | 58% |
| Cue study, 48 people | 0.34 [0.28, 0.39] | EEG 62% · skin 61% · **both 64%** |
| Alert study, 51 people | 0.20 [0.15, 0.25] | EEG 58% · skin 58% · **both 60%** |

\*Correlation with each person's ratings after removing laser strength; pass mark 0.10. Shuffled ratings give 0.00.

## What we learned
- **Sensor placement matters more than sensor count.** These six match 27 electrodes. Six placed where glasses would sit lose most of the signal.
- **EEG adds information beyond the skin sensor**, and the two combined beat either alone in both tests.
- **The score is not just expectation.** A "probably strong" warning raised ratings but barely moved the EEG score.
- **The model is not the bottleneck.** A tiny EEGNet, a CNN and a 22x bigger transformer all score the same, and more training data of the same kind barely helps.

## Limits
- It is not a pain meter. It tracks one person's ups and downs, not who hurts more.
- Part of the signal is alertness or surprise. In one test, reaction time alone predicted ratings better than the EEG did.
- All three test sets come from one lab, with healthy adults, brief laser pulses and gel EEG.

Full numbers, controls and known issues: **[RESULTS.md](RESULTS.md)**. Interactive replay: `results/report.html`.

## Run it
Needs numpy, scipy, torch, pandas and matplotlib. Download scripts were written for Kaggle.
```bash
python prep_train.py && python develop.py && python freeze.py && python net.py   # train
python munich_test.py open     # Munich test (after munich_extract.py)
python skin_test.py open       # EEG + skin test (after skin_extract.py)
python check_live.py           # live readout matches the offline result
```

## Data and licences
- Training: OpenNeuro ds005280, 284, 285, 286, 289, 291, 292, 293, 473 (CC0). Two of these (ds005284, ds005289) contributed nobody, because they have too few rated pulses per person.
- Tests: [OSF z2h86](https://osf.io/z2h86) (Tiemann et al.), [OSF jw8rv](https://osf.io/jw8rv/) (Nickel et al. 2022, CC BY-NC-SA) and [OSF bsv86](https://osf.io/bsv86/) (Tiemann et al. 2018).
- No EEG recordings are included in this repo.
