# Pain readout from six EEG sensors

**Two laser pulses have the same strength, but one hurts more. Can six EEG sensors tell which, on people and in a lab the model has never seen?**

**Yes, modestly.** On 165 new people the model ranked the more painful of two equal pulses higher **58%** of the time (chance is 50%). The link with felt pain, once laser strength is removed, was **0.217 [0.194, 0.241]**. The pass mark was 0.10.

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
2. **A finger sensor does at least as well as EEG.** Skin response scored 0.249, EEG 0.217, both together 0.290. I compared them after opening the results, so this is a lead, not a test.
3. **H3 passed for a different reason than I expected.** The gain came from lining up the *training* labs, whose triggers differ by up to 0.1 s. Calibrating on the new person added nothing in Munich (-0.002 [-0.015, 0.012], checked afterwards), where timing was already right.
4. **Nothing personal carried over a month.** The shared model was as good as one nudged with the person's own ratings.

![Sensor sets](results/fig2_sensors.png)

## Method
- **Training:** nine open laser-pain experiments, 548 people, 23,468 rated pulses. People whose recording and ratings did not match were left out.
- **Test:** PainLabMunich, 165 people, 327 sessions about a month apart, 22,867 scored pulses. Raw EEG, with no cleaning and nothing excluded for bad signal.
- **Input:** 2.5 s around each pulse, 1-30 Hz, six sensors referenced to their own average. The first 10 pulses, without their ratings, set timing, offset and gain. They are never scored.
- **Model:** two convolutions and a two-layer transformer, 32,065 parameters, average of five runs. Baseline: ridge regression.
- **Score:** per session, correlation of prediction and rating after removing laser strength and pulse number; averaged per person, then over people. Intervals resample people.
- **Choices made on training data only:** nine sensor sets plus three close variants of the chosen one, one network design, and six strengths for H5. Development scores with the test lab held out: transformer 0.289, linear 0.258.

## What this does not show
- It is not a pain meter. It follows one person's ups and downs, not who hurts more.
- It may partly be surprise or attention, which laser pulses also trigger.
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
python posthoc.py; python figures.py; python build_page.py
python check_live.py                   # live readout = offline result
```
`live.py` is the streaming version: push samples, mark a pulse, get an answer 1.5 s later (about 4 ms of computing). `results/report.html` replays one person.

Needs numpy, scipy, torch, pandas (training data) and matplotlib (figures).

## Data and licences
Training and replay: OpenNeuro ds005280, 284, 285, 286, 289, 291, 292, 293, 473 (CC0).
Test: [OSF z2h86](https://osf.io/z2h86), Tiemann et al., [doi](https://doi.org/10.1097/j.pain.0000000000003571). Its licence file says CC BY-NC-ND 4.0 while its description file says CC BY 4.0. I followed the stricter one, so no Munich signals are in this repo.
