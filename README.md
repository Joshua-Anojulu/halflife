# Halflife

Flashcard apps treat every card as its own little island. A course is not like that. If the chain rule has faded, you will miss the questions built on top of it, and the app will blame the wrong card. Halflife writes a course down as a map of what you need before what, lets a topic fade faster when the things under it have faded, and then tests whether that map is worth having.

The test was built so that it could come back negative, and twice it did. For predicting whether a student will get an item right, the map helps: on students the model had never seen, the error fell from 0.146 to 0.111, and given students with no such effect in them at all the model reported almost none back, 0.03 where the truth was 0. For deciding what to review next, the map changes nothing, unless you are short of time, and then it roughly doubles how much stays in memory. And the map is shallower than it sounds. The effect reaches one step down the graph and stops there, so I measured what that costs instead of leaving it as an assumption.

![Two charts. Left: the coupling strength the model reports, against the strength that was really in the simulated data. It reports 0.03 when the data holds none, then 0.20, 0.54 and 0.82 as the true strength goes 0.4, 0.8, 1.2, every point below the dashed line that marks an exact fit. Right: mean absolute error on students the model never saw. The two lines start together at 0.157 and 0.156 where there is no coupling; from there the line for the model that uses the prerequisite map falls to 0.110 while the line for the model that treats items as independent only reaches 0.143.](docs/recovery.png)

Left: the estimate errs in the safe direction. It does not invent an effect that is absent, and it understates one that is there. Right: where the effect is real, using the map takes about a quarter off the error. Where it is not, the two models are the same. Being able to show that second thing is the point of the whole study.

Everything here is simulated. No real student has used it. The whole study reruns from one command, and there is a page that draws the course and colours it by predicted recall:

```bash
pip install -r requirements.txt
pytest -q                 # 24 tests, about 15 seconds
python study.py           # the whole study, about two minutes, prints every table below
python study.py --quick   # a smaller version, about thirty seconds
python -m http.server 8000   # then open http://localhost:8000/web/index.html
```

![A browser showing the Halflife page, after the button marked "Neglect partial derivatives" has been pressed. A line of text reads: neglecting partial derivatives dragged 7 other concepts down, none of which were practised any less than before, 22 further down the same chains did not move at all, the coupling reaches one step and stops there. Below it the 52 concepts of the course are drawn as boxes joined by curved arrows. Partial derivatives is outlined in black, seven red arrows run from it to seven boxes drawn in red with a dashed outline, and everything below those seven is untouched. A table at the foot lists the seven with their recall before and after, 0.86 down to 0.41 at the top of the list.](docs/graph.png)

## The model

Settles and Meeder (ACL 2016) predict a memory half-life from the practice history, `h = 2 ** (theta . x)`, with recall decaying as `p = 2 ** (-delta / h)`. The features are a bias, the square roots of the right and wrong answers so far, and the logs of the times seen and of the days known. The extension here is one scalar:

```
h_eff(i) = h(i) * product over prerequisites j of p(j) ** gamma
```

`gamma = 0` gives back the base model exactly, so the extension is nested inside the thing it is compared against. The comparison is then honest by construction, and a gamma near zero is a real null result rather than a failure.

The product runs over a concept's **own** prerequisites, and `p(j)` is the prerequisite's own recall, not its coupled one. So the effect reaches one step down the graph and no further. On the page, neglecting partial derivatives for three weeks drags its seven direct dependents from 0.86 predicted recall to 0.42, and leaves the 22 concepts below them exactly where they were. Section 3 measures what that one-step limit costs.

## What the study asks

Simulating students with the coupling built in and then reporting that a coupled model wins would prove nothing except that the code runs. So the experiment sweeps the **true** coupling strength, including zero, and asks whether the fit finds what was really there.

### 1. The fit recovers a coupling it was never told about

60 simulated students per cell, 5 trials, scored on held-out students. The split is on students, never on reviews, so no student's early answers train a model that is then tested on their later ones.

| True gamma | Fitted gamma | Held-out MAE, base to coupled | Held-out AUC, base to coupled |
| --- | --- | --- | --- |
| 0.0 | **0.028** (sd 0.009) | 0.1575 to 0.1558 | 0.9710 to 0.9710 |
| 0.4 | 0.200 (sd 0.012) | 0.1498 to 0.1267 | 0.9750 to 0.9813 |
| 0.8 | 0.542 (sd 0.023) | 0.1463 to 0.1106 | 0.9762 to 0.9863 |
| 1.2 | 0.823 (sd 0.079) | 0.1426 to 0.1094 | 0.9781 to 0.9871 |

The null row is the important one. With no coupling in the data the fit returns 0.028, and the coupled model's held-out error is level with the base model's.

The estimates are **attenuated**: a true 0.8 reads as 0.54. I used to write that down to noise in the prerequisite recall fed to the fit, which was wrong. That number is exact in this code, so noise in it cannot bias anything. The half-life model is the culprit: five features cannot express a half-life that differs per student and per concept, and what the features miss is absorbed out of gamma. Hand the fit the true half-lives and leave it only gamma to find, and the bias is gone (40 students, seed 5):

| True gamma | Fitted, half-life from the features | Fitted, half-life given |
| --- | --- | --- |
| 0.0 | 0.016 | -0.006 |
| 0.4 | 0.212 | **0.397** |
| 0.8 | 0.539 | **0.811** |
| 1.2 | 0.790 | **1.217** |

So the coupling term itself is close to unbiased. The attenuation reported above is the price of predicting the half-life rather than knowing it, and better features would shrink it. `model/hlr.py: fit_gamma_alone` is the one-parameter fit, and `test_the_half_life_model_is_what_attenuates_the_coupling` holds the finding in place.

### 2. A correction to the published loss, and why it matters here

The original loss has a term penalising the gap between the predicted half-life and the one an observation implies. Settles and Meeder fit on **session recall**, a proportion over several items, so the implied half-life is a real quantity. A single review is **binary**: the implied half-life of a correct answer is unbounded and of a wrong answer is zero, so after clamping the term is almost pure noise.

Left switched on it stops the coupling estimate from tracking the truth. `alpha` weights the term, and the study sweeps it rather than testing one value, because "0 beats 1" would leave open that something in between beats both. 40 simulated students, seed 5:

| True gamma | alpha 0 | alpha 0.1 | alpha 1 | alpha 5 |
| --- | --- | --- | --- | --- |
| 0.0 | 0.016 | 0.063 | 0.048 | 0.039 |
| 0.4 | 0.212 | 0.216 | 0.192 | 0.182 |
| 0.8 | **0.539** | 0.234 | 0.212 | 0.202 |
| 1.2 | **0.790** | 0.216 | 0.194 | 0.185 |

At every weight above zero the last three rows collapse onto each other, so the model cannot tell a coupling of 0.4 from one of 1.2 and is blind to the thing it was built to measure. `alpha` therefore defaults to 0 for binary outcomes, and the reason sits in the docstring of `fit`. Two tests hold it there. Putting the default back to 1 fails `test_gamma_is_recovered_when_the_coupling_is_real`, and wiring the term in unconditionally fails `test_the_half_life_term_hides_the_coupling`. I broke it both ways on purpose to check.

### 3. How far the coupling reaches, and what the limit costs

One step is an assumption, not a finding, so the study tests it. The generated truth is run two ways at the same settings. **One step**: a concept is dragged down by the recall its direct prerequisites would have on their own, which is the form the model assumes. **The whole chain**: a prerequisite's recall is itself already dragged down by its own prerequisites, all the way to the root, which the model cannot represent. The model is identical in both. 30 simulated students, seed 777.

![Two charts. Left: bars for the cut in held-out error at each true coupling strength, one bar for a truth that stops at one step and one for a truth that runs the whole chain. The pairs are nearly equal: 1 and 1 percent at strength 0, then 20 against 19, 27 against 25, and 28 against 26. Right: fitted coupling strength against true strength. The line for the one-step truth stays below the dashed line of an exact fit and ends at 0.82 for a true 1.2. The line for the whole-chain truth shoots above it and ends at 1.84.](docs/depth.png)

| True gamma | Truth | Fitted gamma | Held-out MAE, base to coupled | Error cut |
| --- | --- | --- | --- | --- |
| 0.0 | one step | 0.027 | 0.1638 to 0.1615 | 1.4% |
| 0.4 | one step | 0.198 | 0.1569 to 0.1252 | 20.2% |
| 0.8 | one step | 0.542 | 0.1505 to 0.1102 | 26.8% |
| 1.2 | one step | 0.819 | 0.1442 to 0.1041 | 27.8% |
| 0.0 | whole chain | 0.027 | 0.1638 to 0.1615 | 1.4% |
| 0.4 | whole chain | 0.217 | 0.1431 to 0.1163 | 18.8% |
| 0.8 | whole chain | **1.474** | 0.1345 to 0.1014 | 24.6% |
| 1.2 | whole chain | **1.836** | 0.1311 to 0.0970 | 26.0% |

Two things, and they point opposite ways.

The good one: as a predictor, one step is nearly enough. When the truth runs the whole chain, the one-step rule still takes 25 to 26 per cent off the held-out error, against 27 to 28 per cent when the truth matches it exactly. Most of what a deeper rule could win is already won by looking one step down.

The bad one: as a measurement, one step breaks. A true 0.8 comes back as 1.47 and a true 1.2 as 1.84, both far above the truth, because the single scalar is made to stand in for a whole chain of multiplications. So a fitted gamma from real data would say something about how strongly prerequisites matter only if memory really does stop at one step. If it does not, the number is not interpretable, and the honest reading of the table in section 1 is that it recovers a one-step world and nothing more.

A recursive coupling is the obvious next model and this repository does not have one. What it has is the measurement of what the simple version misses, which is what I would want to know before writing the recursive one.

### 4. Scheduling: a negative result, then a positive one

The half-life planner beats the published baselines clearly. Reviews a day needed to hold mean recall at or above 0.8 for 30 days, median over 8 simulated students:

| Scheduler | gamma 0.0 | gamma 0.8 |
| --- | --- | --- |
| Half-life, no coupling | **25.5** | **35.5** |
| Half-life, coupled | 25.5 | 36.5 |
| Half-life, prerequisite first | 25.5 | 40.5 |
| Leitner | 38.0 | 50.0 |
| SM-2 | 42.5 | 46.5, held for 6 of 8 |
| Fixed interval | 42.5 | 51.0, held for 3 of 8 |

Where a scheduler failed some students even at the 60-a-day ceiling, its median counts only the students it did hold, so its figure is better than it deserves. That applies to SM-2 and to the fixed interval at gamma 0.8.

But **the coupling does not help here.** Coupled and uncoupled land within one review a day of each other, and the sign of the gap flips with gamma, so it is noise. The obvious fix, reviewing the prerequisite first because it lifts everything resting on it, is **worse** than both: 40.5 against 35.5.

That is worth understanding rather than burying. A scheduler with enough budget to hold everything above target keeps prerequisites fresh as a side effect, so the coupling term sits near 1 and knowing about it changes nothing. The negative result is a consequence of the schedule working.

Starve the budget and it reverses. Mean recall held over 30 days at 15 reviews a day, a budget too small to keep everything up, mean over 6 students:

| True gamma | No coupling | Coupled | Prerequisite first |
| --- | --- | --- | --- |
| 0.0 | 0.538 | 0.538 | 0.538 |
| 0.4 | 0.196 | **0.362** | 0.112 |
| 0.8 | 0.124 | **0.255** | 0.088 |
| 1.2 | 0.089 | **0.229** | 0.074 |

Under scarcity the coupled planner roughly doubles the recall held, and at gamma 0 it is identical to the uncoupled one, exactly as it must be. The same holds at 8 and at 25 reviews a day; `study.py` prints all three columns.

So the finding is conditional and the condition is stated: **the map helps prediction always, and helps scheduling only when you cannot review everything.** That is the realistic case for a student in a 52-concept course the week before an exam.

## The scheduling policy, and why it is not "review what you forgot"

Under this memory model a review multiplies the half-life by `g` when answered correctly and divides by `g` when answered wrongly, so the expected change in log half-life is `(2p - 1) * log(g)`. Reviewing an item whose recall has already fallen below one half is expected to make it **worse**, because the wrong answer is the likely one.

So the planner takes the item closest to slipping from above, not the one most forgotten. If everything has already slipped it takes the one most likely to come back. Finding this mattered: an earlier version chased the most-forgotten item and lost to SM-2.

## What is where

```
data/concepts/calc3.json    52 multivariable calculus concepts, 70 prerequisite edges
model/hlr.py                half-life regression, the coupling term, the gamma-only fit
model/simulate.py           students with a known decay model, one step deep or the whole chain
model/baselines.py          SM-2, Leitner boxes, fixed intervals
schedule/planner.py         the policy, the 30-day run, the budget search
study.py                    every table above, printed in the order they appear here
web/index.html              the course graph, and what neglecting one concept moves
tests/test_model.py         24 tests, including every negative result
tools/figure.py             draws docs/recovery.png and docs/depth.png from results.json
```

Python 3.11 or newer: `model/hlr.py` uses `math.exp2`. The study writes `results.json`, which the figure script reads, so the pictures above cannot drift away from the numbers. `tools/figure.py` needs matplotlib, which nothing else here does, so it sits in `requirements-figures.txt` on its own. `.github/workflows/check.yml` runs the tests, the small study and the figure script on every push to main and on every pull request.

## What this does not show

- **Every number here is from simulation, not from students.** The Duolingo half-life regression dataset, 13 million practice records released with the paper, is the right next step and this repository does not use it. Simulation answers a question real data cannot, which is whether the fit recovers a known coupling. It cannot tell you that human memory works this way, and nothing here claims it does.
- **The generative model and the fitted model share a functional form**, except in section 3, where they deliberately do not. Recovery under matched form is the weakest version of the test. Real data would be a much harder one.
- **The prerequisite graph is a teaching judgement.** 52 concepts and 70 edges written by hand from the Stewart chapter 12 to 14 sequence. Reasonable people would draw different edges.
- **The coupling reaches one step.** Section 3 measures what that costs on simulated data. Whether a deeper rule fits real data better is untested, and no recursive model is implemented here.
- **The simulated student is simple.** One half-life per concept, a fixed growth factor, no interference between similar concepts, no sleep, no time of day, no motivation.
- **The budget search assumes recall rises with the budget.** It binary-searches on that assumption. `test_more_reviews_never_hurt` checks it at two budgets, not everywhere.
- **The scheduling comparison gives every scheduler the same budget.** A real student's budget varies, and SM-2 in Anki is tuned differently from the published constants used here.
- **The half-lives on the page are illustrative, not fitted.** They are set from a concept's depth in the graph so that the page has something to show. The fitted numbers are the ones in the tables.

## Originality note

I have prior work in test preparation: **GrindSAT**, an SAT preparation site. This project shares no code, no data and no subject matter with it. The overlap is the category "study tool" and nothing else, and I would rather say so here than have anyone wonder. The repository was created after the STEM2Connect hacking period opened on 11 October 2026; its first commit is dated 2 November 2026.

## How it was built

I chose the problem and decided what the study had to ask. Claude wrote `model/`, `schedule/`, `study.py`, `web/`, the tests, the concept graph and this README, and did the earlier specification and architecture planning. Four things in here came out of running the experiment rather than out of the plan, and all four are written up above: dropping the half-life term for binary outcomes, the scheduling policy that does not chase forgotten items, the finding that the coupling helps scheduling only under scarcity, and the two-sided result about the depth of the coupling. The negative results are here because they are what the numbers said.

## Credits

Burr Settles and Brendan Meeder, "A Trainable Spaced Repetition Model for Language Learning", ACL 2016, for half-life regression. Piotr Wozniak's SuperMemo 2 for the SM-2 baseline constants. Sebastian Leitner for the box system. Concept sequence from the standard multivariable calculus ordering as presented in Stewart.
