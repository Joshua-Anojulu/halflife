# Halflife

Flashcard apps treat every card as its own little island. A course is not like that. If the chain rule has faded, you will miss the questions built on top of it, and the app will blame the wrong card. Halflife writes a course down as a map of what you need before what, lets a topic fade faster when the things under it have faded, and then tests whether that map is worth having.

The test was built so that it could come back negative, and on one of the two questions it did. For predicting whether a student will get an item right, the map helps: on students the model had never seen, the error fell from 0.146 to 0.111. Given students with no such effect in them at all, the model reported almost none back, 0.03 where the truth was 0, and predicted no better than the plain model. For deciding what to review next, the map changes nothing, unless you are short of time, and then it roughly doubles how much stays in memory.

![Two charts. Left: the coupling strength the model reports, against the strength that was really in the simulated data. It reports 0.03 when the data holds none, then 0.20, 0.54 and 0.82 as the true strength goes 0.4, 0.8, 1.2, every point below the dashed line that marks an exact fit. Right: mean absolute error on students the model never saw. The two lines start together at 0.157 and 0.156 where there is no coupling; from there the line for the model that uses the prerequisite map falls to 0.110 while the line for the model that treats items as independent only reaches 0.143.](docs/recovery.png)

Left: the estimate errs in the safe direction. It does not invent an effect that is absent, and it understates one that is there. Right: where the effect is real, using the map takes about a quarter off the error. Where it is not, the two models are the same. Being able to show that second thing is the point of the whole study.

Everything here is simulated. No real student has used it. The whole study reruns from one command, and there is a page that draws the course and colours it by predicted recall:

```bash
pip install -r requirements.txt
pytest -q                 # 21 tests, about 5 seconds
python study.py           # the whole study, about two minutes, prints every table below
python study.py --quick   # a smaller version, about twenty seconds
python -m http.server 8000   # then open http://localhost:8000/web/index.html
```

![A browser showing the Halflife page. At the top, a slider reading 21 days since the selected concept was practised, a coupling slider at 0.8, a dropdown holding "Chain rule for several variables", and a button reading "Neglect the chain rule for 3 weeks". Under them a line of text: predicted recall 0.01 after 21 days, own half-life 5.4 days, effective 3.3 days. Below that, the 52 concepts of the course drawn as a graph of boxes joined by curved arrows, each box coloured green, yellow or red by its predicted recall, with the chain rule box outlined in black.](docs/graph.png)

## The model

Settles and Meeder (ACL 2016) predict a memory half-life from the practice history, `h = 2 ** (theta . x)`, with recall decaying as `p = 2 ** (-delta / h)`. The features are a bias, the square roots of the right and wrong answers so far, and the logs of the times seen and of the days known. The extension here is one scalar:

```
h_eff(i) = h(i) * product over prerequisites j of p(j) ** gamma
```

`gamma = 0` gives back the base model exactly, so the extension is nested inside the thing it is compared against. The comparison is then honest by construction, and a gamma near zero is a real null result rather than a failure.

The product runs over a concept's **own** prerequisites, and `p(j)` is the prerequisite's own recall, not its coupled one. So the effect reaches one step down the graph and no further. On the page, neglecting the chain rule for three weeks takes implicit differentiation from the 0.63 its own history implies down to 0.02 predicted, and it does the same to chain rule tree diagrams. Those are the chain rule's two direct dependents, and nothing deeper moves. Making the coupling recursive would be a different model, and I have not tested one.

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

The estimates are **attenuated**: a true 0.8 reads as 0.54. That is expected and it is not hidden. The prerequisite recall fed into the fit is itself an estimate, and regressing on a noisy covariate pulls its coefficient toward zero. The claim is that the estimate tracks the truth and vanishes at zero, not that it is unbiased.

### 2. A correction to the published loss, and why it matters here

The original loss has a term penalising the gap between the predicted half-life and the one an observation implies. Settles and Meeder fit on **session recall**, a proportion over several items, so the implied half-life is a real quantity. A single review is **binary**: the implied half-life of a correct answer is unbounded and of a wrong answer is zero, so after clamping the term is almost pure noise.

Left switched on it stops the coupling estimate from tracking the truth. Measured on 40 simulated students, seed 5, at `alpha = 1` against the `alpha = 0` default:

| True gamma | Fitted with the half-life term | Fitted without it |
| --- | --- | --- |
| 0.0 | 0.048 | 0.016 |
| 0.4 | 0.192 | 0.212 |
| 0.8 | 0.212 | **0.539** |
| 1.2 | 0.194 | **0.790** |

With the term on, a true coupling of 1.2 reads slightly lower than one of 0.8, so the model cannot tell them apart. I tried `alpha` from 0.02 to 5 and the picture does not change: every value above zero flattens the last two rows. So `alpha` defaults to 0 for binary outcomes, and the reason sits in the docstring of `fit`. Two tests hold it there. Putting the default back to 1 fails `test_gamma_is_recovered_when_the_coupling_is_real`, and wiring the term in unconditionally fails `test_the_half_life_term_hides_the_coupling`. I broke it both ways on purpose to check.

### 3. Scheduling: a negative result, then a positive one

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
model/hlr.py                half-life regression and the coupling term
model/simulate.py           students with a known decay model, so there is ground truth
model/baselines.py          SM-2, Leitner boxes, fixed intervals
schedule/planner.py         the policy, the 30-day run, the budget search
study.py                    recovery, the budget comparison, scarcity, the alpha ablation
web/index.html              the graph, coloured by predicted recall
tests/test_model.py         21 tests, including both the positive and the negative result
tools/figure.py             draws docs/recovery.png from results.json, needs matplotlib
```

Python 3.11 or newer: `model/hlr.py` uses `math.exp2`. The study writes `results.json`, which the figure script reads, so the picture at the top cannot drift away from the numbers. `.github/workflows/check.yml` runs the tests and the small study on every push to main and on every pull request.

## What this does not show

- **Every number here is from simulation, not from students.** The Duolingo half-life regression dataset, 13 million practice records released with the paper, is the right next step and this repository does not use it. Simulation answers a question real data cannot, which is whether the fit recovers a known coupling. It cannot tell you that human memory works this way, and nothing here claims it does.
- **The generative model and the fitted model share a functional form.** Recovery under matched form is the weakest version of the test. Real data would be a much harder one.
- **The prerequisite graph is a teaching judgement.** 52 concepts and 70 edges written by hand from the Stewart chapter 12 to 14 sequence. Reasonable people would draw different edges.
- **The coupling reaches one step, not the whole chain.** Whether a deeper rule would fit real data better is untested.
- **The simulated student is simple.** One half-life per concept, a fixed growth factor, no interference between similar concepts, no sleep, no time of day, no motivation.
- **Attenuation is unquantified.** The estimates are biased low and the table above says by roughly how much at four points, but no correction is applied.
- **The budget search assumes recall rises with the budget.** It binary-searches on that assumption. `test_more_reviews_never_hurt` checks it at two budgets, not everywhere.
- **The scheduling comparison gives every scheduler the same budget.** A real student's budget varies, and SM-2 in Anki is tuned differently from the published constants used here.
- **The half-lives on the page are illustrative, not fitted.** They are set from a concept's depth in the graph so that the page has something to show. The fitted numbers are the ones in the tables.

## Originality note

I have prior work in test preparation: **GrindSAT**, an SAT preparation site. This project shares no code, no data and no subject matter with it. The overlap is the category "study tool" and nothing else, and I would rather say so here than have anyone wonder. The repository was created after the STEM2Connect hacking period opened on 11 October 2026; its first commit is dated 2 November 2026.

## How it was built

I chose the problem and decided what the study had to ask. Claude wrote `model/`, `schedule/`, `study.py`, `web/`, the tests, the concept graph and this README, and did the earlier specification and architecture planning. Three things in here came out of running the experiment rather than out of the plan, and all three are written up above: dropping the half-life term for binary outcomes, the scheduling policy that does not chase forgotten items, and the finding that the coupling helps scheduling only under scarcity. The negative results are here because they are what the numbers said.

## Credits

Burr Settles and Brendan Meeder, "A Trainable Spaced Repetition Model for Language Learning", ACL 2016, for half-life regression. Piotr Wozniak's SuperMemo 2 for the SM-2 baseline constants. Sebastian Leitner for the box system. Concept sequence from the standard multivariable calculus ordering as presented in Stewart.
