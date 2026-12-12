# Part 4b: Where the Score Comes From

**Series:** Action Operators in Generalized Reinforcement Learning
**Part:** 4b of 4 (supplement to [Part 4: The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md))
**Audience:** Readers who want to know how the operator's score rose from $0.645$ to $0.917$, and how much of that was the operator's doing.

An operator never works alone. Something has to turn a cell into numbers before the operator acts, and something has to turn the numbers back into a cell afterwards. This note follows the score through those stages and asks of each one: how much did you contribute?

Two numbers from [Part 4](./04-the-minimum-viable-experiment.md) §5 come up throughout, both measured on twenty gene pairs that no model saw in training. $\Delta r$ is the correlation between the predicted and the measured change in gene expression, and 1 is a perfect match. $e_p$ is the size of the error relative to the size of the real change, so lower is better. The rounds are numbered as in ssl-lab's [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md).

---

## 1. The First Meeting: a Tie, and a Stronger Rival

Round 3 was the first time the operator met real cells. It did not work alone. The model is a relay of three stages. An encoder turns a cell into a list of 256 numbers, its latent state. A transition moves that latent state from "before" to "after". A decoder turns the result back into gene expression. The operator is one way to build the middle stage. A transport flow, which learns a velocity for every point and lets cells drift along it, is another. Both were given the same encoder and the same decoder.

The rival was built differently. The conditional NB-VAE is a variational autoencoder that learns all of its parts together from scratch, and it describes sequencing counts with a negative binomial distribution, which is the "NB" in its name.

| Model | $\Delta r$ |
|---|---|
| Transport flow | 0.648 |
| **Action operator** | 0.645 |
| Conditional NB-VAE | **0.766** |

The operator and the flow came out level. Their difference is $-0.003$, and its interval runs from $-0.030$ to $+0.024$, so nothing separates them. The NB-VAE was clearly ahead: the operator trails it by $0.121$, with an interval from $0.014$ to $0.228$.

---

## 2. Why the Tie Told Us So Little

It is tempting to read something into that tie. The operator is linear and the flow can bend in any direction, so if they perform the same, perhaps the cells respond in a linear way, as the Koopman idea in Part 2 would have it. Before accepting that, ssl-lab asked a plainer question: could any transition have scored much better?

Think of two singers heard over a bad phone line. They may sound alike, and that says more about the line than about the singers. To find out how good the line was, ssl-lab swapped a perfect stand-in for each stage and measured how much of the score each real stage gives up. This is called a ceiling analysis, because it finds the best score that a stage could possibly reach.

| What is being measured | $\Delta r$ | Lost at this step |
|---|---|---|
| Everything perfect | 1.000 | |
| The real encoder, read out by a simple linear fit | 0.852 | 0.148 |
| The real encoder and the real decoder, with a perfect transition | 0.679 | 0.173 |
| All three real stages, with the flow as the transition | 0.648 | 0.031 |

The last step is where the operator works, and only $0.031$ was left to gain there. Even a transition that made no mistakes would have scored $0.679$. With so little room, a linear model and a curved one were bound to look the same, whichever was closer to the truth.

The table also shows where the score was going. The decoder alone lost $0.173$. The information was present in the latent state, since a simple linear fit could read it out at $0.852$, well above the NB-VAE. The decoder was not passing it on. §3 picks up that trail.

For GRL, this is the most useful habit to take from the early rounds. **Before giving an operator credit or blame for a score, check that a better operator could have changed it.**

---

## 3. Better Neighbors Made a Better Operator

The ceiling analysis had left a clear trail. The transition had almost nothing to give, and the decoder was losing the signal. The next rounds followed it.

**Round 10 found the symptom.** The decoder's predictions were off in the same way for every condition, like a scale that was not set to zero before weighing. The error was shared by all conditions, so it was not lost information. But each prediction was compared with real control cells, so the error ended up inside every predicted change.

**Round 11 found the cause.** The decoder predicts what share of a cell's molecules belongs to each of 5,000 genes, then multiplies by the cell's total count. That total had been counted over all the measured genes, which makes it about $3.2$ times too large for those 5,000. Counting it over the right genes was a change to a single quantity. It removed the error and lifted every model that uses the decoder.

**Round 12 let the encoder and the decoder learn together,** where earlier rounds had frozen the encoder and trained a decoder on top of it. The best score possible with a perfect transition rose from $0.865$ to $0.936$.

**Round 13 asked where that gain came from.** The encoder had been pretrained by JEPA before the joint training began. Starting from random weights instead did just as well, at $0.948$ and $0.961$ for two versions of the training, so the gain can be explained by learning together, with no need for the pretraining.

All this time the operator kept the same basic form, and it rose with the stages around it. On round 13's encoder, in round 16:

| Model | $\Delta r$ | $e_p$ |
|---|---|---|
| Best possible with a perfect transition | 0.961 | |
| Transport flow | 0.921 | 0.461 |
| Nonlinear field $dz/dt = v(z, c)$ | 0.921 | 0.430 |
| **Affine operator** $(I + M_p)z + b_p$ | **0.917** | 0.441 |
| Exponential operator $\exp(M_p)z + b_p$ | 0.916 | 0.441 |

In the third row, $v$ is a learned velocity, $z$ is the latent state and $c$ describes the perturbation. The operator that scored $0.645$ in round 3 now belongs to a family that scores $0.917$, and the gain came from the encoder and the decoder, just where the ceiling analysis had pointed.

Two other models help to place these numbers. The conditional NB-VAE improved too, to $0.939$ in $\Delta r$ and $0.455$ in $e_p$, after it was allowed to see which perturbation a cell had received and was given the corrected count. It has not been compared with these operators inside a single round. The other is the simplest model of all, and it has the best score.

---

## 4. The Model to Beat Is a Sum

Suppose you had no model at all. You have measured what gene $A$ does alone and what gene $B$ does alone, and someone asks about the two together. The natural guess is to add the two effects.

Round 7 scored that guess, and it beat every model the project had trained, with a $\Delta r$ of $0.961$. Round 8 looked at the size of the changes as well as their pattern, and the lead grew. The sum has a relative error of $0.29$, against $0.455$ for the conditional NB-VAE and $0.44$ for the best operator. Round 7b tried giving the models more freedom to combine two genes in ways other than adding, and that did not help.

Does this mean that genes do not interact? They do, and round 4 measured it on these same pairs. Adding is a good first guess because most of what a pair does, its two genes already do on their own. The interesting part is what remains, and it is hard to learn from 91 training pairs. A model that learns it imperfectly can do worse than one that leaves it out.

The result applies to these twenty pairs and to the 20 genes that respond most clearly in each, with the adding done on a logarithmic scale, $\log(1 + x)$ for $x$ counts per 10,000. For GRL it marks out the next step well. The value of learning how actions combine will show where there is much more to learn from than pairs that arrive all at once.

---

## 5. What Does the Operator's Form Contribute?

Part 2 makes a case for linear operators through Koopman theory: look at a complicated process through the right coordinates, and it becomes linear. Round 5 asked whether the encoder's coordinates are already of that kind. It fitted two maps from control cells to perturbed cells and compared how much of the response each explained. One was affine, which means it may stretch, turn and shift the cloud but never bend it. The other was free to bend. The freedom to bend explained only about $1.5\%$ more, at least in the part of the latent space that a few hundred cells are enough to measure. This also cleared up something from round 4. The generators there were large because the move was large, and it was still very nearly affine.

Round 16 then took the transition apart to see which piece does the work. It trained four versions, each adding one ingredient to the last:

1. an **affine map**, $z' = (I + M_p) z + b_p$, where $z'$ is the latent state after the action;
2. the same map written with the **exponential**, $z' = \exp(M_p) z + b_p$;
3. a **nonlinear field**, $dz/dt = v(z, c)$, followed from $t = 0$ to $t = 1$;
4. a nonlinear field that also **changes with time**, $dz/dt = v(z, t, c)$.

All four had the same training objective, and each was trained on four different encoders. Averaged over the encoders, they score $0.882$, $0.882$, $0.884$ and $0.883$.

Nothing separates them, and this time the tie means something. A difference smaller than $0.02$ had been declared too small to matter before the experiment began, and the intervals are narrow enough to rule out anything larger. The exponential could be making a difference of about $0.001$ at most, time dependence about $0.002$, and nonlinearity about $0.013$. Round 5's probe, repeated on all four encoders, found the response affine to within about $1.5\%$ on each. Even the fields, which were free to curve, carried cells along paths only 1% to 2% longer than a straight line.

**What this means for GRL.** Part 2 §4.4 chooses the exponential for what it makes possible. Every operator can be undone, operators can be chained, and the bracket can say whether their order matters. A single action uses none of that. Applied once, $\exp(M)$ and $I + M$ are two ways of writing an affine map, and on these cells they predict the same thing. The reasons to prefer the exponential all begin with the second action.

There is also a hint worth following up. In round 16 each operator had a separate shift, $b_p$, next to its matrix, and the matrices stayed much closer to the identity than before. The typical distance $\lVert A_p - I \rVert_F$ was between $1.4$ and $2.1$, where round 3's operators, which had no shift, were at about $6$, and round 4's were at about $11$. Perhaps the shift takes care of moving the cloud as a whole and leaves the matrix free to stay small. If so, it would ease the tug of war described in [Part 4a](./04a-does-the-bracket-predict-interaction.md) §4. These numbers come from different rounds, so an experiment designed for the question would have to confirm it.

---

## 6. A Better Training Score Is Not a Better Model

One lesson came up four separate times. A change made the training objective happier, and the predictions did not improve, or got worse.

- Pairing control and perturbed cells by **optimal transport**, which matches each cell to a nearby partner, gave the flow an easier training problem and worse predictions.
- An extra term that guided the decoder's estimate of **how much each gene varies** improved its fit to the counts and not the quality it was meant to improve.
- An operator with **randomness** in it matched the latent clouds better, while the cells it generated came out less varied than before.
- In round 16, the **nonlinear fields** matched the latent clouds better than the operators on all four encoders. On one of the jointly trained encoders, the remaining distance fell from $0.519$ to $0.445$. After decoding, that advantage was gone.

The reason is the same each time. The training objective is measured at one point in the relay, and the question we care about is asked at the end. Part 2 §4.2 proposes an energy for operators to minimize, and it would be natural to assume that lower energy means a better operator. These four cases suggest checking that assumption, every time, on the thing you actually want to predict.

---

**Back to:** [Part 4: The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md) · **See also:** [Part 4a: Does the Bracket Predict How Genes Interact?](./04a-does-the-bracket-predict-interaction.md)

**Related documents:**

- [Part 2: Action Operator Formalization](./02-action-operator-formalization.md), where the exponential map and the least-action energy are introduced
- [The ceiling](https://github.com/pleiadian53/ssl-lab/blob/main/docs/experimental-method/07-the-ceiling.md), ssl-lab's full account of the ceiling analysis
- [Round 16 in the results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-16-transition-form.md), which compares the four transitions
