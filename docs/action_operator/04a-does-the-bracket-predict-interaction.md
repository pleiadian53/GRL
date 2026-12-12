# Part 4a: Does the Bracket Predict How Genes Interact?

**Series:** Action Operators in Generalized Reinforcement Learning
**Part:** 4a of 4 (supplement to [Part 4: The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md))
**Audience:** Readers who want the full story of the one experiment that put the bracket next to a laboratory measurement.

[Part 4](./04-the-minimum-viable-experiment.md) §4 introduced the bracket, $[A,B] = AB - BA$, and drew what it measures: how far apart two actions land when you change their order. This note tells what happened when ssl-lab compared it with something biologists had already measured. The short answer is that the two did not match. The longer answer explains why, and what to do differently next time.

---

## 1. A Lovely Idea

Biologists measure how far a pair's effect departs from the sum of its two single effects, and call it **genetic interaction**. The bracket measures how far two operators depart from simply adding up. Perhaps they are two views of the same thing.

---

## 2. The Test

To find out, the fourth round of experiments gave every gene its own generator $M_g$, a full $256 \times 256$ matrix, where $g$ names the gene. The size comes from the encoder, which turns each cell into a list of 256 numbers for the operator to move. The operator for one gene is $\exp(M_g)$, the matrix exponential of its generator, and the operator for a pair of genes $A$ and $B$ was built from their two generators, using the product $\exp(\tfrac{1}{2}M_A)\exp(M_B)\exp(\tfrac{1}{2}M_A)$. Half of $A$ goes on each side of $B$ because the two genes are activated at once, so neither should count as first. The prediction was written down before the experiment ran:

$$\mathrm{corr}\big(\lVert [M_A, M_B] \rVert_F, \mathrm{GI}(A,B)\big) > 0.$$

In words: the pairs with the bigger brackets should also be the pairs with the bigger interactions. On the left is the size of the bracket, measured by the Frobenius norm $\lVert \cdot \rVert_F$: square every entry of the matrix, add them up, and take the square root. On the right, $\mathrm{GI}(A,B)$ is the size of the measured interaction, relative to the size of the pair's effect.

The comparison uses **Spearman's $\rho$**, which ranks the pairs by each quantity and asks whether the two rankings agree. It is $+1$ when they agree perfectly, $0$ when they have nothing to do with each other, and $-1$ when one is the reverse of the other. The $p$ next to it says how often shuffling the pairs at random would do at least as well, so a small $p$ means luck is an unlikely explanation.

| What was compared | 91 training pairs | 20 held-out pairs |
|---|---|---|
| **Bracket size and interaction** (the planned test) | $-0.070$ ($p = 0.75$) | $-0.262$ ($p = 0.87$) |
| Bracket size and the part of the interaction that moves unexpected genes | $+0.114$ | $+0.042$ |
| Bracket size, corrected for the size of the generators, and interaction | $-0.141$ | $-0.344$ |
| The corrected bracket and the part that moves unexpected genes | $-0.023$ | $-0.120$ |

The answer was no. The two rankings show no sign of agreeing. The last three rows were added afterwards, to see whether the idea had been asked the wrong way, and they show nothing either. The plan said that a blank result on the 91 training pairs would end the round, so it ended there.

How that answer was reached is worth as much as the answer itself.

---

## 3. A Test That Almost Fooled Us

The first time the test ran, it also said no, and that "no" meant nothing. The link between brackets and departures from adding up holds for operators that are *near the identity*, meaning operators that move things only a little. The generators had grown far past that. Their typical size, the median of $\lVert M_g \rVert_F$, was $12.4$. Any two matrices that large will fail to commute simply because they are large, and so the bracket had turned into a measure of how strong the two perturbations were: its ranking agreed at $0.916$ with the product of the generators' sizes.

So the test was repeated properly. Training includes a penalty that discourages large generators, called the least-action penalty. Turning it up brought the typical size down to $1.10$, where the mathematics applies, and the answer was still no. The table above comes from that second run. ssl-lab's training code now checks the size of the generators and refuses to read the bracket when they are too large.

---

## 4. Two Things an Operator Could Not Do at Once

The two runs also showed a tug of war. In the table, $\Delta r$ is the score from [Part 4](./04-the-minimum-viable-experiment.md) §5: the correlation between the predicted and the measured change in gene expression, where 1 is a perfect match.

| Penalty on large generators | Typical size $\lVert M_g \rVert_F$ | Can the bracket be trusted? | $\Delta r$ |
|---|---|---|---|
| Weak ($10^{-4}$) | $12.40$ | No | **0.629** |
| Strong ($10^{-1}$) | $1.10$ | Yes | **0.497** |

Predicting the cells well took large generators, and trusting the bracket took small ones. Keeping them small cost $0.13$ in $\Delta r$.

The reason goes back to an assumption that sounded safe: a perturbation is a small nudge, because it changes a few genes while thousands stay where they are. That is true if you look at the list of genes. The operator, though, works on the encoder's 256 numbers, and nothing obliges the encoder to turn a small change in genes into a small change in those numbers. In this case it did not, and the nudge became a large move. The exponential map of Part 2 §4.4 and the least-action energy of §4.2 both lean on the assumption of small moves. The lesson is to ask "small, measured where?" and then to measure it there.

---

## 5. Why the Bracket Had Nothing to Say

Each generator has $256 \times 256 = 65{,}536$ numbers in it, and training asks only one thing of them: move the cloud of control cells onto the cloud of perturbed cells. Many different matrices can do that equally well. Training has no reason to prefer one over another, so the bracket, which depends on exactly which matrix was chosen, is left largely to chance. Statisticians call this a problem of **identifiability**: the data do not pin down the quantity you want to read. Even with small generators, the bracket still mostly followed their sizes, with a rank agreement of $0.63$.

One remedy would be to leave the generators less freedom, by building them all from a small shared set of basis matrices. The main model in [Part 4](./04-the-minimum-viable-experiment.md) §3 does that already, but it combines the two genes before the operator is built, so it has no separate bracket for a pair. Joining the two ideas would be a new experiment with its own plan.

The two sides of the comparison are both in good order. On made-up generators, where the right answer is known, the bracket follows the departure from adding up with a rank agreement of $0.89$. The biology offers plenty to find as well. Nine of the twenty held-out pairs do more than the sum of their genes, seven do less, and four match it, with scale factors running from $0.655$ to $1.266$. The missing piece is the link between them: a way of learning generators that gives the bracket something real to measure.

---

## 6. What This Tells Us About Other Problems

It helps to separate what the experiment settled from what it left open.

The mathematics stands, because it was never the thing being tested. Near the identity, two generators commute exactly when their operators combine by adding up. That is a theorem, and no measurement of cells can change it.

What was tested is a much more particular recipe: one free matrix per gene, learned by matching one population to another, from genes that are activated at the same moment. With that recipe the bracket does not follow genetic interaction. A different problem would change the recipe, so the useful question is which of the difficulties would come along.

Take digital phenotyping as the comparison. A phone or a wearable follows a person over time, and the interventions might be a change of medication, a therapy session or a reminder to take a walk.

| What made it hard with cells | Would it be as hard when following a person over time? |
|---|---|
| **The data left the generators too free.** One "before" cloud and one "after" cloud say little about 65,536 numbers | **Probably less so.** Every step along a person's record tells the model something more about the operator |
| **No cell is ever seen twice.** Sequencing destroys the cell, so only whole populations can be compared | **No.** The same person is observed before and after, so the paired loss of Part 3 §8 can be used |
| **The encoder never learned about change.** It was trained to predict hidden parts of a cell's profile, then frozen | **It can be fixed.** With observations over time, the encoder can be trained to predict what happens next |
| **Moves that look small in the data were large for the operator** | **Yes, this can happen anywhere.** It depends on the encoder, not on the biology |

The last row is the one to remember, because it applies to every domain. It is also easy to check: measure how large the generators are, and how far $A$ has moved from the identity, before reading anything into a bracket.

Following a person over time would also ask a different question. Two genes activated together have no order, so cells could only ever show the half of the bracket that ignores order. When actions come one after another, the other half comes into view: does it matter which came first? That is GRL's own claim, and no experiment has tested it yet.

There are good reasons for care as well. Sensor records have gaps, labels are noisy, people differ from one another, and the same person changes over the months. A large model trained on a thin signal can go wrong there just as it did here. What the cell experiments give us is a way to notice early.

---

**Back to:** [Part 4: The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md) · **Next:** [Part 4b: Where the Score Comes From](./04b-where-the-score-comes-from.md)

**Related documents:**

- [Part 2: Action Operator Formalization](./02-action-operator-formalization.md), whose §4 sets out the algebra tested here
- [Round 4 in ssl-lab's results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-04-operator-algebra.md), with every setting and number
