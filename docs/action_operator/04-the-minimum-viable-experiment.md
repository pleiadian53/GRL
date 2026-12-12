# Part 4: The Minimum Viable Experiment — Action Operators on Cell Perturbation

**Series:** Action Operators in Generalized Reinforcement Learning
**Part:** 4 of 4
**Audience:** Readers of Parts 1-3 who want to see the formalism put in front of real data
**Prerequisites:** Parts 1-3. Part 2 §4.4 (Lie group structure) and Part 3 §10 (the full arc) are the direct antecedents.

---

## 1. Where Part 3 Left Off

Part 3 closed by naming the frontier and stopping there:

> The full hybrid — operator-based actions with learned-kernel particle memory and equivariant feature maps — is the research frontier.

What it did not have was an experiment. Parts 1 through 3 are formal from end to end: they argue that actions should be operators, show how to construct one from parameters, and extend the kernel machinery to learned feature maps, without ever putting a number in front of a measurement.

The action operator is this repository's idea, and its formalism is a living one. It first appeared in the original GRL paper (Chiu and Huber, 2022, referred to here as GRL0), where an action was a parameter vector, each domain supplied its own rule for how a parameter transforms the state, and learning ran over a discretized parameter space. Parts 1 to 3 are the second version: actions become operators the agent constructs, with a general generator, an algebra to compose them in, and learned kernels. This chapter begins the third, in which the formalism is revised by what experiments return. Each version keeps what held up in the last and states plainly what changed, so GRL0 remains the record of where the ideas started rather than their current statement.

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](./images/action-operator-concept.svg)

*Three ways to say "act". The operator on the right is computed rather than sketched: it is an affine map of the kind this chapter puts to the test.*

Read the figure from left to right and watch what the word "action" comes to mean. In standard RL the agent picks an item from a menu, "right", and the environment decides what that does to the state $s$. In GRL0's navigation example the agent sets two dials, a distance $\Delta r$ and an angle $\Delta\theta$, and a rule written for that domain turns them into the next state $s'$. On the right, the agent builds the transformation itself. The operator $\hat{O}$ is one rule that says where every state goes: the whole gray grid turns, stretches and shifts into the blue one, and the state the agent happens to occupy is carried along with the rest.

Now think of each open circle as one cell before a gene is activated. Activating the gene is a single action, yet it acts on the entire population, and an operator lets each cell travel a different distance depending on where it started. Learning such an operator from real cells is what this chapter is about.

GRL is where the theory of action operators is written down. Learning to use one is a more practical matter: how to set up an operator so that it can be trained, how to train it, and how to tell whether it did any work. Those questions are being worked out in the sibling project **ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)), one special case at a time. A special case here is a real problem, with real data, that needs only part of the framework. Each one teaches us something about operators, and knowing which parts of the framework it left out tells us how far to trust the lesson. If a problem applies only one action, for example, it can teach us how to train an operator, but it cannot tell us what happens when many actions follow one another.

The first special case is **cell-perturbation response**. Activating one gene, or two genes at once, carries a population of cells from one state to another, so the operator is applied a single time. The second, still ahead, is **digital phenotyping**. It follows a person's state over time through sensor data, and interventions arrive one after another, so operators have to work in sequence. This chapter is about the first.

**From a line of theory to something that learns.** Part 2 §4.4 describes a policy that emits an element $X$ of a Lie algebra, in practice a matrix saying which way to push the state, and lets the exponential map $\exp$ turn that push into a full transformation. On paper this takes one line. Making it learn raises questions the line leaves open. Should every action have its own generator, or should they share a few? How large may a generator grow before the algebra stops describing it? And when the score improves, how do you know the operator earned it, rather than the encoder in front of it or the decoder behind it? Real data settles questions like these faster than more theory does, so the first version that learns from measurements was built in ssl-lab, with cells as its subject. The affine, field and kernel operators in `src/grl/operators/` are the base it will build on here. As the practical examples mature, the work returns to this repository for a more complete treatment of action-operator learning, with generators, the exponential map and composition in time. §6 describes what is ready to make that trip.

**Then the cells started answering back.** The test is easy to state: show the model single genes and some pairs, then ask what happens under twenty pairs it has never seen. Sixteen rounds later, four answers stand out.

- **The operator learns, and the parts around it matter most.** The correlation between predicted and measured change climbed from $0.645$ to $0.917$ with the same family of operator. The gains came from a better encoder and decoder.
- **Simple models are strong opponents.** The operator draws level with a transport flow, which learns to carry control cells to their outcome. Adding the two single-gene effects together, with no training at all, still predicts better than any model learned so far.
- **The bracket has not yet found its measurement.** It did not track the genetic interactions biology measured, and §5.3 traces why: matching one population to another leaves the generators too free for their bracket to mean much.
- **One step is too short to show what an operator adds.** Applied once, the exponential map predicts as well as a plain affine map and no better, and nonlinearity and time dependence add nothing measurable either. What sets an operator apart is how it composes, and that calls for actions that follow one another.

The last answer sets the direction. Cells showed how to build an operator, train it and check its work; sequences of actions are where its algebra can be put to the test. The rest of the chapter tells that story, beginning with why a reinforcement learning project went looking for its first experiment inside a cell.

---

## 2. Why Cell Perturbation

The choice looks eccentric for a reinforcement learning project. It is not, and the reason is the point of the chapter.

The GRL thesis is that an action is not a symbol you select but a function you construct: $s' = \hat{O}(s)$. Most RL benchmarks resist this framing. In CartPole the action really is a symbol, and dressing it as an operator adds machinery without adding truth. The framing earns its keep only where the action genuinely *is* a transformation of the whole state.

Gene perturbation is such a domain, on four counts.

**The action is natively an operator.** The intervention is CRISPRa activation of a target gene in a cell. The state $s$ is the cell's expression profile across roughly 20,000 genes. Activating one gene does not add a displacement to the state; it propagates through the regulatory network and transforms the entire profile. There is no sense in which "activate gene X" is a menu item. It is a map $\mathcal{S} \to \mathcal{S}$, exactly Definition 1 of Part 2.

**Real data exists at scale.** Norman et al. 2019 measured K562 cells under 237 perturbation classes: 105 single-gene activations, 131 two-gene pairs, and one non-targeting control.

**The combinatorial structure tests the algebra directly.** This is the decisive reason. Part 2 §4 claims that operator composition carries structure, and Part 3 never tests it. Norman's design holds out two-gene combinations, so a model trained on singles and some pairs must predict unseen pairs. Predicting a pair *is* composing two operators. The dataset is a test of $\hat{O}_B \circ \hat{O}_A$ against measurement.

**There is ground truth for the interaction itself.** Biology has a name and a measurement for what happens when two perturbations fail to compose additively: **genetic interaction**, or epistasis. So the commutator is not merely a quantity the model can compute. It is a quantity that can be correlated against a number the wet lab measured independently.

That last point is what makes the domain a minimum viable experiment rather than a demonstration. The claim under test has an external referent.

---

## 3. What Is Being Restricted: the $T = 1$ Corner

Cell perturbation is a *special case* of the framework in Parts 1-3: it uses some parts in full, simplifies others, and leaves a few out. This section goes through them one by one, so that when a result comes in later you can tell whether it speaks about operators in general or only about this simpler setting.

The latent operator is the object being learned. An encoder $E$ maps the expression profile to $z = E(s) \in \mathbb{R}^{256}$, and the operator acts there. In the first rounds $E$ was a JEPA encoder, pretrained by masked prediction and then frozen. Later rounds added encoders trained jointly with the decoder that turns latents back into expression, and a frozen single-cell foundation model, Geneformer, projected to 256 dimensions, so that a result about the operator could be checked across more than one representation.

The parameterization ssl-lab built is Part 2 §4.4's, with a policy that constructs the operator from a shared basis:

$$c = e(p), \qquad \alpha = \pi(c), \qquad M_p = \sum_{i=1}^{16} \alpha_i B_i, \qquad A_p = \exp(M_p), \qquad z' = A_p z + b_p.$$

Here $p$ is the perturbation, meaning the gene or pair of genes activated. $e(p)$ is a learned embedding of $p$; for a pair it is built from the two genes' embeddings by addition, so that a pair never seen in training still has one. $\pi$ is a small network, the policy, which emits 16 coefficients $\alpha_1, \ldots, \alpha_{16}$. The $B_i$ are 16 learned $256 \times 256$ basis generators shared by every perturbation. $M_p$ is the Lie-algebra element and $A_p$ the group element. $b_p$ is a shift computed from $c$ by a second small network; the first operator rounds had no shift, and round 16 added it. The policy's last layer starts at zero, so at the start of training $M_p = 0$, $A_p = \exp(0) = I$, and every operator begins as "this perturbation does nothing." A least-action penalty on $\lVert M_p \rVert_F^2$, the squared Frobenius norm defined in §4, pulls the generator back toward zero. Round 4 replaced the basis and policy with one dense generator per gene, $M_g$, and composed a pair in the group rather than in the embedding; §5.3 reports that round.

Here is how that setup compares with the general framework:

| Part of the framework | In general | In the cell experiments |
|---|---|---|
| Number of applications $T$ | A trajectory $z_0 \to z_1 \to \cdots$ | $1$: control population to perturbed population |
| Actions per application | Any | One gene, or two genes delivered at once |
| Operator family | Affine, field, potential, kernel, attention | Affine, $A_p z + b_p$; round 16 also nonlinear velocity fields |
| Policy $\pi: \mathcal{S} \to \Delta(\Theta)$ | State chooses the parameters | The perturbation chooses the coefficients and the state does not, so one operator serves every cell of a perturbation |
| Reward | Drives the Bellman recursion | None. No environment, no return |
| Composition rule | Ordered, a time-ordered product | Unordered: both genes are applied at once, composed in the embedding (basis model) or in the group (round 4) |
| Training signal | TD / actor-critic | Distribution matching between two unpaired populations |

Two of those restrictions are worth dwelling on, because they are not arbitrary simplifications. They are what the domain forces.

**There is no clock.** The Koopman framing that licenses the linear operator is a statement about *dynamics*, and this setting has no trajectory. A control population and a perturbed population are observed, and that is all. The operator models the time-1 map of a response that has already settled; the "1" is bookkeeping, not a measurement.

**The pairs are unpaired.** Reading a cell's transcriptome by sequencing destroys the cell. So for any given cell, $s$ and $s'$ never both exist. The equivariance loss that Part 3 §8 leans on,

$$\mathcal{L}_{\text{equiv}} = \lVert E(\hat{O}_\theta(s)) - f_\theta(E(s)) \rVert^2,$$

**cannot be computed at all** in this domain. There is no pair to take the difference of. ssl-lab replaces it with marginal matching between the two clouds via the energy distance, and observes that the per-pair squared error is the special case where the coupling happens to be given. That is a genuine contribution flowing back: it says the equivariance loss is not the general form, but the lucky corner of one.

**A consequence that should be recorded as a limit, not a detail:** $A = \exp(M)$ is always invertible, hence a diffeomorphism, hence it cannot split a connected cloud into two. Where a perturbation drives cells to a bimodal fate, this operator family cannot express the outcome. Invertibility is sold in Part 2 §4.3 as a feature. Here it bites, and round 16 measured how often. For each perturbation it asked how much better two Gaussian clusters describe the perturbed cells than one does, minus the same gain on a control sample of equal size. For 63% to 75% of perturbations, depending on the encoder, the perturbed cells carry structure of that kind, such as a responding and a non-responding subpopulation, that no invertible image of the control cloud can produce. On the mean-effect endpoint this cost nothing measurable, because a mean does not see the split. It is the reason a transition with randomness in it, judged on how well its generated populations match the real ones, remains an open follow-up.

---

## 4. The Bracket Is the Interface

This is the part that matters most for GRL, and it is why the biology is not a detour.

Part 2 §4.4 gestures at the Lie algebra without saying what the bracket buys. ssl-lab makes it concrete.

Start with the object itself. Given two generators $M_A$ and $M_B$, both $D \times D$ matrices, their **commutator** (also called the bracket) is

$$[M_A, M_B] = M_A M_B - M_B M_A.$$

Read it as a question: *does the order of multiplication matter?* For ordinary numbers it never does, so $3 \times 5 - 5 \times 3 = 0$. For matrices it usually does, and the bracket measures by how much. When $[M_A, M_B] = 0$ the two commute and order is irrelevant. When it is large, order matters a lot.

The reason this is the right object is a theorem. For near-identity operators, generators commute **if and only if** composition is additive, and the Baker-Campbell-Hausdorff (BCH) series says exactly what the correction is when they do not:

$$\log(\exp(A)\exp(B)) = A + B + \tfrac{1}{2}[A,B] + \tfrac{1}{12}([A,[A,B]] + [B,[B,A]]) + \cdots$$

Read the right-hand side as "the naive answer plus corrections." The naive answer is $A + B$, which is what you would get if you could just add the two generators. Every term after it is built from brackets and nothing else. If $[A,B] = 0$, every correction vanishes and $\exp(A)\exp(B) = \exp(A+B)$ exactly. So non-commutativity is not an analogy for non-additivity. It is what the group product computes.

Now the observation that connects the two projects. **The same bracket has two readings, and which one you get depends entirely on whether your actions are simultaneous or sequential.**

The hinge is a symmetry. Swap the labels $A \leftrightarrow B$ and ask what survives. The bracket flips sign, i.e. it is **odd** under the swap:

$$[B,A] = BA - AB = -(AB - BA) = -[A,B].$$

A worked case makes this concrete. Take two $2 \times 2$ generators, a shear and a scaling:

$$A = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}, \qquad B = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}.$$

Multiplying them both ways gives

$$AB = \begin{pmatrix} 0 & -1 \\ 0 & 0 \end{pmatrix}, \qquad BA = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix},$$

so $[A,B] = AB - BA = \begin{pmatrix} 0 & -2 \\ 0 & 0 \end{pmatrix}$, while $[B,A] = \begin{pmatrix} 0 & 2 \\ 0 & 0 \end{pmatrix}$. Same size, opposite sign. That is the oddness, in one calculation: **the magnitude of the bracket does not care which gene you call $A$, but its sign is nothing but a statement about which one you applied first.**

It helps to see this happen to a shape. Take a square of states, mark one corner, and apply half a step of each move, $\exp(tA)$ and $\exp(tB)$ with $t = \tfrac{1}{2}$, in both orders:

![The same two moves in two orders. Top: a square is sheared, then stretched. Bottom: the same square is stretched, then sheared. Right: laid over each other, the two results share a base and a height but lean by different amounts, and an arrow marks the gap between the two places where the marked corner ends.](./images/bracket-order-matters.svg)

*The same two moves, in two orders. Every shape is computed from the matrices $A$ and $B$ above.*

The shear $A$ slides the top of the square sideways, and the scaling $B$ stretches it wide and presses it flat. Now follow the marked corner. Shear first, and the stretch that comes after pulls the lean wider. Stretch first, and the square is already flat when the shear arrives, so it leans less. Both routes end with the same width and the same height, yet the corner lands in two different places, $0.52$ of a side apart.

The bracket sees that gap coming. For small steps the two results differ by $\exp(tA)\exp(tB) - \exp(tB)\exp(tA) \approx t^2 [A,B]$. Applied to the marked corner, $t^2 [A,B]$ is a move of $0.50$ to the left, which is nearly the arrow in the figure. Swap the roles of $A$ and $B$ and the arrow keeps its length and turns around. So the bracket carries two pieces of news: its size says how far apart the two orders land, and its sign says which order you took.

The consequence is the whole point. If two interventions land *simultaneously*, there is no "first," so there is no fact of the matter for the sign to encode. The odd part cancels by construction, and only the swap-**even** part of the algebra survives into anything you could measure. Its leading term is a double commutator, whose size is governed by $\lVert [M_A, M_B] \rVert_F^2$, where $\lVert \cdot \rVert_F$ is the **Frobenius norm**, the square root of the sum of the squares of all a matrix's entries. It is just "how big is this matrix," collapsing the whole thing to one non-negative number and discarding the sign along with everything else. In the worked case above, $\lVert [A,B] \rVert_F = \lVert [B,A] \rVert_F = 2$: identical, as the symmetry demands.

So a simultaneous perturbation can see the *magnitude* of non-commutativity and never its *sign*.

If the actions are *sequential*, the order is a real, observable fact. The time-ordered product does not collapse, and the odd part becomes visible.

| | ssl-lab: perturbation | GRL: world model |
|---|---|---|
| Number of actions $T$ | $1$ combined intervention | A sequence $c_0, c_1, \ldots$ |
| Composition | Unordered, so the product is swap-even | Ordered, a time-ordered product |
| What the bracket means | **Epistasis**: departure from additive | **Path-dependence**: the order of a plan matters |
| Part of the algebra probed | Even only, $\sim \lVert [M_A, M_B] \rVert_F^2$ | Even *and* odd; the raw bracket $\tfrac{1}{2}[M_A,M_B]$ becomes visible |
| Ground truth | Norman's measured genetic interaction | Reward, realized trajectory |

Read the table as a division of labour. ssl-lab takes the even half of the bracket algebra to a measurement biology already trusts. GRL inherits the same generators and tests the odd half against trajectories. Nothing about "two genes" is doing the simplifying work here. **The simultaneity is.** Lift that one restriction and the same mathematical object starts answering a question about plans instead of a question about cells.

The even half has already had its first test. ssl-lab asked whether pairs of genes with larger learned brackets are also the pairs with larger interactions in the lab, and in that experiment they were not. §5.3 tells how the test was done, and §5.4 works out what the answer means for other problems. The split in the table is unaffected, because it follows from the mathematics: simultaneous actions can show only the even half, and sequential actions can show both. What both settings still need is a way to learn generators whose brackets carry real information, and the cell experiments give some good clues about what that takes.

This also supplies a concrete instruction for this repository: `ComposedOperator` should be rebuilt as the time-ordered product. Writing $c_k$ for the action taken at step $k$, and $M_{c_k}$ for the generator that action configures, a plan of $T$ actions carries the latent from $z_0$ to $z_T$ by

$$z_T = \left( \prod_{k=T-1}^{0} \exp(M_{c_k}) \right) z_0 = \exp(M_{c_{T-1}}) \cdots \exp(M_{c_1}) \exp(M_{c_0}) z_0.$$

The index running *downward*, from $T-1$ to $0$, is doing real work and is easy to misread. Matrices apply right-to-left, so the factor nearest $z_0$ acts first. The **first** action $c_0$ sits at the **rightmost** position, and the last action sits at the left. Written out for $T = 2$, "do $c_0$, then $c_1$" is $\exp(M_{c_1})\exp(M_{c_0}) z_0$, which reads backwards compared to the order you would say it aloud. Swapping those two factors is not a cosmetic change. By the BCH series it changes the result by $[M_{c_0}, M_{c_1}]$ to leading order, which is precisely the path-dependence the sequential setting exists to measure.

Any sum-inside-the-exponential form, $\exp(\sum_k M_{c_k})$, should be kept only where it is labelled for what it is: a commutative approximation, valid when the brackets vanish and wrong otherwise. Any model that aggregates a sequence of interventions by summing their coefficients has silently assumed they all commute.

---

## 5. What Has Come Back So Far

The status below is current as of 2026-12-11, after sixteen rounds. ssl-lab keeps an append-only [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) with one page per round, and that ledger, not this chapter, is authoritative.

Every round scores the same benchmark: the twenty two-gene combinations held out from Norman's data, three training seeds per model, and simultaneous 95% intervals from a joint bootstrap, so that several contrasts can be read together without inflating the chance of a false positive. The primary endpoint is the **$\Delta$-correlation**, $\Delta r$. For each held-out pair it takes the 20 genes whose mean expression the perturbation changes most, computes the change from control cells that the model predicts and the change that was measured, and reports their Pearson correlation, averaged over pairs. A score of 1 means the predicted change points exactly along the measured one. Because a correlation ignores size, later rounds added the **relative error** of the predicted change, $e_p$: the length of the difference between predicted and measured change, divided by the length of the measured change, on the same 20 genes. An $e_p$ of $0.3$ means the prediction misses by 30% of the effect.

### 5.1 The first comparison: the operator ties the flow, and both lose to the baseline

Round 3 was the first time the operator met the data. On the frozen JEPA encoder, under the conventions of the time:

| Configuration | $\Delta r$ |
|---|---|
| Transport flow (control to outcome) | 0.648 |
| **Action operator** (deterministic) | 0.645 |
| Conditional NB-VAE (the baseline) | **0.766** |

Operator minus transport flow is $-0.003$, interval $[-0.030, +0.024]$: a dead tie. Operator minus baseline is $-0.121$, interval $[-0.228, -0.014]$: the baseline wins, significantly. A from-scratch conditional variational autoencoder with a negative-binomial count model, the NB-VAE, beat the operator framework by about $0.12$ on the task both were built for.

### 5.2 Why the tie was not evidence for anything

The temptation is to read "linear operator ties expressive nonlinear flow" as support for the Koopman premise. ssl-lab refused that reading, and the refusal is the most transferable methodological result of the project.

A ceiling analysis decomposed the pipeline into an oracle ladder, replacing each stage in turn with a perfect one and measuring what the metric could reach:

| Step | From | To | Lost |
|---|---|---|---|
| Encoder, under a linear readout | 1.000 | 0.852 | 0.148 |
| Decoder | 0.852 | 0.679 | 0.173 |
| Transition | 0.679 | 0.648 | 0.031 |

**The transition stage was saturated.** It scored $0.648$ against a ceiling of $0.679$. There was at most $0.031$ of headroom in the stage where the operator lives, no matter how that stage was modelled. A metric with three points of room cannot distinguish a linear transition from a nonlinear one. The tie was preordained by the measurement instrument, and reporting it as evidence would have been reporting the instrument's noise floor.

The bottleneck was the decoder, at $0.173$, and the representation was not the problem: a plain linear readout of the frozen latent scored $0.852$, well above the baseline's $0.766$. The information was in the latent. The readout was losing it. §5.5 follows that lead to its end.

For this repository the lesson generalizes past the biology. **Before attributing a result to your operator, prove the stage the operator occupies has room to move the metric.** That is a discipline Parts 1-3 do not currently impose on themselves.

### 5.3 The bracket-equals-epistasis test: refuted

This is the round that would most directly justify Part 2 §4's algebra section. It ran, and **the claim did not survive.**

Round 4 gave each single gene its own dense generator $M_g$ and composed a pair in the group, through the symmetric product $\exp(\tfrac{1}{2}M_A)\exp(M_B)\exp(\tfrac{1}{2}M_A)$, which is symmetric because both genes arrive at once. The pre-committed claim was

$$\mathrm{corr}\big(\lVert [M_A, M_B] \rVert_F, \mathrm{GI}(A,B)\big) > 0.$$

In words: across gene pairs, the bigger the model's bracket, the bigger the interaction biology actually measured. The left argument is the model's quantity, the size of the commutator from §4. The right argument, $\mathrm{GI}(A,B)$, is the measured **genetic interaction**, i.e. how far the real pair's effect departs from the sum of the two single effects. If the theory is right, these two should rise together.

Two statistics report it. **Spearman $\rho$** is a rank correlation: it asks whether the pairs with the largest brackets are the same pairs with the largest measured interaction, without assuming the relationship is a straight line. It runs from $-1$ (perfectly opposed) through $0$ (no relation) to $+1$ (perfectly aligned). The **permutation $p$** is how often you would see a correlation at least this strong by luck alone: shuffle the labels thousands of times, recompute $\rho$ each time, and count what fraction of the shuffles beat the real one. A small $p$ means chance rarely does this well.

| Test | In-sample ($n = 91$) | Held-out ($n = 20$) |
|---|---|---|
| **Raw bracket vs measured interaction** (*the endpoint*) | $-0.070$ ($p = 0.75$) | $-0.262$ ($p = 0.87$) |
| Raw vs directional part (*post-hoc*) | $+0.114$ | $+0.042$ |
| Normalized bracket vs interaction (*post-hoc*) | $-0.141$ | $-0.344$ |
| Normalized vs directional (*post-hoc*) | $-0.023$ | $-0.120$ |

Four tests, both splits, all 111 pairs: nothing. The two post-hoc rescues also failed, which makes the negative **stronger, not weaker**, since a claim that cannot be saved by retrofitting is a claim that was simply wrong. The pre-registered kill rule fired on the in-sample null and the round stopped there.

Two things about how this was measured are worth more to GRL than the result.

**The near-identity trap, which nearly produced a fake refutation.** The first run returned the same null, but it was *uninformative*, and only a diagnostic caught it. The learned generators had median $\lVert M_g \rVert_F = 12.4$, giving $\lVert A - I \rVert \approx 11$. That is nowhere near the identity. Recall from §4 that the bracket-equals-non-additivity theorem holds *for near-identity operators*; far from the identity, large generic matrices fail to commute simply because they are large, and indeed the bracket correlated at $\rho = 0.916$ with $\lVert M_A \rVert \cdot \lVert M_B \rVert$. It had become a pure magnitude readout. It was measuring how strong each perturbation is, not how the two interact. Sweeping the least-action weight until $\lVert M_g \rVert_F = 1.10$ brought the model back inside the regime where the math applies; the endpoint did not move. **The refutation is credible precisely because it was re-measured where the theorem is valid.** The trainer now gates itself on this premise rather than trusting it.

**The requirements conflict, which is the finding worth more than the refutation.**

| Least-action weight | $\lVert M_g \rVert_F$ | Near-identity gate | $\Delta r$ |
|---|---|---|---|
| $10^{-4}$ | $12.40$ | **failed** | **0.629** |
| $10^{-1}$ | $1.10$ | passed | **0.497** |

Fitting the response demands a **large** generator. An interpretable bracket demands a **small** one. The operator cannot do both, and it pays $0.13$ of $\Delta r$ to buy a valid bracket. That is not a tuning problem. It indicts the premise the whole design rested on: *"effects are small shifts on a large baseline."* That premise is true of **expression**, where a few genes move among thousands. It does **not** survive the encoder into **latent** coordinates, where the same response is a large rotation. **The near-identity prior was imported from the wrong space.** Part 2 §4.4's exponential map and Part 2 §4.2's least-action energy both quietly assume the operator lives near the identity. This is the first evidence about *which space* that assumption is a statement about, and the answer is that it does not transfer across an encoder for free.

The diagnosed cause of the null itself is **identifiability**. Each $M_g$ carries $256 \times 256 = 65{,}536$ parameters, and the loss only ever asks it to push one cloud of control cells onto one target marginal. The bracket lives in directions that loss never constrains, so it is free to be arbitrary. Even at near-identity it still correlated at $\rho = 0.63$ with the norm product. A shared basis would confine brackets to $\mathrm{span}([B_i, B_j])$. The basis model of §3 has one, but it composes a pair in the embedding rather than in the group, so its brackets have never been tested against interaction; doing so would be a new experiment, pre-registered as such rather than bolted on as a rescue.

For contrast: the algebra itself is fine. On synthetic generators the bracket tracks non-additivity at Spearman $0.89$. And the biology has real signal, with the pairs' interaction coefficient $\lambda$, the factor by which the measured pair effect departs from the sum of the singles, spanning $[0.655, 1.266]$ (9 super-additive, 7 sub-additive, 4 neither). The mathematics works and the biology varies. **What failed is the attempt to connect them through generators this under-determined.**

### 5.4 What the refutation does and does not license

A negative result is only useful if its scope is stated precisely, so here is the scope.

**The mathematics is untouched, and cannot be otherwise.** That $[A,B] = 0$ if and only if $\exp(A)\exp(B) = \exp(A+B)$ near the identity is a theorem. Data does not get a vote. It was confirmed numerically on synthetic generators at Spearman $0.89$, and if it had failed there the bug would have been in the code, not the world. So nothing here says the bracket is the wrong object for compositional structure.

**What was refuted is an empirical bridge**, and a narrow one: that *these* generators, dense and per-gene, fit *this way*, by matching marginals of unpaired populations under a single simultaneous intervention, produce brackets that track measured epistasis. Every qualifier in that sentence is load-bearing.

The useful question is therefore not "is the theory dead" but **which of the diagnosed causes travel to another domain.** Take digital phenotyping as the concrete comparison, meaning passive sensor streams from a phone or wearable encoded into a latent state, with interventions such as a medication change, a therapy session, or a behavioral nudge.

| Diagnosed cause here | Does it follow to a sequential domain? |
|---|---|
| **Identifiability.** Each $M_g$ is $65{,}536$ parameters constrained only to push one cloud onto one marginal, so the bracket is free in every direction the loss ignores | **Much weaker.** A trajectory constrains the operator at every step. Constraints scale with subjects times timesteps, not one marginal per condition |
| **Unpaired observations.** Sequencing destroys the cell, so $\mathcal{L}_{\text{equiv}}$ cannot be computed and only marginal matching is available | **Gone.** The same subject is observed at $t$ and $t+1$. The paired equivariance loss of Part 3 §8 is simply available |
| **The Koopman form without the Koopman training.** The encoder was trained by masked prediction, never for dynamics, then frozen | **Fixable, and only there.** A domain with a clock permits training the encoder on the dynamics. Cell perturbation structurally cannot, having no trajectory to train on |
| **The near-identity prior imported from the wrong space** | **This one follows you.** It is a statement about encoders, not about biology |

That last row deserves the emphasis rather than the first three. "Effects are small shifts on a large baseline" was true in expression coordinates and false in latent coordinates. Any encoder whose objective never mentioned dynamics can do the same thing in any domain, placing states that are semantically adjacent far apart because nothing asked it not to. The gain is not that the problem disappears elsewhere. It is that it is now **checkable**: measure $\lVert M \rVert_F$ and $\lVert A - I \rVert$ before trusting a bracket, and gate on them. That diagnostic is the most portable artifact this round produced.

**A sequential domain is not a retry of this experiment.** It is a different test. Cell perturbation is simultaneous, so as §4 established, only the swap-even half of the bracket was ever observable, and that half reads as epistasis. Sequencing the actions exposes the swap-odd half, which reads as path-dependence, and that is GRL's own claim. It has never been tested, here or anywhere. So the honest position is that the even half has been tried once, in the domain least able to support it, and failed for reasons that are largely diagnosable and largely local; while the odd half remains untested and lives in domains where three of the four failure modes are structurally weaker.

**The caution against reading that too warmly.** By round 4, three levers had failed in a row, and a fourth should inherit a lower prior, not a fresh one. The mechanism that killed this round, a high-capacity operator fit to a thin training signal, recurs anywhere supervision is weak, and digital phenotyping supplies its own thin signals: missing sensor data, noisy labels, non-stationarity, and heterogeneity between subjects. The correct move is not to assume the next domain rescues the idea. It is to carry the diagnostic forward and let it fail fast again if it is going to.

### 5.5 The stages around the operator carried the gains

The ceiling analysis of §5.2 said the transition had at most $0.03$ to give and the decoder was losing $0.173$. Later rounds followed that lead, and it held.

Round 10 found that the decoder's loss was not lost information but an offset: decoded expression sat below the measured profile by the same amount for every condition, and that offset was inside every predicted change. Round 11 traced it to the decoder's likelihood, which multiplied its predicted expression profile by a library size, the cell's total count, taken over all measured genes, about $3.2$ times the total over the 5,000 genes the decoder actually models. Counting it over the modeled genes, a one-line change, removed the offset and raised every decoder-based model. Round 12 then trained the encoder and the decoder together by reconstruction, which raised the readout ceiling, the score the pipeline would reach with a perfect transition, from $0.865$ to $0.936$. Round 13 found that the same joint training from randomly initialized weights reaches $0.948$ and $0.961$, so the gain is accounted for by joint training rather than by the JEPA pretraining.

The operator rode that rise with no change to its family. On round 13's encoder, under round 16's protocol:

| Model | $\Delta r$ | $e_p$ |
|---|---|---|
| Readout ceiling (the real perturbed latents, decoded) | 0.961 | |
| Transport flow | 0.921 | 0.461 |
| Nonlinear field $dz/dt = v(z, c)$ | 0.921 | 0.430 |
| **Affine operator** $(I + M_p)z + b_p$ | **0.917** | 0.441 |
| Exponential operator $\exp(M_p)z + b_p$ | 0.916 | 0.441 |

Round 3's operator scored $0.645$; the same basis-and-policy operator now scores $0.917$, and none of that came from the operator. It came from the encoder and the decoder, exactly where the ceiling analysis had pointed. Two outside references frame the table. The conditional NB-VAE, with an encoder that also reads the perturbation and the corrected library size, scores $0.939$ in $\Delta r$ and $0.455$ in $e_p$, from round 11; it was not tested against these operators in one round. The additive reference of §5.6 scores $0.961$ and $0.289$.

### 5.6 No learned model beats adding the singles

The sharpest result for GRL's compositional claim did not come from the bracket. Round 7 scored a reference that needs no training: predict a pair's change as the sum of its two genes' measured single-gene changes, in log-normalized expression ($\log(1 + x)$ of counts per 10,000). It assumes the two genes do not interact. It scores $\Delta r$ $0.961$, above every learned model the project has built. Round 8's relative error widened the gap: $0.29$ for the sum, against $0.455$ for the conditional NB-VAE and $0.44$ for the best operator. Round 7b gave the gene-set embedding the freedom to depart from a sum, and it did not help.

The scope matters as much as the number. The result holds on twenty held-out pairs, on each pair's top 20 genes, with additivity taken in log-normalized expression. It does not say the genes do not interact: round 4 measured real interactions on these same pairs. It says that a model which learns composition from 105 singles and 91 training pairs, all delivered simultaneously, has not learned the departure from additivity well enough to beat ignoring it. For GRL this is a statement about how thin a signal simultaneous pairs provide, not about whether composition has structure.

### 5.7 The response is close to affine, and the exponential adds nothing at $T = 1$

Part 2 motivates a linear operator through Koopman theory: in the right coordinates, nonlinear dynamics act linearly. Round 5 asked whether the frozen JEPA latents already respond that way. A probe fit the best affine map from control to perturbed cells and a nonlinear map, and compared how much of the held-out response each explains, using a calibrated energy distance. The nonlinear map explains about $1.5\%$ more. Round 4's large generators were large, not curved: what failed there was the near-identity assumption, not linearity.

Round 16 then asked which assumption in the transition does any measurable work. It trained four transitions by the same objective, each changing one assumption from its neighbor:

1. an affine map, $z' = (I + M_p) z + b_p$;
2. the same map written through the exponential, $z' = \exp(M_p) z + b_p$;
3. a nonlinear velocity field that does not depend on time, $dz/dt = v(z, c)$, integrated from $t = 0$ to $t = 1$;
4. a nonlinear field that does, $dz/dt = v(z, t, c)$.

All four were trained by the energy distance plus a least-action penalty, $\lVert M_p \rVert_F^2$ for the operators and the kinetic energy of the path for the fields, on four encoders: the frozen JEPA encoder, both jointly trained encoders, and projected Geneformer. Pooled over encoders they score $0.882$, $0.882$, $0.884$ and $0.883$ in $\Delta r$. Every adjacent contrast's simultaneous interval lies inside $\pm 0.02$, the margin fixed in advance as too small to matter: the exponential within about $0.001$ of the affine map, nonlinearity within $0.013$, time dependence within $0.002$. The probe, rerun on all four encoders, finds each encoder's response affine to within about $1.5\%$, and the fitted fields move cells along paths only 1% to 2% longer than a straight line.

**What this means for GRL.** Part 2 §4.4 chooses the exponential map for what it guarantees: invertibility, a group to compose in, and an algebra whose bracket measures non-commutativity. None of those guarantees is exercised by a single application. At $T = 1$, $\exp(M)$ and $I + M$ are two parameterizations of the same family of affine maps, and on these data they predict identically. The case for the exponential therefore rests on composition in time, which is exactly what cell perturbation cannot reach. This sharpens §5.4: the claims that distinguish an operator from a learned displacement all live at $T > 1$.

One observation bears on the near-identity finding, though it was not tested. With the shift $b_p$ alongside the matrix, round 16's operators stayed close to the identity at the weak penalty of $10^{-4}$: the median of $\lVert A_p - I \rVert_F$ over perturbations is $1.4$ to $2.1$ across encoders, against about $6$ for round 3's shift-free operator and about $11$ for round 4's per-gene generators. A separate shift may let the matrix leave the mean displacement to $b_p$ and stay near the identity, which would ease the conflict of §5.3. Whether it does is a question for a pre-registered comparison, not this cross-round reading.

### 5.8 A finding this repository should adopt

Four separate times in ssl-lab, a change that improved the training objective did not improve, or worsened, the model on the endpoint: an optimal-transport coupling, a dispersion anchor, and a stochastic operator arm whose energy distance fell while its downstream score dropped; and in round 16, nonlinear fields whose transported latent clouds matched the real held-out ones better than the operators did on every encoder (energy distance $0.519$ against $0.445$ on one of the jointly trained encoders), with no gain once decoded into expression. **A better training loss is not a better model.** Part 2 §4.2 offers a subadditive composition-energy bound as though the energy functional were self-evidently the right thing to minimize. Four instances of that inference failing on real data is worth more than the bound.

---

## 6. What Comes Home, and When

The intended flow is that ssl-lab develops the constructs against a real domain, and once they hold, the abstractions refactor into `src/grl/`. The candidates, ranked by what actually survived:

- **The near-identity diagnostic.** Measure $\lVert M \rVert_F$ and $\lVert A - I \rVert$, and gate on them, because a bracket read outside the near-identity regime is a magnitude readout wearing a theorem's clothes. It nearly produced a fake refutation in round 4. Any GRL code that exponentiates a generator should carry this check from the first commit.
- **Ceiling before attribution, and one assumption per arm.** Before crediting an operator, measure how much the stage it occupies can move the metric. When comparing operator forms, change one assumption per arm and fix an equivalence margin in advance, so that "this assumption does no measurable work" is a reading the experiment can return rather than a failure to reject. Round 16 is the template.
- **The basis-and-policy parameterization.** A policy maps the condition to coefficients on a shared basis of generators, zero-initialized so every operator starts at the identity, with a least-action penalty on $\lVert M \rVert_F^2$ and a separate shift. This is GRL's "the policy constructs the operator" at the $T = 1$ corner, and it is stable and cheap to train.
- **The exponential map, with its scope stated.** $A = \exp(M)$ is buildable and stable, and at $T = 1$ indistinguishable from $I + M$. It earns its place only where operators compose in time. One implementation detail travels with it: apply the operator as its departure from the identity, $z + (A - I)z$. On GPUs, PyTorch's default matrix multiplication rounds its inputs to TF32, a reduced-precision format, so $Az$ moves a vector slightly even when $A$ is exactly $I$; the departure form keeps an identity operator exact.
- **The group composition rule**, generalized from the symmetric product ssl-lab used for simultaneous pairs to the time-ordered product GRL needs for sequences. Untouched by the refutation, which tested the even half; the time-ordered product is how the odd half becomes visible at all.
- **The bracket as a first-class computable.** $[M_A, M_B]$ and its Frobenius norm, **demoted to a diagnostic, not a training signal.** As a quantity to inspect it is fine. As a thing to fit, it failed, and the diagnosed cause was identifiability rather than anything about biology.
- **Marginal matching via energy distance**, for the regime where paired transitions do not exist, with per-pair error kept as the given-coupling special case. Lower priority for GRL, which usually has the pair, but conceptually clarifying.

The trigger for the `examples/` convention is worth stating plainly, because it governs when this repository grows a topic directory. `examples/<topic>` exists to put code into real use *while* the reusable abstraction is built under `src/`, so the examples test whether the abstraction is correct rather than demonstrating it after the fact. That means a topic directory earns its place the moment there is a generator or exponential map in `src/grl/operators/` for it to exercise. Creating one before then would produce a plan filed in a directory reserved for software.

**The next special case is sequential.** ssl-lab's next application, still pending, is digital phenotyping: passive sensor streams from a phone or wearable, such as continuous glucose monitoring in diabetes, encoded into a latent state, with interventions such as a medication change, a meal or a behavioral nudge. It lifts three of the restrictions in §3 at once. There is a clock. The same person is observed before and after an intervention, so transitions are paired and the equivariance loss of Part 3 §8 becomes available. And interventions arrive in sequence, so the order of two actions is observable and the swap-odd half of the bracket, GRL's own claim, can finally be tested. ssl-lab's [worked diabetes example](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/05-worked-example-diabetes.md) sets out what that model would look like.

So the work that comes back to GRL brings practical experience with it: a way to set up an operator and train it, checks that show when its bracket can be trusted and when its score means something, and a habit of changing one assumption at a time. It also brings back a better question. The cell experiments showed that matching one population to another leaves a generator too free for its bracket to mean much. How much more would the bracket tell us if we could watch the same subject move step by step, through one action after another? The next special case is a chance to find out.

---

## 7. Where This Leaves the Series

Parts 1-3 argued that actions should be operators, showed how to construct them from parameters, and extended the kernel machinery to learned feature maps. Every step was formal. The series ended with a frontier and no experiment.

Part 4's contribution is that the experiment now exists and has produced findings that constrain the theory rather than decorate it:

1. **The exponential map works and is buildable, and at $T = 1$ it does no measurable work.** Part 2 §4.4 is not aspirational; it runs. On a single application it predicts exactly as the plain affine map does, so its value is a claim about sequences.
2. **The bracket remains the right object mathematically, and the one attempt to tie it to a measurement failed.** The theorem is a theorem, and confirmed synthetically. The empirical bridge, from a learned generator's bracket to a measured interaction, broke on identifiability, in the domain least able to support it. The even half has one negative result attached; the odd half, which is GRL's own claim, is untested.
3. **The operator did not beat simpler models.** It ties a transport flow on every encoder tried, and every learned model, operator included, trails the training-free sum of the single-gene effects.
4. **Ceiling analysis before attribution works.** It said the transition had nothing to give and the decoder was losing the signal. The pipeline then rose from $0.645$ to $0.917$ through the encoder and the decoder, with the operator family unchanged.
5. **A near-identity claim is a claim about a coordinate system**, and it does not cross an encoder for free. Part 2 §4.4's exponential map and §4.2's least-action energy both assume the operator lives near the identity without asking near the identity *of what space*. Measure it; do not assume it.
6. **In these latent coordinates the response is close to affine, but the populations are not single clouds.** A nonlinear map adds about $1.5\%$, and nonlinear or time-dependent fields predict no better. Yet most perturbations split cells into groups that no invertible map of the control cloud can produce, which points to transitions with randomness in them rather than to more expressive deterministic ones.
7. **Sequential actions remain the frontier**, and are now the *only* place the compositional claim can still be tested as intended. Digital phenotyping is where ssl-lab will meet them next.

Put together, these findings point somewhere specific. An action operator can be built, trained on real data, and brought level with a transport flow. For a single action, adding up the individual effects is still the prediction to beat. What an operator offers beyond that should show when actions follow one another, because that is where their order begins to matter. Testing it takes three things that cells could not give us: a clock, so that actions have an order; the same subject observed before and after each action; and an encoder trained on the changes the operator is meant to describe. Following a person through time supplies the first two and makes the third possible. That is where this story picks up next, and where GRL's own claim about the order of actions gets its first test.

---

**Related documents:**

- Part 1: [The GRL0 Gap](./01-the-grl0-gap.md). What the first version of the formalism left open, and how Part 2 closes it.
- Part 2: [Action Operator Formalization](./02-action-operator-formalization.md). Sections 3.6 and 4.4 are what ssl-lab built.
- Part 3: [From Fixed Kernels to Learned Kernels](./03-from-fixed-to-learned-kernels.md). Section 10's frontier is this chapter's subject.

**In ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)):

| Document | What it covers |
|---|---|
| [Action operators: the on-ramp series](https://github.com/pleiadian53/ssl-lab/tree/main/docs/action_operator) | From actions to operators, the operator gallery, the algebra of composition, and the JEPA connection |
| [Operator world models](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/index.md) | The world-model reading: conditioning JEPA on actions, generator bases, and a worked diabetes example |
| [The action-operator arm](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/README.md) | The operator for perturbation response: its code, a development series from what an operator is to training it, and its open questions |
| [Why the operator may be linear](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/02-why-linear-koopman.md) | The Koopman argument, and the premise the encoder never satisfied |
| [The results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md) | The authoritative running scoreboard, with one page per round |
| Round pages: [3](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-03-action-operator.md), [4](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-04-operator-algebra.md), [5](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-05-koopman-probe.md), [7](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-07-additive-reference.md), [16](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-16-transition-form.md) | The operator, the bracket test, the linearity probe, the additive reference, and the form of the transition |
| [The ceiling](https://github.com/pleiadian53/ssl-lab/blob/main/docs/experimental-method/07-the-ceiling.md) | The ceiling analysis |
