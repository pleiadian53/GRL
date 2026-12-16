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

***Figure 1.** Three ways to say "act". The operator on the right is computed rather than sketched: it is an affine map of the kind this chapter puts to the test.*

Read Figure 1 from left to right and watch what the word "action" comes to mean. In standard RL the agent picks an item from a menu, "right", and the environment decides what that does to the state $s$. In GRL0's navigation example the agent sets two dials, a distance $\Delta r$ and an angle $\Delta\theta$, and a rule written for that domain turns them into the next state $s'$. On the right, the agent builds the transformation itself. The operator $\hat{O}$ is one rule that says where every state goes: the whole gray grid turns, stretches and shifts into the blue one, and the state the agent happens to occupy is carried along with the rest.

Now think of each open circle as one cell before a gene is activated. Activating the gene is a single action, yet it acts on the entire population, and an operator lets each cell travel a different distance depending on where it started. Learning such an operator from real cells is what this chapter is about.

GRL is where the theory of action operators is written down. Learning to use one is a more practical matter: how to set up an operator so that it can be trained, how to train it, and how to tell whether it did any work. Those questions are being worked out in the sibling project **ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)), one special case at a time. A special case here is a real problem, with real data, that needs only part of the framework. Each one teaches us something about operators, and knowing which parts of the framework it left out tells us how far to trust the lesson. If a problem applies only one action, for example, it can teach us how to train an operator, but it cannot tell us what happens when many actions follow one another.

In this chapter we will use [**cell-perturbation response**](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/README.md) as our running example, because it is the "simplest" test we could ask for. Predicting how a cell reacts when a gene is switched on is, of course, a hard problem in its own right: thousands of genes can shift at once, the measurements are noisy, and no cell is ever seen both before and after. Anyone who has built a generative model for this kind of data will smile at the word "simple".

For an action operator, though, the setup could hardly be simpler. Take a dish of cells, switch on one gene or perhaps two, and see what the cells turn into. There is one action and one change, with no earlier action to account for and no later one to plan. The biology can be as complicated as it likes, and we still get to study the operator by itself: how to build one, how to train it, and how to tell whether it did any work.

One action at a time only takes us so far, though. Most of what we do comes in sequences. So we will keep a second example in view, one where the order of actions starts to count: [**digital phenotyping**](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/README.md), which means following a person's health through the devices they carry, such as a watch, a phone or a glucose sensor.

Life outside the dish is rarely as tidy as life inside it. Think of someone living with diabetes. They eat breakfast, take their medication and go for a walk, and each of these acts on a body that the one before has already changed. One operator is no longer enough; we need one for the meal, one for the medication and one for the walk, applied one after another. We will return to this example in §6, once the cells have taught us what they can. Figure 2 puts the two side by side.

![Top: a control cell, drawn with bars for how active each gene is, passes through an action operator labelled "activate gene G" and becomes a perturbed cell, where gene G is much more active and several other genes have moved up or down. Bottom: a person moves through four states as a meal, a medication and a walk act one after another.](./images/cell-perturbation-operator.svg)

***Figure 2.** One action on a cell, and many actions on a person. The bar heights are made up to show the idea.*

Look at the top row of Figure 2 first. The state $s$ of a cell is its list of gene activities, drawn here as bars. The action is to switch on one gene, marked $G$. Its own bar shoots up, but it does not move alone: other genes respond, some rising and some falling, and the cell settles into a new state $s'$. The operator $\hat{O}$ stands for that whole change, from one full set of bars to the other. The same action is given to a whole population of cells, which is why Figure 2 shows several cells.

The bottom row is where the story goes next. Each action starts from the state the previous one left behind, so it may matter whether the walk comes before the meal or after it. That is the question cells could not ask.

**From a line of theory to something that learns.** Part 2 §4.4 describes a policy that emits an element $X$ of a Lie algebra, in practice a matrix saying which way to push the state, and lets the exponential map $\exp$ turn that push into a full transformation. On paper this takes one line. Making it learn raises questions the line leaves open. Should every action have its own generator, or should they share a few? How large may a generator grow before the algebra stops describing it? And when the score improves, how do you know the operator earned it, rather than the encoder in front of it or the decoder behind it? Real data settles questions like these faster than more theory does, so the first version that learns from measurements was built in ssl-lab, with cells as its subject. The affine, field and kernel operators in `src/grl/operators/` are the base it will build on here. As the practical examples mature, the work returns to this repository for a more complete treatment of action-operator learning, with generators, the exponential map and composition in time. §6 describes what is ready to make that trip.

**Then the cells started answering back.** The test is easy to state: show the model single genes and some pairs, then ask what happens under twenty pairs it has never seen. Sixteen rounds later, four answers stand out.

- **The operator learns, and the parts around it matter most.** The correlation between predicted and measured change climbed from $0.645$ to $0.917$ with the same family of operator. The gains came from a better encoder and decoder.
- **Simple models are strong opponents.** The operator draws level with a transport flow, which learns to carry control cells to their outcome. Adding the two single-gene effects together, with no training at all, still predicts better than any model learned so far.
- **The bracket has not yet found its measurement.** It did not track the genetic interactions biology measured, and [Part 4a](./04a-does-the-bracket-predict-interaction.md) traces why: matching one population to another leaves the generators too free for their bracket to mean much.
- **One step is too short to show what an operator adds.** Applied once, the exponential map predicts as well as a plain affine map and no better, and nonlinearity and time dependence add nothing measurable either. What sets an operator apart is how it composes, and that calls for actions that follow one another.

The last answer sets the direction. Cells showed how to build an operator, train it and check its work; sequences of actions are where its algebra can be put to the test. The rest of the chapter tells that story, beginning with why a reinforcement learning project went looking for its first experiment inside a cell.

---

## 2. Why Start Inside a Cell?

Most reinforcement learning projects start with something like a cart balancing a pole. There, the action really is a choice between two buttons, push left or push right, and calling it an operator would add a word and no insight. The idea of an operator shows its worth where an action transforms the whole state at once. We wanted a place where that is plainly true, and where measurements could tell us if we were wrong. A cell turned out to be both.

**One switch changes everything.** The technique behind the data is called CRISPR activation, and it turns a chosen gene up inside a living cell. A cell's state $s$ is how active each of its roughly 20,000 genes is. Genes regulate one another, so turning one up sends a ripple through many others, and the whole list changes. The action is a map from one full state to another, which is exactly what Definition 1 of Part 2 calls an action operator.

**There is plenty to learn from.** In 2019, Norman and colleagues published measurements of human blood cancer cells under 237 conditions: 105 genes activated one at a time, 131 pairs activated together, and cells that were left alone for comparison.

**Pairs put composition to the test.** Part 2 §4 claims that operators can be combined, and that how they combine has structure. Here that claim turns into a question with an answer. Teach a model the single genes and some of the pairs, then ask it about a pair it has never seen. To answer, it has to combine two actions, and the real cells are there to compare with.

**Biology keeps its own score.** When two genes together do something other than the sum of what each does alone, biologists call it a **genetic interaction**, or epistasis, and they can measure it. GRL has a quantity of its own for how far two actions depart from simply adding up: the bracket, which §4 introduces. So a piece of GRL's algebra could be set beside a number from the laboratory, one that had been measured with no thought of GRL at all.

That last point is why we call this a minimum viable experiment. It is small, and it can prove us wrong.

---

## 3. The Model, and What It Leaves Out

Before the results, it helps to see what was actually built. This section opens up the model, then goes through the ways it is simpler than the framework of Parts 1-3. Keep those in mind when the results arrive, because they tell you which results speak about operators in general and which only about this setting.

### 3.1 A relay with an operator in the middle

A cell's state is a long list of gene activities, thousands of numbers that rise and fall together in complicated ways. An operator acting on that list directly would be enormous. So the work is passed along a relay, shown in the top half of Figure 3.

![Top: a control cell passes through an encoder and becomes 256 numbers, the operator moves those numbers, and a decoder turns them into a perturbed cell. Bottom: inside the operator, a policy reads which genes to activate and sets sixteen sliders that mix sixteen shared matrices into one generator, the exponential turns the generator into a matrix, and a second network supplies a shift.](./images/operator-model.svg)

***Figure 3.** The model from end to end, and a look inside the operator. Sliders and shades are made up to show the idea.*

First, an **encoder** $E$ condenses the cell's state $s$ into 256 numbers, $z = E(s)$, called its **latent state**. Then the **operator** moves $z$ to a new latent state $z'$. Last, a **decoder** turns $z'$ back into gene activities, and we have a predicted cell.

The operator is the piece this chapter cares about, but it can only be as good as its neighbors allow. That is why the experiments tried several encoders. The first was a JEPA, which learns by predicting hidden parts of a cell's profile from the parts it can see, and was then frozen. Later ones were trained together with the decoder. One more was Geneformer, a large model that others had already trained on millions of cells, with its output condensed to the same 256 numbers. A finding about the operator that holds for all of them is worth more than one that holds for a single encoder.

### 3.2 How an operator is built for each perturbation

There are hundreds of perturbations, and learning a separate $256 \times 256$ matrix for each would leave nothing to say about a pair of genes the model has never seen. So the model learns a small shared vocabulary of moves and describes every perturbation as a mix of them. The bottom half of Figure 3 shows how.

Think of a mixing desk with sixteen sliders. Each slider controls one **basis matrix**, a $256 \times 256$ matrix that stands for one way of moving the latent state. The sixteen matrices $B_1, \ldots, B_{16}$ are learned during training and shared by every perturbation. What changes is the position of the sliders. A small network called the **policy** looks at which genes are being activated and sets them. This is GRL's central idea at work: the policy does not pick an action from a list, it builds one.

In symbols, for a perturbation $p$, meaning the gene or pair of genes to activate:

$$c = e(p), \qquad \alpha = \pi(c), \qquad M_p = \sum_{i=1}^{16} \alpha_i B_i,$$

$$A_p = \exp(M_p), \qquad z' = A_p z + b_p.$$

Piece by piece:

- $e(p)$ turns the perturbation into a list of numbers $c$ that the networks can read. For a pair, it adds together what it has learned about each of the two genes, and that is how the model can describe a pair it has never seen.
- $\pi$ is the policy. Its output $\alpha$ holds the sixteen slider positions $\alpha_1, \ldots, \alpha_{16}$.
- $M_p$ is the resulting mix, called the **generator**. It says which way to push.
- $A_p = \exp(M_p)$ is the **matrix exponential** of the generator, which turns that push into a finished move.
- $b_p$ is a **shift** that moves every cell by the same amount. A second small network computes it from $c$. The first rounds did without it, and round 16 added it.

Training starts with every slider at zero. Then $M_p = 0$ and $A_p$ is the identity matrix $I$, so each perturbation begins as "nothing happens" and has to earn every move away from that. A gentle penalty on the size of the generator, the **least-action penalty** $\lVert M_p \rVert_F^2$, keeps pulling it back toward zero. It is the sum of the squares of all the entries of $M_p$.

Round 4 used a different design for one particular question: every gene got a generator of its own, and a pair was built by multiplying the two operators. [Part 4a](./04a-does-the-bracket-predict-interaction.md) tells that story.

### 3.3 What is simpler here than in the general framework

| Question | In the general framework | In the cell experiments |
|---|---|---|
| How many actions follow one another? | As many as the task needs | One. Control cells become perturbed cells, and the story ends there ($T = 1$, where $T$ counts the actions) |
| What is an action? | Anything that transforms the state | Activating one gene, or two genes at the same moment |
| What shapes can an operator take? | Affine, field, potential, kernel, attention | Affine, $A_p z + b_p$. Round 16 also tried nonlinear fields |
| What does the policy look at? | The current state | The perturbation. Every cell that receives it is moved by the same operator |
| How do two actions combine? | In order, one after the other | With no order, since both genes are activated at once |
| What drives the learning? | Reward, gathered over time | How closely the predicted cells match the real ones. There is no reward and no environment |

### 3.4 What the cells will and will not tell us

Three of these differences come from the nature of the data, and they shape everything that follows.

**There is no film, only two photographs.** We see cells that were left alone and cells that were perturbed, and nothing in between. The model is free to describe how a cell travels from one to the other, but no measurement can confirm the route. Only the destination can be checked.

**No cell appears in both photographs.** Measuring a cell's gene activity destroys it, so we never see the same cell before and after. Part 3 §8 trains an operator by comparing its prediction with what really happened to the same state:

$$\mathcal{L}_{\text{equiv}} = \lVert E(\hat{O}_\theta(s)) - f_\theta(E(s)) \rVert^2.$$

Here $\hat{O}_\theta$ is the action on the real state, $f_\theta$ is its counterpart on the latent state, and $\theta$ stands for their parameters. For cells, this loss cannot be computed, because the two halves of the comparison never exist together. ssl-lab compares crowds instead. It moves a whole cloud of control cells, sets it beside the cloud of perturbed cells, and measures how far apart the two clouds are with a quantity called the **energy distance**. This idea is useful beyond cells. Whenever before and after cannot be matched one to one, crowds can still be compared, and when they can be matched, Part 3's loss is there to use.

**An operator can reshape a crowd but not split it.** Because $A_p = \exp(M_p)$ can always be undone, it can stretch, turn and shift a cloud of cells, but it can never tear one cloud into two. Real cells sometimes do split: some respond to the perturbation and others hardly notice. Round 16 looked for signs of this by asking whether two clusters describe the perturbed cells better than one does, beyond what the same check finds in control cells. Depending on the encoder, 63% to 75% of perturbations showed such signs. The main score in this chapter is an average over cells, so it does not notice the split. An operator with some randomness in it could send similar cells to different places, and that is one of the ideas waiting to be tried.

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

It helps to see this happen to a shape. Take a square of states, mark one corner, and apply half a step of each move, $\exp(tA)$ and $\exp(tB)$ with $t = \tfrac{1}{2}$, in both orders, as in Figure 4:

![The same two moves in two orders. Top: a square is sheared, then stretched. Bottom: the same square is stretched, then sheared. Right: laid over each other, the two results share a base and a height but lean by different amounts, and an arrow marks the gap between the two places where the marked corner ends.](./images/bracket-order-matters.svg)

***Figure 4.** The same two moves, in two orders. Every shape is computed from the matrices $A$ and $B$ above.*

The shear $A$ slides the top of the square sideways, and the scaling $B$ stretches it wide and presses it flat. Now follow the marked corner. Shear first, and the stretch that comes after pulls the lean wider. Stretch first, and the square is already flat when the shear arrives, so it leans less. Both routes end with the same width and the same height, yet the corner lands in two different places, $0.52$ of a side apart.

The bracket sees that gap coming. For small steps the two results differ by $\exp(tA)\exp(tB) - \exp(tB)\exp(tA) \approx t^2 [A,B]$. Applied to the marked corner, $t^2 [A,B]$ is a move of $0.50$ to the left, which is nearly the arrow in Figure 4. Swap the roles of $A$ and $B$ and the arrow keeps its length and turns around. So the bracket carries two pieces of news: its size says how far apart the two orders land, and its sign says which order you took.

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

The even half has already had its first test. ssl-lab asked whether pairs of genes with larger learned brackets are also the pairs with larger interactions in the lab, and in that experiment they were not. [Part 4a](./04a-does-the-bracket-predict-interaction.md) tells how the test was done and works out what the answer means for other problems. The split in the table is unaffected, because it follows from the mathematics: simultaneous actions can show only the even half, and sequential actions can show both. What both settings still need is a way to learn generators whose brackets carry real information, and the cell experiments give some good clues about what that takes.

This also supplies a concrete instruction for this repository: `ComposedOperator` should be rebuilt as the time-ordered product. Writing $c_k$ for the action taken at step $k$, and $M_{c_k}$ for the generator that action configures, a plan of $T$ actions carries the latent from $z_0$ to $z_T$ by

$$z_T = \left( \prod_{k=T-1}^{0} \exp(M_{c_k}) \right) z_0 = \exp(M_{c_{T-1}}) \cdots \exp(M_{c_1}) \exp(M_{c_0}) z_0.$$

The index running *downward*, from $T-1$ to $0$, is doing real work and is easy to misread. Matrices apply right-to-left, so the factor nearest $z_0$ acts first. The **first** action $c_0$ sits at the **rightmost** position, and the last action sits at the left. Written out for $T = 2$, "do $c_0$, then $c_1$" is $\exp(M_{c_1})\exp(M_{c_0}) z_0$, which reads backwards compared to the order you would say it aloud. Swapping those two factors is not a cosmetic change. By the BCH series it changes the result by $[M_{c_0}, M_{c_1}]$ to leading order, which is precisely the path-dependence the sequential setting exists to measure.

Any sum-inside-the-exponential form, $\exp(\sum_k M_{c_k})$, should be kept only where it is labelled for what it is: a commutative approximation, valid when the brackets vanish and wrong otherwise. Any model that aggregates a sequence of interventions by summing their coefficients has silently assumed they all commute.

---

## 5. What Has Come Back So Far

This section tells the story of sixteen rounds of experiments, as of 2026-12-11. Each round asks one question, and its answer usually decides what the next round should ask. The full record, with every setting and number, is ssl-lab's [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md), which has one page per round. If the ledger and this chapter ever disagree, trust the ledger.

**The test.** Norman's data includes many pairs of genes that were activated together. Twenty of those pairs are set aside, and no model sees them during training. A model learns from single genes and from other pairs, and is then asked what cells will look like when two particular genes are activated together for the first time.

**The score.** For each of the twenty pairs, pick the 20 genes that respond most clearly, meaning the ones a standard statistical test separates best from unperturbed cells. Write down how much each of those genes changed in the real cells, and next to it how much the model said it would change. The main score, written $\Delta r$ and called the **$\Delta$-correlation**, is the Pearson correlation between those two lists, averaged over the twenty pairs. A score of 1 means the model got the pattern right: which genes go up, which go down, and in what proportion.

Correlation has a blind spot. A model that predicts every change at half its real strength still scores 1. So later rounds added a second number, the **relative error** $e_p$, where $p$ stands for the pair. It is the distance between the predicted and the measured changes, divided by the size of the measured change. An $e_p$ of $0.3$ means the prediction misses by 30% of the effect, so lower is better.

**When is a difference real?** Every trained model is trained three times from different random starting points. When this section says that one model beats another, or that two tie, it relies on a 95% interval for the difference between them. The intervals are widened when several comparisons are read together, so that none of them looks like a win by luck.

### 5.1 The operator learned, and its neighbors did the heavy lifting

The operator works in the middle of a relay. An encoder turns a cell into a list of 256 numbers, the operator moves those numbers from "before" to "after", and a decoder turns the result back into gene expression. In round 3, its first try, the operator scored a $\Delta r$ of $0.645$. By round 16 the same family of operator scored $0.917$.

What changed was the rest of the relay. ssl-lab measured how much of the score each stage was giving up, and found that even a perfect operator would have reached only $0.679$ in round 3, because the decoder was losing the signal. Fixing the decoder, and then training it together with the encoder, brought the rise. A transport flow, which learns a velocity for every point and lets cells drift along it, rose by the same route and scores $0.921$, level with the operator.

The habit to take from this is simple. **Before giving an operator credit or blame for a score, check that a better operator could have changed it.**

### 5.2 The model to beat is a sum

Suppose you know what gene $A$ does alone and what gene $B$ does alone, and someone asks about the two together. The natural guess is to add the two effects. That guess needs no training, and it scores $0.961$, higher than any model the project has trained. It is also closer on size, with a relative error of $0.29$ against $0.44$ for the best operator.

Genes do interact, and the same data show it. But most of what a pair does, its two genes already do on their own, and what remains is hard to learn from 91 training pairs. Learning how actions combine will pay off where there is more to learn from.

### 5.3 The bracket did not follow genetic interaction

Biologists measure how far a pair's effect departs from the sum of its two single effects. The bracket measures how far two operators depart from simply adding up. Round 4 asked whether the two go together, and they did not, in the 91 training pairs or in the 20 held-out ones.

The likely reason is that the training left the generators too free. It asked each one to move a cloud of control cells onto a cloud of perturbed cells, and many different matrices can do that equally well, so nothing settled what their brackets should be. [Part 4a](./04a-does-the-bracket-predict-interaction.md) tells the whole story, including a first test that almost fooled us, and works out which of these difficulties would go away when a person is followed over time.

### 5.4 One action is too short to show what an operator can do

Round 16 trained four versions of the transition, from a plain affine map to a nonlinear field that changes with time, on four different encoders. All four scored the same, between $0.882$ and $0.884$, and the comparison was precise enough to rule out any difference that would matter.

For the exponential map this makes sense. What it offers is a way to undo operators, to chain them, and to ask whether their order matters, and a single action uses none of that. The reasons to prefer it all begin with the second action.

[Part 4b](./04b-where-the-score-comes-from.md) follows the score through all of these rounds: the first tie and why it told us so little, the repairs to the decoder, the sum that is so hard to beat, and the four transitions side by side.

---

## 6. What Comes Back to GRL

The plan from the beginning was to work things out on a real problem and then bring home what holds up. Here is what is ready to travel.

**Ways to build an operator**

- **The mixing desk.** A policy sets a few sliders, the sliders mix a small set of shared matrices, and a separate shift moves everything together. Every operator starts out as "do nothing", and a gentle penalty keeps it from growing without reason. This is GRL's idea of a policy that builds its action, and it trains quickly and reliably.
- **The exponential map, for sequences.** It can be built and trained, and its promises start to count once there is a second action. One practical tip comes with it: compute the move as $z + (A - I)z$ instead of $Az$. The two are equal on paper, but graphics cards round their numbers, and the first form guarantees that an operator set to "do nothing" really does nothing.
- **A rule for chaining.** The cell experiments multiplied operators symmetrically, because the two genes arrive together. In GRL, actions arrive in order, and the time-ordered product of §4 is the version to build.

**Checks that tell you what to believe**

- **How much room is there?** Before crediting an operator for a score, or blaming it, find out the best score that a perfect operator could have reached.
- **How far has it moved?** Before reading anything into a bracket, measure the size of the generators and how far $A$ is from the identity. Round 4 nearly drew a conclusion from a bracket that only reflected size.
- **What changed?** When comparing two kinds of operator, change one thing at a time, and decide in advance how small a difference is too small to matter. Then a tie is an answer too.

**Ideas to keep close**

- **The bracket is for looking, not yet for training.** It is a fine thing to inspect. Before a model can be asked to match it, the data have to settle what the generators are.
- **Crowds can be compared when individuals cannot.** The energy distance trains an operator even when no one is ever seen both before and after. GRL will often have the matched pairs, but it is good to know what to do without them.

The code will follow the same path. The operators in `src/grl/operators/` gain generators and the exponential map first, and worked examples appear next to them, so that each new piece is used as soon as it is written.

**The next special case is a person.** ssl-lab's next application is digital phenotyping, which follows someone through the sensors they carry. Continuous glucose monitoring in diabetes is a good example: the state is encoded from the readings, and the actions are a meal, a change of medication or a walk. Three things that the cells could not offer come together here. There is a clock. The same person is seen before and after each action, so the paired loss of Part 3 §8 can be used. And actions arrive one after another, so their order can be observed. ssl-lab's [worked diabetes example](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/05-worked-example-diabetes.md) shows what such a model could look like.

It also takes up the question the cells left us with. Matching one population to another left the generators too free for their bracket to mean much. How much more would the bracket tell us if we could watch the same person move step by step, through one action after another?

---

## 7. How to Read Parts 1-3 Now

Parts 1 to 3 argued that actions should be operators, showed how to build them, and let the kernels learn. The ideas stand. What the cells add is experience, and it is worth having at hand when you go back to those pages.

| In the theory | What the cell experiments add |
|---|---|
| A policy can emit a generator, and the exponential map turns it into an operator (Part 2 §4.4) | It can be built and trained on real data. With a single action it predicts exactly as well as a plain affine map, so its advantages are something to look for in sequences |
| Good operators do little: prefer the ones with small energy (Part 2 §4.2) | "Little" depends on where you measure. A small change in a cell's genes was a large move in the encoder's numbers |
| The bracket says whether the order of two actions matters (Part 2 §4) | The mathematics holds. A bracket that has been *learned* needs richer data behind it before it can be read as a measurement |
| Representations can be learned instead of fixed (Part 3) | They matter a great deal. Improving the encoder and the decoder raised the score from $0.645$ to $0.917$, while changing the form of the operator made no measurable difference |
| Operators can be undone (Part 2 §4.3) | Useful for composing them, and a limit too: many cell populations split into groups, and an operator that can be undone cannot split anything. Some randomness may be needed |

Put together, these findings point somewhere specific. An action operator can be built, trained on real data, and brought level with a transport flow. For a single action, adding up the individual effects is still the prediction to beat. What an operator offers beyond that should show when actions follow one another, because that is where their order begins to matter. Testing it takes three things that cells could not give us: a clock, so that actions have an order; the same subject observed before and after each action; and an encoder trained on the changes the operator is meant to describe. Following a person through time supplies the first two and makes the third possible. That is where this story picks up next, and where GRL's own claim about the order of actions gets its first test.

---

**Next:** [Part 5: The Operator You Mean and the Operator You Build](./05-the-operator-you-mean-and-the-operator-you-build.md). Version 3 begins by restating the formalism with what these experiments taught.

---

**Related documents:**

- [Research](../research/README.md): how the theory here and the experiments in ssl-lab feed each other.
- Part 1: [The GRL0 Gap](./01-the-grl0-gap.md). What the first version of the formalism left open, and how Part 2 closes it.
- Part 4a: [Does the Bracket Predict How Genes Interact?](./04a-does-the-bracket-predict-interaction.md) The experiment behind §5.3, and what it means for other problems.
- Part 4b: [Where the Score Comes From](./04b-where-the-score-comes-from.md) The experiments behind §§5.1, 5.2 and 5.4.
- Part 2: [Action Operator Formalization](./02-action-operator-formalization.md). Section 4.4 describes the operator that ssl-lab built.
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
