# Part 7: Basis, Gauge and Least Action

**Series:** Action Operators in Generalized Reinforcement Learning  
**Part:** 7, version 3  
**Audience:** Readers who want to know where a learned generator comes from, what can be read off it, and how the least-action penalty should be placed  
**Prerequisites:** Part 6 (generators and the exponential). Part 2 §4.2 and §5 introduce the energy that this part revisits.

---

## 1. Where Part 6 Left Off

Part 6 treated the generator $M$ as one matrix. For the navigator that is fine: $M$ is $4 \times 4$ and written down by hand. For a learned operator on a latent of $D = 256$ numbers, $M$ has $65{,}536$ entries, and a policy that had to output all of them for every action would learn slowly and generalize poorly. In practice the generator is assembled from parts:

$$c \xrightarrow{\ \pi\ } \alpha \longrightarrow M = \sum_{i=1}^{m} \alpha_i B_i \xrightarrow{\ \exp\ } A = \exp(M).$$

An action description $c$ (a gene to activate, the grams of a meal, a speed and a turning rate) goes through a **policy** $\pi$ that outputs a short vector of **coefficients** $\alpha \in \mathbb{R}^m$. The coefficients mix a set of **basis generators** $B_1, \ldots, B_m$ into the generator, and the exponential turns the generator into the operator.

This makes precise the title of Part 1's first piece, "the action is the transformation; parameters are its coordinates." The basis is a coordinate system on the space of generators, and $\alpha$ holds the coordinates. The navigator already has this form: its basis is $\{B_{\text{drive}}, B_{\text{turn}}\}$ and its coefficients are the speed and turning rate, $\alpha = (v, \omega)$.

The three objects carry different weight:

| Object | What it decides |
|---|---|
| The basis $\{B_i\}$ | Which transformations can be represented at all, which interactions between actions can be represented, and whether anything can be read off a single generator |
| The policy $\pi$ | How an action description selects among the representable transformations |
| The energy $E$ | How far an operator may depart from doing nothing, and therefore how far a plan can be trusted |

---

## 2. What a Basis Decides

### 2.1 What can be represented

The generator lies in the span of the basis, so the operator lies in whatever part of the group that span can reach. Part 6 §5 showed that restricting the generator restricts the operator to a subgroup. The basis is how that restriction is applied in practice: a basis of skew-symmetric matrices makes every action a rotation, however the data push. Structure enters as a fact about the architecture, not as a penalty the optimizer can trade away.

### 2.2 Which interactions can be represented

Part 8 shows that how two actions interact is governed by the **commutator** of their generators, $[X, Y] = XY - YX$. The basis confines every commutator the model can produce.

**Proposition 7.1 (Bracket confinement).** If $M_A = \sum_i \alpha_i B_i$ and $M_B = \sum_j \beta_j B_j$, then

$$[M_A, M_B] = \sum_{i,j} \alpha_i \beta_j [B_i, B_j],$$

so every commutator lies in the span of the pairwise commutators of the basis.

*Proof.* The commutator is bilinear. $\square$

A small basis is therefore a strong prior on interactions, and no basis at all, a dense generator per action, is no prior: the commutator can point in any of $D^2$ directions, including ones the training never constrained. That is what happened in round 4 of the cell experiments, the round whose bracket did not track genetic interaction ([Part 4a](./04a-does-the-bracket-predict-interaction.md)).

### 2.3 Whether composition stays in the family

If every pairwise commutator of the basis is again a combination of basis elements, the span is closed under the bracket. It is then a **Lie subalgebra**, and composing actions never leaves the family the basis describes: near the identity, the generator of a composite is again in the span (this follows from the series of Part 8 §2, which contains only nested commutators).

The navigator's basis is not closed. $[B_{\text{drive}}, B_{\text{turn}}]$ is a third generator, a step sideways, which neither basis element contains. Adding it closes the algebra into the three-dimensional algebra of planar rigid motions. So a navigator that can only drive and turn can still reach, through sequences, a direction no single action provides. Whether a non-closed basis is a defect or a resource depends on the question. For predicting what one action does it is a gap. For planning, Part 8 shows it is what makes parallel parking possible.

### 2.4 The dial

Four kinds of basis span a dial from free to fixed:

| Basis | Construction | Gives | Assumes | Example in this series |
|---|---|---|---|---|
| Free | $m$ learnable dense matrices | Any invertible flow in the span | Nothing beyond invertibility | Cell experiments, round 3 ($m = 16$) |
| Named | One learnable generator per kind of action | Generators attached to actions one can name | That the actions which matter can be named and logged | A person's day: $\exp(M_0 + g M_{\text{meal}} + w M_{\text{walk}})$, with $g$ the grams and $w$ the walking logged in each five minutes ([ssl-lab](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/01-shifts-and-matrices.md)) |
| Structured | Learnable, within a constrained class (skew, $JS$ with $S$ symmetric) | Rotations, energy-conserving flows | That the constraint holds | Part 6 §5 |
| Fixed | Generators given by the domain | Exactly the domain's motions | That the domain's motions are known | The navigator; rigid motions $\mathfrak{se}(3)$ |

The given and learned poles of Part 5 sit at the two ends. A realistic system often wants a hybrid: named generators for the actions it can log, and a small free residual for whatever it cannot. That hybrid has not yet been tested in either project.

---

## 3. The Gauge Freedom

A free basis has a property that decides whether anything can be read off it.

**Proposition 7.2 (Gauge freedom).** For any invertible $m \times m$ matrix $S$, the substitution

$$B_i \mapsto \sum_j S_{ji} B_j, \qquad \alpha \mapsto S^{-1} \alpha$$

leaves every generator $M = \sum_i \alpha_i B_i$ unchanged, and with it every operator and every value of the loss.

*Proof.* $\sum_i (S^{-1}\alpha)_i \sum_j S_{ji} B_j = \sum_j \big(\sum_i S_{ji} (S^{-1}\alpha)_i\big) B_j = \sum_j \alpha_j B_j$. $\square$

A learned free basis is therefore determined only up to a change of basis, and its elements carry no meaning individually. Training returns one arbitrary representative of a whole family of equivalent parameterizations. The eigenvalues of $B_3$ can be computed, and they are arbitrary.

What *is* determined is whatever the substitution leaves alone: the span of the basis, every generator $M$, and every commutator of generators. Those are the quantities that can be read and reported.

**How the gauge is broken.** A named basis helps only when something pins the coefficients. If the coefficients are fixed by the data in physical units, as when $\alpha$ is the logged grams of a meal (a **direct** policy, $\alpha = c$), the substitution would change $\alpha$ and is no longer free, so each generator is identified: $M_{\text{meal}}$ is what one gram of food does. If instead a network outputs the coefficients, it can absorb $S^{-1}$, and the freedom returns. A named basis with one learned scalar per element keeps a smaller freedom, a separate rescaling of each element. Part 9 returns to this as one of four sources of non-identifiability.

---

## 4. Least Action, Placed Correctly

### 4.1 A penalty that regularizes nothing

The least-action principle says that among operators that do the job, prefer the one that moves the state least. It is tempting to apply it to the coefficients, $\lVert \alpha \rVert^2$, since $\alpha$ is what the policy outputs.

**Proposition 7.3 (The rescaling trap).** With a learnable basis, $(c B_i, \alpha / c)$ gives the same generators as $(B_i, \alpha)$ for every $c > 0$, while $\lVert \alpha / c \rVert = \lVert \alpha \rVert / c$.

A penalty on $\lVert \alpha \rVert$ alone can therefore be driven to zero by inflating the basis, at no cost to the fit. It penalizes a choice of units. Three placements work:

- **Penalize the generator**, $E(M) = \lVert M \rVert_F^2$. It is unchanged by any gauge substitution, because $M$ is.
- **Fix the basis scale, then penalize the coefficients.** With a basis that is orthonormal under the Frobenius inner product, $\lVert M \rVert_F = \lVert \alpha \rVert$, and the two penalties coincide.
- **With a direct policy, penalize the basis elements.** The coefficients are physical quantities and cannot be rescaled, so the size of each generator is the thing to keep small. The person-level models in ssl-lab do this, penalizing the squared size of $M_{\text{meal}}$ and $M_{\text{walk}}$.

The navigator's basis is orthogonal, with $\lVert B_{\text{drive}} \rVert_F^2 = \lVert B_{\text{turn}} \rVert_F^2 = 2$, so its energy is $\lVert v B_{\text{drive}} + \omega B_{\text{turn}} \rVert_F^2 = 2(v^2 + \omega^2)$: the squared driving speed plus the squared turning rate, the cost one would write down for a vehicle without thinking about matrices.

### 4.2 The penalty is a kinetic energy, and it depends on the coordinates

For a linear flow $\dot{z} = Mz$, the speed at the state $z$ is $\lVert Mz \rVert$. Averaged over states drawn with covariance $\Sigma$,

$$\mathbb{E} \lVert Mz \rVert^2 = \mathrm{tr}(M \Sigma M^\top),$$

which equals $\lVert M \rVert_F^2$ when the latents are standardized ($\Sigma = I$). So the Frobenius penalty is the mean squared speed of the motion over the data: least action in its literal sense, a kinetic energy.

This also says what the penalty depends on. "Small" is a statement about a space. The cell experiments found that a perturbation that changes a handful of genes among thousands, a small change in expression, was a large motion in the encoder's coordinates: the operator that fit the data best had a median generator norm of $12.4$ ([Part 4a](./04a-does-the-bracket-predict-interaction.md) §3). The near-identity prior was true where it was first imagined and false where it was applied. Two remedies follow, neither yet tested: measure the energy in the space where smallness is believed (for instance through the decoder, in expression space), or train the encoder so that actions become small motions in its coordinates.

### 4.3 What the penalty buys

The person-level experiments in ssl-lab give the clearest evidence of what least action does in a learned operator. In a simulated body where a meal and a walk do not interact, a model trained on two weeks of data with the penalty invented an interaction of $1.4$ mg/dL; the same model without it invented $4.8$ mg/dL, about 40% of the true interaction ($12.3$ mg/dL) in the world where one exists, and forecast worse ([shifts and matrices](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/01-shifts-and-matrices.md)). With little data, large generators fit noise, and the noise shows up as interactions between actions that are not there. Least action is a prior against inventing structure.

It also has a cost. In the cell experiments, holding the generators near the identity ($\lVert M \rVert \approx 1$) cost $0.13$ of effect-size correlation compared with letting them grow ($0.50$ against $0.63$). Fidelity wanted large generators; the regime where commutators can be trusted wanted small ones (Part 8 §3).

---

## 5. How Energy Composes

### 5.1 A correction to Part 2

Part 2 §4.2 states that composition energy is subadditive,

$$E(\hat{O}_2 \circ \hat{O}_1) \le E(\hat{O}_2) + E(\hat{O}_1) + E(\hat{O}_2) E(\hat{O}_1),$$

with the energy of Part 2 §3.1, $E = \lVert A - I \rVert_F^2 + \lVert b \rVert^2$. For that squared energy the inequality is false. Take two equal unit shifts, $z \mapsto z + b$ with $\lVert b \rVert = 1$. Each has energy $1$, and their composite, a shift by $2b$, has energy $4 > 1 + 1 + 1$. Random affine operators violate it too.

The reason is instructive. For shifts the composite energy is exactly

$$\lVert b_1 + b_2 \rVert^2 = \lVert b_1 \rVert^2 + \lVert b_2 \rVert^2 + 2 \langle b_1, b_2 \rangle.$$

The last term is an **alignment** term. Two actions that push the same way cost more together than apart, and two that push in opposite ways partly cancel, down to zero for an action followed by its reverse. For general affine operators the same term, $2\langle A_1 - I, A_2 - I \rangle_F$ plus the shift part, leads the expansion near the identity. A squared energy cannot be subadditive in general, because aligned actions are exactly the ones whose costs compound.

### 5.2 The statements that hold

Measure departure from the identity without squaring, using a norm that is submultiplicative ($\lVert XY \rVert \le \lVert X \rVert \lVert Y \rVert$, true of the Frobenius and spectral norms). Write an affine operator as the enlarged matrix of Part 6 §3.4, and let $d(A) = \lVert A - I \rVert$.

**Proposition 7.4.** $d(A_2 A_1) \le d(A_1) + d(A_2) + d(A_1) d(A_2)$. Equivalently, $\ell(A) = \log(1 + d(A))$ is subadditive: $\ell(A_2 A_1) \le \ell(A_1) + \ell(A_2)$.

*Proof.* $A_2 A_1 - I = (A_2 - I)(A_1 - I) + (A_2 - I) + (A_1 - I)$. Take norms and use submultiplicativity. The second form follows from $1 + d(A_2A_1) \le (1 + d(A_1))(1 + d(A_2))$. $\square$

This is the inequality Part 2 intended. Its natural currency, $\ell$, is additive along a plan. For operators that are exponentials, the generator's norm bounds it directly.

**Proposition 7.5 (Plans have a budget).** For any generators $M_1, \ldots, M_T$,

$$\big\lVert e^{M_T} \cdots e^{M_1} - I \big\rVert \le \exp\Big(\sum_{k} \lVert M_k \rVert\Big) - 1, \qquad \big\lVert e^{M_T} \cdots e^{M_1} \big\rVert \le \exp\Big(\sum_{k} \lVert M_k \rVert\Big).$$

*Proof.* From the series, $\lVert e^{M} - I \rVert \le e^{\lVert M \rVert} - 1$, so $\ell(e^M) \le \lVert M \rVert$. Proposition 7.4 adds these along the plan. The second bound follows from submultiplicativity and $\lVert e^M \rVert \le e^{\lVert M \rVert}$. $\square$

So the sum of the generators' norms is a budget: it bounds how far a whole plan can carry the state, before the plan is run. It also controls the error growth of Part 5 §4.4, where a one-step residual is amplified by powers of $\lVert A \rVert \le e^{\lVert M \rVert}$.

### 5.3 The coupling

The budget is informative only when it is small. A median generator norm of $12$, the regime the cell operators fit best in, gives a factor of $e^{12} \approx 1.6 \times 10^5$ per action: true, and useless. The least-action penalty, the fidelity of each step, and the horizon over which a plan can be trusted are one dial seen three ways. Weaken the penalty for fidelity and the guarantees on plans go vacuous; strengthen it and each step may no longer fit. A planning agent has to choose its place on that dial, and a single-action experiment never has to.

---

## 6. The Policy

Three choices live in the policy, each with consequences.

**Direct or learned.** A direct policy sets $\alpha = c$: the logged action is the coefficient vector, as for the navigator and the person-level models. It needs a named basis, and it identifies the generators (§3). A learned policy outputs $\alpha = \pi_\psi(c)$ through a network whose last layer starts at zero, so every action begins as the identity and must earn each departure from it. It works with any basis.

**On the action alone, or on the state too.** This is Part 5 §5.1 again. $\alpha(c)$ gives one operator per action, shared by every state, with one exponential per action; it claims that the action's effect is the same operator everywhere in latent coordinates. $\alpha(z, c)$ lets the operator vary with the state, at the cost of an exponential per state and of the clean algebra of plans.

**Deterministic or random.** This choice decides what kinds of change an operator can represent at all.

**Proposition 7.6.** Let $A$ be invertible and $b$ any vector. The map $z \mapsto Az + b$ sends a density with $k$ modes to a density with $k$ modes, and a population whose support is connected to one whose support is connected. A nonlinear invertible map also keeps the support connected, but it can create modes. A random choice among affine maps can split a population in two.

*Proof sketch.* The pushed-forward density is $p(A^{-1}(y - b)) / |\det A|$, so its critical points are the images of the original ones. A continuous map sends connected sets to connected sets. For the nonlinear case, $x \mapsto x + 0.95 \sin x$ is strictly increasing, and it maps a wide single-peaked Gaussian to a density with several peaks, because it compresses some regions and stretches others. For the split, send each individual through $z \mapsto 0.3z - 3$ or $z \mapsto 0.3z + 3$ with equal probability. $\square$

A deterministic operator of the form $\exp(M) z + b$ cannot represent a population in which some individuals respond and others do not. Part 4 found signs of exactly that in 63% to 75% of perturbations, depending on the encoder. A distribution over $\alpha$, giving a mixture of operators, is the cheapest repair, and it connects to the distributional view of the state in [Part 1b](./01b-what-the-soft-state-became.md). (An earlier statement in ssl-lab, that any invertible operator preserves the number of modes, holds for affine operators. For nonlinear ones the precise statement is about the support.)

---

## 7. Summary, and What's Next

| In version 2 | In version 3 |
|---|---|
| The policy outputs operator parameters $\theta$ (Part 2, Definition 3) | It outputs coefficients in a basis of generators. The basis is the main design decision: it fixes what can be represented, confines every interaction (Proposition 7.1), and decides whether composition stays in the family |
| Not discussed | A free basis is defined only up to a change of basis (Proposition 7.2). Generators, their span and their commutators can be read; individual free basis elements cannot |
| Energy $E(\hat{O})$ as a least-action penalty (Part 2 §5) | The penalty belongs on the generator, or on a basis whose scale is pinned (Proposition 7.3). For a linear flow it is a kinetic energy, and it depends on the coordinates |
| Squared energy subadditive under composition (Part 2 §4.2) | False. The correct statements are Proposition 7.4 and the plan budget of Proposition 7.5 |
| Not discussed | A deterministic affine operator cannot split a population (Proposition 7.6); a mixture can |

Two threads now point to the same place. Proposition 7.1 says the basis confines how actions can interact, and §5.3 says small generators are needed for a plan to be trusted. **Part 8** takes up composition directly: what the commutator measures, how far its reading can be trusted, what a simultaneous experiment can see of it and what only a sequence can, and why a shift can never interact with another shift.

---

**Related documents:**

- Part 2: [Action Operator Formalization](./02-action-operator-formalization.md). §4.2 is corrected here; §5 introduces the energy.
- Part 6: [Actions as Flows](./06-actions-as-flows.md). Generators and the exponential.
- Part 4a: [Does the Bracket Predict How Genes Interact?](./04a-does-the-bracket-predict-interaction.md) The round in which no basis meant no prior on interactions.
- Numerical checks for every computable claim in this part: `scripts/checks/part07_basis_gauge_least_action.py` in the repository.

**In ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)):

| Document | What it covers |
|---|---|
| [Basis, policy and least action](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/04-basis-policy-least-action.md) | The same anatomy worked through for cell perturbation, with the settings each round used |
| [Generator bases and the operator in code](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/04-generator-bases-and-the-operator-in-code.md) | The four bases as code, with their guarantees checked numerically |
| [Shifts and matrices](https://github.com/pleiadian53/ssl-lab/blob/main/examples/digital_phenotyping/results/01-shifts-and-matrices.md) | A named basis on a simulated person, and what the penalty prevents |
