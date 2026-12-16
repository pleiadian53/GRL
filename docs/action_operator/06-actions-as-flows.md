# Part 6: Actions as Flows: Why $\exp(M)$

**Series:** Action Operators in Generalized Reinforcement Learning  
**Part:** 6, version 3  
**Audience:** Readers who want to know why an operator is written as a matrix exponential, and what that choice does and does not buy  
**Prerequisites:** Part 5 (the latent operator $f_\theta$ and the navigator example). Part 2 §4.4 states the idea in one paragraph; this part develops it.

---

## 1. Where Part 5 Left Off

Part 5 ended with the navigator's latent operator, a product of two matrices:

$$f_\theta = R(\Delta\beta) T(\Delta r).$$

$T$ drives the navigator forward and $R$ turns it. Each was written down by hand. An agent that has to learn its operators cannot do that, so the question becomes how a learned operator should be represented. The obvious answer is to let a network output the matrix $A_\theta$ directly. This part argues that the better answer is to output a different matrix, the **generator** $M_\theta$, and to obtain the operator as its exponential,

$$A_\theta = \exp(M_\theta) = I + M_\theta + \tfrac{1}{2} M_\theta^2 + \tfrac{1}{6} M_\theta^3 + \cdots$$

Part 2 §4.4 gives the reason in one sentence: the generator lives in a vector space, which a network can output easily, while the operator lives in a curved group, which it cannot. That sentence is right, and it is the smaller half of the story. The larger half is that $\exp(M)$ is not a convenient way to write an operator. For any operator that comes from motion, it is the only way.

---

## 2. Four Problems With Outputting the Matrix Directly

Let a network output $A_\theta$, $D^2$ numbers arranged as a matrix, and apply it as $z' = A_\theta z$. Four things go wrong.

**It can be singular.** Nothing stops $\det A_\theta$ from being zero or close to it. A singular operator sends distinct states to the same place, and the action cannot be undone. If actions transform a state without destroying information about it, invertibility has to be enforced by hand.

**Doing nothing is not at the origin.** The identity is the most important operator of all, because Part 4 and Part 5 measure every action's effect as its departure from the identity. In a direct parameterization the identity sits at $A = I$, an arbitrary point. Weight decay, the most common regularizer, pulls the parameters toward zero, and $A = 0$ is the operator that annihilates every state.

**The space has a hole in it.** The invertible matrices, $GL(D)$, do not form a vector space. They form a manifold from which the singular matrices have been removed. A network outputs points of a flat space, gradient steps do not respect the hole, and the straight line between two invertible matrices can pass through a singular one.

**Repetition and fractions are awkward.** Applying the same action $k$ times costs $k$ multiplications, and nothing in $A$ says what "half the action" would be.

Each problem could be patched on its own. They share a cause, and removing the cause removes all four.

---

## 3. The Operator Is Where a Motion Ends

### 3.1 The generator

Stop asking for the matrix that maps one state to the next, and ask instead for the velocity that carries one to the other. Let the latent state move continuously with a velocity that is linear in the state:

$$\dot{z} = M z.$$

Read $M$ as an instruction: at the point $z$, move in the direction $M z$. This differential equation has a closed-form solution,

$$z(t) = \exp(tM) z(0),$$

and after one unit of time the motion has applied the operator $A = \exp(M)$.

**Definition 6.1 (Generator).** The **generator** of an action is the matrix $M$ whose flow, run for one unit of time, produces the action's operator: $A = \exp(M)$.

$M$ and $A$ are two different objects. $M$ is a rate, the instantaneous tendency of the action. $A$ is an outcome, where that tendency has taken the state after one unit of time. The exponential connects them as the solution of a differential equation.

### 3.2 Why this is structural

A family of operators $\Phi_t$, indexed by how long an action has run, ought to satisfy two conditions that say nothing more than what "running for a while" means:

$$\Phi_{t+u} = \Phi_t \Phi_u, \qquad \Phi_0 = I.$$

Running for $u$ and then for $t$ is running for $t + u$, and running for no time does nothing. Such a family is a **one-parameter group**.

**Proposition 6.1.** Let $t \mapsto \Phi_t$ be a continuous map from $\mathbb{R}$ into the invertible $D \times D$ matrices satisfying the two conditions above. Then there is exactly one matrix $M$ with $\Phi_t = \exp(tM)$ for every $t$, namely $M = \frac{d}{dt}\Phi_t \big|_{t=0}$.

*Proof sketch.* A continuous one-parameter group of matrices is automatically differentiable, a standard result about continuous homomorphisms of Lie groups. Differentiating $\Phi_{t+u} = \Phi_t \Phi_u$ in $u$ at $u = 0$ gives $\frac{d}{dt}\Phi_t = \Phi_t M$ with $\Phi_0 = I$, whose unique solution is $\exp(tM)$. $\square$

So writing an operator as $\exp(M)$ asserts that the operator was produced by a steady motion, and names the motion's rate. That assertion is what the rest of this part draws on. It can also be false: an operator that did not come from a steady motion has no obligation to be an exponential, and §6 describes what happens when one is written as an exponential anyway.

### 3.3 The navigator's two generators

The navigator of Part 5 has two generators in its coordinates $z = (x, y, \cos\beta, \sin\beta)$. Driving moves the position along the heading vector, and turning rotates the heading vector:

$$
B_{\text{drive}} = \begin{pmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{pmatrix}, \qquad
B_{\text{turn}} = \begin{pmatrix} 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & -1 \\ 0 & 0 & 1 & 0 \end{pmatrix}.
$$

Part 5's matrices are their flows: $T(\Delta r) = \exp(\Delta r B_{\text{drive}})$ and $R(\Delta\beta) = \exp(\Delta\beta B_{\text{turn}})$. Because $B_{\text{drive}}^2 = 0$, the series for $T$ stops after two terms, $T(\Delta r) = I + \Delta r B_{\text{drive}}$, which is exactly the matrix written down in Part 5.

Now consider a different action: drive at speed $v$ while turning at rate $\omega$, both at once, for one unit of time. Its generator is the sum, and its operator is

$$\exp(v B_{\text{drive}} + \omega B_{\text{turn}}),$$

which carries the navigator along a circular arc. GRL0's step, driving and then turning, is the product $\exp(\Delta\beta B_{\text{turn}}) \exp(\Delta r B_{\text{drive}})$. The two are different actions, and the difference between them is the subject of Part 8. Generators can be added; operators are multiplied; and the two operations agree only when the generators commute.

### 3.4 Affine actions are flows too

Part 2's affine operators, $z \mapsto Az + b$, include a shift. Add a constant term to the velocity, $\dot{z} = Mz + b$, and run it for one unit of time:

$$z(1) = \exp(M) z(0) + \varphi_1(M) b, \qquad \varphi_1(M) = \sum_{k=0}^{\infty} \frac{M^k}{(k+1)!}.$$

When $M$ is invertible, $\varphi_1(M) = M^{-1}(\exp(M) - I)$. The series form also works when $M$ is singular, which matters because generators often are: $B_{\text{drive}}$ is. The whole affine operator is itself one exponential, of a matrix one size larger:

$$\exp\begin{pmatrix} M & b \\ 0 & 0 \end{pmatrix} = \begin{pmatrix} \exp(M) & \varphi_1(M) b \\ 0 & 1 \end{pmatrix}.$$

Two special cases are worth naming. With $M = 0$, the flow is a pure shift, $z \mapsto z + b$: the displacement family that Part 2 §3.1 uses to recover classical continuous control. With $b = 0$, it is a linear operator. Part 8 uses the enlarged matrix to compute what happens when affine actions are composed.

---

## 4. What Comes for Free

Every problem of §2 disappears, and none of the fixes is a patch.

| Property | Why it holds | What it gives |
|---|---|---|
| Always invertible | $\exp(M)\exp(-M) = \exp(0) = I$ for every $M$ | Every action can be undone, by the generator $-M$. No constraint to enforce |
| Identity at the origin | $\exp(0) = I$ | A zero-initialized network starts with every action doing nothing, and shrinking the parameters pulls toward doing nothing |
| A flat space to output | $M$ ranges over all matrices, a vector space | A network can output any generator, and every output is valid |
| Repetition is one matrix | $\exp(M)^k = \exp(kM)$ | $k$ repetitions of an action cost one exponential, and $k$ need not be an integer |
| Partial actions are defined | $\exp(tM)$ for $t \in [0, 1]$ | "Half the action" is a well-defined operator, not an invention |
| The spectrum is readable | The eigenvalues of $\exp(M)$ are $e^{\lambda}$ for the eigenvalues $\lambda$ of $M$ | An eigenvalue $a + bi$ of $M$ means growth or decay at rate $e^{a}$ and rotation by the angle $b$ |
| Size is meaningful | $\lVert M \rVert$ measures the velocity of the motion | A natural least-action penalty, and the bounds of Part 7 |

Two rows deserve more than a line.

**The identity at the origin aligns three things.** The initialization (zero-initialize the last layer and every operator starts as the identity), the regularizer (penalizing $M$ pulls toward doing nothing rather than toward annihilation), and the meaning of an effect (a departure from the identity) all point the same way. With $A$ output directly, they point in three different directions.

**The spectrum turns an operator into something one can read.** The navigator's $B_{\text{turn}}$ has eigenvalues $0, 0, \pm i$: no growth or decay, and a rotation in the heading plane. $B_{\text{drive}}$ has only the eigenvalue $0$ and is nilpotent: it moves the position by the heading vector without stretching anything. For a learned operator the same reading applies. A generator with an eigenvalue whose real part is positive has a direction that the action amplifies, which is worth knowing before the action is used in a plan.

---

## 5. Constraining $M$ Constrains the Operator

The invertible matrices form a **Lie group**: a group (operators compose, invert, and include the identity) that is also a smooth manifold. Its **Lie algebra** is the space of directions in which one can leave the identity, and that space is a vector space. The exponential map takes the algebra to the group. Part 2 §4.4 states this design: the policy works in the flat algebra, and the exponential delivers a valid group element.

The payoff is that restricting the generator to a subspace restricts the operator to a subgroup, automatically:

| Restrict $M$ to | $\exp(M)$ lies in | The operator is |
|---|---|---|
| All matrices | $GL^{+}(D)$, determinant positive | Any orientation-preserving invertible map that a single flow can reach |
| Skew-symmetric, $M^\top = -M$ | $SO(D)$ | A rotation: no lengths change |
| Symmetric | The positive-definite matrices | A pure stretch along fixed axes |
| $JS$ with $S$ symmetric | $Sp(2n)$, the symplectic matrices | A linear Hamiltonian flow |
| The span of fixed rigid-motion generators | $SE(2)$ or $SE(3)$ | A rigid motion of the plane or of space |

This is how knowledge of a domain enters a model as structure rather than as a penalty the optimizer may trade away. If an action cannot change lengths, make its generator skew, and the model cannot represent a stretch however the data push.

**A Hamiltonian operator, realized.** Part 2 §3.6 lists Hamiltonian operators, $\exp(\tau J \nabla H)$, as planned. In the linear case they are already here. Take a quadratic energy $H(z) = \frac{1}{2} z^\top S z$ with $S$ symmetric, and the symplectic matrix $J = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix}$. Hamilton's equations read $\dot{z} = J \nabla H = JSz$, so the generator is $M = JS$, and the operator $\exp(\tau JS)$ conserves $H$ and preserves the symplectic form, $A^\top J A = J$. A policy that outputs the symmetric matrix $S$, or coefficients over a basis of symmetric matrices, builds energy-conserving actions by construction.

**The navigator's group.** The navigator's two generators do not span a subalgebra on their own. Their commutator is a third generator, a sideways step, and the three together close into the Lie algebra of planar rigid motions. Part 8 shows that this third direction is what lets a car parallel-park.

---

## 6. What $\exp$ Does Not Give

Four limits, none of them fatal, all worth knowing.

**Not every invertible operator is a single exponential.** For a real generator, $\det\exp(M) = e^{\mathrm{tr} M} > 0$, so a reflection is out of reach. That suits actions produced by motion, since no motion starting from rest reaches a reflection. A subtler point is that not even every matrix with a positive determinant is one exponential. The matrix $\mathrm{diag}(-1, -2)$ has determinant $2$, yet no real matrix has it as its exponential: a real matrix has a real logarithm exactly when it is invertible and its Jordan blocks for negative eigenvalues come in pairs ([Culver, 1966](https://doi.org/10.1090/S0002-9939-1966-0202740-6)). Products of exponentials do reach every matrix with positive determinant, so this limits single actions and not plans.

**Different generators can give the same operator.** Turning by $2\pi$ and not turning at all are the same operator: $\exp(2\pi B_{\text{turn}}) = I$. So "the generator of this operator" is well defined only near the identity, which is one more reason the near-identity regime is where the framework stands on firm ground.

**The logarithm frays far from the identity.** Recovering $M$ from $A$ is needed whenever composed actions are analyzed through their generators, as Part 8 does. The matrix logarithm is single-valued only in a neighborhood of $I$.

**The exponential costs something.** A matrix exponential takes roughly $D^3$ operations, by scaling and squaring, and its gradient costs more. The remedy is the third case of Part 5 §5.1: when an action's operator is the same for every state, it needs one exponential per action, not one per state. In PyTorch the exponential is `torch.matrix_exp`. One numerical habit from Part 4 helps as well: compute the move as $z + (A - I) z$ rather than $A z$. The two are equal on paper, but in reduced precision only the first guarantees that an operator set to do nothing really does nothing.

---

## 7. The Exponential Has to Be Used

Every chapter of version 3 names a premise and the shape of its failure. This part's premise is:

> $A = \exp(M)$ because a steady motion produced $A$, and $M$ is its rate.

The failure produces no error message. It consists of writing $\exp(M)$ and never using what it offers. Apply the exponential once per action, never compose two actions, never take a fraction of one, never read a spectrum, never repeat one through $\exp(kM)$, and the exponential has bought exactly two things, invertibility and a good initialization, at the cost of one matrix exponential per action. A directly output matrix with an identity initialization would have done the same work more cheaply.

The cell experiments of Part 4 show this failure in measured form. Each perturbation there is a single action applied once. In round 3, the exponential operator tied a transport flow that it was meant to improve on. In round 16, four forms of the transition were trained the same way on four encoders: the exponential, a plain affine map, a nonlinear field, and a nonlinear field that changes with time. All four tied ([round 16](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-16-transition-form.md)). At a single step there was nothing for the exponential to do.

An agent is different, and the list of §4 says where. A skill that repeats one action is $\exp(kM)$. A partial action, such as a smaller dose or a shorter drive, is $\exp(tM)$. A plan is a product of exponentials whose order matters (Part 8). A safety check reads the spectrum of a generator before the action runs. The exponential earns its place in GRL exactly where the cells could not use it, once actions are repeated, scaled, composed and inspected.

---

## 8. Summary, and What's Next

| In version 2 | In version 3 |
|---|---|
| A policy can output a Lie-algebra element and exponentiate it (Part 2 §4.4) | The exponential is what an operator is when a steady motion produced it (Proposition 6.1) |
| Affine operators $As + b$ as a separate family | Affine operators are flows of affine velocity fields, one exponential of a matrix one size larger. Pure shifts are the case $M = 0$ |
| Hamiltonian operators planned (Part 2 §3.6) | Linear Hamiltonian operators are $\exp(\tau JS)$, energy-conserving by construction |
| Invertibility and group structure as properties to hope for (Part 2 §4.3) | Consequences of the form, together with repetition, fractions and a readable spectrum |
| Not discussed | The limits: one exponential reaches only part of $GL^{+}(D)$, generators are not unique, the logarithm is local, and the form must be used to be worth its cost |

The generator was treated here as one matrix. A learned generator is usually built from parts: a small set of basis generators, mixed by coefficients that a policy chooses. **[Part 7](./07-basis-gauge-and-least-action.md)** asks what that basis decides, why its individual elements can be meaningless, how the least-action penalty should be placed so that it actually regularizes, and how large generators may grow before a plan's behavior can no longer be bounded.

---

**Related documents:**

- Part 2: [Action Operator Formalization](./02-action-operator-formalization.md). §4.4 states the Lie-algebra design and §3.6 lists Hamiltonian operators as planned.
- Part 5: [The Operator You Mean and the Operator You Build](./05-the-operator-you-mean-and-the-operator-you-build.md). The navigator and its latent operator.
- Numerical checks for every computable claim in this part: `scripts/checks/part06_flows.py` in the repository.

**In ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)):

| Document | What it covers |
|---|---|
| [Why exp(M)](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/03-why-exp-of-m.md) | The same argument developed for cell perturbation |
| [Lie groups from the ground up](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/03a-lie-groups-from-the-ground-up.md) | Groups, algebras, generators and brackets built from hand-computable matrices, with exercises |
| [A gallery of operators](https://github.com/pleiadian53/ssl-lab/blob/main/docs/action_operator/02-operator-gallery.md) | What rotation, decay, oscillation and instability look like as generators |
| [Round 3](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-03-action-operator.md) and [round 16](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-16-transition-form.md) | The exponential operator tying simpler transitions at a single step |
