# Part 5: The Operator You Mean and the Operator You Build

**Series:** Action Operators in Generalized Reinforcement Learning  
**Part:** 5, the first part of version 3  
**Audience:** Readers who want the formalism restated with what the experiments of Part 4 taught  
**Prerequisites:** Part 2 (Definitions 1 to 3), Part 3 §7 (equivariance in feature space). Part 4 is helpful but not required.

---

## 1. Why Version 3 Starts With a Definition

Part 4 put action operators in front of real data, and the experiments leaned on a distinction that Parts 1 to 3 never made explicit. A cell's response to a gene being switched on is a real transformation of the cell, and nobody can write it down. What the model learned was a different object, a matrix acting on a list of 256 numbers. The two were tied together by an encoder and a training loss, and most of what went right or wrong in Part 4 can be traced to how well that tie held.

Part 2 has one symbol for both objects. Its transition rule is

$$s' = \hat{O}_\theta(s) + \xi,$$

and the rule can be read in three ways:

1. **The operator is a model.** The agent learns $\hat{O}_\theta$ as an approximation to how the world responds, and $\xi$ is the model's error. This is model-based reinforcement learning.
2. **The operator is a request.** The agent specifies $\hat{O}_\theta$ and the environment interprets it, possibly differently. The operator is a way to represent actions, not a description of the dynamics.
3. **The operator is the structure of the problem.** The environments GRL addresses are those whose dynamics have this form for some family $\{\hat{O}_\theta\}$. The family belongs to the problem specification, and the policy chooses $\theta$.

Parts 1 and 2 lean on the first reading in their wording ("the agent constructs the transition"), while their mathematics follows the third (the recovery of classical RL in Part 2 §3.1 reads the operator off the environment). This part separates the two objects that the three readings run together. Once they are separated, the readings stop competing: the third describes one object, the first describes the other, and the second turns out not to need an object of its own.

---

## 2. Two Operators

### 2.1 The action in the world

**Definition 5.1 (Action in the world).** For each parameter $\theta \in \Theta$, the **action in the world** is the map $\hat{O}_\theta : \mathcal{S} \to \mathcal{S}$ that the environment applies when the agent acts with $\theta$:

$$s' = \hat{O}_\theta(s) + \xi.$$

This is Part 2's Definition 1, with its meaning fixed: $\hat{O}_\theta$ is what actually happens. The hat marks an operator, as in physics, not an estimate. Sometimes the family $\{\hat{O}_\theta\}$ is known exactly, as for a robot whose wheels obey known kinematics. Sometimes it is known only through the states it produces, as for a cell or a person.

### 2.2 The operator the agent builds

An agent rarely works with $\mathcal{S}$ directly. It works with a representation

$$z = \varphi(s) \in \mathcal{Z} = \mathbb{R}^D,$$

where $\varphi$ is the feature map of Part 3, now called the **encoder** because it may be learned, fixed by hand, or pretrained elsewhere.

**Definition 5.2 (Latent operator).** A **latent operator** for the action $\theta$ is a map $f_\theta : \mathcal{Z} \to \mathcal{Z}$ that the agent can compute, compose and inspect. The usual choice is affine, $f_\theta(z) = A_\theta z + b_\theta$.

The two operators have opposite virtues. $\hat{O}_\theta$ carries the meaning but is often nonlinear, high-dimensional and impossible to write down. $f_\theta$ is whatever the agent chooses it to be, so it can be chosen to be simple: linear, composable, close to the identity. The encoder is what lets an agent have both.

### 2.3 The square that ties them

Nothing in Definition 5.2 connects $f_\theta$ to $\hat{O}_\theta$. Calling $f_\theta$ "the latent operator for $\theta$" does not make it one, and until something forces the connection, $f_\theta$ is a matrix with a suggestive name. What forces it is the requirement that the following square **commutes**:

$$
\begin{array}{ccc}
s & \xrightarrow{\ \hat{O}_\theta\ } & s' \\[4pt]
{\scriptstyle \varphi}\big\downarrow & & \big\downarrow{\scriptstyle \varphi} \\[4pt]
z & \xrightarrow{\ f_\theta\ } & z'
\end{array}
\qquad\Longleftrightarrow\qquad
\varphi\big(\hat{O}_\theta(s)\big) = f_\theta\big(\varphi(s)\big).
$$

There are two routes from $s$ to the bottom-right corner. Acting first and then encoding gives $\varphi(\hat{O}_\theta(s))$, which is what really happened, written in the agent's coordinates. Encoding first and then applying the agent's operator gives $f_\theta(\varphi(s))$, which is the agent's prediction. When the two agree for every state, $f_\theta$ is the action, written in coordinates the agent can compute with. Part 3 §7.1 called this condition **equivariance** and treated it as a property one might train for. In version 3 it is what gives $f_\theta$ its meaning.

**Definition 5.3 (Consistency residual).** The **consistency residual** of the action $\theta$ at the state $s$ is

$$r_\theta(s) = \varphi\big(\hat{O}_\theta(s)\big) - f_\theta\big(\varphi(s)\big),$$

and the latent operator is **consistent** when $r_\theta \equiv 0$.

Training drives the residual down with the loss of Part 3 §7.3,

$$\mathcal{L}_{\text{equiv}} = \mathbb{E}_{s, \theta} \big\lVert f_\theta(\varphi(s)) - \mathrm{sg}\big(\varphi(s')\big) \big\rVert^2,$$

where $s' = \hat{O}_\theta(s) + \xi$ is the observed next state and $\mathrm{sg}$ (stop-gradient) holds the target still during the update. Two cautions come with this loss when $\varphi$ is also being trained.

- **The square can commute for a useless reason.** A constant encoder, $\varphi(s) = c$ for every $s$, makes the square commute with $f_\theta = I$ and says nothing at all. Anything that trains $\varphi$ against this loss needs an anchor that keeps $z$ informative: a reconstruction or reward-prediction head, or a penalty that keeps the latents spread out.
- **The square constrains the operator, given the encoder.** If $\varphi$ discards what the action changes, then $\varphi(s) \approx \varphi(s')$, the square commutes with $f_\theta = I$, and "this action does nothing" is indistinguishable from a good fit.

### 2.4 A worked example: GRL0's navigator, given a heading

The original paper's running example is an agent on a plane ([Part 1a](./01a-what-grl0-already-had.md) §1). Its state is a position $(u, v)$, and an action with parameters $(\Delta r, \Delta\theta)$ moves it to $(u + \Delta r \cos\Delta\theta, v + \Delta r \sin\Delta\theta)$. That operator is a pure shift, $s \mapsto s + b_\theta$. Shifts can be applied in any order with the same result, which is one reason GRL0's navigator never needed an algebra of actions.

Now give the agent a heading $\beta$, as a wheeled robot has. Its state is $s = (x, y, \beta)$, and an action $\theta = (\Delta r, \Delta\beta)$ drives a distance $\Delta r$ along the current heading and then turns by $\Delta\beta$:

$$\hat{O}_\theta(x, y, \beta) = (x + \Delta r \cos\beta, y + \Delta r \sin\beta, \beta + \Delta\beta).$$

This is nonlinear in the state, because the heading enters through $\cos\beta$ and $\sin\beta$. The same action moves the robot east when it faces east and north when it faces north.

Choose the encoder

$$\varphi(x, y, \beta) = (x, y, \cos\beta, \sin\beta) = (z_1, z_2, z_3, z_4).$$

In these coordinates both halves of the action are linear. Driving adds $\Delta r$ times $(z_3, z_4)$ to $(z_1, z_2)$, and turning rotates $(z_3, z_4)$ by $\Delta\beta$:

$$
f_\theta = R(\Delta\beta) T(\Delta r), \qquad
T(\Delta r) = \begin{pmatrix} 1 & 0 & \Delta r & 0 \\ 0 & 1 & 0 & \Delta r \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
R(\Delta\beta) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & \cos\Delta\beta & -\sin\Delta\beta \\ 0 & 0 & \sin\Delta\beta & \cos\Delta\beta \end{pmatrix}.
$$

Check the square at any state: $f_\theta(\varphi(s)) = (x + \Delta r \cos\beta, y + \Delta r \sin\beta, \cos(\beta + \Delta\beta), \sin(\beta + \Delta\beta)) = \varphi(\hat{O}_\theta(s))$. The residual is exactly zero.

Two things in this example recur through the rest of version 3.

- **The effect depends on the state, but the operator does not.** One matrix $f_\theta$ serves every state. The dependence of the effect on the heading has moved out of the operator and into the coordinates, where $z_3$ and $z_4$ carry it.
- **The action is built from two moves that do not commute.** Turning and then driving lands somewhere different from driving and then turning. Part 6 writes $T$ and $R$ as exponentials of two generators, and Part 8 shows that their commutator is a sideways step that neither move makes on its own.

---

## 3. Where the Structure Comes From

The robot and the cell sit at opposite ends of one dial.

| | The action in the world, $\hat{O}_\theta$ | The encoder, $\varphi$ | The latent operator, $f_\theta$ |
|---|---|---|---|
| **Given pole** (the robot) | Known: kinematics, rigid motions | Chosen by hand, or the identity | Derived, and exactly consistent |
| **Learned pole** (cells, people) | Unknown, seen only through data | Learned or pretrained | Learned, consistent only approximately |

At the **given pole**, the operator family is part of the problem. This is the third reading of §1, and it remains GRL's primary statement: the environments GRL addresses are those whose dynamics have operator structure, and the policy chooses within that structure. Part 2's transition rule $s' = \hat{O}_\theta(s) + \xi$ is a claim about the environment class, and $\xi$ is whatever the family does not capture.

At the **learned pole**, the operator is not given, so the agent learns $f_\theta$, and possibly $\varphi$, from observed transitions. This is the first reading of §1, and it is model-based reinforcement learning with operator-structured dynamics. It is an extension of the primary framing rather than a replacement for it, and Part 4's experiments sit entirely at this pole.

The second reading needs no object of its own. If the environment responds to $\theta$ differently from what the agent intended, the response is still some map, and that map is $\hat{O}_\theta$. The gap between intention and response is the residual $r_\theta$.

Familiar settings are corners of the same picture:

| Setting | $\varphi$ | $f_\theta$ | Consistency |
|---|---|---|---|
| Part 2 as written (version 2) | identity | $\hat{O}_\theta$ itself | automatic |
| Classical RL, recovered | identity | one operator per discrete action | automatic |
| Latent world models (Dreamer, MuZero, JEPA predictors) | learned | learned, action-conditioned | trained toward in some (Dreamer, JEPA), not asked for in others (MuZero) |
| Part 4, cell perturbation | pretrained, then frozen | $\exp(M_p) z + b_p$, learned | trained on populations, since cells come unpaired |
| Following a person over time | learned | one matrix and shift per kind of action | trained by forecasting, since the same person is seen before and after |

The recovery of classical RL deserves a plain statement here. Wrapping each discrete action $a_i$ as an operator, $\hat{O}_{a_i}(s) = \mathbb{E}[s' \mid s, a_i]$, places any classical MDP in this notation. That is a relabeling. It does not show that operators improve on classical RL for every problem. What GRL adds shows up where the operator family has structure to exploit: continuity in $\theta$, composition, and the algebra that later parts develop.

**What becomes of "the environment only adds noise."** Part 2 §1 says that under the operator framework the environment's role is reduced to adding noise. At the given pole that is a modeling assumption about the environment class, and it can be checked. At the learned pole it is not true: the environment applies $\hat{O}_\theta$, and the agent's $f_\theta$ is a model of it. The model's error is the residual $r_\theta$, which is structured, depends on the state and the action, and is not Gaussian in general. Version 3 keeps the agent as the one who *builds* an operator, and specifies that what it builds is $f_\theta$.

---

## 4. When the Operator You Build Can Be Linear

The robot's latent operator came out linear because we found the right coordinates. Whether such coordinates exist in general is an old question with a precise answer.

### 4.1 The Koopman operator

For each action $\theta$, the **Koopman operator** $\mathcal{K}_\theta$ acts on functions of the state, called **observables**, $g : \mathcal{S} \to \mathbb{R}$:

$$(\mathcal{K}_\theta g)(s) = g\big(\hat{O}_\theta(s)\big).$$

In words, $\mathcal{K}_\theta g$ reports what $g$ will read after the action, as a function of the state before it. $\mathcal{K}_\theta$ is linear in $g$ however nonlinear $\hat{O}_\theta$ is, because $(\alpha g_1 + \beta g_2) \circ \hat{O}_\theta = \alpha (g_1 \circ \hat{O}_\theta) + \beta (g_2 \circ \hat{O}_\theta)$. The nonlinearity has not been approximated away. It has moved into the functions the operator acts on ([Koopman, 1931](https://doi.org/10.1073/pnas.17.5.315)).

The price is dimension: the space of all observables is infinite-dimensional. Everything practical depends on finding a finite set of observables whose span the dynamics never leave.

### 4.2 Consistency and Koopman invariance are one condition

Each coordinate of the encoder is an observable, $z_i = \varphi_i(s)$. Part 3 §7.4 noted that a feature map satisfying the equivariance condition with a linear $f_\theta$ spans a Koopman-invariant subspace. In version 3 the statement runs in both directions.

**Proposition 5.1.** Let $f_\theta(z) = A_\theta z$. The square of §2.3 commutes for every state if and only if, for every coordinate $i$,

$$\mathcal{K}_\theta \varphi_i = \sum_{j=1}^{D} (A_\theta)_{ij} \varphi_j,$$

that is, if and only if the span of $\varphi_1, \ldots, \varphi_D$ is invariant under $\mathcal{K}_\theta$, and $A_\theta$ is the matrix of $\mathcal{K}_\theta$ on that span.

*Proof.* The $i$-th coordinate of $\varphi(\hat{O}_\theta(s))$ is $\varphi_i(\hat{O}_\theta(s)) = (\mathcal{K}_\theta \varphi_i)(s)$. The $i$-th coordinate of $A_\theta \varphi(s)$ is $\sum_j (A_\theta)_{ij} \varphi_j(s)$. The square commutes for every $s$ exactly when these two functions of $s$ are equal for every $i$. $\square$

An affine $f_\theta(z) = A_\theta z + b_\theta$ fits the same statement once a constant observable $\varphi_0 \equiv 1$ is added to the encoder.

So the two questions "does the agent's operator mean the action?" and "do the encoder's coordinates close under the dynamics?" are the same question whenever $f_\theta$ is linear. Training against $\mathcal{L}_{\text{equiv}}$ is training toward Koopman coordinates, and an encoder trained without it has no particular reason to supply them. This is the program of deep Koopman methods, which learn $\varphi$ jointly with linear dynamics ([Lusch, Kutz and Brunton, 2018](https://doi.org/10.1038/s41467-018-07210-0)).

The robot satisfies the proposition with $D = 4$: $\mathcal{K}_\theta$ maps $\cos\beta$ to $\cos(\beta + \Delta\beta) = \cos\Delta\beta \cos\beta - \sin\Delta\beta \sin\beta$, which is again in the span, and likewise for the other three coordinates. Most systems are less obliging. Under $s \mapsto s^2$, tracking $s$ requires $s^2$, which requires $s^4$, and the span never closes. A finite invariant span is a property of the system and the chosen coordinates together, and it is worth knowing which systems have one before assuming it.

### 4.3 One subspace for every action

Classical Koopman theory concerns a single dynamics. An agent has a family, one $\hat{O}_\theta$ for every $\theta$, and a single encoder must serve all of them. Proposition 5.1 then asks for a span that is invariant under every $\mathcal{K}_\theta$ at once. That is a stronger demand than invariance under one, and the theory of controlled Koopman operators is less settled than the autonomous case. GRL uses it as a well-motivated extension and does not claim it as an inherited theorem.

### 4.4 Where the error lives

Real encoders are not exactly invariant. Write the best linear fit and what it misses,

$$\mathcal{K}_\theta \varphi_i = \sum_j (A_\theta)_{ij} \varphi_j + \rho_{\theta, i},$$

where $\rho_{\theta, i}$ is the part of $\mathcal{K}_\theta \varphi_i$ outside the span. The consistency residual is $r_\theta = (\rho_{\theta, 1}, \ldots, \rho_{\theta, D})$, and two consequences follow.

**The error belongs to the encoder.** No choice of $A_\theta$ removes $\rho_\theta$, because $\rho_\theta$ points in directions the span cannot represent. When the residual is large, a more expressive latent operator treats the symptom. The repair is coordinates that close.

**The error compounds over a plan.** Suppose the model rolls forward $k$ steps, $\hat{z}_{t+1} = A \hat{z}_t$, from the true start $\hat{z}_0 = \varphi(s_0)$, while the encoded true states satisfy $z_{t+1} = A z_t + r_t$. The error $e_t = z_t - \hat{z}_t$ obeys $e_{t+1} = A e_t + r_t$ with $e_0 = 0$, so

$$\lVert e_k \rVert \le \sum_{j=0}^{k-1} \lVert A \rVert^j \max_t \lVert r_t \rVert.$$

A one-step error that looks negligible can grow geometrically when $\lVert A \rVert > 1$. Single-action settings such as Part 4 never pay this bill. A plan does, and Part 7 shows that the least-action penalty is what keeps $\lVert A \rVert$ in check.

**What the cells measured.** In Part 4's setting, ssl-lab tested whether the frozen encoder's coordinates were close to invariant, by fitting an affine map and a flexible nonlinear map to carry each population of control cells onto the matching perturbed population. The nonlinear map explained only about 1.5% more of the response, within the roughly twenty directions that a few hundred cells per perturbation can resolve ([co-adaptation, chapter 0](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/co-adaptation/docs/00-the-premise-as-a-number.md); [round 5 of the results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/round-05-koopman-probe.md)). The encoder had never been trained for this property, so it held by luck of the representation rather than by design. The measurement is population-level and one-step, and it says nothing about how the residual would accumulate over a sequence.

---

## 5. Where $\theta$ Enters, and How It Is Learned

A natural question about Part 2's pipeline $s \to \theta \to \Phi(\theta, s) \to \hat{O}_\theta \to s'$ is where the state enters and how the parameters are found. The two-operator picture makes both answers sharper.

### 5.1 Three places the state can enter

1. **In the choice.** The policy reads the state: $\theta = \pi_\psi(z)$. Different states call for different actions.
2. **In the operator.** The generator builds an operator that depends on the state, $\Phi(\theta, s)$. Part 2's field operators do this: the displacement $F_\theta(s)$ differs from state to state.
3. **In the coordinates.** The operator is the same for every state, $f_\theta(z) = A_\theta z$, and the effect still varies from state to state because the coordinates carry that variation.

The robot is the third case. Its single matrix $f_\theta$ moves the robot east or north depending on $z_3$ and $z_4$. Good coordinates move state dependence out of the operator, which is what makes operators cheap to compose: a plan becomes a product of matrices, independent of the states it will pass through. The cell experiments of Part 4 also used the third case, with one operator per perturbation shared by every cell. That choice is a modeling claim, namely that an action's effect is the same operator wherever it is applied in latent coordinates. Where it fails, the first two cases are the fallbacks.

### 5.2 Three signals that train $\theta$ and the operator

| Signal | What is trained | Needs | Where it is developed |
|---|---|---|---|
| **Reward** | The policy $\pi_\psi$ that chooses $\theta$ | An environment that returns rewards | Part 2 §5; [Learning with Action Operators](../learning_with_action_operator/00-overview.md) |
| **Prediction** | $f_\theta$, and $\varphi$ if it is learned | Observed transitions $(s, \theta, s')$ | §2.3 above |
| **Population matching** | $f_\theta$ when before and after are never seen for the same individual | Two populations per action | Part 4 §3.4; Part 9 |

Prediction needs no reward. An agent can learn what its actions do before it has any goal, which is how the person-level experiments in ssl-lab learn their operators. Reward enters only when there is something to optimize, and then the policy is trained by the pathwise gradient through $f_\theta$, as the Learning series describes.

---

## 6. The Bellman Equation Over the Operator You Build

Part 2 §5 writes the generalized Bellman equation over the action in the world:

$$Q(s, \theta) = R(s, \hat{O}_\theta(s)) - \lambda E(\hat{O}_\theta) + \gamma \mathbb{E}_\xi \big[V(\hat{O}_\theta(s) + \xi)\big].$$

At the given pole this can be evaluated as written. At the learned pole the agent cannot evaluate $\hat{O}_\theta$, so it backs up through its own operator:

$$\hat{Q}(z, \theta) = \hat{R}(z, f_\theta(z)) - \lambda E(f_\theta) + \gamma \hat{V}\big(f_\theta(z)\big).$$

How much does the substitution cost? For one step, in a deterministic environment, it is controlled by the residual.

**Proposition 5.2.** Let $\hat{V}$ be $L$-Lipschitz on $\mathcal{Z}$, and let $z = \varphi(s)$. Then the future-value term computed through the latent operator differs from the one computed at the encoded true next state by at most

$$\gamma \big| \hat{V}(f_\theta(z)) - \hat{V}(\varphi(\hat{O}_\theta(s))) \big| \le \gamma L \lVert r_\theta(s) \rVert.$$

*Proof.* By the Lipschitz property, $|\hat{V}(a) - \hat{V}(b)| \le L \lVert a - b \rVert$, and $f_\theta(z) - \varphi(\hat{O}_\theta(s)) = -r_\theta(s)$ by Definition 5.3. $\square$

The proposition is simple, and its point is where it puts the burden. A planner that looks $k$ steps ahead through $f_\theta$ pays the compounded error of §4.4, so the quality of the square, not the cleverness of the planner, sets the horizon over which a learned operator can be trusted. The digital-phenotyping studies in ssl-lab show the practical form of this: a planner searching through a learned model finds exactly the actions the model has never seen, expects them to work, and is wrong (Part 9).

The energy term changes too. $E(\hat{O}_\theta)$ penalized how far the action in the world departs from the identity. With a learned operator the penalty is placed on $f_\theta$, so it depends on the coordinates. Part 4 found that a small change in a cell's genes was a large move in the encoder's coordinates. Part 7 takes up what that means for least action.

---

## 7. Summary, and What's Next

| In version 2 | In version 3 |
|---|---|
| An action is a map $\hat{O}: \mathcal{S} \to \mathcal{S}$ (Definition 1) | Unchanged, and now called the action in the world |
| "The agent constructs the transition" | The agent builds a latent operator $f_\theta$ and chooses $\theta$. At the given pole, the operator family is part of the problem |
| $s' = \hat{O}(s) + \xi$ with Gaussian $\xi$ | A statement about the environment class at the given pole. At the learned pole, the model's error is the consistency residual, which is structured |
| Equivariance as a training option (Part 3 §7) | The condition that gives the latent operator its meaning |
| Koopman as an analogy (Part 3 §7.4) | For a linear operator, consistency and Koopman invariance are the same condition (Proposition 5.1) |
| Classical RL as a special case | A relabeling, with $\varphi$ the identity and a finite operator family. GRL's contribution lies where the family has structure |

The robot's latent operator was a product of two matrices, $f_\theta = R(\Delta\beta) T(\Delta r)$. Each of them is the exponential of a simpler matrix, a generator, and that is no accident: each is what a steady motion produces after one unit of time. **[Part 6](./06-actions-as-flows.md)** develops this, explains why $\exp(M)$ is the natural form for an operator that comes from motion, and states what the form gives for free and what it costs. **Part 7** asks where the generator comes from when it must be learned. **Part 8** turns to composition, where the robot's two moves fail to commute and the failure turns out to be useful. **Part 9** asks what an operator can be learned from.

---

**Related documents:**

- Part 2: [Action Operator Formalization](./02-action-operator-formalization.md). Definition 1 and the generalized Bellman equation, restated here.
- Part 3: [From Fixed to Learned Kernels](./03-from-fixed-to-learned-kernels.md). §7 introduced equivariance and the Koopman connection.
- Part 4: [The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md). The experiments that made this distinction necessary.
- [Learning with Action Operators](../learning_with_action_operator/00-overview.md). How a reward trains the policy through the pipeline.
- Numerical checks for every computable claim in this part: `scripts/checks/part05_two_operators.py` in the repository.

**In ssl-lab** ([github.com/pleiadian53/ssl-lab](https://github.com/pleiadian53/ssl-lab)), where this distinction was developed on real data:

| Document | What it covers |
|---|---|
| [What an operator is](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/01-what-an-operator-is.md) | The two operators and the commuting square, worked through for cells |
| [When can the operator be linear?](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/action-operator/docs/02-why-linear-koopman.md) | The Koopman argument at length, with an exactly linearizable example |
| [State and latent operators](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/01-state-and-latent-operators.md) | The same picture for world models, and the given and learned poles |
| [The premise as a number](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/co-adaptation/docs/00-the-premise-as-a-number.md) | How the near-linearity of the cell encoder was measured |
