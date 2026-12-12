# Part 1b: What the Soft State Became

**Series:** Action Operators in Generalized Reinforcement Learning
**Part:** 1b of 4 (supplement to [Part 1: The GRL0 Gap](./01-the-grl0-gap.md))
**Audience:** Readers who want to follow one GRL0 idea, the soft state, into the tools that now make it precise.

GRL's formalism is evolving in versions. The original paper (GRL0) introduced several ideas in a form that was suggestive rather than finished, and later versions keep what held up and make it precise. [Part 1a](./01a-what-grl0-already-had.md) follows the action operator through that process. This note follows a second idea, the **soft state**, which GRL0 defined, illustrated, and then explicitly left "to future research." Since then several well-developed tools have each formalized one of its ingredients. None of them was built with GRL in mind, which is part of what makes the match worth recording: the soft state was pointing at real structure.

---

## 1. The soft state in GRL0

GRL0 stores experience as particles in an augmented space. A particle is a point $\mathbf{x} = (\mathbf{x}_s, \mathbf{x}_a)$ that joins a state vector $\mathbf{x}_s$ with the parameter vector $\mathbf{x}_a$ of the action taken there, and a kernel $k(\mathbf{x}, \mathbf{x}')$ measures how similar two such points are. Section IV.B of the paper uses that kernel to relax what a state is.

**A soft state is a macro-state with volume.** An ordinary state $s$ of a Markov decision process is a point, a *micro-state*. A soft state is a region of the state space whose particles are correlated under the kernel, meaning $k(\mathbf{x}, \mathbf{x}') \geq \tau$ for a threshold $\tau$ that sets how large the region is. Inside it, a local policy generalizes: similar states paired with similar actions lead to similar outcomes, so the region behaves as one unit for decision making. With a translation-invariant kernel, such as the squared-exponential kernel, every soft state has the same shape everywhere; with a non-stationary kernel, such as a dot-product kernel, the boundary varies across the space.

**A soft state transition summarizes many micro-transitions.** The paper's Figure 5 shows trajectories through five circles, each a soft state. Many individual transitions run from points in one circle to points in the next, and all of them are captured, less precisely but more compactly, by a single transition from one soft state to the next. The paper's example counts 9 concrete transitions between two soft states that one macroscopic transition represents.

The paper attaches four further properties to the idea:

- **Weak and strong bonds.** Two soft states are *weakly bonded* when their particles are correlated under the kernel, and *strongly bonded* when particles across the boundary are also mutually reachable through some feasible action. A strong-bond soft transition is essentially an ordinary MDP transition at the coarser scale.
- **A duality of uncertainty.** Uncertainty in an action's parameters can be traded for uncertainty in the observed start state: a noisy action from a fixed state and a fixed action from nearby states can lead to the same successor region.
- **Concepts from clusters.** Clustering soft states groups decision contexts that lead to similar results, and those clusters become the abstract actions, or concepts, of the paper's Section V.
- **A POMDP reading.** Section IV.C notes that the same relaxation can be reached probabilistically, by analogy to the belief state of a partially observable MDP.

What GRL0 did not supply is equally clear. The kernel was fixed, so similarity was measured in whatever coordinates the state happened to be given in. The threshold $\tau$ was set by hand. The region was implicit, never an object with its own dynamics. And the soft transition was described rather than modelled. The sections below take each ingredient in turn.

---

## 2. Similarity becomes learned: representations

The soft state's boundary is drawn by the kernel, so the soft state is only as good as the notion of similarity the kernel encodes. A fixed kernel on raw coordinates calls two states similar when their coordinates are close, which may have little to do with whether the same policy suits both.

The modern answer is to learn the coordinates. An encoder $E$ maps an observation $s$ to a latent vector $z = E(s)$, and similarity is measured there, for example as $k_\psi(s, s') = \langle E(s), E(s') \rangle$, where $\psi$ denotes the encoder's weights. [Part 3](./03-from-fixed-to-learned-kernels.md) develops this as the move from fixed to learned kernels. A soft state becomes a neighborhood in latent space, and its shape is whatever the encoder's training made it.

The training objective decides what "similar" means. A JEPA encoder is trained to predict the latent of a hidden part of an observation from the visible part; an autoencoder is trained to reconstruct the observation; a foundation model is pretrained on a large corpus and reused. The sibling project ssl-lab has used all three as the state space for action operators on cell-perturbation data, and found that the choice of representation moved its results far more than anything about the operator did ([Part 4b](./04b-where-the-score-comes-from.md), §3). For a soft state this is the central point: the region is a property of the representation before it is a property of the dynamics.

---

## 3. The region becomes a distribution

A region with volume is naturally read as a probability distribution: a measure $\mu$ over micro-states that says how the soft state's mass is spread. Once the soft state is a distribution, an action operator $\hat{O}$ acts on it by moving every point, which is the **pushforward** $\hat{O}_\# \mu$: the distribution of $\hat{O}(s)$ when $s$ is drawn from $\mu$.

Cell perturbation makes this reading concrete, and in a way that matches Figure 5 closely. Activating a gene in a dish of cells is an action applied to a whole population. The control cells form one soft state and the perturbed cells another. Reading a cell's state by sequencing destroys the cell, so no individual cell's micro-transition is ever observed: what the experiment measures is the macroscopic transition between two populations, exactly the object GRL0 drew as one arrow between two circles. ssl-lab trains its operators on that object alone, by pushing the control population through the operator and comparing the result with the perturbed population.

The comparison it uses brings GRL0's kernel machinery back in a new role. The **energy distance** between two distributions $\mu$ and $\nu$ is

$$D(\mu, \nu) = 2 \mathbb{E}\lVert X - Y \rVert - \mathbb{E}\lVert X - X' \rVert - \mathbb{E}\lVert Y - Y' \rVert,$$

where $X$ and $X'$ are independent draws from $\mu$, and $Y$ and $Y'$ independent draws from $\nu$. It is zero exactly when the two distributions are equal. Sejdinovic and colleagues showed that it equals twice the squared **maximum mean discrepancy** (MMD) under a kernel built from the distance itself ([arXiv:1207.6076](https://arxiv.org/abs/1207.6076)). The MMD is the RKHS distance between the two distributions' **kernel mean embeddings**, where the embedding of $\mu$ is the function $m_\mu = \mathbb{E}_{s \sim \mu}[k(\cdot, s)]$: the average of the kernel centered at each point of the distribution. A soft state represented by kernels placed on its particles is, in this language, an estimate of a kernel mean embedding. So training an operator by energy distance is comparing two soft states in an RKHS, the native workspace of GRL0, without the threshold $\tau$ and with the soft state's full shape taken into account rather than its boundary alone.

---

## 4. The duality of uncertainty becomes probabilistic states and transitions

GRL0 observed that uncertainty can sit in the action or in the state and produce the same spread of outcomes. Two modern tools make the two sides explicit.

**Uncertainty about the state.** A variational autoencoder maps each observation to a distribution over latents, $q(z \mid s)$, rather than to a single point. Each observation then carries its own small soft state, whose width expresses how much the observation pins the latent down. Conditional versions, $q(z \mid s, c)$ for a condition $c$, are among the strongest models of perturbation response in ssl-lab.

**Uncertainty about the transition.** A stochastic transition replaces the map $s \mapsto s'$ by a conditional distribution $p(s' \mid s, a)$. Generative models such as flows and diffusion models represent such distributions flexibly, and when the source is a whole population they transport one soft state to another.

The perturbation data add something GRL0's picture did not anticipate. ssl-lab measured, for each perturbation, whether the perturbed cells are better described by two clusters than one, beyond what the same test finds on a control sample of equal size. For 63% to 75% of perturbations they are: a single soft state of control cells becomes, under one action, something like two soft states, cells that respond and cells that do not. An invertible operator cannot do this, because it cannot split a connected region. The soft transition of Figure 5 runs from one region to one region; real transitions sometimes run from one region to several, which is a concrete reason to make the transition itself stochastic.

---

## 5. Weak and strong bonds become similarity and reachability

GRL0's distinction between weak bonds, correlated under the kernel, and strong bonds, mutually reachable through actions, separates two things that a single kernel conflates: looking alike and being connected by the dynamics.

Reinforcement learning has since given the strong-bond notion a precise form. **Bisimulation metrics** (Ferns, Panangaden and Precup, 2004) define the distance between two states by how differently they behave: how different their rewards are, and how far apart the distributions of states they lead to are, measured recursively. Two states at distance zero are interchangeable for every policy. Representation-learning methods such as deep bisimulation for control ([arXiv:2006.10742](https://arxiv.org/abs/2006.10742)) train encoders so that latent distance approximates this behavioral distance. In such a representation a kernel neighborhood is a strong-bond soft state by construction.

The gap between the two notions is not academic. An encoder trained without any reference to dynamics provides only weak bonds: it can place states that the dynamics connect easily far apart, because nothing in its objective asked otherwise. [Part 4a](./04a-does-the-bracket-predict-interaction.md) §4 records how this surfaced in ssl-lab, where an operator that should have stayed close to the identity in the latent space did not, because a small effect in the measured coordinates became a large rotation in the learned ones. Training the representation on the dynamics is the modern route to strong bonds, and it needs data with a clock.

---

## 6. Clusters of soft states become metastable sets of a transfer operator

GRL0 grouped soft states into concepts by clustering particles, and its Part II treats this spectrally. Dynamical systems theory offers a version of the same move in which the clusters come from the dynamics.

Two linear operators describe any dynamical system, even a nonlinear one. The **transfer operator**, also called the Perron-Frobenius operator, moves distributions forward in time: it maps the distribution of the state now to the distribution one step later. The **Koopman operator** moves functions of the state, the observables, and it is the transfer operator's adjoint. Both are linear, because pushing a mixture of distributions forward gives the mixture of the pushed distributions. So a soft state, read as a distribution, evolves linearly even when individual points do not, and the soft state transition GRL0 described becomes the action of a linear operator.

The leading eigenfunctions of the transfer operator identify **almost-invariant**, or metastable, sets: regions that the dynamics rarely leaves (Dellnitz and Junge, 1999). Those are soft states chosen by the dynamics rather than by a threshold, and finding them is a spectral clustering problem on the transition operator, close in spirit to GRL0's spectral discovery of concepts. On the point-level side, ssl-lab's linearity probe asked whether a perturbation's effect in latent coordinates is already linear, which is the Koopman premise; it found the response affine to within about 1.5%.

---

## 7. The POMDP reading becomes a filtered belief

GRL0's Section IV.C suggested that the soft state could equally be reached through a belief state. In a partially observable problem the agent never sees its state, only observations, and the belief is the distribution over states consistent with everything observed so far, updated after each action and observation.

Latent world models made this practical. PlaNet and Dreamer ([arXiv:1811.04551](https://arxiv.org/abs/1811.04551)) keep a recurrent state that summarizes the observation history, with a stochastic part that represents what remains uncertain, and they plan by rolling that state forward under candidate actions. Their belief is a soft state that moves with the agent's information as well as with the world.

This reading needs sequences, and cell perturbation has none: each cell is observed once. It becomes central in digital phenotyping, the setting ssl-lab plans next, where a person's state is followed through sensors that see only part of it and interventions arrive one after another.

---

## 8. Summary

| Ingredient of the GRL0 soft state | What makes it precise now | Where it has been used |
|---|---|---|
| Micro-state, a point $s$ | The observation | Everywhere |
| Similarity from a fixed kernel, region size from $\tau$ | A learned representation $z = E(s)$, with similarity measured in latent space | ssl-lab's encoders: JEPA, jointly trained encoder and decoder, a foundation model |
| A region with volume | A distribution $\mu$, moved by pushforward $\hat{O}_\# \mu$ and compared by energy distance, equivalently MMD between kernel mean embeddings | ssl-lab's operator training on unpaired cell populations |
| Many micro-transitions, one macro-transition | A transition fitted between populations without knowing which point went where | Cell perturbation, where only populations are observable |
| Uncertainty in the action or the state | Probabilistic latents $q(z \mid s)$ and stochastic transitions $p(s' \mid s, a)$ | Conditional VAEs in ssl-lab; stochastic transitions are open |
| Weak versus strong bonds | Representational similarity versus behavioral distance, as in bisimulation metrics | Not yet; needs dynamics to train on |
| Concepts from clustered soft states | Metastable sets from the spectrum of the transfer operator | Not yet |
| The POMDP view | A belief filtered from the observation history, as in latent world models | Pending, in digital phenotyping |

Read together, the rows suggest how the soft state is likely to appear in the formalism's next version. It splits into two objects: a learned representation, which decides what counts as nearby, and a distribution over that representation, which is what actions act on. Transitions then act on distributions, linearly at that level, and stochastically where one region of states becomes several. Every one of those pieces is now a working tool somewhere, and GRL0's question, how an agent should reason about regions of states rather than points, has more ways to be answered than when the paper left it open.

---

**Back to:** [Part 1: The GRL0 Gap](./01-the-grl0-gap.md) · **See also:** [Part 1a: The Action Operator in GRL0](./01a-what-grl0-already-had.md) · **Next:** [Part 2: Action Operator Formalization](./02-action-operator-formalization.md)

**Related documents:**

- [GRL0 tutorial: MemoryUpdate](../GRL0/tutorials/06-memory-update.md), where kernel overlap gives rise to soft transitions in the particle memory
- [Part 3: From Fixed Kernels to Learned Kernels](./03-from-fixed-to-learned-kernels.md), the learned-representation side of §2
- [Part 4: The Minimum Viable Experiment](./04-the-minimum-viable-experiment.md), the cell-perturbation results cited in §§2 to 6
