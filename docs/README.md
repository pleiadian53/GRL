# GRL Documentation

You are browsing the documentation source. The rendered version is at **[pleiadian53.github.io/GRL](https://pleiadian53.github.io/GRL/)**, which is what most readers want.

**Generalized Reinforcement Learning (GRL)** is a framework in which an action is a transformation of the state, rather than a label or a few numbers. These pages explain where that idea comes from, how it works, and what has been learned by trying it. The [main README](../README.md) gives the short version. Here we take a little more time, with a robot in a storeroom.

## Standard reinforcement learning

Picture a small robot in a storeroom. It has to find its way to a charging dock, and there are shelves in the way. Nobody gives it a map. It can only try things and see what happens.

The usual way to set this up is to divide the room into squares. Each turn, the robot looks at which square it is in, which is its **state** $s$, and chooses one of four **actions** $a$: up, down, left or right. Every step costs it one point, and the trip ends when it reaches the dock, so the best total score goes to the shortest route. At first it wanders and bumps into shelves. After enough trips it knows a good direction for every square, and that full set of arrows is its **policy**, written $a = \pi(s)$.

![A room of ten by six squares with three shelves. Every free square holds an arrow pointing up, down, left or right. Following the arrows from the robot's square leads around the shelves to the dock.](images/grid-world-policy.svg)

*Figure 1. A grid world. The arrows show the best action in every square, and the pale blue band is the route the robot takes from where it stands.*

There are two classic ways to learn those arrows. The robot can learn the **value** of each square, meaning how good the rest of the trip is likely to be from there, and then step toward better squares. Q-learning and DQN work this way. Or it can adjust the policy directly, making the choices that led to good trips more likely, which is the idea behind policy gradients and PPO. Actor-critic methods do both at once. If any of this is new, the [policy gradient series](policy_gradient/01_PG.md) starts from the beginning.

### From grid worlds to today's systems

The storeroom is a toy, but the recipe has travelled a long way. These systems were all trained by reinforcement learning, and each has its own kind of action:

| System | One action is | What the action leaves unsaid |
|---|---|---|
| ♟️ [AlphaZero](https://arxiv.org/abs/1712.01815) playing Go | One of the 361 points on the board | How the game will unfold from there |
| 💬 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) reasoning through a math problem | The next token, from a very large vocabulary | How that token changes the line of thought |
| 🐕 [A four-legged robot](https://arxiv.org/abs/2109.11978) climbing stairs | Twelve numbers, one target for each joint | How the body will move |
| ⚛️ [A controller for an experimental fusion reactor](https://www.nature.com/articles/s41586-021-04301-9) | Nineteen voltages, one for each magnetic coil | How the plasma will change shape |

The last column is the part GRL cares about. In every row, the action is a name or a short list of numbers, and what it *does* is written somewhere else: in the rules of the game, in the physics, in the world. Even in the storeroom, "right" only means "one square to the right" because the room says so. Next to a shelf, the same action does nothing at all.

## What GRL changes

**Generalized Reinforcement Learning (GRL)** writes the effect into the action. An action becomes an **operator**, a rule that takes any state and returns the state it leads to:

$$
s' = \hat{O}(s)
$$

Here $s$ is the state before the action, $s'$ is the state after it, and $\hat{O}$ is the operator. Let's go back to the storeroom and take the squares away, so that the robot can stand anywhere and move in any direction:

![The same room without squares. Small arrows flow around the shelves toward the dock from everywhere. Three paths that start in different places all reach the dock by applying the same operator again and again.](images/operator-in-a-room.svg)

*Figure 2. The same room, seen as an operator. Each arrow shows which way the operator moves the robot from that place, and each blue dot is one more application of the same operator. This one was built from a map of the room, to show the idea. How an operator can be learned instead is the subject of the pages below.*

The orange arrows are no longer a menu of four. Together they are one object, a flow that bends around the shelves and gathers at the dock. Wherever the robot starts, it applies the operator, lands somewhere new, and applies it again.

Treating the action as a transformation brings three things with it:

- **Actions can be chained.** Applying one operator after another gives a new operator, so a long trip can be put together from short moves.
- **Actions have a size.** An operator that nudges the state can be told apart from one that throws it across the room. GRL prefers the gentlest one that does the job, which is how the **least-action principle** from physics enters the picture.
- **Actions can be about more than position.** The state could be a cell, and the operator a drug or a switched-on gene. It could be a person's blood sugar, and the operator a meal. The same equation covers all of them.

In practice a policy does not write down a whole operator from nothing. It chooses a few parameters $\theta$, and those define the operator $\hat{O}_\theta$. Grid worlds still fit: "one square to the right" is an operator too, just a very simple one. [Recovering Classical RL](GRL0/recovering_classical_rl.md) shows how the familiar methods come back as special cases.

## Where to start

```mermaid
flowchart LR
    Q(["<b>What brings<br/>you here?</b>"])
    Q -->|"What is an<br/>action operator?"| A["<b>Part 1</b><br/>The GRL0 Gap"] --> A2["<b>Part 2</b><br/>The formalism"] --> A3["<b>Part 3</b><br/>Learned kernels"] --> A4["<b>Part 4</b><br/>The first experiment"]
    Q -->|"Show me<br/>real data"| A4
    Q -->|"The original<br/>paper, explained"| F["<b>Reinforcement Fields</b><br/>Chapter 0"]
    Q -->|"Where is this<br/>going?"| R["<b>Research</b>"]

    style Q fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    style A fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style A2 fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style A3 fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style A4 fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style F fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    style R fill:#c8e6c9,stroke:#388e3c,stroke-width:2px,color:#000
```

## Actions as operators

This is where most of the new work is happening. The series explains the idea with pictures and worked examples, then follows it into experiments on living cells, carried out in the sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab). One question runs through all of it: when two actions follow one another, does the order matter?

![The same two moves in two orders. Top: a square is sheared, then stretched. Bottom: the same square is stretched, then sheared. Right: laid over each other, the two results share a base and a height but lean by different amounts, and an arrow marks the gap between the two places where the marked corner ends.](action_operator/images/bracket-order-matters.svg)

*Figure 3. The same two moves, made in two different orders, end in different places. Operators come with a tool for measuring that gap, called the bracket.*

| Page | What it tells you |
|---|---|
| [Part 1: The GRL0 Gap](action_operator/01-the-grl0-gap.md) | What the original paper started, and what it left to build |
| [1a: The Action Operator in GRL0](action_operator/01a-what-grl0-already-had.md) · [1b: What the Soft State Became](action_operator/01b-what-the-soft-state-became.md) | Two ideas from the paper, traced to their modern form |
| [Part 2: Action Operator Formalization](action_operator/02-action-operator-formalization.md) | The definitions, the families of operators, and how operators combine |
| [Part 3: From Fixed to Learned Kernels](action_operator/03-from-fixed-to-learned-kernels.md) | Letting data decide which states are similar |
| [Part 4: The Minimum Viable Experiment](action_operator/04-the-minimum-viable-experiment.md) | Operators trained on real cells: the model, the results, and what comes next |
| [4a: Does the Bracket Predict How Genes Interact?](action_operator/04a-does-the-bracket-predict-interaction.md) · [4b: Where the Score Comes From](action_operator/04b-where-the-score-comes-from.md) | Two threads of Part 4, told in full |
| [Learning with Action Operators](learning_with_action_operator/00-overview.md) | How a policy that builds operators is trained |

## Everything else

| Directory | Contents |
|---|---|
| **[research/](research/README.md)** | How the theory evolves, and how GRL and ssl-lab work together |
| **[GRL0/](GRL0/)** | The tutorial version of the [original paper](https://arxiv.org/abs/2208.04822): [tutorials](GRL0/tutorials/), [quantum-inspired extensions](GRL0/quantum_inspired/), [implementation guide](GRL0/implementation/), and [how GRL recovers classical RL](GRL0/recovering_classical_rl.md) |
| **[policy_gradient/](policy_gradient/)** | Background: policy gradients, TRPO, PPO and its variants, GRPO, and the bridge to operators |
| **[notebooks/](notebooks/)** | Hands-on notebooks, from vector fields to reinforcement fields |
| **[theory/](theory/)** | A short overview of the theory, and a note on particle and gradient fields |
| **[tutorials/](tutorials/quickstart.md)** | Quickstart: train your first operator in a few seconds, then put one inside an agent |
| **[runpods/](runpods/)** | Setting up a GPU pod |
| **[ROADMAP.md](ROADMAP.md)** | What is written, what is next, and what is planned |
| **[index.md](index.md)** | The home page of the documentation site |

`javascripts/` and `stylesheets/` are site assets. `CONTRIBUTING.md` and `LICENSE.md` are what they sound like.

## Conventions

**Status lives in one place, [ROADMAP.md](ROADMAP.md).** Other pages carry no chapter counts or percentages, so there is only one page to keep current.

**This directory is public.** Private development notes, paper drafts and planning are kept outside it and are never published, so pages here link only to other pages in `docs/`, to code in the repository, or to absolute URLs.
