# GRL Documentation

You are browsing the documentation source. The rendered version is at **[pleiadian53.github.io/GRL](https://pleiadian53.github.io/GRL/)**, which is what most readers want.

## Standard reinforcement learning

Reinforcement learning (RL) is learning by doing. An **agent** looks at the situation it is in, called the **state**, and takes an **action**. The world responds with a new state and a **reward**, a number that says how well things are going. Over many tries, the agent learns a **policy**, a rule for choosing the actions that bring the most reward over time.

```mermaid
flowchart LR
    A["🤖 <b>Agent</b><br/>follows a policy"] -- "action" --> E["🌍 <b>Environment</b><br/>works out what happens"]
    E -- "new state + reward" --> A

    style A fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px,color:#000
    style E fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,color:#000
```

This simple loop is behind some remarkable systems. What changes from one to the next is what counts as an action:

| Where | What the agent sees | What an action is | Typical methods |
|---|---|---|---|
| 🧭 A robot finding its way | Its position on a map | A direction: up, down, left or right | Q-learning |
| 🎮 A video game | The screen | A button to press | DQN |
| 🦾 A robot arm | Joint angles and speeds | A handful of numbers, one per motor | PPO, SAC |
| 💬 A language model | The text so far | The next token, picked from a large vocabulary | PPO (RLHF), GRPO |

The methods have become very powerful, but the idea of an action has stayed much the same. It is **an item picked from a list, or a few numbers**. The action itself says nothing about what it does. Working that out is left to the environment.

## What is GRL?

**Generalized Reinforcement Learning (GRL)** starts by asking what an action really is. When a robot turns, or a patient takes a medicine, something happens to the whole state. So GRL lets the action *be* that change. The agent no longer picks a label for a move. It builds the move itself, as an **operator**: a transformation that takes one state and returns the next.

```mermaid
flowchart TB
    subgraph TRL["🔵 Standard RL: pick an action"]
        direction LR
        S1["<b>State</b><br/>s"] --> P1["<b>Policy</b><br/>π"]
        P1 --> A1["<b>Action</b><br/>a label or a few numbers"]
        A1 --> E1["<b>Environment</b><br/>decides what it does"]
        E1 --> N1["<b>Next state</b><br/>s'"]
    end

    TRL --> GRL

    subgraph GRL["✨ Generalized RL: build an action"]
        direction LR
        S2["<b>State</b><br/>s"] --> P2["<b>Policy</b><br/>π"]
        P2 --> T2["<b>Parameters</b><br/>θ"]
        T2 --> O2["<b>Operator</b><br/>Ô<sub>θ</sub>, the action itself"]
        O2 --> N2["<b>Next state</b><br/>s' = Ô<sub>θ</sub>(s)"]
    end

    style S1 fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,color:#000
    style P1 fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px,color:#000
    style A1 fill:#fff9c4,stroke:#f57c00,stroke-width:3px,color:#000
    style E1 fill:#eeeeee,stroke:#666666,stroke-width:3px,color:#000
    style N1 fill:#c8e6c9,stroke:#388e3c,stroke-width:3px,color:#000

    style S2 fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,color:#000
    style P2 fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px,color:#000
    style T2 fill:#fff59d,stroke:#fbc02d,stroke-width:3px,color:#000
    style O2 fill:#ffcc80,stroke:#f57c00,stroke-width:3px,color:#000
    style N2 fill:#c8e6c9,stroke:#388e3c,stroke-width:3px,color:#000

    style TRL fill:#fafafa,stroke:#666,stroke-width:2px,color:#000
    style GRL fill:#fafafa,stroke:#666,stroke-width:2px,color:#000
    linkStyle 4 stroke:#666,stroke-width:2px
```

In the second row, the policy chooses a few parameters, written θ, and they define the operator Ô. Because an action is now a transformation, two actions can be combined into a third, and a small change can be told apart from a large one. Familiar methods such as Q-learning and Actor-Critic are still there, as [special cases](GRL0/recovering_classical_rl.md). The [main README](../README.md) adds a picture of a robot on a plane and the commands to install and run the code.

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

This is where most of the new work is happening. The series explains the idea with pictures and worked examples, then follows it into experiments on living cells, carried out in the sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab).

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](action_operator/images/action-operator-concept.svg)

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
| **[tutorials/](tutorials/)** | Quickstart |
| **[runpods/](runpods/)** | Setting up a GPU pod |
| **[ROADMAP.md](ROADMAP.md)** | What is written, what is next, and what is planned |
| **[index.md](index.md)** | The home page of the documentation site |

`javascripts/` and `stylesheets/` are site assets. `CONTRIBUTING.md` and `LICENSE.md` are what they sound like.

## Conventions

**Status lives in one place, [ROADMAP.md](ROADMAP.md).** Other pages carry no chapter counts or percentages, so there is only one page to keep current.

**This directory is public.** Private development notes, paper drafts and planning are kept outside it and are never published, so pages here link only to other pages in `docs/`, to code in the repository, or to absolute URLs.
