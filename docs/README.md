# GRL Documentation

You are browsing the documentation source. The rendered version is at **[pleiadian53.github.io/GRL](https://pleiadian53.github.io/GRL/)**, which is what most readers want.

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
