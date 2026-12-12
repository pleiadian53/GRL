# GRL: Generalized Reinforcement Learning

**Actions as Operators on State Space**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**📚 [Read the documentation →](https://pleiadian53.github.io/GRL/)**

**Generalized Reinforcement Learning (GRL)** is a framework for reinforcement learning that rethinks what an action is. In most systems, the agent picks an action from a list, or sends out a few numbers, and the environment works out what happens next. In GRL, the action is itself a transformation, called an **operator**: it takes the current state and returns the next one. The agent learns to build the right operator for the situation, and familiar methods such as Q-learning and Actor-Critic come back as special cases.

Here is the picture we are working toward:

![A small robot stands in a night landscape of hills. From everywhere around it, glowing lines flow around the hills and gather in a golden basin, the goal. The robot's own path, drawn brighter, is a sequence of steps, each labelled as one operator.](docs/images/ideal-action-operator.svg)

*A GRL agent planning with ideal action operators. The glowing lines picture the **reinforcement field**, a guide that covers the whole landscape and shows, from any state, which way leads toward the goal and around the places that are costly to cross. The agent follows it by acting. Each step along the white path is one action, an operator Ô that transforms the current state into the next, and the steps together form a plan. This scene is drawn from a formula, to show the aim. In GRL, the field grows out of the agent's own experience, as [this chapter](https://pleiadian53.github.io/GRL/GRL0/tutorials/04-reinforcement-field/) explains.*

An operator can say more than a label can. It can describe a change that unfolds over time, show which actions are alike, suggest a stand-in when an action is missing, and let the agent plan ahead. We come back to each of these [further down](#what-do-we-gain), once the pieces are in place.

This repository develops the theory in illustrated tutorials, along with a PyTorch library of operators, policies and environments to try it with.

**The theory is being developed as we go.** Many questions about GRL are still open: what is the best way to build an operator, how should an agent learn one, and when does the order of actions matter? We work on them one at a time, in smaller special cases where real data can give an answer. That happens in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**. The first case is predicting how cells respond when some of their genes are switched on. What we learn there comes back here and shapes the next version of the theory. The [Research](#research) section below says where that stands.

We begin with standard reinforcement learning and work our way up to the picture above.

---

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

---

## What GRL changes

GRL starts by asking what an action really is. When a robot turns, or a patient takes a medicine, something happens to the whole state. So GRL lets the action *be* that change. The agent no longer picks a label for a move. It builds the move itself, as an **operator**: a transformation that takes one state and returns the next.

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

In the second row, the policy chooses a few parameters, written θ, and they define the operator Ô. The environment still has its say: it gives the reward, and it adds whatever the agent cannot control. Here are three ways to describe an action, for a robot on a plane:

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](docs/action_operator/images/action-operator-concept.svg)

On the left, the robot picks one of four directions. In the middle, it sets a distance and an angle, which is how the [original GRL paper](https://arxiv.org/abs/2208.04822) described an action (GRL0, for short). On the right, it builds a transformation that says where *every* position would go, its own included.

### What do we gain?

- **Actions can unfold over time.** An operator may stand for a single move, or for a change that happens gradually, the way a medicine takes effect over hours.
- **Similar actions are recognized as similar.** To an agent that picks from a list, "walk" and "jog" are only two different names. Operators can be compared by what they do to the state, so what the agent learns about one also tells it something about the other.
- **A missing action can be replaced.** Suppose a mechanical fault leaves the robot unable to turn left. Because it knows what turning left *did*, it can look for something else with the same effect, such as three right turns.
- **Actions can be chained into a plan.** Two operators, one after the other, make a third. Each predicted state is the starting point for the next action, so the agent can try out a whole sequence in its head before taking the first step, much as it would when planning with a world model.
- **Gentle actions can be preferred.** Some operators change the state a little and some a lot. GRL favors the ones that get the job done without more change than needed, an idea borrowed from the **least-action principle** in physics.
- **Familiar methods are still there.** Q-learning, DQN, REINFORCE and Actor-Critic all appear as special cases. See [Recovering Classical RL](https://pleiadian53.github.io/GRL/GRL0/recovering_classical_rl/).

[Part 2](https://pleiadian53.github.io/GRL/action_operator/02-action-operator-formalization/) develops the mathematics of building and combining operators, and [Part 3](https://pleiadian53.github.io/GRL/action_operator/03-from-fixed-to-learned-kernels/) looks at how an agent can learn what counts as similar.

---

## Documentation

Everything lives at **[pleiadian53.github.io/GRL](https://pleiadian53.github.io/GRL/)**.

| Track | What it covers |
|---|---|
| **[Action Operators](https://pleiadian53.github.io/GRL/action_operator/01-the-grl0-gap/)** | What an action operator is, how to build one, and what happened when operators met real data. Four parts with companion notes |
| **[Learning with Action Operators](https://pleiadian53.github.io/GRL/learning_with_action_operator/00-overview/)** | How a policy that builds operators actually learns |
| **[Reinforcement Fields](https://pleiadian53.github.io/GRL/GRL0/tutorials/00-overview/)** | The tutorial version of the original paper: experience as particles, energy landscapes, and learning over states and actions together |
| **[Quantum-Inspired Extensions](https://pleiadian53.github.io/GRL/GRL0/quantum_inspired/)** | Amplitudes, interference and concept subspaces as tools for reinforcement learning |
| **[Research](https://pleiadian53.github.io/GRL/research/)** | How the theory is evolving, the work with ssl-lab, and the [roadmap](https://pleiadian53.github.io/GRL/ROADMAP/) |

New to policy gradients? There is a [background series](https://pleiadian53.github.io/GRL/policy_gradient/01_PG/) from the basics to PPO and GRPO. Browsing the source instead? [`docs/README.md`](docs/README.md) maps the directory.

---

## Quick Start

```bash
git clone https://github.com/pleiadian53/GRL.git
cd GRL

mamba env create -f environment.yml
mamba activate grl
pip install -e .

python scripts/verify_installation.py   # auto-detects CPU/GPU/MPS
```

See **[INSTALL.md](INSTALL.md)** for detailed setup, troubleshooting, and GPU notes.

Then try the **[Quickstart](https://pleiadian53.github.io/GRL/tutorials/quickstart/)**: train an operator that guides a robot to a goal, watch it walk, and put the same kind of operator inside an agent. The first part takes a few seconds on a laptop. If you would rather read first, start with [Chapter 0: Overview](https://pleiadian53.github.io/GRL/GRL0/tutorials/00-overview/).

---

## Research

The theory of action operators is written here. Learning to use them happens in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**, on one real problem at a time.

![On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, where one action is applied, and next a person followed over time, where many actions arrive in order. Questions go from GRL to ssl-lab and answers come back.](docs/research/images/theory-and-practice.svg)

- **Now: one action on a cell.** Operators learned to predict how cells respond when two genes are activated together, for pairs they had never seen. They do as well as a flow model, which is a common way to learn how cells move from one state to another. Simply adding up the effects of the two genes is still the prediction to beat. [Read the story →](https://pleiadian53.github.io/GRL/action_operator/04-the-minimum-viable-experiment/)
- **Next: many actions on a person.** When meals, medication and exercise follow one another, their order may matter, and that is what GRL's algebra is built to describe. [See where this is going →](https://pleiadian53.github.io/GRL/research/02-learning-through-special-cases/)

The idea began with the [original paper](https://arxiv.org/abs/2208.04822) (Chiu & Huber, 2022) and has been growing since. [How the formalism evolves →](https://pleiadian53.github.io/GRL/research/01-how-the-formalism-evolves/)

---

## Citation

```bibtex
@article{chiu2022generalized,
  title={Generalized Reinforcement Learning: Experience Particles, Action Operator,
         Reinforcement Field, Memory Association, and Decision Concepts},
  author={Chiu, Po-Hsiang and Huber, Manfred},
  journal={arXiv preprint arXiv:2208.04822},
  year={2022},
  url={https://arxiv.org/abs/2208.04822}
}
```

The tutorial series and the operator extensions are in preparation. Entries for those are on the [documentation site](https://pleiadian53.github.io/GRL/#citation).

---

## License

MIT. See [LICENSE](LICENSE).
