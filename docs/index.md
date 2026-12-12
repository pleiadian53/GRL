# GRL: Generalized Reinforcement Learning

**Actions as Operators on State Space**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Generalized Reinforcement Learning (GRL)** is a framework for reinforcement learning that rethinks what an action is. In most systems, the agent picks an action from a list, or sends out a few numbers, and the environment works out what happens next. In GRL, the action is itself a transformation, called an **operator**: it takes the current state and returns the next one. The agent learns to build the right operator for the situation, and familiar methods such as Q-learning and Actor-Critic come back as special cases.

Here is the picture we are working toward:

![A small robot stands in a night landscape of hills. From everywhere around it, glowing lines flow around the hills and gather in a golden basin, the goal. The robot's own path, drawn brighter, is a sequence of steps, each labelled as one operator.](images/ideal-action-operator.svg)

*A GRL agent planning with ideal action operators. The glowing lines picture the **reinforcement field**, a guide that covers the whole landscape and shows, from any state, which way leads toward the goal and around the places that are costly to cross. The agent follows it by acting. Each step along the white path is one action, an operator Ô that transforms the current state into the next, and the steps together form a plan. This scene is drawn from a formula, to show the aim. In GRL, the field grows out of the agent's own experience, as [this chapter](GRL0/tutorials/04-reinforcement-field.md) explains.*

An operator can say more than a label can. It can describe a change that unfolds over time, show which actions are alike, suggest a stand-in when an action is missing, and let the agent plan ahead. We come back to each of these [further down](#what-do-we-gain), once the pieces are in place.

These pages develop the theory in illustrated tutorials, along with a PyTorch library of operators, policies and environments to try it with.

**The theory is being developed as we go.** Many questions about GRL are still open: what is the best way to build an operator, how should an agent learn one, and when does the order of actions matter? We work on them one at a time, in smaller special cases where real data can give an answer. That happens in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**. The first case is predicting how cells respond when some of their genes are switched on. What we learn there comes back here and shapes the next version of the theory. The [Research](#research) section below says where that stands.

We begin with standard reinforcement learning and work our way up to the picture above.

---

## 🔁 Standard reinforcement learning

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

## 🎯 What GRL changes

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

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](action_operator/images/action-operator-concept.svg)

On the left, the robot picks one of four directions. In the middle, it sets a distance and an angle, which is how the [original GRL paper](https://arxiv.org/abs/2208.04822) described an action (GRL0, for short). On the right, it builds a transformation that says where *every* position would go, its own included.

### What do we gain?

- **Actions can unfold over time.** An operator may stand for a single move, or for a change that happens gradually, the way a medicine takes effect over hours.
- **Similar actions are recognized as similar.** To an agent that picks from a list, "walk" and "jog" are only two different names. Operators can be compared by what they do to the state, so what the agent learns about one also tells it something about the other.
- **A missing action can be replaced.** Suppose a mechanical fault leaves the robot unable to turn left. Because it knows what turning left *did*, it can look for something else with the same effect, such as three right turns.
- **Actions can be chained into a plan.** Two operators, one after the other, make a third. Each predicted state is the starting point for the next action, so the agent can try out a whole sequence in its head before taking the first step, much as it would when planning with a world model.
- **Gentle actions can be preferred.** Some operators change the state a little and some a lot. GRL favors the ones that get the job done without more change than needed, an idea borrowed from the **least-action principle** in physics.
- **Familiar methods are still there.** Q-learning, DQN, REINFORCE and Actor-Critic all appear as special cases. See [Recovering Classical RL](GRL0/recovering_classical_rl.md).

[Part 2](action_operator/02-action-operator-formalization.md) develops the mathematics of building and combining operators, and [Part 3](action_operator/03-from-fixed-to-learned-kernels.md) looks at how an agent can learn what counts as similar.

---

## 🧭 Where to go next

| If you want to... | Start here |
|---|---|
| ⚙️ See what an action operator is, with pictures and real data | [Action Operators, Part 1](action_operator/01-the-grl0-gap.md), or jump to the experiments in [Part 4](action_operator/04-the-minimum-viable-experiment.md) |
| 🌐 Follow the original paper, explained step by step | [Reinforcement Fields, Chapter 0](GRL0/tutorials/00-overview.md) |
| 📓 Play with interactive notebooks | [Field Series](notebooks/README.md) |
| 📚 Brush up on policy gradients first | [Policy Gradient series](policy_gradient/01_PG.md) |
| 🔬 Know where the research is going | [Research](research/README.md) |

---

## ⚙️ Actions as operators

This is where most of the new work is happening. The series explains what an action operator is, how an agent can build one, and what happened when operators met real data.

That data comes from living cells. Turning up one gene changes a cell's whole state, so the action really is a transformation. The next step is to follow a person through time, where actions arrive one after another:

![Top: a control cell passes through an action operator labelled "activate gene G" and becomes a perturbed cell. Bottom: a person moves through four states as a meal, a medication and a walk act one after another.](action_operator/images/cell-perturbation-operator.svg)

| Page | What it tells you |
|---|---|
| [Part 1: The GRL0 Gap](action_operator/01-the-grl0-gap.md) | What the original paper started, and what it left to build |
| [Part 2: Action Operator Formalization](action_operator/02-action-operator-formalization.md) | The definitions, the families of operators, and how operators combine |
| [Part 3: From Fixed to Learned Kernels](action_operator/03-from-fixed-to-learned-kernels.md) | Letting data decide which states are similar |
| [Part 4: The Minimum Viable Experiment](action_operator/04-the-minimum-viable-experiment.md) | Operators trained on real cells: the model, the results, and what comes next |
| [Learning with Action Operators](learning_with_action_operator/00-overview.md) | How a policy that builds operators is trained |

Parts 1 and 4 come with companion notes that go deeper: [1a](action_operator/01a-what-grl0-already-had.md), [1b](action_operator/01b-what-the-soft-state-became.md), [4a](action_operator/04a-does-the-bracket-predict-interaction.md) and [4b](action_operator/04b-where-the-score-comes-from.md).

---

## 🌐 Reinforcement fields

The original paper also asks how an agent should remember. Its answer is to keep each experience as a **particle**, a remembered moment that influences the choices near it. Together the particles form a **reinforcement field**, a landscape over states and actions that shows where good choices lie. The agent reads the landscape, acts, and adds what it learned:

```mermaid
flowchart LR
    A["🌍 <b>State</b><br/>where am I?"] --> B["📊 <b>Field</b><br/>what do my memories say?"]
    B --> C["🎯 <b>Action</b><br/>go where it looks best"]
    C --> D["👁️ <b>Outcome</b><br/>new state and reward"]
    D --> E["✨ <b>Particle</b><br/>remember this"]
    E -- "the field changes" --> B

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,color:#000
    style B fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px,color:#000
    style C fill:#ffcc80,stroke:#f57c00,stroke-width:3px,color:#000
    style D fill:#c8e6c9,stroke:#388e3c,stroke-width:3px,color:#000
    style E fill:#fff9c4,stroke:#f57c00,stroke-width:3px,color:#000
```

| Theme | Chapters |
|---|---|
| **Foundations** | [0: Overview](GRL0/tutorials/00-overview.md) · [1: Core Concepts](GRL0/tutorials/01-core-concepts.md) · [2: RKHS Foundations](GRL0/tutorials/02-rkhs-foundations.md) · [3: Energy and Fitness](GRL0/tutorials/03-energy-and-fitness.md) |
| **Field and memory** | [4: Reinforcement Field](GRL0/tutorials/04-reinforcement-field.md) · [5: Particle Memory](GRL0/tutorials/05-particle-memory.md) · [6: MemoryUpdate](GRL0/tutorials/06-memory-update.md) |
| **Learning** | [7: RF-SARSA](GRL0/tutorials/07-rf-sarsa.md), with notes on [continuous actions](GRL0/tutorials/07a-continuous-policy-inference.md), [Q-learning](GRL0/tutorials/07b-rf-q-learning-and-convergence.md) and [experience replay](GRL0/tutorials/07c-experience-replay-and-particle-memory.md) |

Chapters on interpretation, and a second part on how concepts emerge from the field, are planned. The [full chapter list](GRL0/tutorials/README.md) has the supplements too.

For the adventurous, the [quantum-inspired extensions](GRL0/quantum_inspired/README.md) explore what happens when the field behaves like a wave, with amplitudes that can add up or cancel out.

---

## 🔑 The two views side by side

| | Standard RL | GRL |
|---|---|---|
| **An action is** | A label or a few numbers | An operator, a transformation of the state |
| **The set of actions is** | A list, or a range of numbers | A continuous family of operators |
| **Experience is kept as** | A replay buffer | Particles that shape a field |
| **Good choices are found by** | A learned value function or policy | Reading the energy landscape of the field |
| **Uncertainty comes from** | Extra machinery, such as ensembles | Places where particles are sparse |

Choose the operators in the simplest way and the left column comes back. [Recovering Classical RL](GRL0/recovering_classical_rl.md) shows how, for Q-learning, DQN, policy gradients and the methods used to fine-tune language models.

---

## 🚀 Quick start

```bash
git clone https://github.com/pleiadian53/GRL.git
cd GRL

mamba env create -f environment.yml
mamba activate grl
pip install -e .

python scripts/verify_installation.py   # auto-detects CPU/GPU/MPS
```

Then try your first operator. This one turns the plane by a quarter and moves everything one step to the right:

```python
import torch
from grl.operators import AffineOperator

turn = AffineOperator(state_dim=2)     # s' = A s + b
positions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])

with torch.no_grad():
    turn.A.copy_(torch.tensor([[0.0, -1.0], [1.0, 0.0]]))
    turn.b.copy_(torch.tensor([1.0, 0.0]))
    print(turn(positions))             # every position moves
```

```text
tensor([[ 1.,  1.],
        [ 0.,  0.],
        [-1.,  2.]])
```

In GRL, a policy learns to choose the numbers in `A` and `b`. The **[Quickstart](tutorials/quickstart.md)** picks up from here: you train an operator to guide a robot to a goal, then put one inside an agent.

See [INSTALL.md](https://github.com/pleiadian53/GRL/blob/main/INSTALL.md) for detailed setup, and the [implementation guide](GRL0/implementation/README.md) for the design behind the library.

---

## 🔬 Research

The theory is written here, and it learns from real data in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**, one problem at a time.

![On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, where one action is applied, and next a person followed over time, where many actions arrive in order. Questions go from GRL to ssl-lab and answers come back.](research/images/theory-and-practice.svg)

- [How the Formalism Evolves](research/01-how-the-formalism-evolves.md): three versions of one idea, from the 2022 paper to today.
- [Learning Through Special Cases](research/02-learning-through-special-cases.md): what the cells have taught us, and why a person comes next.
- [Research Roadmap](ROADMAP.md): what is written, what is planned, and the papers in preparation.

### Ideas GRL builds on

- **Kernel methods** give the particles their geometry: they say which experiences are alike.
- **Energy-based models** share the picture of choosing by moving downhill on a landscape.
- **The least-action principle** in physics inspires the preference for actions that change no more than they need to.
- **Lie groups and Koopman theory** supply the tools for building operators and combining them.
- **Belief states in POMDPs**, where an agent acts without seeing everything, are close relatives of the particle memory.

---

## 📝 Citation

If GRL is useful in your work, please cite the [original paper](https://arxiv.org/abs/2208.04822):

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

The tutorial series and the operator extensions are in preparation:

```bibtex
@article{chiu2026part1,
  title={Reinforcement Fields: Particle-Based Learning},
  author={Chiu, Po-Hsiang and Huber, Manfred},
  journal={In preparation},
  year={2026}
}

@article{chiu2026part2,
  title={Reinforcement Fields: Emergent Structure and Spectral Abstraction},
  author={Chiu, Po-Hsiang and Huber, Manfred},
  journal={In preparation},
  year={2026}
}

@article{chiu2026operators,
  title={Generalized Reinforcement Learning — Actions as Operators},
  author={Chiu, Po-Hsiang},
  journal={In preparation},
  year={2026+}
}
```

---

## 📜 License

MIT. See [LICENSE](LICENSE.md).
