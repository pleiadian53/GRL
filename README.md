# GRL: Generalized Reinforcement Learning

**Actions as Operators on State Space**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**📚 [Read the documentation →](https://pleiadian53.github.io/GRL/)**

---

## What is GRL?

In most of reinforcement learning, an action is a choice from a list or a few numbers sent to a motor. **Generalized Reinforcement Learning (GRL)** starts from a different idea: an action is an **operator**, a transformation that the agent builds and that carries the whole state to a new one.

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](docs/action_operator/images/action-operator-concept.svg)

Seen this way, actions can be combined, compared and sometimes undone, and a good action is one that gets the job done without more change than it needs. That last idea comes from the **least-action principle** in physics.

Classical methods appear as special cases. Make the operators discrete and GRL recovers Q-learning; add neural networks and it recovers DQN; use Boltzmann policies and it recovers REINFORCE and Actor-Critic. See [Recovering Classical RL](https://pleiadian53.github.io/GRL/GRL0/recovering_classical_rl/).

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

Then start with [Chapter 0: Overview](https://pleiadian53.github.io/GRL/GRL0/tutorials/00-overview/).

---

## Research

The theory of action operators is written here. Learning to use them happens in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**, on one real problem at a time.

![On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, where one action is applied, and next a person followed over time, where many actions arrive in order. Questions go from GRL to ssl-lab and answers come back.](docs/research/images/theory-and-practice.svg)

- **Now: one action on a cell.** Operators learned to predict how cells respond when two genes are activated together, for pairs they had never seen. They match a transport flow, and a simple sum of the two single-gene effects is still the one to beat. [Read the story →](https://pleiadian53.github.io/GRL/action_operator/04-the-minimum-viable-experiment/)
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
