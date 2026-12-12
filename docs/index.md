# GRL: Generalized Reinforcement Learning

**Actions as Operators on State Space**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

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

## 🎯 What is GRL?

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

In the second row, the policy chooses a few parameters, written θ, and they define the operator Ô. The environment still has its say: it gives the reward, and it adds whatever the agent cannot control. Here is what that looks like for a robot on a plane:

![Three panels. Standard RL picks one arrow from four and moves one state. GRL0 sets a distance and an angle and moves one state by them. An action operator turns, stretches and shifts a whole grid, so every state moves at once.](action_operator/images/action-operator-concept.svg)

On the left, the robot picks one of four directions. In the middle, it sets a distance and an angle, which is how the [original GRL paper](https://arxiv.org/abs/2208.04822) described an action. On the right, it builds a transformation that says where *every* position would go, its own included.

**What do we gain?**

- **Actions can be combined.** Two transformations, one after the other, make a third, so larger moves can be built from smaller ones.
- **Actions can be compared.** Some change the state a little and some a lot. GRL prefers the ones that get the job done without more change than needed, an idea borrowed from the **least-action principle** in physics.
- **Familiar methods are still there.** Q-learning, DQN, REINFORCE and Actor-Critic all appear as special cases. See [Recovering Classical RL](GRL0/recovering_classical_rl.md).

---

## 📖 Tutorial Papers

### Part I: Reinforcement Fields — Particle-Based Learning

**Status:** 🔄 In progress (see the [Research Roadmap](ROADMAP.md) for current chapter status)

Particle-based belief representation, energy landscapes, and functional learning over augmented state-action space.

**[Start Learning →](GRL0/tutorials/00-overview.md)** | **[Research Roadmap →](ROADMAP.md)**

| Section | Chapters | Topics |
|---------|----------|--------|
| **Foundations** | [0](GRL0/tutorials/00-overview.md), [1](GRL0/tutorials/01-core-concepts.md), [2](GRL0/tutorials/02-rkhs-foundations.md), [3](GRL0/tutorials/03-energy-and-fitness.md) | Augmented space, particles, RKHS, energy |
| **Field & Memory** | [4](GRL0/tutorials/04-reinforcement-field.md), [4a](GRL0/tutorials/04a-riesz-representer.md), [5](GRL0/tutorials/05-particle-memory.md), [6](GRL0/tutorials/06-memory-update.md), [6a](GRL0/tutorials/06a-advanced-memory-dynamics.md) | Functional fields, Riesz theorem, belief states, MemoryUpdate, advanced memory |
| **Algorithms** | [7](GRL0/tutorials/07-rf-sarsa.md), [7a](GRL0/tutorials/07a-continuous-policy-inference.md), [7b](GRL0/tutorials/07b-rf-q-learning-and-convergence.md), [7c](GRL0/tutorials/07c-experience-replay-and-particle-memory.md) | RF-SARSA, continuous policy inference, RF-Q-learning, experience replay |
| **Interpretation** | 8-10 | Soft transitions, POMDP, synthesis (planned) |

---

### Part II: Reinforcement Fields — Emergent Structure & Spectral Abstraction

**Status:** 📋 Planned (after Part I)

Spectral discovery of hierarchical concepts through functional clustering in RKHS.

| Section | Chapters | Topics |
|---------|----------|--------|
| **Functional Clustering** | 11 | Clustering in function space |
| **Spectral Concepts** | 12 | Concepts as eigenmodes |
| **Hierarchical Control** | 13 | Multi-level abstraction |

**Based on:** Section V of the [original paper](https://arxiv.org/abs/2208.04822)

**Reading time:** ~10 hours total (both parts)

---

### Quantum-Inspired Extensions

**Status:** 🔬 Advanced topics (see the [Research Roadmap](ROADMAP.md))

Mathematical connections to quantum mechanics and novel probability formulations for ML.

**[Explore Advanced Topics →](GRL0/quantum_inspired/README.md)**

| Theme | Chapters | Topics |
|-------|----------|--------|
| **Foundations** | [01](GRL0/quantum_inspired/01-rkhs-quantum-parallel.md), [01a](GRL0/quantum_inspired/01a-wavefunction-interpretation.md), [02](GRL0/quantum_inspired/02-rkhs-basis-and-amplitudes.md) | RKHS-QM parallel, state vs. wavefunction, amplitude interpretation |
| **Complex RKHS** | [03](GRL0/quantum_inspired/03-complex-rkhs.md) | Complex-valued kernels, interference, phase semantics |
| **Projections** | [04](GRL0/quantum_inspired/04-action-and-state-fields.md), [05](GRL0/quantum_inspired/05-concept-projections-and-measurements.md), [06](GRL0/quantum_inspired/06-agent-state-and-belief-evolution.md) | Action/state fields, concept subspaces, belief dynamics |
| **Learning & Memory** | [07](GRL0/quantum_inspired/07-learning-the-field-beyond-gp.md), [08](GRL0/quantum_inspired/08-memory-dynamics-formation-consolidation-retrieval.md) | Beyond GP, memory dynamics, principled consolidation |
| **Paths & Kernels** | [09](GRL0/quantum_inspired/09-path-integrals-and-action-principles.md), [10](GRL0/quantum_inspired/10-complex-kernels-tutorial.md) | Path integrals and action principles, complex-kernel patterns |

**Novel Contributions:**

- **Amplitude-based RL:** Complex-valued value functions with phase semantics
- **MDL consolidation:** Information-theoretic memory management
- **Concept-based MoE:** Hierarchical RL via subspace projections

---

## 🔑 Key Innovations

| Aspect | Classical RL | GRL |
|--------|--------------|-----|
| **Action** | Discrete index or vector | Parametric operator $\hat{O}(\theta)$ |
| **Action Space** | Finite or bounded | Continuous manifold |
| **Value Function** | $Q(s, a)$ | Reinforcement field $Q^+(s, \theta)$ over augmented space |
| **Experience** | Replay buffer | Particle memory in RKHS |
| **Policy** | Learned function | Inferred from energy landscape |
| **Uncertainty** | External (dropout, ensembles) | Emergent from particle sparsity |

### GRL as a Unifying Framework

**Key Insight**: Traditional RL algorithms (Q-learning, DQN, PPO, SAC, **RLHF for LLMs**) are **special cases** of GRL!

When you:

- **Discretize actions** → GRL recovers Q-learning
- **Use neural networks** → GRL recovers DQN
- **Apply Boltzmann policies** → GRL recovers REINFORCE/Actor-Critic
- **Fine-tune LLMs** → GRL generalizes RLHF

**[See: Recovering Classical RL from GRL →](GRL0/recovering_classical_rl.md)**

### Why GRL?

- **Generalization**: Subsumes existing methods as special cases
- **Continuous actions**: No discretization, full precision
- **Smooth interpolation**: Nearby parameters → similar behavior  
- **Compositional**: Operators can be composed (operator algebra)
- **Uncertainty**: Sparse particles = high uncertainty (no ensembles needed)
- **Interpretability**: Energy landscapes, particle inspection
- **Modern applications**: Applies to RLHF, prompt optimization, neural architecture search

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/pleiadian53/GRL.git
cd GRL

# Create environment with mamba/conda
mamba env create -f environment.yml
mamba activate grl

# Install in development mode
pip install -e .

# Verify installation (auto-detects CPU/GPU/MPS)
python scripts/verify_installation.py
```

See **[INSTALL.md](https://github.com/pleiadian53/GRL/blob/main/INSTALL.md)** for detailed setup, troubleshooting, and GPU notes.

### First Steps

1. **Read the tutorial**: Start with [Chapter 0: Overview](GRL0/tutorials/00-overview.md)
2. **Explore concepts**: Work through [Chapter 1: Core Concepts](GRL0/tutorials/01-core-concepts.md)
3. **Understand algorithms**: Work through [Chapter 7: RF-SARSA](GRL0/tutorials/07-rf-sarsa.md) and its supplements on [continuous policy inference](GRL0/tutorials/07a-continuous-policy-inference.md) and [RF-Q-learning](GRL0/tutorials/07b-rf-q-learning-and-convergence.md)
4. **Implement**: Follow the [implementation guide](GRL0/implementation/README.md)

---

## 📁 Project Structure

```
GRL/
├── src/grl/                    # Core library
│   ├── core/                   # Particle memory, kernels
│   ├── algorithms/             # MemoryUpdate, RF-SARSA
│   ├── envs/                   # Environments
│   └── visualization/          # Plotting tools
├── docs/                       # 📚 Public documentation
│   └── GRL0/                   # Tutorial paper (Reinforcement Fields)
│       ├── tutorials/          # Tutorial chapters
│       ├── paper/              # Paper-ready sections
│       └── implementation/     # Implementation specs
├── notebooks/                  # Jupyter notebooks
│   └── vector_field.ipynb     # Vector field demonstrations
├── examples/                   # Runnable examples
├── scripts/                    # Utility scripts
├── tests/                      # Unit tests
└── configs/                    # Configuration files
```

---

## 📄 Documentation

### Tutorial Papers: Reinforcement Fields (Two Parts)

**Part I: Particle-Based Learning**

- **[Start Here](GRL0/tutorials/00-overview.md)**: Overview
- **[Tutorials](GRL0/tutorials/README.md)**: Chapter-by-chapter learning
- **[Implementation](GRL0/implementation/README.md)**: Technical specifications

**Part II: Emergent Structure & Spectral Abstraction** (Planned)

### Additional Resources

- **[Installation Guide](https://github.com/pleiadian53/GRL/blob/main/INSTALL.md)**: Detailed setup instructions
- **[Implementation Guide](GRL0/implementation/README.md)**: Technical specifications
- **[Research Roadmap](ROADMAP.md)**: Future directions. **The single source of truth for status**
- **[Interactive Notebooks](notebooks/README.md)**: Jupyter demos with visualizations

---

## 🔬 Research Papers

### Original Paper (arXiv 2022)

**[Generalized Reinforcement Learning: Experience Particles, Action Operator, Reinforcement Field, Memory Association, and Decision Concepts](https://arxiv.org/abs/2208.04822)**

*Po-Hsiang Chiu, Manfred Huber*  
arXiv:2208.04822 (2022), 37 pages, 15 figures

The foundational work introducing particle-based belief states, reinforcement fields, and concept-driven learning.

---

### Tutorial Papers (This Repository)

**Reinforcement Fields Framework**: Enhanced exposition with modern formalization

**Part I: Particle-Based Learning**

- Functional fields over augmented state-action space
- Particle memory as belief state in RKHS
- MemoryUpdate and RF-SARSA algorithms
- Emergent soft state transitions, POMDP interpretation

**Status:** 🔄 Tutorial in progress (see the [Research Roadmap](ROADMAP.md))

**Part II: Emergent Structure & Spectral Abstraction**

- Functional clustering (clustering functions, not points)
- Spectral methods on kernel matrices
- Concepts as coherent subspaces of the reinforcement field
- Hierarchical policy organization

**Status:** 📋 Planned (after Part I)

---

### Planned Extensions

| Paper | Title | Status | Progress |
|-------|-------|--------|----------|
| **Paper A** | **Generalized Reinforcement Learning — Actions as Operators** | 🟢 Draft Complete | **~70%** |
| | *Operator algebra, generalized Bellman equation, energy regularization* | | Complete draft, 3/7 figures, proofs outlined |
| **Paper B** | **Operator Policies — Learning State-Space Operators with Neural Operator Networks** *(tentative)* | ⏳ Planned | **~0%** |
| | *Neural operators, scalable training, operator-actor-critic* | | After Paper A |
| **Paper C** | **Applications of GRL to Physics, Robotics, and Differentiable Control** *(tentative)* | ⏳ Planned | **~0%** |
| | *Physics-based control, compositional behaviors, transfer learning* | | After Paper B |

**Timeline:**

- **Paper A:** Target submission April 2026 (NeurIPS/ICML)
- **Paper B:** Target submission June 2026 (ICML/NeurIPS)
- **Paper C:** Target submission July 2026 (CoRL)

**See:** [Research Roadmap](ROADMAP.md) for detailed timeline and additional research directions.

---

## 📊 How GRL Works: Particle-Based Learning

```mermaid
flowchart LR
    A["🌍 <b>State</b><br/>s"] --> B["💾 <b>Query</b><br/>Memory Ω"]
    B --> C["📊 <b>Compute</b><br/>Field Q⁺"]
    C --> D["🎯 <b>Infer</b><br/>Action θ"]
    D --> E["⚡ <b>Execute</b><br/>Operator"]
    E --> F["👁️ <b>Observe</b><br/>s', r"]
    F --> G["✨ <b>Create</b><br/>Particle"]
    G --> H["🔄 <b>Update</b><br/>Memory"]
    H -->|Loop| B
    
    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:3px,color:#000
    style B fill:#fff9c4,stroke:#f57c00,stroke-width:3px,color:#000
    style C fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px,color:#000
    style D fill:#fff59d,stroke:#fbc02d,stroke-width:3px,color:#000
    style E fill:#ffcc80,stroke:#f57c00,stroke-width:3px,color:#000
    style F fill:#c8e6c9,stroke:#388e3c,stroke-width:3px,color:#000
    style G fill:#f8bbd0,stroke:#c2185b,stroke-width:3px,color:#000
    style H fill:#b2dfdb,stroke:#00796b,stroke-width:3px,color:#000
```

### Code Example

```python
from grl.core import ParticleMemory
from grl.core import RBFKernel
from grl.algorithms import MemoryUpdate, RFSarsa

# Create particle memory (the agent's belief state)
memory = ParticleMemory()

# Define similarity kernel
kernel = RBFKernel(lengthscale=1.0)

# Learning loop
for episode in range(num_episodes):
    state = env.reset()
    
    for step in range(max_steps):
        # Infer action from particle memory
        action = infer_action(memory, state, kernel)
        
        # Execute and observe
        next_state, reward, done = env.step(action)
        
        # Update particle memory (belief transition)
        memory = memory_update(memory, state, action, reward, kernel)
        
        state = next_state
```

---

## 📝 Citation

### Original arXiv Paper

The foundational work is available on arXiv:

**Chiu, P.-H., & Huber, M. (2022).** *Generalized Reinforcement Learning: Experience Particles, Action Operator, Reinforcement Field, Memory Association, and Decision Concepts.* arXiv:2208.04822.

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

**[Read on arXiv →](https://arxiv.org/abs/2208.04822)**

---

### Tutorial Papers (This Repository)

The tutorial series provides enhanced exposition and modern formalization:

**Part I: Particle-Based Learning** (In progress)
```bibtex
@article{chiu2026part1,
  title={Reinforcement Fields: Particle-Based Learning},
  author={Chiu, Po-Hsiang and Huber, Manfred},
  journal={In preparation},
  year={2026}
}
```

**Part II: Emergent Structure & Spectral Abstraction** (Planned)
```bibtex
@article{chiu2026part2,
  title={Reinforcement Fields: Emergent Structure and Spectral Abstraction},
  author={Chiu, Po-Hsiang and Huber, Manfred},
  journal={In preparation},
  year={2026}
}
```

---

### Operator Extensions (Future Work)

```bibtex
@article{chiu2026operators,
  title={Generalized Reinforcement Learning — Actions as Operators},
  author={Chiu, Po-Hsiang},
  journal={In preparation},
  year={2026+}
}
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🌟 The GRL Framework

**GRL** (Generalized Reinforcement Learning) is a family of methods that rethink how actions are represented and learned.

**Original paper:** [arXiv:2208.04822](https://arxiv.org/abs/2208.04822) (Chiu & Huber, 2022)

### Reinforcement Fields (This Repository)

**Two-Part Tutorial Series:**

**Part I: Particle-Based Learning**

- Actions as continuous parameters in augmented state-action space
- Particle memory as belief state, kernel-induced value functions
- Learning through energy landscape navigation

**Part II: Emergent Structure & Spectral Abstraction**

- Concepts emerge from functional clustering in RKHS
- Spectral methods discover hierarchical structure
- Multi-level policy organization

**Key Innovation**: Learning emerges from particle dynamics in function space, not explicit policy optimization.

---

### Actions as Operators (Paper A — In Development)

**Core Idea**: Actions as parametric operators that transform state space, with operator algebra providing compositional structure.

**Key Innovation**: Operator manifolds replace fixed action spaces, enabling compositional behaviors and physical interpretability.

**The series:** [Part 1](action_operator/01-the-grl0-gap.md) (the GRL0 gap) · [Part 2](action_operator/02-action-operator-formalization.md) (the formalism) · [Part 3](action_operator/03-from-fixed-to-learned-kernels.md) (learned kernels) · [Part 4](action_operator/04-the-minimum-viable-experiment.md) (the first experiment), with companion notes [4a](action_operator/04a-does-the-bracket-predict-interaction.md) and [4b](action_operator/04b-where-the-score-comes-from.md)

The theory is written here, and it learns from real data in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**. Operators have been trained to predict how cells respond when genes are activated, and the next step is to follow a person through time, where actions arrive one after another. The **[Research](research/README.md)** pages tell [how the formalism evolves](research/01-how-the-formalism-evolves.md) and [what the experiments have taught us](research/02-learning-through-special-cases.md).

---

## 🙏 Acknowledgments

### Mathematical Foundations

**Core Framework:**

- Formulated in **Reproducing Kernel Hilbert Spaces (RKHS)**, the functional framework for particle-based belief states
- **Kernel methods** define the geometry and similarity structure of augmented state-action space
- Inspired by the **least-action principle** in classical mechanics

**Quantum-Inspired Probability:**

- **Probability amplitudes** instead of direct probabilities, with RKHS inner products as amplitude overlaps
- **Complex-valued RKHS** enabling interference effects and phase semantics for temporal/contextual dynamics
- **Wave function analogy**: the reinforcement field as a superposition of particle basis states
- This formulation is **novel to mainstream ML** and opens new directions for probabilistic reasoning

See: [Quantum-Inspired Extensions](GRL0/quantum_inspired/README.md) for technical details.

### Conceptual Connections
- **Energy-based models** (EBMs): control as energy landscape navigation
- **POMDPs** and **belief-based control**: particle ensembles as implicit belief states
- **Score-based methods**: energy gradients guide policy inference

### Implementation Tools
- **Gaussian process regression** can model scalar energy fields (but is not essential to the framework)
- **Neural operators** for learning parametric action transformations
- **Diffusion models** share the gradient-field perspective

---

**[📚 Start the Tutorial →](GRL0/tutorials/00-overview.md)**
