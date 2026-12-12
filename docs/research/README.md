# Research: Where GRL Is Going

What is an action? In most of reinforcement learning it is a choice from a list, or a few numbers sent to a motor. GRL begins with a different answer: an action is a **transformation**, something that takes the whole state of the world and carries it to a new one. Much of the research in this repository comes from taking that answer seriously and seeing how far it goes.

![On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, where one action is applied, and next a person followed over time, where many actions arrive in order. Questions go from GRL to ssl-lab and answers come back.](./images/theory-and-practice.svg)

*Two projects, one idea. The theory grows here, and it learns from real data in ssl-lab.*

## Two directions

**Reinforcement fields** follow the question of how an agent remembers and judges. Experience is kept as particles in a space of states and actions, and together they form a field that shows where good actions lie. This direction reworks the original paper as a tutorial, with fuller explanations and modern tools. It starts at [Chapter 0: Overview](../GRL0/tutorials/00-overview.md).

**Actions as operators** follow the question of what an action is. The agent builds a transformation instead of choosing from a list, and transformations can be combined, compared and undone. This is where most of the new work is happening. It starts at [Part 1: The GRL0 Gap](../action_operator/01-the-grl0-gap.md), and readers who prefer to begin with real data can go straight to [Part 4: The Minimum Viable Experiment](../action_operator/04-the-minimum-viable-experiment.md).

## Read on

| Page | What it tells you |
|---|---|
| [How the Formalism Evolves](01-how-the-formalism-evolves.md) | The three versions of the idea so far, and what each one added |
| [Learning Through Special Cases](02-learning-through-special-cases.md) | How GRL and its sibling project [ssl-lab](https://github.com/pleiadian53/ssl-lab) work together, what the cell experiments found, and what comes next |
| [Research Roadmap](../ROADMAP.md) | What is written, what is planned, and the papers in preparation |

## The original paper

Po-Hsiang Chiu and Manfred Huber (2022). *Generalized Reinforcement Learning: Experience Particles, Action Operator, Reinforcement Field, Memory Association, and Decision Concepts.* [arXiv:2208.04822](https://arxiv.org/abs/2208.04822). 37 pages, 15 figures.
