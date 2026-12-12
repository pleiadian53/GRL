# How the Formalism Evolves

GRL's theory is alive. It has gone through two versions and is now in its third, and each one kept what worked in the last and added what was missing.

![Version 1, the 2022 paper: an action has parameters. Version 2, Parts 1 to 3: an action is built. Version 3, Part 4 onward: experiments shape the theory.](./images/three-versions.svg)

*Three versions of one idea.*

## Version 1: an action has parameters

The original paper, published in 2022, introduced the **action operator**. Its running example is an agent that moves around a plane. Instead of picking "north" or "east" from a list, the agent sets a distance and an angle, and the action is the move that those two numbers describe.

The same paper brought in **experience particles**, which are remembered experiences that influence the choices near them, and the **reinforcement field** they form together. What it left for later was a general recipe. Each problem came with its own rule for turning numbers into a move, and learning took place over a fixed set of parameter values.

Read more: [The Action Operator in GRL0](../action_operator/01a-what-grl0-already-had.md), and the [Reinforcement Fields tutorial](../GRL0/tutorials/00-overview.md).

## Version 2: an action is built

Parts 1 to 3 of the action-operator series supply the recipe. A **generator** turns parameters into a transformation, so the agent can build the action it needs. Transformations come with an **algebra**: two of them can be combined into a third, some can be undone, and a quantity called the bracket says how much the order of two actions matters. The kernels, which decide which states count as similar, can be **learned** from data.

Read more: [The GRL0 Gap](../action_operator/01-the-grl0-gap.md), [Action Operator Formalization](../action_operator/02-action-operator-formalization.md) and [From Fixed to Learned Kernels](../action_operator/03-from-fixed-to-learned-kernels.md).

## Version 3: experiments shape it

A theory of actions should be able to learn from real ones. The third version began when the first operators were trained on measurements of living cells. They learned to predict combinations they had never seen, and they showed which parts of the theory need more than a single action to prove their worth.

This version is still being written. Its next chapter is about actions that follow one another, where their order begins to matter.

Read more: [The Minimum Viable Experiment](../action_operator/04-the-minimum-viable-experiment.md), whose [last section](../action_operator/04-the-minimum-viable-experiment.md#7-how-to-read-parts-1-3-now) goes through the earlier parts in the light of the experiments.

---

**Back to:** [Research](README.md) · **Next:** [Learning Through Special Cases](02-learning-through-special-cases.md)
