# Learning Through Special Cases

A general theory is hard to test all at once. It is easier to find a real problem that needs only part of it, work that part out properly, and bring the lessons home. This is how the action operator is being developed. The theory is written in this repository, and the practical work takes place in the sibling project **[ssl-lab](https://github.com/pleiadian53/ssl-lab)**, which studies how models learn useful representations from data without labels.

![On the left GRL holds the idea and the theory. On the right ssl-lab learns to use it on real problems: cells, where one action is applied, and next a person followed over time, where many actions arrive in order. Questions go from GRL to ssl-lab and answers come back.](./images/theory-and-practice.svg)

## First case: one action on a cell

Turn up one gene in a living cell and many others respond. The action transforms the cell's whole state, which is just what an action operator is meant to describe.

![Top: a control cell passes through an action operator labelled "activate gene G" and becomes a perturbed cell. Bottom: a person moves through four states as a meal, a medication and a walk act one after another.](../action_operator/images/cell-perturbation-operator.svg)

The test is to predict what happens when two genes are turned up together, for pairs the model has never seen. After sixteen rounds of experiments, this is what we know:

- **An operator can learn this.** The match between its predictions and the real changes, where 1 is perfect, rose from $0.645$ to $0.917$. It performs as well as a transport flow, a model that learns to carry cells from one state to the other.
- **What surrounds the operator matters most.** The rise came from better ways of turning a cell into numbers and back again.
- **A simple sum is hard to beat.** Adding up what each gene does alone, with no training, scores $0.961$, which is better than any trained model so far.
- **One action is too few to show the algebra at work.** The exponential map predicts as well as a plain affine map and no better, and the bracket did not follow the gene interactions measured in the laboratory.

The whole story is in [Part 4](../action_operator/04-the-minimum-viable-experiment.md). Two companions go deeper: [Part 4a](../action_operator/04a-does-the-bracket-predict-interaction.md) on the bracket, and [Part 4b](../action_operator/04b-where-the-score-comes-from.md) on where the score comes from. To see the code and every number, visit the [perturbation study](https://github.com/pleiadian53/ssl-lab/tree/main/examples/perturbation_response) and its [results ledger](https://github.com/pleiadian53/ssl-lab/blob/main/examples/perturbation_response/docs/results/index.md).

## Next case: many actions on a person

A cell is measured once. A person can be followed for months, through a watch, a phone or a glucose sensor, while meals, medication and exercise arrive one after another. This is called **digital phenotyping**, and it offers what the cells could not: time, the same person before and after each action, and actions in a definite order.

Does a walk before a meal do the same as a walk after it? If the order matters, the bracket should be able to say by how much. This is GRL's own claim about actions, and digital phenotyping is where it can first be tested. ssl-lab's [worked diabetes example](https://github.com/pleiadian53/ssl-lab/blob/main/docs/operator_world_models/05-worked-example-diabetes.md) sketches what such a model could look like.

## What comes back

As each case matures, what holds up returns to GRL: ways to build and train an operator, and checks that tell you when to trust one. [Part 4 §6](../action_operator/04-the-minimum-viable-experiment.md#6-what-comes-back-to-grl) lists what is ready now. The aim is a more complete treatment of learning with action operators, built here and tested on problems that people care about.

---

**Back to:** [Research](README.md) · **Previous:** [How the Formalism Evolves](01-how-the-formalism-evolves.md) · **Status and plans:** [Research Roadmap](../ROADMAP.md)
