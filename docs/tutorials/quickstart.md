# Quickstart: Train Your First Operator

In this tutorial you will build an action operator, train it to guide a robot to a goal, and draw what it learned. Then you will put the same kind of operator inside a reinforcement learning agent. Everything runs on a laptop, and the operator you train first takes only a few seconds.

**What you need to know first.** In most of reinforcement learning, an action is a choice from a list or a few numbers. In GRL, an action is an **operator** $\hat{O}$, a function that takes a state $s$ and returns the next state $s' = \hat{O}(s)$. That one sentence is enough to follow along. For the idea with pictures, see the [home page](../index.md). For how it came about, see [Part 1](../action_operator/01-the-grl0-gap.md). If agents, policies and rewards are new to you, the [policy gradient series](../policy_gradient/01_PG.md) starts from the beginning.

```mermaid
flowchart LR
    A["<b>1. Build</b><br/>an operator that<br/>does nothing yet"] --> B["<b>2. Train</b><br/>it to move toward<br/>a goal"] --> C["<b>3. Apply</b><br/>it again and again"] --> D["<b>4. Draw</b><br/>what it learned"] --> E["<b>5. Hand it</b><br/>to an agent"]

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    style B fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style C fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style D fill:#ffcc80,stroke:#f57c00,stroke-width:2px,color:#000
    style E fill:#c8e6c9,stroke:#388e3c,stroke-width:2px,color:#000
```

## Install

```bash
git clone https://github.com/pleiadian53/GRL.git
cd GRL

mamba env create -f environment.yml
mamba activate grl
pip install -e .
```

The [installation guide](https://github.com/pleiadian53/GRL/blob/main/INSTALL.md) covers other ways to set up, GPUs, and what to do when something goes wrong.

The Python examples below build on one another, so run them in order in one session or notebook.

## 1. Build an operator

GRL comes with several families of operators. We will use a **field operator**, which gives every state its own small push:

$$
\hat{O}(s) = s + F(s)
$$

Here $F$ is a neural network that takes a state and returns the push. Our state is a position on a plane, so it has two numbers.

```python
import torch
from grl.operators import FieldOperator

torch.manual_seed(0)

operator = FieldOperator(state_dim=2, hidden_dims=[64, 64])

position = torch.tensor([[-4.0, 1.0]])
print("before:", position.tolist())
print("after: ", operator(position).tolist())
print("energy:", operator.energy().item())
```

```text
before: [[-4.0, 1.0]]
after:  [[-4.0, 1.0]]
energy: 0.0
```

Nothing moved, and that is on purpose. A new field operator starts with $F(s) = 0$, so it leaves every state where it is, and training teaches it what to do from there.

The last line prints the operator's **energy**, which measures how much it changed the state. It is the average of the squared entries of the push $F(s)$. Doing nothing costs nothing.

## 2. Train it

Let's give the robot a goal at the point $(3, 3)$ and ask two things of the operator:

1. **Get closer to the goal.** The distance that remains after the move should be small.
2. **Don't overdo it.** The energy should be small too. This is the **least-action principle** at work: of all the ways to make progress, prefer the gentle ones.

The two requests pull in opposite directions, and a number called `gentleness` says how much the second one counts.

```python
goal = torch.tensor([3.0, 3.0])


def train_operator(gentleness, steps=1000):
    torch.manual_seed(0)
    operator = FieldOperator(state_dim=2, hidden_dims=[64, 64])
    optimizer = torch.optim.Adam(operator.parameters(), lr=0.01)

    for step in range(steps):
        # 256 random places, with x and y between -10 and 10
        positions = torch.rand(256, 2) * 20 - 10
        next_positions = operator(positions)

        distance = (next_positions - goal).norm(dim=1).mean()
        loss = distance + gentleness * operator.energy()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return operator


operator = train_operator(gentleness=1.0)

with torch.no_grad():
    moved = operator(position)

print("after: ", [round(x, 2) for x in moved[0].tolist()])
print("length of the move:", round((moved - position).norm().item(), 2))
```

```text
after:  [-3.04, 1.26]
length of the move: 1.0
```

The robot now takes a step toward the goal, and the step is about one unit long. Nobody told the operator how far to go. The length came out of the balance between the two requests.

Change the balance and the length changes with it:

```python
for gentleness in [0.5, 1.0, 2.0]:
    trained = train_operator(gentleness)
    with torch.no_grad():
        length = (trained(position) - position).norm().item()
    print(f"gentleness {gentleness}: the move is {length:.2f} long")
```

```text
gentleness 0.5: the move is 1.98 long
gentleness 1.0: the move is 1.00 long
gentleness 2.0: the move is 0.50 long
```

Asking for twice the gentleness halves the step.

**Why exactly half?** Call the length of the push $r$ and the gentleness $\lambda$. With two coordinates, the energy is the average of two squares, which is $r^2 / 2$. A push of length $r$ straight toward the goal shortens the distance by $r$, so the part of the loss that depends on $r$ is $-r + \lambda r^2 / 2$. That is smallest when $r = 1/\lambda$, which gives 2, 1 and 0.5 for the three values above.

## 3. Apply it again and again

One application of the operator is one step. Since its output is a state, we can feed that state right back in:

```python
path = [position]
with torch.no_grad():
    for _ in range(12):
        path.append(operator(path[-1]))

for step in [0, 2, 4, 6, 8, 10, 12]:
    x, y = path[step][0].tolist()
    print(f"step {step:2d}: ({x:5.2f}, {y:5.2f})")
```

```text
step  0: (-4.00,  1.00)
step  2: (-2.08,  1.53)
step  4: (-0.16,  2.07)
step  6: ( 1.74,  2.61)
step  8: ( 3.00,  2.97)
step 10: ( 2.97,  2.96)
step 12: ( 2.97,  2.96)
```

The robot walks to the goal and stays there. We never wrote a special rule for stopping. Close to the goal there is little left to gain by moving, so the operator has learned to push less and less.

## 4. Draw what it learned

An operator is defined for every position, not only the ones on our path. That means it can be drawn as a field of arrows:

```python
import matplotlib.pyplot as plt
from grl.eval.visualization import plot_operator_field

fig, ax = plot_operator_field(operator, xlim=(-8, 8), ylim=(-8, 8))
fig.savefig("learned_operator.png")
```

Figure 1 shows two trained operators side by side, with a few walks drawn on top.

![Two panels of orange arrows that all point to a goal at (3, 3). On the left the arrows are long and the blue paths reach the goal in a few large steps. On the right the arrows are short and the paths take many small steps.](images/quickstart-learned-field.svg)

*Figure 1. The same training with two settings of gentleness. Arrows are drawn to scale, and each blue dot is one application of the operator. Both operators know the way. One takes it in big strides and the other in small steps.*

Because the operator covers the whole plane, a robot that starts somewhere new, or gets bumped off course, applies the same operator and carries on. And because the operator *is* the action, this picture shows the action itself: where it sends every position, and how strongly.

## 5. Hand it to an agent

In step 2 we could measure the distance to the goal and adjust the operator directly. A reinforcement learning agent doesn't have that luxury. It acts, sees a reward, and has to work out from experience what was worth doing.

GRL splits this job between two networks, an arrangement called **operator-actor-critic**. The **actor** is the policy, and it holds the operator. The **critic** learns to judge how promising a state is and how good a move was. The policy then changes its operator to please the critic, while keeping the energy low. [Actor-Critic and Components](../learning_with_action_operator/01-actor-critic-and-components.md) explains each piece with diagrams.

The library includes a small world to practice in. In `FieldNavigationEnv`, both the starting point and the goal change every episode, so the state has four numbers: the robot's position and the goal's position. The environment takes a velocity, which is how far the operator wants to move the robot.

```python
from grl.algorithms import OperatorActorCritic
from grl.envs import FieldNavigationEnv
from grl.policies import OperatorPolicy

torch.manual_seed(0)

env = FieldNavigationEnv(arena_size=10.0, max_steps=200)
policy = OperatorPolicy(state_dim=4, operator_class=FieldOperator)
agent = OperatorActorCritic(policy=policy, gamma=0.99, least_action_weight=0.01)

for episode in range(5):
    obs, _ = env.reset(seed=episode)
    state = torch.tensor(obs).unsqueeze(0)
    total_reward = 0.0

    while True:
        # The agent applies its operator to the state
        proposed = agent.select_action(state)

        # The move of the robot's position becomes a velocity for the environment
        velocity = (proposed - state)[0, :2].numpy()
        obs, reward, terminated, truncated, info = env.step(velocity)
        next_state = torch.tensor(obs).unsqueeze(0)

        # The agent learns from what happened
        metrics = agent.update(
            states=state,
            rewards=torch.tensor([reward]),
            next_states=next_state,
            dones=torch.tensor([terminated]),
        )

        state = next_state
        total_reward += reward
        if terminated or truncated:
            break

    print(f"episode {episode}: total reward {total_reward:6.2f}, "
          f"distance to goal at the end {info['distance']:.2f}")
```

```text
episode 0: total reward -36.66, distance to goal at the end 24.81
episode 1: total reward -12.95, distance to goal at the end 3.57
episode 2: total reward -16.18, distance to goal at the end 18.41
episode 3: total reward -28.86, distance to goal at the end 17.18
episode 4: total reward -35.88, distance to goal at the end 24.28
```

The reward is a small penalty for distance at every step and a bonus of 100 for reaching the goal. Five episodes are enough to see all the parts working together: the operator proposes a move, the world responds, and both networks update. They are not enough to learn the way, and at this stage the robot often ends up further from the goal than it began. Finding the way from rewards alone is a much harder problem than step 2, because the agent has to stumble on the goal before it can discover that reaching it is worth 100 points. Treat this loop as a starting point for your own experiments. You could try a smaller arena, a larger `goal_radius`, or more exploration noise, and watch how the last column changes.

## The same thing from the command line

Three commands wrap the training loop, an evaluation, and the drawing:

```bash
grl-train --episodes 20 --device cpu --save-dir checkpoints
grl-evaluate checkpoints/final_checkpoint.pt --episodes 10 --device cpu
grl-visualize --checkpoint checkpoints/final_checkpoint.pt
```

The first saves a checkpoint. The second loads it and reports the average return, how often the goal was reached, and how smooth the paths were. The third draws the agent's operator for a goal at the center of the arena and saves it as `results/visualizations/operator_field.png`. These networks are small, so the CPU is a good choice. Leave out `--device` and the commands will look for a GPU.

## Where to go next

- **Other kinds of operators.** [Part 2](../action_operator/02-action-operator-formalization.md) introduces the families, from simple shifts and rotations to fields and kernels, and shows how they combine.
- **How the agent learns.** [Learning with Action Operators](../learning_with_action_operator/00-overview.md) follows the gradient from the reward back to the operator's parameters.
- **Operators on real data.** [Part 4](../action_operator/04-the-minimum-viable-experiment.md) tells what happened when operators learned how living cells respond to a change in their genes.
- **Vector fields by hand.** The [field series notebooks](../notebooks/field_series/README.md) build up the pictures in this tutorial from scratch.
