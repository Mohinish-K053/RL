# Reinforcement Learning Practical Examination — README

Complete exam-ready notes and independent Python programs for all 14 practical questions in **Reinforcement Learning Practical Question Slips.pdf** (Labs 1–14, in original order). The environments and parameters are chosen for simplicity because the question slips specify algorithms, not a particular environment or hyperparameters.

## How to run in Google Colab or Jupyter Notebook

Copy the entire **Python code** block for your assigned lab into one notebook cell and run it. Each lab is standalone: you do not need to run earlier labs. Labs 1–2 use standard Python, Labs 3–10 use NumPy, and Labs 11–14 use PyTorch. If an import is missing, run this installation cell once (not part of the exam program):

```python
%pip install numpy torch
```

Both Colab and Jupyter support `%pip`. CPU is sufficient; no GPU, Gym, external dataset, or local files are needed. The exact programs below were executed independently in Python with NumPy and PyTorch in a local CPU runtime; the actual Colab and Jupyter interfaces were not separately tested. Seeded results may vary across versions.

## Contents

- [Lab 1 — Implementation of a Simple Markov Decision Process (MDP) using Python](#lab-1)

- [Lab 2 — Implementation of Grid World Environment using MDP Concepts](#lab-2)

- [Lab 3 — Implementation of Dynamic Programming – Policy Evaluation Algorithm](#lab-3)

- [Lab 4 — Implementation of Dynamic Programming – Policy Iteration and Value Iteration Algorithms](#lab-4)

- [Lab 5 — Implementation of Monte Carlo Prediction for State-Value Estimation](#lab-5)

- [Lab 6 — Implementation of Monte Carlo Control using Epsilon-Greedy Policy](#lab-6)

- [Lab 7 — Implementation of Temporal Difference (TD) Learning – TD(0) Prediction Algorithm](#lab-7)

- [Lab 8 — Implementation and Comparison of TD(0), TD(λ), and Monte Carlo Learning](#lab-8)

- [Lab 9 — Implementation of SARSA Algorithm for Reinforcement Learning](#lab-9)

- [Lab 10 — Implementation of Q-Learning Algorithm and Comparison with SARSA](#lab-10)

- [Lab 11 — Implementation of Deep Q-Network (DQN) using a Neural Network](#lab-11)

- [Lab 12 — Implementation of Experience Replay and Target Network in DQN](#lab-12)

- [Lab 13 — Implementation of Policy Gradient using the REINFORCE Algorithm](#lab-13)

- [Lab 14 — Implementation of REINFORCE with Baseline for Variance Reduction](#lab-14)

---

<a id="lab-1"></a>
## Lab 1 — Implementation of a Simple Markov Decision Process (MDP) using Python

### Aim
To implement an MDP and calculate expected action values and the best action.

### Theory
An MDP consists of states S, actions A, transition probabilities P, rewards R and discount factor γ. The next state depends only on the current state and action (Markov property). Q(s,a) = Σ P(s'|s,a)[R + γV(s')]. A terminal state has value zero. Here state 0 is the start, state 1 is an intermediate state and state 2 is terminal.

### Algorithm
1. Define states, actions, probabilities and rewards.
2. Set values of terminal and intermediate states.
3. Calculate expected return of each action using probabilities.
4. Select the action with maximum expected return and sample one episode.

### Pseudocode
```text
Initialize P, R and γ
V[terminal] = 0
FOR states in reverse order:
    FOR each action:
        Q = sum of probability × (reward + γ × next value)
    V[state] = maximum Q
    policy[state] = best action
Simulate using policy and P
```

### Python code
```python
import random
random.seed(1)
gamma = 0.9
# Each outcome is (probability, next_state, reward)
P = {0: {'safe': [(1.0, 1, 2)],
         'risky': [(0.5, 2, 10), (0.5, 2, -2)]},
     1: {'finish': [(1.0, 2, 5)]}}
V = {2: 0}
policy = {}
for s in [1, 0]:
    Q = {a: sum(p * (r + gamma * V[n])
                for p, n, r in outcomes)
         for a, outcomes in P[s].items()}
    policy[s] = max(Q, key=Q.get)
    V[s] = Q[policy[s]]
    print('State:', s, 'Q:', Q, 'Best:', policy[s])

s, total, discount = 0, 0, 1
while s != 2:
    outcomes = P[s][policy[s]]
    p, n, r = random.choices(outcomes,
                             weights=[x[0] for x in outcomes])[0]
    print(s, '->', n, 'Reward:', r)
    total += discount * r
    discount *= gamma
    s = n
print('Discounted return:', total)
```

### Sample output (actual test run)
```text
State: 1 Q: {'finish': 5.0} Best: finish
State: 0 Q: {'safe': 6.5, 'risky': 4.0} Best: safe
0 -> 1 Reward: 2
1 -> 2 Reward: 5
Discounted return: 6.5
```

### Result / Conclusion
The best action at state 0 is safe, with expected return 6.5; at state 1 the value is 5.

---

<a id="lab-2"></a>
## Lab 2 — Implementation of Grid World Environment using MDP Concepts

### Aim
To create a grid world with states, actions, transitions, rewards and a goal state.

### Theory
Grid world is an MDP where each cell is a state and actions move the agent up, down, left or right. A move outside the grid leaves the agent in the same cell. Each move has reward −1 except reaching the goal, which gives +10. The goal is terminal. Transitions here are deterministic.

### Algorithm
1. Create a 3 × 3 grid and set start and goal.
2. Define four actions and boundary rules.
3. Return next state, reward and terminal status for an action.
4. Run a sample sequence of actions and display the grid.

### Pseudocode
```text
Create grid, start and goal
FUNCTION step(state, action):
    Calculate new position
    IF outside grid: keep old position
    IF goal: return new state, 10, True
    RETURN new state, -1, False
Execute actions until goal and print rewards
```

### Python code
```python
rows = cols = 3
start, goal = (0, 0), (2, 2)
actions = {'up': (-1, 0), 'down': (1, 0),
           'left': (0, -1), 'right': (0, 1)}

def step(s, a):
    if s == goal:
        return s, 0, True
    dr, dc = actions[a]
    r, c = s[0] + dr, s[1] + dc
    if not (0 <= r < rows and 0 <= c < cols):
        r, c = s
    n = (r, c)
    return n, 10 if n == goal else -1, n == goal

def show(s):
    for r in range(rows):
        print(' '.join('A' if (r, c) == s else
                       'G' if (r, c) == goal else '.'
                       for c in range(cols)))

s, total = start, 0
show(s)
for a in ['up', 'right', 'right', 'down', 'down']:
    s, reward, done = step(s, a)
    total += reward
    print(a, s, 'Reward:', reward)
    show(s)
    if done:
        break
print('Total reward:', total)
```

### Sample output (actual test run)
```text
A . .
. . .
. . G
up (0, 0) Reward: -1
A . .
. . .
. . G
right (0, 1) Reward: -1
. A .
. . .
. . G
right (0, 2) Reward: -1
. . A
. . .
. . G
down (1, 2) Reward: -1
. . .
. . A
. . G
down (2, 2) Reward: 10
. . .
. . .
. . A
Total reward: 6
```

### Result / Conclusion
The agent reaches (2, 2); total reward is 6, including one invalid move.

---

<a id="lab-3"></a>
## Lab 3 — Implementation of Dynamic Programming – Policy Evaluation Algorithm

### Aim
To estimate the value of each state under a fixed policy using dynamic programming.

### Theory
Policy evaluation calculates Vπ(s), the expected discounted return when following policy π. The Bellman expectation equation is Vπ(s) = Σa π(a|s) Σs' P(s'|s,a)[R + γVπ(s')]. Here all four actions have probability 0.25; the transition model is known. Repeat until the maximum value change is below a threshold.

### Algorithm
1. Initialize all state values to zero.
2. Choose a fixed uniform random policy.
3. Calculate the average of the four action returns for every nonterminal state.
4. Repeat until values converge; display the value grid.

### Pseudocode
```text
V = zeros
REPEAT:
    old = copy of V
    FOR each nonterminal state:
        V[s] = average of (reward + γ × old[next_state])
    delta = maximum absolute change
UNTIL delta < threshold
Display V
```

### Python code
```python
import numpy as np
S, A, goal, gamma = 9, 4, 8, 0.9
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def step(s, a):
    if s == goal:
        return s, 0
    r, c = divmod(s, 3)
    dr, dc = moves[a]
    r, c = r + dr, c + dc
    n = r * 3 + c if 0 <= r < 3 and 0 <= c < 3 else s
    return n, 10 if n == goal else -1

def q(s, a, V):
    n, r = step(s, a)
    return r + gamma * V[n]

V = np.zeros(S)
iterations = 0
while True:
    old = V.copy()
    for s in range(S - 1):
        V[s] = np.mean([q(s, a, old) for a in range(A)])
    iterations += 1
    if np.max(np.abs(V - old)) < 1e-6:
        break
print('Iterations:', iterations)
print('Value function:\n', V.reshape(3, 3).round(3))
```

### Sample output (actual test run)
```text
Iterations: 90
Value function:
 [[-5.922 -5.016 -3.767]
 [-5.016 -3.144  0.251]
 [-3.767  0.251  0.   ]]
```

### Result / Conclusion
The value grid converges; the terminal value remains zero and states near the goal have higher values.

---

<a id="lab-4"></a>
## Lab 4 — Implementation of Dynamic Programming – Policy Iteration and Value Iteration Algorithms

### Aim
To find an optimal policy and value function using both policy iteration and value iteration.

### Theory
Policy iteration alternates policy evaluation (V(s) = R + γV(s') for the current action) and policy improvement (π(s) = argmaxₐ Q(s,a)) until the policy is stable. Value iteration directly applies the Bellman optimality equation V(s) = maxₐ [R + γV(s')] repeatedly, then extracts the greedy policy. Both use the known MDP model.

### Algorithm
1. Initialize a policy and state values.
2. Evaluate the current policy until convergence.
3. Improve each action greedily; repeat until policy is stable.
4. Separately initialize values and apply maximum Bellman updates until convergence.
5. Extract the greedy policy and compare results.

### Pseudocode
```text
POLICY ITERATION:
    Initialize V and policy
    REPEAT evaluate policy until convergence
           improve policy with argmax Q
    UNTIL policy is unchanged
VALUE ITERATION:
    Initialize V = 0
    REPEAT V[s] = max Q(s,a) for each state
    UNTIL values converge
    Extract policy using argmax Q
Compare both value functions
```

### Python code
```python
import numpy as np
S, A, goal, gamma = 9, 4, 8, 0.9
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def step(s, a):
    if s == goal:
        return s, 0
    r, c = divmod(s, 3)
    dr, dc = moves[a]
    r, c = r + dr, c + dc
    n = r * 3 + c if 0 <= r < 3 and 0 <= c < 3 else s
    return n, 10 if n == goal else -1

def q(s, a, V):
    n, r = step(s, a)
    return r + gamma * V[n]

# Policy iteration
V = np.zeros(S)
policy = np.zeros(S, dtype=int)
while True:
    while True:
        old = V.copy()
        for s in range(S - 1):
            V[s] = q(s, policy[s], old)
        if np.max(np.abs(V - old)) < 1e-8:
            break
    previous = policy.copy()
    for s in range(S - 1):
        policy[s] = np.argmax([q(s, a, V) for a in range(A)])
    if np.array_equal(policy, previous):
        break

# Value iteration
W = np.zeros(S)
while True:
    old = W.copy()
    for s in range(S - 1):
        W[s] = max(q(s, a, old) for a in range(A))
    if np.max(np.abs(W - old)) < 1e-8:
        break
best = np.array([np.argmax([q(s, a, W) for a in range(A)])
                 for s in range(S - 1)] + [-1])
policy[goal] = -1
print('Policy iteration values:\n', V.reshape(3, 3).round(2))
print('Policy iteration policy:\n', policy.reshape(3, 3))
print('Value iteration values:\n', W.reshape(3, 3).round(2))
print('Value iteration policy:\n', best.reshape(3, 3))
print('Same values:', np.allclose(V, W))
print('Actions: 0=up, 1=down, 2=left, 3=right, -1=goal')
```

### Sample output (actual test run)
```text
Policy iteration values:
 [[ 4.58  6.2   8.  ]
 [ 6.2   8.   10.  ]
 [ 8.   10.    0.  ]]
Policy iteration policy:
 [[ 1  1  1]
 [ 1  1  1]
 [ 3  3 -1]]
Value iteration values:
 [[ 4.58  6.2   8.  ]
 [ 6.2   8.   10.  ]
 [ 8.   10.    0.  ]]
Value iteration policy:
 [[ 1  1  1]
 [ 1  1  1]
 [ 3  3 -1]]
Same values: True
Actions: 0=up, 1=down, 2=left, 3=right, -1=goal
```

### Result / Conclusion
Both methods produce the same optimal values; ties may allow different equally optimal actions.

---

<a id="lab-5"></a>
## Lab 5 — Implementation of Monte Carlo Prediction for State-Value Estimation

### Aim
To estimate state values using first-visit Monte Carlo prediction.

### Theory
Monte Carlo prediction learns from complete episodes without a transition model. Return Gₜ = Rₜ₊₁ + γGₜ₊₁. First-visit MC averages the return following the first occurrence of a state in each episode. Here a random walk ends at state 0 or 6, with reward 1 only at state 6 and γ = 1.

### Algorithm
1. Initialize state values and visit counts.
2. Generate a complete episode using the random policy.
3. Compute discounted returns backwards.
4. Update only the first occurrence of each state using the running average.
5. Repeat for many episodes and print estimated values.

### Pseudocode
```text
Initialize V and count
FOR each episode:
    Generate full trajectory
    Calculate returns backwards
    visited = empty set
    FOR each step in forward order:
        IF state not visited:
            count[state] += 1
            V[state] += (G - V[state]) / count[state]
            Mark state visited
Print V
```

### Python code
```python
import numpy as np
rng = np.random.default_rng(42)
# States 0 and 6 are terminal; start at state 3.
# Random policy: equal probability of left and right.
def step(s):
    n = s + rng.choice([-1, 1])
    return n, float(n == 6), n in (0, 6)

def episode():
    s = 3
    path = []
    while s not in (0, 6):
        n, r, done = step(s)
        path.append((s, r, n))
        s = n
    return path

V = np.zeros(7)
count = np.zeros(7)
gamma = 1.0
for _ in range(5000):
    path = episode()
    G = 0
    returns = []
    for s, r, n in reversed(path):
        G = r + gamma * G
        returns.append(G)
    visited = set()
    for (s, r, n), G in zip(path, reversed(returns)):
        if s not in visited:
            count[s] += 1
            V[s] += (G - V[s]) / count[s]
            visited.add(s)
print('Estimated values:', V[1:6].round(3))
print('True values:', (np.arange(1, 6) / 6).round(3))
```

### Sample output (actual test run)
```text
Estimated values: [0.162 0.334 0.504 0.667 0.829]
True values: [0.167 0.333 0.5   0.667 0.833]
```

### Result / Conclusion
The estimates approach [0.167, 0.333, 0.500, 0.667, 0.833].

---

<a id="lab-6"></a>
## Lab 6 — Implementation of Monte Carlo Control using Epsilon-Greedy Policy

### Aim
To learn an improved policy using first-visit Monte Carlo control and epsilon-greedy action selection.

### Theory
MC control estimates Q(s,a) by averaging complete episode returns for state-action pairs. Epsilon-greedy selects a random action with probability ε and a greedy action otherwise. Updating Q and then using epsilon-greedy on the updated Q improves the behavior policy. Here γ = 0.9 and ε = 0.2.

### Algorithm
1. Initialize Q and state-action counts to zero.
2. Generate a complete episode using epsilon-greedy actions.
3. Calculate discounted returns from the end.
4. Update Q for the first visit of each state-action pair.
5. Repeat and extract the greedy policy.

### Pseudocode
```text
Initialize Q, counts, epsilon
FOR each episode:
    Generate trajectory using epsilon-greedy(Q)
    Compute returns backwards
    FOR first occurrence of each (s,a):
        Increment count[s,a]
        Q[s,a] += (G - Q[s,a]) / count[s,a]
Extract policy = argmax Q
```

### Python code
```python
import numpy as np
# A 1-D world: states 0..4, start 0, goal 4.
# Action 0 = left; action 1 = right.
def step(s, a):
    n = max(0, min(4, s + (1 if a == 1 else -1)))
    return n, 10 if n == 4 else -1, n == 4

def choose(Q, s, rng, epsilon):
    if rng.random() < epsilon:
        return rng.integers(2)
    return rng.choice(np.flatnonzero(Q[s] == Q[s].max()))

rng = np.random.default_rng(42)
Q = np.zeros((5, 2))
count = np.zeros((5, 2))
gamma, epsilon = 0.9, 0.2
for _ in range(2000):
    s, path = 0, []
    while s != 4:
        a = choose(Q, s, rng, epsilon)
        n, r, done = step(s, a)
        path.append((s, a, r))
        s = n
    G, returns = 0, []
    for s, a, r in reversed(path):
        G = r + gamma * G
        returns.append(G)
    visited = set()
    for (s, a, r), G in zip(path, reversed(returns)):
        if (s, a) not in visited:
            count[s, a] += 1
            Q[s, a] += (G - Q[s, a]) / count[s, a]
            visited.add((s, a))
print('Q table:\n', Q.round(2))
print('Greedy policy:', np.argmax(Q[:4], axis=1))
```

### Sample output (actual test run)
```text
Q table:
 [[ 2.14  3.57]
 [ 2.01  5.42]
 [ 3.39  7.59]
 [ 5.36 10.  ]
 [ 0.    0.  ]]
Greedy policy: [1 1 1 1]
```

### Result / Conclusion
The greedy policy learns to move right in all four nonterminal states.

---

<a id="lab-7"></a>
## Lab 7 — Implementation of Temporal Difference (TD) Learning – TD(0) Prediction Algorithm

### Aim
To estimate state values using TD(0) prediction.

### Theory
TD(0) learns from each transition without waiting for an episode to finish. It uses the TD error δ = R + γV(s') − V(s). Update V(s) ← V(s) + αδ. It bootstraps using the estimated next-state value. Terminal values are zero.

### Algorithm
1. Initialize V and choose α and γ.
2. Start each episode at the middle state.
3. Take a random action and observe reward and next state.
4. Update the current state immediately using TD error.
5. Repeat until the terminal state and run many episodes.

### Pseudocode
```text
Initialize V = 0
FOR each episode:
    s = start
    WHILE s is not terminal:
        Observe r and next state n
        delta = r + γ × V[n] - V[s]
        V[s] += α × delta
        s = n
Print estimated values
```

### Python code
```python
import numpy as np
rng = np.random.default_rng(42)
# States 0 and 6 are terminal; start at state 3.
# Random policy: equal probability of left and right.
def step(s):
    n = s + rng.choice([-1, 1])
    return n, float(n == 6), n in (0, 6)

def episode():
    s = 3
    path = []
    while s not in (0, 6):
        n, r, done = step(s)
        path.append((s, r, n))
        s = n
    return path

V = np.zeros(7)
alpha, gamma = 0.03, 1.0
for _ in range(5000):
    s = 3
    while s not in (0, 6):
        n, r, done = step(s)
        delta = r + gamma * V[n] - V[s]
        V[s] += alpha * delta
        s = n
print('TD(0) values:', V[1:6].round(3))
print('True values:', (np.arange(1, 6) / 6).round(3))
```

### Sample output (actual test run)
```text
TD(0) values: [0.185 0.356 0.503 0.66  0.813]
True values: [0.167 0.333 0.5   0.667 0.833]
```

### Result / Conclusion
TD(0) learns approximate values close to the true random-walk values; constant step size causes some fluctuation.

---

<a id="lab-8"></a>
## Lab 8 — Implementation and Comparison of TD(0), TD(λ), and Monte Carlo Learning

### Aim
To implement TD(0), TD(λ) and Monte Carlo prediction and compare their state-value estimation errors.

### Theory
TD(0) updates using one-step TD error. TD(λ) uses eligibility traces to assign credit to recently visited states: e ← γλe, e(s) ← e(s)+1, V ← V+αδe. Monte Carlo waits for the full return G before updating. RMSE = sqrt(mean((estimated − true)²)); lower RMSE means a better estimate. All methods use identical random-walk episodes for a fair comparison.

### Algorithm
1. Initialize three value tables.
2. Generate one episode and feed the same transitions to all methods.
3. Update TD(0) per step.
4. Update TD(λ) per step using accumulating traces reset at episode start.
5. Update first-visit MC after the episode; calculate and compare RMSE.

### Pseudocode
```text
FOR each episode:
    Generate shared trajectory
    Reset eligibility traces e
    FOR each transition:
        Update TD(0) using one-step error
        Decay traces and increment current trace
        Update TD(lambda) using delta × e
    Compute complete returns
    Update first-visit MC using running average
    Calculate RMSE for all three
Print values and compare errors
```

### Python code
```python
import numpy as np
rng = np.random.default_rng(42)
# States 0 and 6 are terminal; start at state 3.
# Random policy: equal probability of left and right.
def step(s):
    n = s + rng.choice([-1, 1])
    return n, float(n == 6), n in (0, 6)

def episode():
    s = 3
    path = []
    while s not in (0, 6):
        n, r, done = step(s)
        path.append((s, r, n))
        s = n
    return path

V0, Vl, Vm = np.zeros((3, 7))
count = np.zeros(7)
alpha, gamma, lam = 0.03, 1.0, 0.8
true = np.arange(1, 6) / 6
for ep in range(5000):
    path = episode()
    e = np.zeros(7)
    for s, r, n in path:
        V0[s] += alpha * (r + gamma * V0[n] - V0[s])
        delta = r + gamma * Vl[n] - Vl[s]
        e *= gamma * lam
        e[s] += 1
        Vl += alpha * delta * e
    G, returns = 0, []
    for s, r, n in reversed(path):
        G = r + gamma * G
        returns.append(G)
    visited = set()
    for (s, r, n), G in zip(path, reversed(returns)):
        if s not in visited:
            count[s] += 1
            Vm[s] += (G - Vm[s]) / count[s]
            visited.add(s)
    if ep + 1 in (10, 100, 1000, 5000):
        errors = [np.sqrt(np.mean((v[1:6]-true)**2))
                  for v in (V0, Vl, Vm)]
        print(ep+1, 'episodes, RMSE:', np.round(errors, 4))
for name, v in zip(['TD(0)', 'TD(lambda)', 'MC'], (V0, Vl, Vm)):
    print(name, 'Values:', v[1:6].round(3))
print('RMSE order: TD(0), TD(lambda), MC')
```

### Sample output (actual test run)
```text
10 episodes, RMSE: [0.5026 0.397  0.1043]
100 episodes, RMSE: [0.2378 0.0651 0.0469]
1000 episodes, RMSE: [0.0067 0.0364 0.0114]
5000 episodes, RMSE: [0.0162 0.0754 0.0034]
TD(0) Values: [0.185 0.356 0.503 0.66  0.813]
TD(lambda) Values: [0.204 0.448 0.593 0.657 0.762]
MC Values: [0.162 0.334 0.504 0.667 0.829]
RMSE order: TD(0), TD(lambda), MC
```

### Result / Conclusion
All methods estimate the same true values; the printed RMSE at different episode counts shows their learning behavior. No method is guaranteed to win every run.

---

<a id="lab-9"></a>
## Lab 9 — Implementation of SARSA Algorithm for Reinforcement Learning

### Aim
To learn an action-value function and policy using SARSA.

### Theory
SARSA means State, Action, Reward, next State and next Action. It is on-policy because its target uses the actual next action selected by the behavior policy. Q(s,a) ← Q(s,a) + α[R + γQ(s',a') − Q(s,a)]. At a terminal state the target is only R.

### Algorithm
1. Initialize Q, learning rate, discount factor and epsilon.
2. Select the first action using epsilon-greedy.
3. Execute action and observe reward and next state.
4. Choose the next action using epsilon-greedy and update Q.
5. Repeat until goal and print the learned policy.

### Pseudocode
```text
Initialize Q
FOR each episode:
    s = start; a = epsilon_greedy(s)
    WHILE not terminal:
        Observe r, n, done
        IF done: target = r
        ELSE: b = epsilon_greedy(n)
              target = r + γ × Q[n,b]
        Q[s,a] += α × (target - Q[s,a])
        IF done: break
        s = n; a = b
Print Q and policy
```

### Python code
```python
import numpy as np
# A 1-D world: states 0..4, start 0, goal 4.
# Action 0 = left; action 1 = right.
def step(s, a):
    n = max(0, min(4, s + (1 if a == 1 else -1)))
    return n, 10 if n == 4 else -1, n == 4

def choose(Q, s, rng, epsilon):
    if rng.random() < epsilon:
        return rng.integers(2)
    return rng.choice(np.flatnonzero(Q[s] == Q[s].max()))

rng = np.random.default_rng(42)
Q = np.zeros((5, 2))
alpha, gamma, epsilon = 0.1, 0.9, 0.2
for _ in range(1000):
    s = 0
    a = choose(Q, s, rng, epsilon)
    while s != 4:
        n, r, done = step(s, a)
        if done:
            target = r
        else:
            b = choose(Q, n, rng, epsilon)
            target = r + gamma * Q[n, b]
        Q[s, a] += alpha * (target - Q[s, a])
        if done:
            break
        s, a = n, b
print('SARSA Q table:\n', Q.round(2))
print('Greedy policy:', np.argmax(Q[:4], axis=1))
```

### Sample output (actual test run)
```text
SARSA Q table:
 [[ 1.83  3.42]
 [ 1.8   5.66]
 [ 2.94  7.47]
 [ 5.26 10.  ]
 [ 0.    0.  ]]
Greedy policy: [1 1 1 1]
```

### Result / Conclusion
SARSA learns to move right in each nonterminal state.

---

<a id="lab-10"></a>
## Lab 10 — Implementation of Q-Learning Algorithm and Comparison with SARSA

### Aim
To implement Q-learning and SARSA and compare their Q tables, policies and rewards.

### Theory
Q-learning is off-policy: it uses the best possible next action even when the behavior explores. Its update is Q(s,a) ← Q(s,a) + α[R + γmax Q(s',a') − Q(s,a)]. SARSA is on-policy and uses the actual next action Q(s',a'). Both use the same environment and parameters here.

### Algorithm
1. Initialize Q separately for both methods.
2. Use epsilon-greedy actions to interact with the environment.
3. For SARSA use the actual next action in the target.
4. For Q-learning use the maximum next-state Q value.
5. Train equally and compare Q tables, policies and mean rewards.

### Pseudocode
```text
FOR method in SARSA, Q-learning:
    Initialize Q
    FOR each episode:
        Choose epsilon-greedy action
        Observe r, n, done
        IF done: target = r
        ELSE IF SARSA: choose b; target = r + γQ[n,b]
        ELSE: target = r + γ max Q[n]
        Update Q[s,a]
        Continue until goal
    Print Q, policy, average reward
```

### Python code
```python
import numpy as np
# A 1-D world: states 0..4, start 0, goal 4.
# Action 0 = left; action 1 = right.
def step(s, a):
    n = max(0, min(4, s + (1 if a == 1 else -1)))
    return n, 10 if n == 4 else -1, n == 4

def choose(Q, s, rng, epsilon):
    if rng.random() < epsilon:
        return rng.integers(2)
    return rng.choice(np.flatnonzero(Q[s] == Q[s].max()))

def train(method):
    rng = np.random.default_rng(42)
    Q = np.zeros((5, 2))
    alpha, gamma, epsilon = 0.1, 0.9, 0.2
    scores = []
    for _ in range(1000):
        s, total = 0, 0
        a = choose(Q, s, rng, epsilon)
        while s != 4:
            n, r, done = step(s, a)
            if done:
                target = r
            elif method == 'SARSA':
                b = choose(Q, n, rng, epsilon)
                target = r + gamma * Q[n, b]
            else:
                target = r + gamma * np.max(Q[n])
            Q[s, a] += alpha * (target - Q[s, a])
            total += r
            if done:
                break
            s = n
            a = b if method == 'SARSA' else choose(Q, s, rng, epsilon)
        scores.append(total)
    return Q, scores

for method in ['SARSA', 'Q-learning']:
    Q, scores = train(method)
    print(method, 'Q table:\n', Q.round(2))
    print('Greedy policy:', np.argmax(Q[:4], axis=1))
    print('Mean reward (last 100):', round(np.mean(scores[-100:]), 2))
```

### Sample output (actual test run)
```text
SARSA Q table:
 [[ 1.83  3.42]
 [ 1.8   5.66]
 [ 2.94  7.47]
 [ 5.26 10.  ]
 [ 0.    0.  ]]
Greedy policy: [1 1 1 1]
Mean reward (last 100): 5.99
Q-learning Q table:
 [[ 3.12  4.58]
 [ 3.12  6.2 ]
 [ 4.58  8.  ]
 [ 6.2  10.  ]
 [ 0.    0.  ]]
Greedy policy: [1 1 1 1]
Mean reward (last 100): 5.95
```

### Result / Conclusion
Both learn the same greedy path in this simple environment, but their Q estimates differ. Training rewards include exploration.

---

<a id="lab-11"></a>
## Lab 11 — Implementation of Deep Q-Network (DQN) using a Neural Network

### Aim
To approximate Q-values using a neural network and train it with the Q-learning target.

### Theory
Deep Q-learning uses a neural network instead of a Q table. Input is a one-hot state; output contains Q-values for both actions. Target y = R if terminal, otherwise R + γmax Q(s',a'). Minimize mean squared error between Q(s,a) and y by backpropagation. This lab demonstrates basic online neural Q-learning; standard DQN stabilization with replay and a target network follows in Lab 12.

### Algorithm
1. Create a neural network and optimizer.
2. Select actions using epsilon-greedy.
3. Observe reward and next state.
4. Calculate detached target and MSE loss.
5. Backpropagate and update weights.
6. Repeat and print Q-values and policy.

### Pseudocode
```text
Initialize neural Q network
FOR each episode:
    Reset state
    WHILE not done (at most 50 steps):
        Select epsilon-greedy action
        Observe r, n, done
        y = r if done else r + γ × max Q(n)
        loss = MSE(Q(s)[a], y)
        Backpropagate and update weights
        s = n
Print Q-values and greedy actions
```

### Python code
```python
import random
import torch
from torch import nn
import torch.nn.functional as F
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)
# Five states; start 0, goal 4; actions left/right.
def step(s, a):
    n = max(0, min(4, s + (1 if a == 1 else -1)))
    return n, 10.0 if n == 4 else -1.0, n == 4

def encode(s):
    return F.one_hot(torch.as_tensor(s, dtype=torch.long), 5).float()

def network():
    return nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))

model = network()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
gamma = 0.9
for ep in range(350):
    s = 0
    epsilon = max(0.1, 1 - ep / 200)
    for _ in range(50):
        if random.random() < epsilon:
            a = random.randrange(2)
        else:
            with torch.no_grad():
                a = model(encode(s)).argmax().item()
        n, r, done = step(s, a)
        with torch.no_grad():
            target = torch.tensor(r)
            if not done:
                target = target + gamma * model(encode(n)).max()
        loss = F.mse_loss(model(encode(s))[a], target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        s = n
        if done:
            break
with torch.no_grad():
    Q = model(encode([0, 1, 2, 3]))
    print('Predicted Q values:\n', Q)
    print('Greedy policy:', Q.argmax(dim=1).tolist())
```

### Sample output (actual test run)
```text
Predicted Q values:
 tensor([[ 3.0276,  4.4902],
        [ 2.9890,  6.1108],
        [ 4.0047,  8.0439],
        [ 5.9017, 10.1538]])
Greedy policy: [1, 1, 1, 1]
```

### Result / Conclusion
The network approximates action values and learns to move right. Lab 12 adds replay and a target network.

---

<a id="lab-12"></a>
## Lab 12 — Implementation of Experience Replay and Target Network in DQN

### Aim
To implement DQN with experience replay and a separate target network.

### Theory
Experience replay stores (s,a,r,s',done) transitions and samples random mini-batches to reduce correlation. The target network is a periodically copied version of the online network. Target y = R + γ(1 − done) max Q_target(s',a'). Only the online network receives gradient updates.

### Algorithm
1. Initialize online and target networks with identical weights.
2. Store transitions in a fixed-size replay buffer.
3. Randomly sample a mini-batch when enough samples exist.
4. Calculate online predictions and target-network targets.
5. Update online weights and periodically copy them to target.
6. Print the learned policy.

### Pseudocode
```text
Initialize online, target, replay buffer
Copy online weights to target
FOR each interaction:
    Choose epsilon-greedy action
    Store (s,a,r,n,done) in replay
    IF enough samples:
        Sample random batch
        y = r + γ × (1-done) × max target(n)
        loss = MSE(online(s)[a], y)
        Update online weights
    Every C steps: copy online to target
Print learned policy
```

### Python code
```python
import random
import torch
from torch import nn
import torch.nn.functional as F
random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)
# Five states; start 0, goal 4; actions left/right.
def step(s, a):
    n = max(0, min(4, s + (1 if a == 1 else -1)))
    return n, 10.0 if n == 4 else -1.0, n == 4

def encode(s):
    return F.one_hot(torch.as_tensor(s, dtype=torch.long), 5).float()

def network():
    return nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))

from collections import deque
online, target = network(), network()
target.load_state_dict(online.state_dict())
target.eval()
optimizer = torch.optim.Adam(online.parameters(), lr=0.01)
replay = deque(maxlen=1000)
gamma, batch_size, steps = 0.9, 32, 0
for ep in range(350):
    s = 0
    epsilon = max(0.1, 1 - ep / 200)
    for _ in range(50):
        if random.random() < epsilon:
            a = random.randrange(2)
        else:
            with torch.no_grad():
                a = online(encode(s)).argmax().item()
        n, r, done = step(s, a)
        replay.append((s, a, r, n, done))
        steps += 1
        if len(replay) >= batch_size:
            bs, ba, br, bn, bd = zip(*random.sample(list(replay), batch_size))
            predicted = online(encode(bs)).gather(
                1, torch.tensor(ba).unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                y = (torch.tensor(br) + gamma * (1 - torch.tensor(bd).float())
                     * target(encode(bn)).max(1).values)
            loss = F.mse_loss(predicted, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if steps % 50 == 0:
            target.load_state_dict(online.state_dict())
        s = n
        if done:
            break
with torch.no_grad():
    Q = online(encode([0, 1, 2, 3]))
    print('Q values:\n', Q)
    print('Greedy policy:', Q.argmax(1).tolist())
print('Replay buffer size:', len(replay))
```

### Sample output (actual test run)
```text
Q values:
 tensor([[ 3.1220,  4.5800],
        [ 3.1220,  6.2000],
        [ 4.5800,  8.0000],
        [ 6.2000, 10.0000]])
Greedy policy: [1, 1, 1, 1]
Replay buffer size: 1000
```

### Result / Conclusion
The model learns using replay mini-batches and periodically synchronized target weights.

---

<a id="lab-13"></a>
## Lab 13 — Implementation of Policy Gradient using the REINFORCE Algorithm

### Aim
To directly learn a stochastic policy using Monte Carlo policy gradient.

### Theory
REINFORCE optimizes policy parameters θ directly instead of learning Q-values. Actions are sampled from a softmax distribution. After a complete episode, compute discounted return Gₜ. Gradient ascent increases log πθ(aₜ|sₜ) weighted by γᵗGₜ. For gradient descent use loss L = −Σ γᵗGₜ log πθ(aₜ|sₜ). Here the policy has trainable logits for two states, with a small fixed reward plus a bonus for a correct action.

### Algorithm
1. Initialize trainable policy parameters and optimizer.
2. Sample actions and store log probabilities and rewards.
3. Generate a complete episode.
4. Compute discounted returns backwards.
5. Calculate policy loss and update parameters.
6. Repeat and print probabilities.

### Pseudocode
```text
Initialize policy parameters
FOR each episode:
    Sample actions until terminal
    Store log probabilities and rewards
    Compute discounted returns G
    loss = -sum(γ^t × G[t] × log_prob[t])
    Backpropagate loss and update policy
Print action probabilities
```

### Python code
```python
import torch
from torch import nn
from torch.distributions import Categorical
torch.manual_seed(42)
torch.set_num_threads(1)
# Two-step episode: states 0, 1; terminal state 2.
# Correct action equals state. Reward 3 for correct, 2 otherwise.
def step(s, a):
    return s + 1, 2.0 + float(a == s), s + 1 == 2

policy = nn.Parameter(torch.zeros(2, 2))
optimizer = torch.optim.Adam([policy], lr=0.05)
gamma = 0.9

def episode():
    s, path = 0, []
    while s != 2:
        dist = Categorical(logits=policy[s])
        a = dist.sample()
        n, r, done = step(s, a.item())
        path.append((s, dist.log_prob(a), r))
        s = n
    return path

def returns(path):
    G, values = 0, []
    for s, logp, r in reversed(path):
        G = r + gamma * G
        values.append(G)
    return list(reversed(values))

scores = []
for _ in range(400):
    path = episode()
    G = returns(path)
    loss = -sum(gamma**t * g * logp
                for t, ((s, logp, r), g) in enumerate(zip(path, G)))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scores.append(sum(r for s, logp, r in path))
print('Learned probabilities:\n', policy.softmax(dim=1).detach())
print('Greedy actions:', policy.argmax(1).tolist())
print('Mean reward (last 100):', sum(scores[-100:]) / 100)
```

### Sample output (actual test run)
```text
Learned probabilities:
 tensor([[0.6897, 0.3103],
        [0.0143, 0.9857]])
Greedy actions: [0, 1]
Mean reward (last 100): 5.6
```

### Result / Conclusion
The policy learns action 0 in state 0 and action 1 in state 1, with reward approaching 6.

---

<a id="lab-14"></a>
## Lab 14 — Implementation of REINFORCE with Baseline for Variance Reduction

### Aim
To implement REINFORCE with a learned state-value baseline and measure gradient variance.

### Theory
A baseline b(s) estimates expected return from a state. Subtracting it from G gives advantage A = G − b(s). Policy loss is −Σ γᵗAₜ log πθ(aₜ|sₜ). An action-independent baseline does not change the expected policy gradient when treated as constant, and can reduce variance. Train the baseline by minimizing squared return error. Compare gradient variance on identical episodes at a fixed policy.

### Algorithm
1. Initialize policy and learnable state-value baseline.
2. Generate complete episodes and compute returns.
3. Compute advantage using detached baseline.
4. Update policy using advantage-weighted log probabilities.
5. Train baseline to predict returns.
6. Compare empirical gradient variance on the same episodes at a fixed policy.

### Pseudocode
```text
Initialize policy and baseline B
FOR each episode:
    Generate trajectory and returns G
    advantage = G - stop_gradient(B[s])
    policy_loss = -sum(γ^t × advantage × log_prob)
    baseline_loss = mean((G - B[s])^2)
    Update policy and baseline separately
Keep parameters fixed and sample episodes
Compare gradient variance with and without baseline
```

### Python code
```python
import torch
from torch import nn
from torch.distributions import Categorical
torch.manual_seed(42)
torch.set_num_threads(1)
# Two-step episode: states 0, 1; terminal state 2.
# Correct action equals state. Reward 3 for correct, 2 otherwise.
def step(s, a):
    return s + 1, 2.0 + float(a == s), s + 1 == 2

policy = nn.Parameter(torch.zeros(2, 2))
optimizer = torch.optim.Adam([policy], lr=0.05)
gamma = 0.9

def episode():
    s, path = 0, []
    while s != 2:
        dist = Categorical(logits=policy[s])
        a = dist.sample()
        n, r, done = step(s, a.item())
        path.append((s, dist.log_prob(a), r))
        s = n
    return path

def returns(path):
    G, values = 0, []
    for s, logp, r in reversed(path):
        G = r + gamma * G
        values.append(G)
    return list(reversed(values))

baseline = nn.Parameter(torch.zeros(2))
b_optimizer = torch.optim.Adam([baseline], lr=0.05)
scores = []
for _ in range(400):
    path = episode()
    G = returns(path)
    states = torch.tensor([s for s, logp, r in path])
    values = torch.tensor(G)
    advantage = values - baseline[states].detach()
    loss = -sum(gamma**t * advantage[t] * logp
                for t, (s, logp, r) in enumerate(path))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    b_loss = ((baseline[states] - values)**2).mean()
    b_optimizer.zero_grad()
    b_loss.backward()
    b_optimizer.step()
    scores.append(sum(r for s, logp, r in path))
print('Policy probabilities:\n', policy.softmax(1).detach())
print('Baseline values:', baseline.detach())
print('Mean reward (last 100):', sum(scores[-100:]) / 100)

# Compare gradient variance at a fixed policy using the same episodes.
plain, reduced = [], []
for _ in range(500):
    path = episode()
    G = returns(path)
    l1 = -sum(gamma**t * g * logp
              for t, ((s, logp, r), g) in enumerate(zip(path, G)))
    l2 = -sum(gamma**t * (g-baseline[s].detach()) * logp
              for t, ((s, logp, r), g) in enumerate(zip(path, G)))
    plain.append(torch.autograd.grad(l1, policy, retain_graph=True)[0])
    reduced.append(torch.autograd.grad(l2, policy)[0])
print('Without baseline gradient variance:', torch.stack(plain).var(0).mean().item())
print('With baseline gradient variance:', torch.stack(reduced).var(0).mean().item())
```

### Sample output (actual test run)
```text
Policy probabilities:
 tensor([[0.9646, 0.0354],
        [0.0078, 0.9922]])
Baseline values: tensor([5.6932, 3.0047])
Mean reward (last 100): 5.99
Without baseline gradient variance: 0.26966288685798645
With baseline gradient variance: 0.012377908453345299
```

### Result / Conclusion
The policy learns both correct actions and the baseline estimates their returns. The printed variances provide an empirical comparison; a state-value baseline does not guarantee lower variance for every policy or sample.

---

## Quick viva revision

| Method | Main idea |
| --- | --- |
| MDP | States, actions, transition probabilities, rewards and discount factor |
| Policy evaluation | Estimate value of a fixed policy |
| Policy iteration | Evaluate, improve, repeat |
| Value iteration | Apply optimal Bellman update, then extract policy |
| Monte Carlo | Learn from complete episode returns |
| TD(0) | Update immediately using next-state value |
| TD(λ) | TD error with eligibility traces |
| SARSA | On-policy; actual next action |
| Q-learning | Off-policy; maximum next Q |
| DQN | Neural network estimates Q-values |
| Replay + target network | Random batches and stable targets |
| REINFORCE | Direct policy gradient using returns |
| REINFORCE + baseline | Use advantage instead of raw return to reduce variance |
