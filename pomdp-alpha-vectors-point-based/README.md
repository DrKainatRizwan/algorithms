# POMDP Planning: Exact Alpha-Vector Value Iteration, Point-Based Solvers and Monte-Carlo Online Search

## Overview

A partially observable Markov decision process (POMDP) models an agent that cannot see the
state it is in. It must choose actions from a *belief*, a probability distribution over
states, and some actions are worth taking only for the information they return. This project
implements the main families of POMDP solver from scratch on NumPy:

| Module | Contents |
|--------|----------|
| `model.py` | dense POMDP model, Bayes filter, generative sampling |
| `problems.py` | tiger, machine maintenance, aliased hallway, RockSample, random instances |
| `exact.py` | own simplex solver, Lark's pruning filter, incremental pruning, exact error bounds |
| `bounds.py` | MDP/QMDP, Fast Informed Bound, blind policies, sawtooth interpolation |
| `point_based.py` | PBVI, Perseus, HSVI, lookahead finite-state controllers |
| `online.py` | POMCP with a particle filter, Monte-Carlo policy evaluation |

## How it works

**Belief update.** After action `a` and observation `o`,
`b'(s') ∝ Z(o|a,s') Σ_s T(s'|s,a) b(s)`.

**Alpha vectors.** The finite-horizon value function is piecewise linear and convex,
`V(b) = max_α α·b`. Each vector is the state-by-state value of one conditional plan.

**Incremental pruning.** For each action and observation the vectors are projected back one
step, then cross-summed one observation at a time, pruning after every step. Pruning removes
pointwise-dominated vectors and then runs Lark's filter, which asks for each candidate `w`
whether some belief prefers it: `max_b min_u (w − u)·b > 0`. This is a zero-sum matrix game,
solved here as a small linear programme. The same programme gives the exact sup-norm
distance between successive value functions, hence the bound `‖V − V*‖ ≤ γr/(1−γ)`
(up to the pruning tolerance).

**Point-based methods** back up only at chosen beliefs.
PBVI grows a belief set by adding the most novel successor of each point. Perseus backs up
random beliefs until every sampled point has improved or held its value. HSVI keeps a lower
bound (vectors) and an upper bound (sawtooth over belief points) and searches depth-first
where the weighted gap is largest, so `upper − lower` at `b0` certifies the quality of the
result.

**POMCP** runs UCT over action-observation histories, using only a simulator, and tracks the
belief with particles.

### Implementation notes

* **Keep vectors unless pointwise dominated.** Dropping vectors that no sampled belief
  currently selects can leave other plans pointing at successors that no longer exist. On the
  hallway the greedy policy then walks right forever while its value function claims +3.7.
  Retaining them keeps `V ≤ HV`, so the greedy policy earns at least `V`.
* **Sibling backups in HSVI.** Trials follow one observation per step, so a rare branch (the
  machine giving a bad signal) can keep its initial lower bound for a very long time. Before
  backing up a belief, the lower bound is also backed up at every successor of the greedy
  action. This is an addition to the published algorithm and leaves both bounds valid.
* **Perseus stopping rule.** A randomised sweep without progress does not imply convergence,
  so all points are checked once before stopping.

## Complexity

`S`, `A`, `O` are the numbers of states, actions and observations, `V` the number of alpha
vectors and `B` the number of beliefs.

| Operation | Time | Space |
|-----------|------|-------|
| Belief update | `O(S²)` | `O(S)` |
| Exact backup | up to `A·V^O` vectors, plus an LP per candidate | `O(A·V^O·S)` |
| Point-based sweep | `O(A·O·V·S² + B·A·O·V·S)` | `O(A·O·V·S + B·S)` |
| Fast Informed Bound, per iteration | `O(A²·O·S²)` | `O(S·A)` |
| Sawtooth evaluation (`P` points) | `O(P·S)` | `O(P·S)` |
| POMCP decision (`N` simulations, depth `D`) | `O(N·D)` simulator calls | `O(N·A)` tree |

Finite-horizon POMDP planning is PSPACE-complete (Papadimitriou and Tsitsiklis, 1987), and
the infinite-horizon problem is undecidable in general (Madani et al., 1999).

## Usage

```python
from pomdp_planning import hallway, hsvi, evaluate_policy, FiniteStateController

model = hallway()
result = hsvi(model, epsilon=0.1)
print(result.lower_value, result.upper_value)      # certified bracket on V*(b0)

controller = FiniteStateController(model, result.alphas)
print(controller.value(model.b0))                  # value of an explicit policy graph
print(evaluate_policy(model, result.alphas.action, episodes=500).mean)
```

```
python -m pytest -q
python examples/demo.py
```

## Results

Measured with `python examples/demo.py` on a 2-core Linux machine (Python 3.12).

**Exact value iteration**

| Problem | γ | V(b0) | Vectors | Backups | Error bound | Time |
|---------|---|-------|---------|---------|-------------|------|
| tiger | 0.75 | 1.9301 | 25 | 25 | 0.0037 | 1.67 s |
| random (3 states) | 0.80 | 0.7371 | 6 | 20 | 0.0080 | 0.04 s |

**Point-based solvers**, value at `b0` with γ = 0.95

| Problem (states) | PBVI | Perseus | HSVI bracket (trials) |
|------------------|------|---------|-----------------------|
| tiger (2) | 19.371 | 19.351 | [19.365, 19.461] (40) |
| maintenance (3) | 123.102 | 122.985 | [118.459, 131.951] (40) |
| hallway (8) | 3.704 | 3.704 | [3.704, 3.800] (21) |
| RockSample 4×4, 3 rocks (129) | 16.491 | 14.735 | [16.491, 17.411] (8) |

Maintenance shows the weak side of HSVI: the Fast Informed Bound starts loose there and
tightens slowly along looping trajectories, so the gap stays wide although PBVI's lower
bound is much higher than HSVI's.

**Value of information** (hallway, 500 simulated episodes): QMDP, which assumes uncertainty
disappears after one step, scores −3.976 and never declares; the HSVI policy scores
3.511 ± 0.389 with a mean episode length of 9.1 steps.

**Online search** (tiger, 10 episodes of 15 steps, "listen" as rollout action):

| Planner | Return (95 % half-width) |
|---------|--------------------------|
| POMCP, 50 simulations | 10.68 ± 4.44 |
| POMCP, 200 simulations | 11.78 ± 4.09 |
| PBVI policy, offline | 16.66 ± 2.50 |

With this few episodes the two POMCP settings cannot be told apart. The rollout choice
matters a great deal: uniformly random rollouts open doors blindly, and the resulting
variance swamps the difference between actions at these simulation counts.

## Limitations

Transition and observation models are dense arrays, so problems are limited to a few hundred
states. The simplex solver is written for the small programmes that arise in pruning, not as
a general LP code.

## References

* R. D. Smallwood and E. J. Sondik, "The optimal control of partially observable Markov processes over a finite horizon", *Operations Research*, 1973.
* L. P. Kaelbling, M. L. Littman and A. R. Cassandra, "Planning and acting in partially observable stochastic domains", *Artificial Intelligence*, 1998.
* A. Cassandra, M. Littman and N. Zhang, "Incremental pruning: a simple, fast, exact method for POMDPs", *UAI*, 1997.
* M. Hauskrecht, "Value-function approximations for partially observable Markov decision processes", *JAIR*, 2000.
* J. Pineau, G. Gordon and S. Thrun, "Point-based value iteration: an anytime algorithm for POMDPs", *IJCAI*, 2003.
* M. Spaan and N. Vlassis, "Perseus: randomized point-based value iteration for POMDPs", *JAIR*, 2005.
* T. Smith and R. Simmons, "Heuristic search value iteration for POMDPs", *UAI*, 2004; "Point-based POMDP algorithms: improved analysis and implementation", *UAI*, 2005.
* D. Silver and J. Veness, "Monte-Carlo planning in large POMDPs", *NeurIPS*, 2010.

---

**Author:** Dr. Kainat Rizwan
