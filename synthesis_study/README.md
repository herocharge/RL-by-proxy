# Comparing synthesis methods under a real execution budget

The question is whether techniques that search for executable programs directly can match a constructor that learns from execution traces. We added a fixed-length linear genetic programming baseline to the existing Sokoban pilot, then tested the published Karel hill climber with and without model-guided ordering. The choices of tasks, seeds, budgets, and search settings were made before inspecting outcomes. [Settings](protocol.json) · [Results](../results/synthesis_comparison/report.md)

## Sokoban

Every run gets 100 actual executions on one fixed Jumanji board, stops on the first native success, and uses the same 120-instruction DSL and reward as the earlier pilot. Optimizer seeds are 0–4. The new method implements steady-state linear genetic programming on this DSL. Initialize 16 independent programs. For each offspring, draw a size-three tournament without replacement and select its highest-return parent. With probability 0.8, choose a second parent the same way and copy a contiguous segment of 1–24 instructions into the first parent at an independently drawn position. With independent probability 0.5, replace one instruction with a different one. Evaluate the offspring, including unchanged copies, and replace the lowest-return individual in a fresh size-three tournament. Random tournament order breaks ties. Population size and operator settings are choices for this experiment. This is a fixed-length adaptation of the algorithm family. [Brameier and Banzhaf, *Linear Genetic Programming*](https://link.springer.com/book/10.1007/978-0-387-31030-5) · [Existing Sokoban methods and protocol](../sokoban_proxy/README.md)

## Karel

We selected the first three numbered hill-climbing configs in the authors' repository. For each task the optimizer sees four fixed starts (task seeds 0–3) and receives the mean return of each complete program on those starts. Optimizer seeds 0–9 are paired across methods. Each starts from scratch. Testing one program uses four real executions, so a run can test at most 25 programs. A solution earns the native maximum return of 1 on every start, within floating point tolerance. StairClimberSparse and MazeSparse reward reaching the marker. TopOff rewards progress toward doubling every existing marker. There is no separate held-out panel.

The baseline uses the authors' StochasticHillClimbing2. It samples K valid syntax-tree mutations, evaluates them in order until the first strict improvement, and starts over from a fresh random program if all K fail. Section 5.2 and Table 1 of the paper report up to one million candidate evaluations per run on 16 starts (up to 16 million actual executions), K=250, and 32 optimizer seeds. The released JSON config sets a higher ceiling of ten million candidate evaluations and uses a 12×12 world for these three tasks. The paper reports final returns and average progress curves. Individual first-solution times cannot be recovered from those aggregates. We retained the environment and grammar and chose four starts and K=10 to allow restarts under the 100-execution budget. Upstream limits include depth four, a maximum sequence length of six and at most 45 serialized tokens for mutated neighbors. Checkpointing and external logging were disabled. The adapter loads the original search and evaluator directly while skipping two imports used only by optional tracking and latent-model code. Upstream owns reset, task rewards, control flow and termination. [Carvalho, Tjhia and Lelis, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/eab69250e98b1f9fc54e473cc7a69439-Abstract-Conference.html) · [Published search code](https://github.com/lelis-research/prog_policies/blob/983905892c012a153330d805b8bff53a0f81a1c6/prog_policies/search/stochastic_hill_climbing2.py) · [Paper config](https://github.com/lelis-research/prog_policies/blob/983905892c012a153330d805b8bff53a0f81a1c6/sample_args/paper/HC/01.json)

Both model-guided variants keep the published mutation, strict acceptance and restart rules. A model may reorder a new set of ten neighbors after three complete real program evaluations. Stable ties preserve the original order. The model records the five public Boolean sensors, the executed action, the subsequent five sensors, the reward and the termination observed on that action. For a query it selects the most frequent observed outcome given the current sensors, action and up to two preceding sensor/action pairs. It backs off to shorter histories if needed. It ends an imagined episode on an unknown transition with the reward accumulated so far. Two starts with identical observations and history are indistinguishable to the model. An imagined loop can also stop early when its observable state and short history repeat. Training uses only the traces already recorded for that run.

- **Complete programs.** Rank each neighbor by its predicted mean return from the four initial observations.
- **Partial programs.** Keep each neighbor's control structure, predicates and first half of action bindings (rounded up). Fill the remaining action slots twice using the original action probabilities, sharing random draws across siblings. Rank by the mean predicted return of these completions. When search selects a neighbor it executes its original complete version. This tests whether scoring a partially specified candidate helps choose the next real execution. The constructor still starts with complete mutations and can only reorder them. It does not synthesize the syntax tree one production at a time.

The imagination pool is four seconds per optimizer seed. The limit is checked between neighbors. A partly scored neighborhood retains its published order. Each imagined start is counted separately, with a 100-action horizon. The reported search wall time also includes trace collection, fitting and real evaluations. It starts after task construction. There is no overall wall-clock search cutoff.

## Reproduce

Use Python 3.11.14. The recorded runs used macOS on Apple Silicon, Jumanji 1.1.1, JAX and jaxlib 0.10.2, NumPy 2.4.2, PyTorch 2.11.0, matplotlib 3.10.8 and Pillow 11.3.0. Commands below run from the repository root. The Boxoban loader verifies SHA-256 `674dda499261deface252c90077ae67181b5c7704c235baf0dd0bd2d16bf072e`. The Karel adapter verifies the checked-out Git revision and checks for tracked changes to the upstream code and configs.

```sh
python3.11 -m venv /private/tmp/rl-proxy-sokoban-venv
source /private/tmp/rl-proxy-sokoban-venv/bin/activate
python -m pip install -r requirements.txt -r sokoban_proxy/requirements.txt 'numpy==2.4.2' 'torch==2.11.0' 'jaxlib==0.10.2' 'matplotlib==3.10.8' 'Pillow==11.3.0'
export MPLCONFIGDIR=/private/tmp/rl-proxy-mpl
curl -fLsS https://raw.githubusercontent.com/google-deepmind/boxoban-levels/master/unfiltered/train/000.txt -o /private/tmp/rl-proxy-boxoban-000.txt
git clone https://github.com/lelis-research/prog_policies.git /private/tmp/rl-proxy-karel-published
git -C /private/tmp/rl-proxy-karel-published checkout 983905892c012a153330d805b8bff53a0f81a1c6
python -m synthesis_study.lgp --source /private/tmp/rl-proxy-boxoban-000.txt
python -m synthesis_study.karel baseline --upstream /private/tmp/rl-proxy-karel-published
python -m synthesis_study.karel models --upstream /private/tmp/rl-proxy-karel-published
python -m synthesis_study.validate --upstream /private/tmp/rl-proxy-karel-published
python -m synthesis_study.report
```

Each search command replaces its own CSV and compressed JSONL file in `results/synthesis_comparison/`. To regenerate figures and tables from the archived runs, execute only the last command. It checks each new run's first success, return, actions, budget and seed coverage against its candidate log. The validation command executes one previously evaluated program per Karel task on all four starts through the uninstrumented evaluator. Those 12 executions are recorded separately. The earlier Sokoban CSVs are reused directly from repository revision `3e40023`.

## Reading the raw records

Each per-seed CSV includes task, optimizer seed, actual executions, first success (empty on budget exhaustion), best return and wall seconds. Karel also records candidate count, primitive actions, the most starts solved by any one candidate, imagined executions, predicted actions, imagination seconds and counts of ranked neighborhoods. Model rows include neighborhoods whose order changed. The partial variant also counts candidates scored with missing action bindings. Sokoban records both peak and final box counts.

Each compressed JSONL line is one real candidate evaluation. Sokoban stores all 120 instruction bytes in hexadecimal, the search operator, actual steps and outcome. Karel stores the serialized program, cumulative actual executions, cumulative imagined executions, and four episode traces. Each trace element is `[sensors_before, action, sensors_after, reward, done_on_action]`. An empty trace denotes a program that yielded no primitive action. Sensor bits from least to most significant are frontIsClear, leftIsClear, rightIsClear, markersPresent and noMarkersPresent. The native DSL can also stop when its instructions finish or its own loop check terminates execution.
