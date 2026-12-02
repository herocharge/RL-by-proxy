# Ten-second follow-up protocol

The 100-execution study could establish first-solution counts only up to 100. This follow-up starts the same methods from scratch for the same seeds and initial states. It replaces the execution cap with the user's 10-second wall-clock search limit per task, method and optimizer seed. The settings for the DSL, proposal generation, success, and resets come from the [previous protocol](../../synthesis_study/protocol.json). Sokoban compares linear GP and the learned model with beam search on all three boards and seeds 0–4. Karel compares the published hill climber, complete-program model ranking and partial-program model ranking on all three tasks and seeds 0–9.

**Counting.** One execution runs one complete program on one start. A Karel candidate costs four executions. Every real training, diagnostic or repeat evaluation counts, including the first 100 in these fresh runs. A filled first-success field is an observed count. A blank means the method still had no solution after the number of executions recorded for that seed. Fast methods can therefore accumulate a larger execution count before timeout. Karel best return is the best four-start mean. No task starts are held out.

**Timing.** Setup, upstream imports, environment creation, JAX compilation and CSV writes occur outside the search timer. Program construction, model fitting, imagination and actual executions occur inside it. The 4-second per-seed imagination allowance remains in place. Each process checks the deadline before beginning a candidate and finishes an admitted candidate, including its four Karel starts. Proposal generation in Karel is interrupted at the deadline. Elapsed search time is saved in each row. Four local processes were launched together, one for each Karel task and one for Sokoban, on the same machine as the original pilot. Fixed seeds reproduce the random streams. Wall-time stopping and timing-based planning can vary with system load.

**Verification.** Each run recorded every increase in best return and a SHA-256 digest of the real program sequence through execution 100 or first solution, whichever came first. The reporting command recomputes the corresponding digests from the earlier candidate archives for the 90 Karel and 15 linear-GP runs. The earlier beam study saved per-seed metrics only, so the report checks its best return through 100. Each Karel row is also checked against four times the number of completed candidates.

## Commands

Use the inputs, pinned upstream checkout and Python environment from the [original setup](../../synthesis_study/README.md). The four search commands below were launched concurrently. Each writes a separate group CSV under this directory after each completed seed/method pair. The last command reads the four completed files and never calls an evaluator.

```sh
source /private/tmp/rl-proxy-sokoban-venv/bin/activate
export MPLCONFIGDIR=/private/tmp/rl-proxy-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m synthesis_study.timed StairClimberSparse --upstream /private/tmp/rl-proxy-karel-published &
python -m synthesis_study.timed MazeSparse --upstream /private/tmp/rl-proxy-karel-published &
python -m synthesis_study.timed TopOff --upstream /private/tmp/rl-proxy-karel-published &
python -m synthesis_study.timed sokoban --source /private/tmp/rl-proxy-boxoban-000.txt &
wait
python -m synthesis_study.timed_report
```

## Source budget

The Karel paper gives its Table 1 budget as one million candidate programs with 16 starts per program, K=250 and 32 optimizer seeds. One full-budget paper run could therefore consume 16 million executions under our counting convention. Its released configuration file sets a higher upper limit of ten million candidate evaluations. The paper reports average best return during search and final return. Neither a budget nor an average return curve gives the exact time to first solution for our settings of four starts and K=10. [Paper, Section 5.2 and Table 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/eab69250e98b1f9fc54e473cc7a69439-Paper-Conference.pdf) · [Released config](https://github.com/lelis-research/prog_policies/blob/983905892c012a153330d805b8bff53a0f81a1c6/sample_args/paper/HC/01.json)
