import argparse
import time
from tempfile import TemporaryDirectory
from .common import PROTOCOL, save_records
from .karel_model import Ranker, sensors
from .upstream import release


class EndRun(Exception):
    pass


class Tap:
    """The native task owns reset, crash logic, reward and termination."""

    def __init__(self, task, start, log, before=None):
        self.task = task
        self.start = start
        self.log = log
        self.before = before

    def evaluate_program(self, program):
        if self.before:
            self.before()
        initial = None
        before = None
        action = None
        trace = []
        native_reward = self.task.get_reward

        class ObservedProgram:
            def run_generator(_, env):
                nonlocal initial, before, action
                initial = before = sensors(env)
                for node in program.run_generator(env):
                    action = str(node.name)
                    yield node

        def reward(env):
            nonlocal before
            done, r = native_reward(env)
            after = sensors(env)
            trace.append(
                (before, action, after, float(r), bool(done or env.is_crashed()))
            )
            before = after
            return done, r

        self.task.get_reward = reward
        try:
            value = self.task.evaluate_program(ObservedProgram())
        finally:
            del self.task.get_reward
            for n in program.get_all_nodes():
                n.reset_state()
        self.log(self.start, program, initial, trace, float(value))
        return value


def one(cls, params, cfg, method, seed, tmp, timer=None, record=None, task_envs=None):
    import torch
    from prog_policies.karel import KarelDSL, KarelEnvironment

    dsl = KarelDSL()
    name = params["task_cls_name"]
    starts = cfg["starts"]
    runner = cls(
        dsl=dsl,
        env_cls=KarelEnvironment,
        device=torch.device("cpu"),
        task_cls_name=name,
        env_args=params["env_args"],
        number_executions=len(starts),
        exp_name="study",
        search_method_args={"k": cfg["neighbors"]},
        max_evaluations=float("inf") if timer else PROTOCOL["cap"],
        search_seed=seed,
        base_output_folder=tmp,
        base_checkpoint_folder=tmp,
        use_checkpoint=False,
    )
    ranker = Ranker(cfg, seed, method, dsl)
    runner.rank = ranker.rank
    runner.log = lambda *args: None
    runner.save_best = lambda: None
    events = []
    episodes = []
    real = 0
    steps = 0
    best = -float("inf")
    first = None
    peak_solved = 0

    def log(start, p, initial, trace, value):
        nonlocal real, steps, best, first, peak_solved
        real += 1
        steps += len(trace)
        assert timer or real <= PROTOCOL["cap"]
        episodes.append(dict(start=start, initial=initial, trace=trace, reward=value))
        if len(episodes) < len(starts):
            return
        vals = [e["reward"] for e in episodes]
        mean = sum(vals) / len(vals)
        best = max(mean, best)
        solved = sum(v >= 1.0 - 1e-9 for v in vals)
        peak_solved = max(peak_solved, solved)
        (record if record is not None else events.append)(
            dict(
                task=name,
                method=method,
                seed=seed,
                execution=real,
                program=dsl.parse_node_to_str(p),
                mean_return=mean,
                imagined=ranker.rollouts,
                episodes=episodes.copy(),
            )
        )
        if method != "published_hc":
            for e in episodes:
                ranker.model.train(e["start"], e["initial"], e["trace"])
        ranker.real_programs += 1
        episodes.clear()
        if solved == len(starts):
            first = real
        if first is not None or (timer is None and real == PROTOCOL["cap"]):
            raise EndRun()
        if timer:
            timer.wait_for_candidate()

    if task_envs is None:
        if starts != list(range(len(starts))):
            raise ValueError(
                "Supply task instances for nonconsecutive native task seeds"
            )
        task_envs = runner.task_envs
    runner.task_envs = [
        Tap(
            task,
            start,
            log,
            timer.begin_candidate if timer and start == starts[0] else None,
        )
        for start, task in zip(starts, task_envs, strict=True)
    ]
    if timer is None and PROTOCOL["cap"] % len(starts):
        raise ValueError("execution cap must admit whole candidates")
    start_time = time.perf_counter()
    try:
        if timer:
            timer.start(start_time)
        runner.init_search_state()
        while True:
            runner.search_iteration()
            runner.current_iteration += 1
    except EndRun:
        pass
    finally:
        if timer:
            timer.close()
    return dict(
        task=name,
        method=method,
        seed=seed,
        real=real,
        first=first,
        programs=ranker.real_programs,
        best_return=best,
        peak_starts_solved=peak_solved,
        steps=steps,
        imagined=ranker.rollouts,
        model_steps=ranker.steps,
        ranked_batches=ranker.batches,
        partial_candidates=ranker.partial_candidates,
        **(
            {"reordered_batches": ranker.reordered_batches}
            if method != "published_hc"
            else {}
        ),
        thinking_seconds=round(ranker.used, 6),
        wall_seconds=round(time.perf_counter() - start_time, 6),
    ), events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["baseline", "models"])
    p.add_argument("--upstream", required=True)
    args = p.parse_args()
    cfg = PROTOCOL["karel"]
    methods = cfg["methods"][:1] if args.phase == "baseline" else cfg["methods"][1:]
    with (
        release(args.upstream) as (native, ranked, params),
        TemporaryDirectory() as tmp,
    ):
        rows = []
        events = []
        for task in params:
            for m in methods:
                group = []
                for seed in cfg["seeds"]:
                    row, log = one(
                        native if m == "published_hc" else ranked,
                        task,
                        cfg,
                        m,
                        seed,
                        tmp,
                    )
                    group.append(row)
                    events.extend(log)
                rows.extend(group)
                print(
                    task["task_cls_name"],
                    m,
                    "solves",
                    sum(r["first"] is not None for r in group),
                    "executions",
                    sum(r["real"] for r in group),
                    flush=True,
                )
        save_records("karel_" + args.phase, rows, events)


if __name__ == "__main__":
    main()
