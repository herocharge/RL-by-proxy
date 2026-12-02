"""Load only the pinned upstream modules needed for direct Karel search."""

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import contextmanager

from .common import PROTOCOL


@contextmanager
def release(path):
    root = Path(path).resolve()
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if sha != PROTOCOL["karel"]["revision"]:
        raise ValueError(f"Wrong Karel source revision: {sha}")
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "prog_policies",
            "sample_args/paper/HC",
        ],
        cwd=root,
        check=True,
    )
    src = root / "prog_policies" / "search"
    sys.path.insert(0, str(root))
    # Their search package eagerly imports an optional LEAPS submodule.
    # Load just the paper HC and its evaluator. Tracking/checkpointing are off.
    with TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "pinned_karel_hc"
        pkg.mkdir()
        (pkg / "__init__.py").touch()
        for name in ["utils.py", "stochastic_hill_climbing2.py"]:
            shutil.copy(src / name, pkg / name)
        base = (src / "base_search.py").read_text()
        for line in [
            "import wandb\n",
            "from prog_policies.latent_space.models import load_model\n",
        ]:
            if base.count(line) != 1:
                raise RuntimeError("unexpected upstream base imports")
            base = base.replace(line, "")
        (pkg / "base_search.py").write_text(base)
        hc = (src / "stochastic_hill_climbing2.py").read_text()
        loop = "for prog in neighbors:"
        if hc.count(loop) != 1:
            raise RuntimeError("unexpected upstream neighborhood")
        (pkg / "ranked.py").write_text(
            hc.replace(loop, "for prog in self.rank(neighbors):")
        )
        sys.path.insert(0, tmp)
        try:
            native = importlib.import_module(
                "pinned_karel_hc.stochastic_hill_climbing2"
            ).StochasticHillClimbing2
            ranked = importlib.import_module(
                "pinned_karel_hc.ranked"
            ).StochasticHillClimbing2
            configs = [
                json.loads((root / "sample_args/paper/HC" / (n + ".json")).read_text())[
                    "search_method_args"
                ]
                for n in PROTOCOL["karel"]["paper_configs"]
            ]
            yield native, ranked, configs
        finally:
            sys.path.remove(tmp)
            sys.path.remove(str(root))
            for name in list(sys.modules):
                if name == "pinned_karel_hc" or name.startswith("pinned_karel_hc."):
                    del sys.modules[name]
