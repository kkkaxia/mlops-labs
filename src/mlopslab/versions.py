"""Runs the pipeline in a temporary copy of the repository and tells which stages DVC started."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from mlopslab.data import ROOT

STAGES = ["prepare", "train", "evaluate"]
NEEDED = ["data/breast_cancer.csv", "src", "params.yaml", "dvc.yaml"]


class Copy:
    """A copy of the pipeline with its own DVC cache, so that nothing in the repository changes."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        for name in NEEDED:
            source, target = ROOT / name, folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "fonts"))
            else:
                shutil.copy(source, target)
        settings = {name: str(folder / ".dvc_settings" / name) for name in ("GLOBAL", "SYSTEM", "SITE")}
        self.environment = {
            **{name: value for name, value in os.environ.items() if name != "MLFLOW_TRACKING_URI"},
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
            "PYTHONPATH": str(folder / "src"),  # the code of the copy, not of the installed package
            "DVC_NO_ANALYTICS": "1",
            "DVC_GLOBAL_CONFIG_DIR": settings["GLOBAL"],
            "DVC_SYSTEM_CONFIG_DIR": settings["SYSTEM"],
            "DVC_SITE_CACHE_DIR": settings["SITE"],
        }
        self.dvc("init", "--no-scm", "--quiet")

    def dvc(self, *arguments: str) -> str:
        done = subprocess.run(
            [sys.executable, "-m", "dvc", *arguments],
            cwd=self.folder,
            env=self.environment,
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise RuntimeError(f"dvc {' '.join(arguments)}\n{done.stdout}{done.stderr}")
        return done.stdout

    def repro(self) -> list[str]:
        """Bring everything up to date and return the names of the stages that were started."""
        return re.findall(r"^Running stage '(\w+)'", self.dvc("repro"), flags=re.M)

    def edit(self, name: str, change: Callable[[str], str]) -> None:
        path = self.folder / name
        before = path.read_text(encoding="utf-8")
        after = change(before)
        if after == before:
            raise ValueError(f"The change did nothing in {name}")
        path.write_text(after, encoding="utf-8")
