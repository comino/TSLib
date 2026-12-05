"""The library installs as one package: `import tslib` works from any folder and brings no other top-level name."""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD_TOP_LEVEL = {"models", "layers", "utils", "exp", "data_provider", "run"}  # names other projects use too
USE = """
import torch
from tslib import build_model, forecast
model = build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7).eval()
assert forecast(model, torch.randn(2, 96, 7)).shape == (2, 24, 7)
"""


def run(code, cwd):
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True)


def test_using_tslib_imports_no_other_top_level_module_of_the_repository():
    done = run(USE + f"import sys\nprint(sorted({OLD_TOP_LEVEL} & set(sys.modules)))", ROOT)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]"


def test_the_wheel_holds_only_tslib_and_forecasts_outside_the_repository(tmp_path):
    skip = shutil.ignore_patterns(".*", "tests", "scripts", "pic", "tutorial", "dataset", "build", "*.egg-info", "_main")
    shutil.copytree(ROOT, tmp_path / "src", ignore=skip)  # the build writes into its source folder
    built = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                            "-w", str(tmp_path), str(tmp_path / "src")], capture_output=True, text=True)
    assert built.returncode == 0, "the repository does not build as a package:\n" + built.stderr[-2000:]
    wheel = zipfile.ZipFile(next(tmp_path.glob("*.whl")))
    names = wheel.namelist()
    assert {name.split("/")[0] for name in names if ".dist-info" not in name} == {"tslib"}
    assert "tslib/models/iTransformer.py" in names and "tslib/cli.py" in names
    metadata = wheel.read(next(name for name in names if name.endswith("METADATA"))).decode()
    needed = [line.split(": ")[1] for line in metadata.splitlines() if line.startswith("Requires-Dist: ")]
    core = {re.split(r"[^A-Za-z0-9_-]", line)[0] for line in needed if "extra ==" not in line}
    assert core == {"torch", "numpy", "pandas", "scikit-learn", "scipy", "einops"}  # installed without any extra
    wheel.extractall(tmp_path / "site")
    (tmp_path / "elsewhere").mkdir()
    done = run(f"import sys\nsys.path.insert(0, {str(tmp_path / 'site')!r})\n" + USE
               + "import tslib\nprint(tslib.__file__)", tmp_path / "elsewhere")
    assert done.returncode == 0, done.stderr[-2000:]
    assert str(tmp_path / "site") in done.stdout  # the installed copy ran, not the checkout


def test_the_command_line_starts_as_a_module_without_a_warning(tmp_path):
    # README: "The command line of run.py is then python -m tslib.cli"
    done = subprocess.run([sys.executable, "-W", "error", "-m", "tslib.cli", "--help"], cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "--task_name" in done.stdout
