"""The library installs as one package: `import tslib` works from any folder and brings no other top-level name."""
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parent.parent
PYTHONS = ["3.10", "3.11", "3.12", "3.13"]
OLD_TOP_LEVEL = {"models", "layers", "utils", "exp", "data_provider", "run"}  # names other projects use too
USE = """
import torch
from tslib import build_model, forecast
model = build_model("iTransformer", seq_len=96, pred_len=24, enc_in=7).eval()
assert forecast(model, torch.randn(2, 96, 7)).shape == (2, 24, 7)
"""


def applies(rule, python):
    return rule.marker is None or rule.marker.evaluate({"python_version": python, "extra": ""})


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
    needed = [Requirement(line.split(": ", 1)[1]) for line in metadata.splitlines() if line.startswith("Requires-Dist: ")]
    for python in PYTHONS:
        core = {rule.name: str(rule.specifier) for rule in needed if applies(rule, python)}  # installed without any extra
        assert set(core) == {"torch", "numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl", "einops"} and core["torch"] and core["einops"], python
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


def test_the_image_imports_tslib_from_any_folder(tmp_path):
    """The folder layout of the Dockerfile, built here from its WORKDIR, ENV and COPY lines; the image itself is not built."""
    lines = re.findall(r"^(WORKDIR|ENV|COPY) (.+)$", (ROOT / "Dockerfile").read_text(), flags=re.M)
    image = lambda path: str(tmp_path / path.lstrip("/"))
    workdir = next(value for word, value in lines if word == "WORKDIR")
    assert ("COPY", ". .") in lines  # the repository goes into the work folder
    shutil.copytree(ROOT / "tslib", Path(image(workdir)) / "tslib")
    path = [value for word, line in lines if word == "ENV" for value in re.findall(r"(?:^|\s)PYTHONPATH[= ](\S+)", line)][-1]  # the last counts
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(image(part) for part in path.split(":") if part.startswith("/"))}
    done = subprocess.run([sys.executable, "-c", "import tslib; print(tslib.__file__)"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert Path(done.stdout.strip()) == Path(image(workdir)) / "tslib" / "__init__.py"


def pins(name):
    return dict(re.findall(r"^([\w-]+)==([\w.]+)", (ROOT / name).read_text(), flags=re.M))


ASKED = {  # what the pinned packages that this suite does not install ask for, from PyPI
    ("timesfm", "3.0.2"): ">=3.10", ("jax", "0.8.1"): ">=3.11", ("tirex-ts", "1.3.0"): ">=3.11", ("chronos-forecasting", "2.2.1"): ">=3.10",
    ("jaxtyping", "0.3.4"): ">=3.10"}


def test_the_python_the_pages_name_is_the_one_the_pinned_requirements_install_on():
    from importlib import metadata
    pages = {"tutorial/TimesNet_tutorial.ipynb": r"Install Python (3\.\d+)", "docs/research/index.md": r"python=(3\.\d+)", "requirements.txt": r"Python (3\.\d+)"}
    assert {name: re.findall(pattern, (ROOT / name).read_text()) for name, pattern in pages.items()} == dict.fromkeys(pages, ["3.11"])
    pinned = pins("requirements.txt")
    installed = {(name, version): metadata.metadata(name)["Requires-Python"] for name, version in pinned.items()
                 if pins("requirements-test.txt").get(name) == version == metadata.version(name)}
    assert {"numpy", "scipy", "pandas"} <= {name for name, _ in installed} and set(ASKED) <= set(pinned.items())
    fits = lambda python: all(SpecifierSet(asked or "").contains(python) for asked in (ASKED | installed).values())
    assert [python for python in PYTHONS if fits(python)] == ["3.11", "3.12", "3.13"]
    assert "Python 3.11 to 3.13" in (ROOT / "requirements.txt").read_text() and "Python 3.11, 3.12 or 3.13" in (ROOT / "docs/research/index.md").read_text()


@pytest.mark.parametrize("name, broken, works", [
    ("timesfm", ["1.2.9", "1.3.0"], "3.0.2"),  # TimesFM_2p5_200M_torch and ForecastConfig came with 2.0.0 (the wheels on PyPI)
    ("transformers", ["3.5.1", "4.39.3", "5.0.0", "5.27.1"], "4.57.3")])  # TimeMoE and Sundial fail on 4.39.3 and forecast NaN on 5.27.1
def test_the_pretrained_models_get_a_version_they_run_on(name, broken, works):
    import tomllib
    extra, = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"][name]
    for asked in (Requirement(extra).specifier, SpecifierSet(f"=={pins('requirements.txt')[name]}")):
        assert works in asked and not [version for version in broken if version in asked]


@pytest.mark.parametrize("python", PYTHONS)
@pytest.mark.parametrize("name, broken", [("torch", ["1.12.1", "1.13.1", "2.2.2"]), ("einops", ["0.4.1"])])
def test_the_package_asks_for_versions_it_works_with_and_says_so(name, broken, python):
    """The oldest versions are run by CI (job install); below them, with the newest NumPy pip installs beside them:
    PyTorch 1.12 cannot read a checkpoint with weights_only, 2.2 and older are built for NumPy 1, einops 0.4 has no einsum."""
    import tomllib
    rules = map(Requirement, tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    needed = next(rule.specifier for rule in rules if rule.name == name and applies(rule, python))
    assert not [version for version in broken if version in needed]
    oldest = next(rule.version for rule in needed if rule.operator == ">=")
    assert f"{name}=={oldest}.0" in (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    pages = {"README.md": "PyTorch {} or newer", "docs/use/index.md": "PyTorch {} or newer", "README_zh.md": "PyTorch {} 或更高版本"}
    assert name != "torch" or all(words.format(oldest) in (ROOT / page).read_text() for page, words in pages.items())


def test_ci_lets_pip_find_the_core_dependencies_itself_on_the_oldest_and_a_new_python():
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    job = workflow[workflow.index("  install:"):workflow.index("  docs:")]
    bare = re.findall(r'\{python-version: "(3\.\d+)"\}', job)  # entries that pin nothing
    assert bare == ["3.10", "3.12"] and " . ${{ matrix.pins }}" in job and "install_check.py\" ${{ matrix.pins }}" in job
    assert set(re.findall(r"pip install (.*)", job)) == {"--extra-index-url https://download.pytorch.org/whl/cpu . ${{ matrix.pins }}"}
