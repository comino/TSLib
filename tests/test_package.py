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


def test_the_image_imports_tslib_from_any_folder(tmp_path):
    """The folder layout of the Dockerfile, built here from its WORKDIR, ENV and COPY lines; the image itself is not built."""
    lines = re.findall(r"^(WORKDIR|ENV|COPY) (.+)$", (ROOT / "Dockerfile").read_text(), flags=re.M)
    image = lambda path: str(tmp_path / path.lstrip("/"))
    workdir = next(value for word, value in lines if word == "WORKDIR")
    assert ("COPY", ". .") in lines  # the repository goes into the work folder
    shutil.copytree(ROOT / "tslib", Path(image(workdir)) / "tslib")
    path = next(value for word, value in lines if word == "ENV" and value.startswith("PYTHONPATH=")).removeprefix("PYTHONPATH=")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(image(part) for part in path.split(":") if part.startswith("/"))}
    done = subprocess.run([sys.executable, "-c", "import tslib; print(tslib.__file__)"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().startswith(image(workdir))


def pins(name):
    return dict(re.findall(r"^([\w-]+)==([\w.]+)", (ROOT / name).read_text(), flags=re.M))


def test_the_python_the_pages_name_can_install_the_pinned_requirements():
    from importlib import metadata

    from packaging.specifiers import SpecifierSet
    pages = {name: re.findall(pattern, (ROOT / name).read_text()) for name, pattern in {
        "tutorial/TimesNet_tutorial.ipynb": r"Install Python (3\.\d+)", "docs/research/index.md": r"python=(3\.\d+)",
        "requirements.txt": r"Python (3\.\d+)"}.items()}
    asked = {name: metadata.metadata(name)["Requires-Python"] for name, version in pins("requirements.txt").items()
             if pins("requirements-test.txt").get(name) == version == metadata.version(name)}  # the pins this suite runs on
    assert {"numpy", "scipy", "pandas"} <= set(asked)
    assert not {(page, python, name) for page, named in pages.items() for python in named for name in asked
                if python not in SpecifierSet(asked[name] or "")}
    assert all(len(named) == 1 for named in pages.values()), pages


def test_the_package_asks_for_versions_it_works_with_and_says_so():
    """The oldest versions are run by CI (job install); below them, with the newest NumPy pip installs beside them:
    PyTorch 1.12 cannot read a checkpoint with weights_only, 2.2 and older are built for NumPy 1, einops 0.4 has no einsum."""
    import tomllib

    from packaging.requirements import Requirement
    needed = {rule.name: rule.specifier for rule in map(Requirement, tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])}
    assert not {("torch", version) for version in ("1.12.1", "1.13.1", "2.2.2") if version in needed["torch"]}
    assert "0.4.1" not in needed["einops"]
    oldest = {name: next(rule.version for rule in needed[name] if rule.operator == ">=") for name in ("torch", "einops")}
    assert all(version in needed[name] for name, version in pins("requirements-test.txt").items() if name == "einops")
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    assert f'torch: {oldest["torch"]}.0, einops: "=={oldest["einops"]}.0"' in workflow
    for page, words in {"README.md": "PyTorch {} or newer", "docs/use/index.md": "PyTorch {} or newer", "README_zh.md": "PyTorch {} 或更高版本"}.items():
        assert words.format(oldest["torch"]) in (ROOT / page).read_text(), page
