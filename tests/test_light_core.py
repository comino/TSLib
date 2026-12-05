"""Models, forecasts and local data need the package's dependencies only (pyproject.toml); the rest is imported on use."""
import json
import subprocess
import sys
from pathlib import Path

from tests.test_forecast import FORECASTERS, SETTINGS, SMALL
from tests.test_models_train import data_dir  # noqa: F401  (the tiny CSV)

ROOT = Path(__file__).resolve().parent.parent
OPTIONAL = ["reformer_pytorch", "local_attention", "matplotlib", "pywt", "sktime", "patoolib", "huggingface_hub",
            "datasets", "transformers", "tqdm", "mamba_ssm", "statsmodels", "chronos", "tirex", "timesfm", "uni2ts",
            "gluonts", "lightning", "hydra", "jax", "jaxtyping", "orjson", "tensorboard", "dotenv"]  # requirements.txt
NEEDS_PACKAGE = {"Reformer": "reformer_pytorch", "WPMixer": "pywt"}


def without_optional_packages(code, *args):
    block = f"import sys\nfor name in {OPTIONAL}:\n    sys.modules[name] = None  # an import of it now fails\n"
    done = subprocess.run([sys.executable, "-c", block + code, *args], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def test_models_forecast_without_optional_packages_or_name_the_one_they_need():
    out = without_optional_packages("""
import json, torch
from tslib import build_model, forecast
models, small, settings, failed = json.loads(sys.argv[1]), json.loads(sys.argv[2]), json.loads(sys.argv[3]), {}
for name in models:
    kwargs = {**small, **settings.get(name, {})}
    try:
        forecast(build_model(name, **kwargs), torch.randn(2, 96, kwargs["enc_in"]), torch.zeros(2, 96, 4),
                 torch.zeros(2, kwargs["label_len"] + 24, 4))
    except ImportError as error:
        failed[name] = str(error)
print("RESULT" + json.dumps(failed))
""", json.dumps(FORECASTERS), json.dumps(SMALL), json.dumps(SETTINGS))
    failed = json.loads(out.split("RESULT")[1])
    assert set(failed) == set(NEEDS_PACKAGE)
    assert all(package in failed[name] for name, package in NEEDS_PACKAGE.items())


def test_a_local_csv_loads_and_the_experiment_imports_without_optional_packages(data_dir):  # noqa: F811
    out = without_optional_packages("""
from tslib import default_args
from tslib.data_provider.data_factory import data_provider
import tslib.exp.exp_long_term_forecasting
args = default_args(data="custom", root_path=sys.argv[1], data_path="tiny.csv", target="x2", seq_len=96, label_len=48,
                    pred_len=24, batch_size=16, num_workers=0)
data, loader = data_provider(args, "train")
print("RESULT", len(data), next(iter(loader))[0].shape)
""", str(data_dir))
    assert "RESULT" in out and "torch.Size([16, 96, 3])" in out
