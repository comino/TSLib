"""Every run.py command in scripts/ passes only arguments run.py knows; argparse would stop the script otherwise."""
import re
from pathlib import Path

from run import build_parser

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
OPTIONS = [option for action in build_parser()._actions for option in action.option_strings]


def known(flag):
    return flag in OPTIONS or sum(option.startswith(flag) for option in OPTIONS) == 1  # argparse takes a unique prefix


def test_scripts_pass_only_arguments_run_py_knows():
    commands, unknown = 0, {}
    for script in sorted(SCRIPTS.rglob("*.sh")):
        for line in script.read_text().replace("\\\n", " ").splitlines():
            if "run.py" in line:
                commands += 1
                flags = sorted({flag for flag in re.findall(r"\s(--\w+)", line) if not known(flag)})
                if flags:
                    unknown[str(script.relative_to(SCRIPTS))] = flags
    assert commands > 1000  # the scan found the commands
    assert not unknown
