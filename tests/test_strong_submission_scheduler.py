from __future__ import annotations

from pathlib import Path

from scripts.run_strong_submission_suite import Task, command_for_task, parse_args


def test_smoke_command_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        ["run_strong_submission_suite.py", "--smoke", "--dry-run", "--results-root", str(tmp_path)],
    )
    args = parse_args()
    task = Task(
        dataset="cifar10",
        partition="iid",
        method="spikebypass",
        protocol="single",
        scale=1.0,
        seed=1,
    )
    cmd = command_for_task(task, args, Path(tmp_path) / "run")
    assert "main_unlearning_measure_cifar10.py" in cmd
    assert "--forget_classes" in cmd
    assert "--run_dir" in cmd
