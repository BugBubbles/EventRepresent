from pathlib import Path
import subprocess

import pytest
import yaml

from models.event_depth import build_backbone
from scripts.run_mvsec_10k_vs_random import (
    CONFIGS,
    assert_pair_is_controlled,
    checkpoint_step,
    compare_metrics,
    make_training_jobs,
    parse_args,
    parse_gpu_ids,
    ProtocolPlan,
    TrainingJob,
    run_training_jobs_parallel,
)


def _read(path):
    return yaml.safe_load(Path(path).read_text())


def test_ablation_pairs_change_only_encoder_source():
    for pretrained_path, random_path in CONFIGS.values():
        pretrained = _read(pretrained_path)
        random_cfg = _read(random_path)
        assert_pair_is_controlled(pretrained, random_cfg)
        assert pretrained["training"]["seed"] == random_cfg["training"]["seed"] == 3407
        for key in (
            "encoder_initialization_seed",
            "adapter_initialization_seed",
            "dpt_initialization_seed",
        ):
            assert pretrained["depth"][key] == random_cfg["depth"][key]


def test_included_10k_checkpoint_matches_current_m_backbone():
    checkpoint = Path("pretrained/tespec_m_10k_best.ckpt")
    if not checkpoint.is_file():
        pytest.skip("optional TESPEC 10k checkpoint is not bundled in this source archive")
    assert checkpoint_step(checkpoint) == 10_000
    backbone_cfg = _read("configs/backbone_m.yaml")
    backbone, neck = build_backbone(
        backbone_cfg,
        str(checkpoint),
        frozen=False,
        pretrained_components=("backbone", "neck"),
        initialization_seed=3407,
    )
    assert sum(parameter.numel() for parameter in backbone.parameters()) > 0
    assert sum(parameter.numel() for parameter in neck.parameters()) > 0


def test_metric_comparison_uses_correct_direction():
    rows = compare_metrics(
        {"rmse": 4.0, "abs_rel": 0.2, "delta1": 0.7},
        {"rmse": 5.0, "abs_rel": 0.25, "delta1": 0.6},
    )
    by_name = {row["metric"]: row for row in rows}
    assert by_name["rmse"]["winner"] == "pretrained_10k"
    assert by_name["abs_rel"]["winner"] == "pretrained_10k"
    assert by_name["delta1"]["winner"] == "pretrained_10k"
    assert by_name["rmse"]["relative_improvement_percent"] == 20.0


def test_four_way_parallel_job_mapping_and_launch(monkeypatch):
    plans = [
        ProtocolPlan(
            protocol="finetune",
            run_dirs={},
            commands={
                "pretrained_10k": ["python", "train.py", "finetune_pretrained"],
                "random": ["python", "train.py", "finetune_random"],
            },
        ),
        ProtocolPlan(
            protocol="probe",
            run_dirs={},
            commands={
                "pretrained_10k": ["python", "train.py", "probe_pretrained"],
                "random": ["python", "train.py", "probe_random"],
            },
        ),
    ]
    jobs = make_training_jobs(plans, ["2", "3", "6", "7"])
    assert [(job.label, job.gpu) for job in jobs] == [
        ("finetune/pretrained_10k", "2"),
        ("finetune/random", "3"),
        ("probe/pretrained_10k", "6"),
        ("probe/random", "7"),
    ]

    spawned = []

    class FakeProcess:
        def __init__(self, command, cwd, env):
            self.command = command
            self.env = env
            self.return_code = None
            spawned.append(self)

        def poll(self):
            # This assertion locks in the important concurrency invariant: all
            # four processes must be spawned before the runner waits/polls any.
            assert len(spawned) == 4
            if self.return_code is None:
                self.return_code = 0
            return self.return_code

        def terminate(self):
            self.return_code = -15

        def wait(self, timeout=None):
            if self.return_code is None:
                self.return_code = 0
            return self.return_code

        def kill(self):
            self.return_code = -9

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    run_training_jobs_parallel(jobs)
    assert [process.env["CUDA_VISIBLE_DEVICES"] for process in spawned] == ["2", "3", "6", "7"]



def test_parallel_runner_terminates_other_jobs_after_failure(monkeypatch):
    jobs = [
        TrainingJob("integration", "fails", "0", ["false"]),
        TrainingJob("integration", "running", "1", ["sleep", "10"]),
    ]
    spawned = []

    class FakeProcess:
        def __init__(self, command, cwd, env):
            self.command = command
            self.return_code = None
            self.terminated = False
            self.index = len(spawned)
            spawned.append(self)

        def poll(self):
            assert len(spawned) == 2
            if self.index == 0:
                return 7
            return self.return_code

        def terminate(self):
            self.terminated = True
            self.return_code = -15

        def wait(self, timeout=None):
            return self.return_code

        def kill(self):
            self.return_code = -9

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_training_jobs_parallel(jobs)
    assert error.value.returncode == 7
    assert spawned[1].terminated is True


def test_parallel_runner_defaults_to_both_and_requires_distinct_gpus(monkeypatch):
    assert parse_args([]).protocol == "both"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert parse_gpu_ids(None) == ["4", "5", "6", "7"]
    with pytest.raises(ValueError, match="distinct"):
        parse_gpu_ids("0,0,1,2")

    plan = ProtocolPlan(
        protocol="finetune",
        run_dirs={},
        commands={"pretrained_10k": ["a"], "random": ["b"]},
    )
    with pytest.raises(ValueError, match="2 concurrent training jobs"):
        make_training_jobs([plan], ["0"])
