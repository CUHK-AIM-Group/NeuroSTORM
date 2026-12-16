#!/usr/bin/env python
"""Evaluate Task5 HCP-YA checkpoints and aggregate Test accuracy."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
MODELS = ("NeuroSTORM", "BAnD", "BNT", "SwiFT", "BrainGNN")
SUFFIX = {"BAnD": ".pt"}
BRAINGNN_FILES = {
    1234: "seed1234_nc32_e253.ckpt",
    1235: "seed1235_nc32_e191.ckpt",
    1236: "seed1236_nc32_e89.ckpt",
    1237: "seed1237_nc32_e182.ckpt",
    1238: "seed1238_nc32_e120.ckpt",
}
CONFIG_PATH_KEYS = (
    "voxel_root", "fc_root", "band_clip_root",
    "checkpoint_root", "output_dir",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_yaml(path):
    try:
        import yaml
    except ImportError as error:  # pragma: no cover
        raise SystemExit("PyYAML is required: pip install pyyaml") from error
    path = Path(path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    for key in CONFIG_PATH_KEYS:
        if key not in config or config[key] is None:
            continue
        value = Path(config[key]).expanduser()
        if not value.is_absolute():
            value = path.parent / value
        config[key] = value.resolve()
    protocol = Path(config["protocol"]).expanduser()
    if not protocol.is_absolute():
        protocol = path.parent / protocol
    config["protocol"] = protocol.resolve()
    return config


def split_number():
    root = ROOT / "nas" / "splits" / "HCPTASK"
    files = sorted(root.glob("split_fixed_*.txt"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected one split_fixed_*.txt under {root}, found {len(files)}"
        )
    match = re.fullmatch(r"split_fixed_(\d+)\.txt", files[0].name)
    if not match:
        raise ValueError(f"Unexpected split filename: {files[0].name}")
    return int(match.group(1))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-config", type=Path,
        default=ROOT / "demo" / "task5_hcpya_config.yaml",
    )
    parser.add_argument("--model", choices=MODELS, default="NeuroSTORM")
    parser.add_argument("--budget", default="100pct")
    parser.add_argument(
        "--gpus", default="0",
        help="Comma-separated CUDA_VISIBLE_DEVICES values",
    )
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def resolve(args):
    config = load_yaml(args.data_config)
    protocol = read_json(config["protocol"])
    if args.output_dir is not None:
        config["output_dir"] = Path(args.output_dir).expanduser().resolve()
    return config, protocol


def checkpoint_relpath(model, budget, seed):
    suffix = SUFFIX.get(model, ".ckpt")
    if model == "BrainGNN":
        if budget != "100pct":
            raise ValueError("BrainGNN demo checkpoints only exist for 100pct")
        return (
            Path("BrainGNN_hcp") / "100pct_testmatch"
            / BRAINGNN_FILES[seed]
        )
    return Path(f"{model}_hcp") / budget / f"seed{seed}{suffix}"


def fetch_checkpoint(model, budget, seed, config):
    root = Path(config["checkpoint_root"]).expanduser().resolve()
    suffix = SUFFIX.get(model, ".ckpt")
    local = root / model / budget / f"seed{seed}{suffix}"
    relpath = checkpoint_relpath(model, budget, seed)
    cached = root / relpath
    if cached.is_file():
        return cached
    repo_id = config.get("repo_id")
    if not repo_id:
        return local

    from huggingface_hub import hf_hub_download

    revision = config.get("revision", "main")
    filename = f"task5/{relpath.as_posix()}"
    print(
        f"{model} {budget}: fetching {filename} from {repo_id}@{revision}",
        flush=True,
    )
    fetched = Path(hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        local_dir=str(root / ".hf"),
    )).resolve()
    cached.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fetched, cached)
    return cached


def data_path_for(model, config):
    if model in ("NeuroSTORM", "SwiFT"):
        key = "voxel_root"
    else:
        key = "fc_root"
    path = Path(config[key]).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Missing data directory {path}; set {key} "
            "in task5_hcpya_config.yaml"
        )
    return path


def common_args(image_path, config, protocol):
    split_num = split_number()
    return [
        "--dataset_name", "HCPTASK",
        "--downstream_task_id", "5",
        "--downstream_task_type", "classification",
        "--task_name", "state_classification",
        "--num_classes", str(len(protocol["class_names"])),
        "--dataset_split_num", str(split_num),
        "--limit_training_samples", "1.0",
        "--sequence_length", "40",
        "--img_size", "96", "96", "96", "40",
        "--stride_between_seq", "1",
        "--stride_within_seq", "1",
        "--num_sanity_val_steps", "0",
        "--enable_progress_bar", "False",
        "--enable_model_summary", "False",
        "--log_every_n_steps", "1",
        "--num_gpus", "1",
        "--num_nodes", "1",
        "--num_workers", "0",
        "--pin_memory", "True",
        "--precision", "32",
        "--image_path", str(image_path),
    ]


def append_hparam(command, hp, key, default=None):
    value = hp.get(key, default)
    if value is None:
        return
    command.append(f"--{key}")
    if isinstance(value, (list, tuple)):
        command.extend(
            "True" if item is True else "False" if item is False else str(item)
            for item in value
        )
    elif isinstance(value, bool):
        command.append("True" if value else "False")
    else:
        command.append(str(value))


def model_args(model, hp):
    backbone = dict(
        embed_dim=36, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        patch_size=[6, 6, 6, 1], window_size=[4, 4, 4, 4],
        first_window_size=[4, 4, 4, 4], c_multiplier=2,
    )
    if model == "NeuroSTORM":
        args = [
            "--model", "neurostorm", "--data_type", "voxel",
            "--optimizer", "AdamW", "--batch_size", "2", "--eval_batch_size", "2",
            "--accumulate_grad_batches", "1", "--last_layer_full_MSA", "True",
            "--attn_drop_rate", "0", "--tpt_strategy", "none",
            "--temporal_normalization", "zscore",
        ]
        options = dict(
            weight_decay=0.01, learning_rate=3e-5,
            clf_head_version="v4", **backbone,
        )
    elif model == "BNT":
        args = [
            "--model", "bnt", "--data_type", "fc_bnt", "--atlas_name", "cc200",
            "--fc_type", "correlation", "--num_rois", "190", "--batch_size", "32",
            "--eval_batch_size", "16", "--optimizer", "Adam",
        ]
        options = dict.fromkeys((
            "pooling_sizes", "do_pooling", "pos_encoding", "pos_embed_dim",
            "hidden_size", "dropout", "learning_rate", "weight_decay",
            "bnt_mixup_alpha",
        ))
    elif model == "SwiFT":
        args = [
            "--model", "swift", "--data_type", "voxel",
            "--last_layer_full_MSA", "True", "--clf_head_version", "v1",
            "--optimizer", "AdamW", "--batch_size", "2", "--eval_batch_size", "2",
            "--temporal_normalization", "zscore",
        ]
        options = dict(
            learning_rate=3e-5, weight_decay=1e-4,
            attn_drop_rate=0, **backbone,
        )
    elif model == "BrainGNN":
        args = [
            "--model", "braingnn", "--data_type", "fc_graph",
            "--atlas_name", "cc200", "--fc_type", "partial_correlation",
            "--num_rois", "190", "--optimizer", "Adam", "--batch_size", "32",
            "--eval_batch_size", "16", "--graph_use_configured_fc",
        ]
        options = dict(
            pooling_ratio=0.5, num_communities=16,
            dropout=0.6, learning_rate=1e-3, weight_decay=1e-4,
        )
    else:
        raise ValueError(f"Unsupported model: {model}")
    for key, default in options.items():
        append_hparam(args, hp, key, default)
    return args


def checkpoint_command(model, checkpoint, seed, out_dir, image_path,
                       config, protocol):
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    hp = payload.get("hyper_parameters", {}) if isinstance(payload, dict) else {}
    command = common_args(image_path, config, protocol) + model_args(model, hp)
    command += [
        "--seed", str(seed), "--project_name", out_dir.name,
        "--output_dir", str(out_dir), "--validate_only",
        "--test_ckpt_path", str(checkpoint),
    ]
    return [sys.executable, "-u", str(MAIN), *command]


def newest_prediction(eval_dir, split):
    candidates = sorted(
        eval_dir.glob(f"**/{split}_epoch_*.npz"),
        key=lambda path: path.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def evaluate_member(model, budget, seed, checkpoint, group_out,
                    image_path, gpu, config, protocol):
    run_name = f"seed{seed}"
    eval_dir = group_out / "runs" / run_name
    command = checkpoint_command(
        model, checkpoint, seed, eval_dir, image_path, config, protocol
    )
    print(
        f"[{model}] seed {seed}: {checkpoint.name}",
        flush=True,
    )

    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONUNBUFFERED="1",
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="4",
    )
    log = eval_dir / "eval.log"
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if process.returncode != 0:
        raise RuntimeError(
            f"{model} seed {seed} failed "
            f"(rc={process.returncode}); see {log}"
        )
    prediction = newest_prediction(eval_dir, "test")
    if prediction is None:
        raise FileNotFoundError(f"No Test predictions under {eval_dir}")

    with np.load(prediction, allow_pickle=True) as data:
        logits = np.asarray(data["logits"], dtype=np.float64)
        targets = np.asarray(data["targets"], dtype=np.int64).reshape(-1)
    if (
        len(targets) == 0
        or logits.ndim != 2
        or logits.shape[0] != len(targets)
        or logits.shape[1] != len(protocol["class_names"])
    ):
        raise ValueError(
            f"Unexpected Test prediction shape in {prediction}: "
            f"{logits.shape}, {targets.shape}"
        )
    correct = int((logits.argmax(axis=1) == targets).sum())
    accuracy = 100.0 * correct / len(targets)
    print(
        f"{model} {budget} seed {seed}: {accuracy:.2f}%",
        flush=True,
    )
    return accuracy


def run_model_group(model, budget, seeds, config, protocol,
                    gpus, output):
    image_path = data_path_for(model, config)
    group_out = output / f"{model}_{budget}"
    group_out.mkdir(parents=True, exist_ok=True)
    print(
        f"{model} {budget}: {len(seeds)} checkpoint(s), data={image_path}",
        flush=True,
    )

    accuracies = []
    for index, seed in enumerate(seeds):
        checkpoint = fetch_checkpoint(model, budget, seed, config)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {model} {budget} seed {seed} checkpoint: "
                f"{checkpoint}"
            )
        accuracies.append(evaluate_member(
            model, budget, seed, checkpoint, group_out,
            image_path, gpus[index % len(gpus)], config, protocol,
        ))

    mean = statistics.mean(accuracies)
    sd = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
    print(
        f"{model} {budget}: Test {mean:.2f} ± {sd:.2f}",
        flush=True,
    )


class ConditionClips(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        data = np.load(row["path"], mmap_mode="r")
        if data.ndim != 4 or data.shape[-1] < 1:
            raise ValueError(f"Unexpected condition-clip shape: {data.shape}")
        frames = np.arange(28) % data.shape[-1]
        clip = torch.from_numpy(np.array(data[..., frames], dtype=np.float64))
        clip = ((clip - 4032.9595) / 5278.9634).to(torch.float32)
        return clip.unsqueeze(0).contiguous(), int(row["label"])


def discover_band_clips(config, protocol):
    root = Path(config["band_clip_root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Missing BAnD condition-clip directory {root}; set "
            "band_clip_root in "
            "task5_hcpya_config.yaml"
        )
    labels = {
        name: index for index, name in enumerate(protocol["class_names"])
    }
    test_subjects = sorted({
        scan.split("_", 1)[0] for scan in protocol["test_scans"]
    })
    rows = []
    for person in test_subjects:
        subject_dir = root / person
        if not subject_dir.is_dir():
            raise FileNotFoundError(
                f"Missing BAnD subject directory for Test subject {person}: "
                f"{subject_dir}"
            )
        for task, label in labels.items():
            indexed = []
            for path in sorted(subject_dir.glob(f"{task}_*.npy")):
                suffix = path.stem[len(task) + 1:]
                if suffix.isdigit():
                    indexed.append((int(suffix), path))
            for clip_index, path in sorted(indexed):
                rows.append({
                    "subject": person,
                    "task": task,
                    "label": label,
                    "index": clip_index,
                    "path": str(path),
                })
    if not rows:
        raise FileNotFoundError(
            f"No BAnD condition clips found under {root} for Test subjects"
        )
    return rows


def run_band(budget, seeds, config, protocol, gpus):
    rows = discover_band_clips(config, protocol)
    clip_root = Path(config["band_clip_root"]).expanduser().resolve()
    print(
        f"BAnD {budget}: {len(seeds)} checkpoint(s), data={clip_root}",
        flush=True,
    )

    checkpoints = {}
    for seed in seeds:
        checkpoint = fetch_checkpoint("BAnD", budget, seed, config)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing BAnD {budget} seed {seed} checkpoint: {checkpoint}; "
                "set checkpoint_root or repo_id in config"
            )
        checkpoints[seed] = checkpoint

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from models.band_official import BAnD

    gpu = gpus[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BAnD(
        transformer_layers=1, max_sequence_length=127
    ).to(device).eval()

    workers = min(4, os.cpu_count() or 1)
    loader_params = {
        "batch_size": 2,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if workers > 0:
        loader_params.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    loader = DataLoader(ConditionClips(rows), **loader_params)

    accuracies = []

    for seed in seeds:
        checkpoint = checkpoints[seed]
        model.load_state_dict(
            torch.load(
                str(checkpoint), map_location="cpu", weights_only=True
            )
        )
        predicted = []
        targets = []
        with torch.inference_mode():
            for clips, labels in loader:
                outputs = model(clips.to(device, non_blocking=True))
                predicted.extend(outputs.argmax(dim=1).cpu().tolist())
                targets.extend(int(value) for value in labels)
        correct = sum(
            int(pred == target)
            for pred, target in zip(predicted, targets, strict=True)
        )
        accuracy = 100.0 * correct / len(targets)
        accuracies.append(accuracy)
        print(
            f"BAnD {budget} seed {seed}: {accuracy:.2f}%",
            flush=True,
        )

    mean = statistics.mean(accuracies)
    sd = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
    print(
        f"BAnD {budget}: Test {mean:.2f} ± {sd:.2f}%",
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    config, protocol = resolve(args)
    gpus = [item.strip() for item in str(args.gpus).split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one device")
    output = Path(config["output_dir"]).expanduser().resolve()
    model = args.model
    budget = args.budget
    if model != "BAnD":
        if not MAIN.is_file():
            raise FileNotFoundError(f"Original main.py not found: {MAIN}")
        split_number()
    if model == "BAnD":
        run_band(budget, protocol["seeds"], config, protocol, gpus)
    else:
        run_model_group(
            model, budget, protocol["seeds"],
            config, protocol, gpus, output,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
