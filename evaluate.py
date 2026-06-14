"""
Evaluate MeanFlow/iMF checkpoints with classifier-feature FashionMNIST-FID.
"""

import argparse
import importlib.util
import os
from pathlib import Path

import torch
from tqdm.auto import tqdm
from torchvision.utils import make_grid, save_image

from fashion_mnist_fid import (
    FEATURE_DIM,
    OutOfRangePixelStats,
    RunningFeatureStats,
    atomic_json_dump,
    calculate_frechet_distance,
    get_real_stats,
    load_classifier_checkpoint,
    sha256_file,
)
from meanflow import MeanFlow
from models.dit import MFDiT


def load_config(path):
    spec = importlib.util.spec_from_file_location("cfg", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--fid_classifier_ckpt",
        default="logs/fashion_mnist_fid/classifier.pt",
    )
    parser.add_argument(
        "--real_stats",
        default=None,
        help="Defaults to a classifier-hash-specific cache path",
    )
    parser.add_argument(
        "--rebuild_real_stats",
        action="store_true",
        help="Explicitly rebuild and atomically replace test10k real stats",
    )
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument(
        "--sample_steps",
        type=int,
        nargs="+",
        default=[1, 2, 4],
    )
    parser.add_argument(
        "--n_per_class_gen",
        type=int,
        default=10,
        help="Samples per class in each generation batch",
    )
    parser.add_argument("--grid_per_class", type=int, default=8)
    parser.add_argument("--real_batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cfg_scale", type=float, default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--no_fid", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def validate_args(args, num_classes):
    if not args.sample_steps:
        raise ValueError("At least one --sample_steps value is required")
    if any(step < 1 for step in args.sample_steps):
        raise ValueError("All sample steps must be at least 1")
    if len(set(args.sample_steps)) != len(args.sample_steps):
        raise ValueError("--sample_steps values must be unique")
    if args.grid_per_class < 1:
        raise ValueError("--grid_per_class must be at least 1")
    if args.n_per_class_gen < 1:
        raise ValueError("--n_per_class_gen must be at least 1")
    if args.no_fid and args.rebuild_real_stats:
        raise ValueError(
            "--rebuild_real_stats cannot be combined with --no_fid"
        )
    if args.num_samples < num_classes:
        raise ValueError("--num_samples must be at least the number of classes")
    if args.num_samples % num_classes != 0:
        raise ValueError(
            f"--num_samples must be divisible by {num_classes} "
            "for class-balanced evaluation"
        )


def validate_fashion_config(cfg):
    model_config = cfg["model"]
    expected = {
        "in_channels": 1,
        "input_size": 32,
        "num_classes": 10,
    }
    mismatches = {
        key: model_config.get(key)
        for key, value in expected.items()
        if model_config.get(key) != value
    }
    if mismatches:
        raise ValueError(
            "FashionMNIST-FID requires model config "
            f"{expected}, received mismatches {mismatches}"
        )


def effective_cfg_scale(meanflow):
    if not meanflow.use_cfg_w:
        return None
    if meanflow.cfg_w_fixed is not None:
        return meanflow.cfg_w_fixed
    low, high = meanflow.cfg_w_range
    return (low + high) / 2


def load_generation_model(args, cfg, device):
    model = MFDiT(**cfg["model"]).to(device)
    checkpoint = torch.load(
        args.ckpt, map_location=device, weights_only=False
    )
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    meanflow_config = dict(cfg["meanflow"])
    meanflow_config.update(
        channels=cfg["model"]["in_channels"],
        image_size=cfg["model"]["input_size"],
        num_classes=cfg["model"]["num_classes"],
    )
    if args.cfg_scale is not None:
        meanflow_config["cfg_scale"] = args.cfg_scale
    return model, MeanFlow(**meanflow_config)


def default_output_dir(args):
    checkpoint_path = Path(args.ckpt)
    checkpoint_dir = checkpoint_path.parent
    run_dir = checkpoint_dir.parent
    step_tag = "-".join(str(step) for step in args.sample_steps)
    tag = f"fashionfid_{checkpoint_path.stem}_s{step_tag}"
    if args.cfg_scale is not None:
        tag += f"_cfg{args.cfg_scale:g}"
    return run_dir / tag


def make_generator(device, seed):
    generator_device = device if device.type == "cuda" else "cpu"
    return torch.Generator(device=generator_device).manual_seed(seed)


@torch.inference_mode()
def save_sample_grids(
    model,
    meanflow,
    sample_steps,
    grid_per_class,
    seed,
    device,
    out_dir,
):
    classes = torch.arange(
        meanflow.num_classes, device=device, dtype=torch.long
    ).repeat(grid_per_class)
    generator = make_generator(device, seed)
    initial_noise = torch.randn(
        classes.shape[0],
        meanflow.channels,
        meanflow.image_size,
        meanflow.image_size,
        device=device,
        generator=generator,
    )
    for step in sample_steps:
        samples = meanflow.sample_from_noise(
            model=model,
            noise=initial_noise.clone(),
            classes=classes,
            sample_steps=step,
            clamp_output=True,
        )
        path = out_dir / f"grid_s{step}.png"
        save_image(
            make_grid(samples, nrow=meanflow.num_classes),
            path,
        )
        print(f">>> sample grid ({step}-step): {path}")


@torch.inference_mode()
def evaluate_step(
    model,
    meanflow,
    classifier,
    real_stats,
    sample_steps,
    num_samples,
    n_per_class_gen,
    seed,
    device,
):
    num_classes = meanflow.num_classes
    per_class_total = num_samples // num_classes
    generator = make_generator(device, seed)
    feature_stats = RunningFeatureStats(FEATURE_DIM, device="cpu")
    pixel_stats = OutOfRangePixelStats()
    class_counts = torch.zeros(num_classes, dtype=torch.long)

    progress = tqdm(
        total=num_samples,
        desc=f"FashionMNIST-FID {sample_steps}-step",
        unit="img",
        dynamic_ncols=True,
    )
    generated_per_class = 0
    while generated_per_class < per_class_total:
        current_per_class = min(
            n_per_class_gen, per_class_total - generated_per_class
        )
        classes = torch.arange(
            num_classes, device=device, dtype=torch.long
        ).repeat(current_per_class)
        initial_noise = torch.randn(
            classes.shape[0],
            meanflow.channels,
            meanflow.image_size,
            meanflow.image_size,
            device=device,
            generator=generator,
        )
        raw_samples = meanflow.sample_from_noise(
            model=model,
            noise=initial_noise,
            classes=classes,
            sample_steps=sample_steps,
            clamp_output=False,
        )
        pixel_stats.update(raw_samples)
        samples = raw_samples.clamp(0, 1).to(dtype=torch.float32)
        features = classifier.extract_features(samples)
        feature_stats.update(features)
        class_counts += torch.bincount(
            classes.cpu(), minlength=num_classes
        )
        generated_per_class += current_per_class
        progress.update(samples.shape[0])
    progress.close()

    expected_counts = torch.full((num_classes,), per_class_total)
    if not torch.equal(class_counts, expected_counts):
        raise RuntimeError(
            f"Generated class counts are not balanced: {class_counts.tolist()}"
        )
    fake_mu, fake_sigma = feature_stats.compute()
    fid = calculate_frechet_distance(
        real_stats["mu"].numpy(),
        real_stats["sigma"].numpy(),
        fake_mu.numpy(),
        fake_sigma.numpy(),
    )
    return {
        "num_samples": feature_stats.num_samples,
        "samples_per_class": per_class_total,
        "class_counts": class_counts.tolist(),
        **pixel_stats.compute(),
        "FashionMNIST-FID": fid,
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = load_config(args.config)
    validate_fashion_config(cfg)
    num_classes = cfg["model"]["num_classes"]
    validate_args(args, num_classes)
    model, meanflow = load_generation_model(args, cfg, device)

    out_dir = Path(args.out_dir) if args.out_dir else default_output_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    generation_checkpoint_hash = sha256_file(args.ckpt)

    print(f">>> device:             {device}")
    print(f">>> generation ckpt:    {args.ckpt}")
    print(f">>> generation SHA256:  {generation_checkpoint_hash}")
    print(f">>> mode:               {meanflow.mode}")
    print(f">>> sample steps:       {args.sample_steps}")
    print(f">>> effective CFG:      {effective_cfg_scale(meanflow)}")
    print(f">>> seed:               {args.seed}")
    print(f">>> output:             {out_dir}")

    classifier = classifier_metadata = classifier_hash = None
    real_stats = real_stats_path = real_stats_hash = None
    if not args.no_fid:
        classifier, classifier_metadata, classifier_hash = (
            load_classifier_checkpoint(args.fid_classifier_ckpt, device)
        )
        print(f">>> classifier ckpt:    {args.fid_classifier_ckpt}")
        print(f">>> classifier SHA256:  {classifier_hash}")
        print(
            f">>> classifier accuracy: "
            f"{classifier_metadata['test_accuracy']:.4%}"
        )
        real_stats, real_stats_path, real_stats_hash = get_real_stats(
            path=args.real_stats,
            model=classifier,
            classifier_metadata=classifier_metadata,
            classifier_hash=classifier_hash,
            data_root=cfg["data_root"],
            device=device,
            rebuild=args.rebuild_real_stats,
            batch_size=args.real_batch_size,
            num_workers=args.num_workers,
        )
        print(f">>> real stats:         {real_stats_path}")
        print(f">>> real stats SHA256:  {real_stats_hash}")

    save_sample_grids(
        model=model,
        meanflow=meanflow,
        sample_steps=args.sample_steps,
        grid_per_class=args.grid_per_class,
        seed=args.seed,
        device=device,
        out_dir=out_dir,
    )
    if args.no_fid:
        return

    identity = {
        "generation_checkpoint": os.path.abspath(args.ckpt),
        "generation_checkpoint_sha256": generation_checkpoint_hash,
        "mode": meanflow.mode,
        "cfg_scale": effective_cfg_scale(meanflow),
        "seed": args.seed,
        "classifier_checkpoint": os.path.abspath(
            args.fid_classifier_ckpt
        ),
        "classifier_checkpoint_sha256": classifier_hash,
        "classifier_test10k_accuracy": classifier_metadata[
            "test_accuracy"
        ],
        "real_stats": os.path.abspath(real_stats_path),
        "real_stats_sha256": real_stats_hash,
        "real_stats_num_samples": real_stats["metadata"]["num_samples"],
        "feature_version": classifier_metadata["feature_version"],
        "feature_dim": classifier_metadata["feature_dim"],
    }
    results = []
    for sample_steps in args.sample_steps:
        step_result = evaluate_step(
            model=model,
            meanflow=meanflow,
            classifier=classifier,
            real_stats=real_stats,
            sample_steps=sample_steps,
            num_samples=args.num_samples,
            n_per_class_gen=args.n_per_class_gen,
            seed=args.seed,
            device=device,
        )
        report = {
            **identity,
            "sample_steps": sample_steps,
            **step_result,
        }
        report_path = out_dir / f"fashionmnist_fid_s{sample_steps}.json"
        atomic_json_dump(report, report_path)
        results.append(report)
        print(
            f">>> {sample_steps}-step FashionMNIST-FID: "
            f"{step_result['FashionMNIST-FID']:.6f}"
        )
        print(
            f">>> {sample_steps}-step pre-clamp out-of-range ratio: "
            f"{step_result['pre_clamp_out_of_range_pixel_ratio']:.8%}"
        )
        print(f">>> report: {report_path}")

    combined_path = out_dir / "fashionmnist_fid_results.json"
    atomic_json_dump(
        {
            "shared_identity": identity,
            "sample_steps": args.sample_steps,
            "results": results,
        },
        combined_path,
    )
    print(f">>> combined report: {combined_path}")


if __name__ == "__main__":
    main()
