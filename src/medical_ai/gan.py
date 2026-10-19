"""Unconditional 64x64 MRI GAN experiments and descriptive sample auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import (
    complete_run,
    device_for,
    require_complete_run,
    seed_everything,
    sha256_file,
    start_run,
    write_json,
)
from .data import load_mri_manifest, stratified_subset
from .models import Discriminator, Generator, ImageDataset
from .workflows import copy_manifest, make_loader


def init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        weight = getattr(module, "weight_orig", module.weight)
        nn.init.normal_(weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def save_grid(images, path, columns=5, titles=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(images)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.1, rows * 2.1), squeeze=False)
    for index, ax in enumerate(axes.flat):
        if index < count:
            image = images[index].detach().cpu().permute(1, 2, 0).numpy()
            ax.imshow(np.clip((image + 1) / 2, 0, 1))
            if titles:
                ax.set_title(titles[index], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_gan(
    data_dir,
    splits,
    out,
    seed=42,
    epochs=30,
    batch_size=64,
    max_images=3000,
    latent_dim=100,
    lr=2e-4,
    noise_std=0.05,
    device="auto",
) -> dict:
    if epochs < 1 or latent_dim < 1 or noise_std < 0:
        raise ValueError("epochs/latent_dim must be positive and noise_std must be nonnegative.")
    seed_everything(seed)
    target = device_for(device)
    manifest = load_mri_manifest(data_dir, splits)
    selected = stratified_subset(manifest[manifest["split"] == "train"], max_images, seed)
    config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_images": max_images,
        "latent_dim": latent_dim,
        "lr": lr,
        "initial_noise_std": noise_std,
        "real_target": 0.9,
        "fake_target": 0.0,
        "generator_target": 1.0,
        "architecture": "Upsample+Conv2d generator; spectral-normalized discriminator with logits",
        "conditional": False,
        "checkpoint_selection": "last_epoch; no quantitative quality selection",
    }
    output = start_run(
        out,
        {
            "task": "gan",
            "model": "upsample_conv_gan",
            "config": config,
            "splits_sha256": sha256_file(splits),
            "quality_evaluated": False,
        },
    )
    copy_manifest(splits, output)
    selected.to_csv(output / "gan_train.csv", index=False)
    loader = make_loader(ImageDataset(selected, data_dir, gan=True), batch_size, True, seed)
    generator, discriminator = Generator(latent_dim).to(target), Discriminator().to(target)
    generator.apply(init_weights)
    discriminator.apply(init_weights)
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    schedule_g = torch.optim.lr_scheduler.StepLR(opt_g, step_size=max(epochs // 2, 1), gamma=0.5)
    schedule_d = torch.optim.lr_scheduler.StepLR(opt_d, step_size=max(epochs // 2, 1), gamma=0.5)
    loss_fn = nn.BCEWithLogitsLoss()
    fixed_noise = torch.randn(20, latent_dim, generator=torch.Generator().manual_seed(seed + 1)).to(target)
    history = []
    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        sum_g = sum_d = count = 0
        sigma = noise_std * max(0.0, 1 - (epoch - 1) / max(epochs - 1, 1))
        for batch in loader:
            real = batch["image"].to(target)
            size = len(real)
            fake = generator(torch.randn(size, latent_dim, device=target))
            discriminator.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            noisy_real = real + sigma * torch.randn_like(real)
            noisy_fake = fake.detach() + sigma * torch.randn_like(fake)
            loss_d = (
                loss_fn(discriminator(noisy_real), torch.full((size, 1), 0.9, device=target))
                + loss_fn(discriminator(noisy_fake), torch.zeros(size, 1, device=target))
            ) / 2
            loss_d.backward()
            opt_d.step()
            discriminator.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            loss_g = loss_fn(
                discriminator(fake + sigma * torch.randn_like(fake)), torch.ones(size, 1, device=target)
            )
            loss_g.backward()
            opt_g.step()
            if not torch.isfinite(loss_g) or not torch.isfinite(loss_d):
                raise ValueError("GAN training produced a nonfinite loss.")
            sum_g += loss_g.item() * size
            sum_d += loss_d.item() * size
            count += size
        history.append(
            {
                "epoch": epoch,
                "generator_loss": sum_g / count,
                "discriminator_loss": sum_d / count,
                "noise_std": sigma,
                "lr": opt_g.param_groups[0]["lr"],
            }
        )
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        generator.eval()
        with torch.inference_mode():
            save_grid(generator(fixed_noise), output / f"fixed_samples_epoch_{epoch:03d}.png")
        schedule_g.step()
        schedule_d.step()
        print(
            f"epoch={epoch} generator_loss={sum_g / count:.4f} discriminator_loss={sum_d / count:.4f}",
            flush=True,
        )
    torch.save(generator.cpu().state_dict(), output / "generator.pt")
    torch.save(discriminator.cpu().state_dict(), output / "discriminator.pt")
    torch.save(fixed_noise.cpu(), output / "fixed_noise.pt")
    report = {
        "training_samples": len(selected),
        "training_class_counts": selected["label"].value_counts().to_dict(),
        "quality_evaluated": False,
        "privacy_guarantee_evaluated": False,
        "note": "Loss curves and sample grids do not prove anatomical validity, privacy or absence of mode collapse.",
    }
    write_json(output / "training_summary.json", report)
    complete_run(
        output,
        {
            "generator_sha256": sha256_file(output / "generator.pt"),
            "gan_train_sha256": sha256_file(output / "gan_train.csv"),
        },
    )
    return report


def audit_gan(run_dir, data_dir, samples=20, device="auto") -> dict:
    if samples < 2 or samples > 100:
        raise ValueError("Use between 2 and 100 generated audit samples.")
    run = Path(run_dir)
    meta = require_complete_run(run, "gan")
    if sha256_file(run / "generator.pt") != meta["generator_sha256"]:
        raise ValueError("Generator checksum mismatch.")
    if (
        sha256_file(run / "splits.csv") != meta["splits_sha256"]
        or sha256_file(run / "gan_train.csv") != meta["gan_train_sha256"]
    ):
        raise ValueError("GAN training manifest checksum mismatch.")
    frame = load_mri_manifest(data_dir, run / "splits.csv")
    selected = pd.read_csv(run / "gan_train.csv", dtype=str)
    if not set(selected["relative_path"]).issubset(set(frame[frame["split"] == "train"]["relative_path"])):
        raise ValueError("GAN sample audit must use its original training images.")
    target = device_for(device)
    seed_everything(meta["config"]["seed"] + 2)
    generator = Generator(meta["config"]["latent_dim"]).to(target).eval()
    generator.load_state_dict(torch.load(run / "generator.pt", map_location=target, weights_only=True))
    dataset = ImageDataset(selected, data_dir, gan=True)
    with torch.inference_mode():
        generated = generator(torch.randn(samples, meta["config"]["latent_dim"], device=target)).cpu()
        # Low-resolution RGB L2 is a descriptive similarity check, not a semantic/privacy metric.
        real_features = torch.cat(
            [
                torch.nn.functional.adaptive_avg_pool2d(batch["image"], (16, 16)).flatten(1)
                for batch in make_loader(dataset, 64)
            ]
        )
        generated_features = torch.nn.functional.adaptive_avg_pool2d(generated, (16, 16)).flatten(1)
        distances = torch.cdist(generated_features, real_features) / np.sqrt(real_features.shape[1])
        best_distance, indices = distances.min(dim=1)
        pairwise = torch.pdist(generated_features) / np.sqrt(real_features.shape[1])
    rows = [
        {
            "generated_index": i,
            "nearest_training_path": selected.iloc[index]["relative_path"],
            "pooled_rgb_rmse": float(best_distance[i]),
        }
        for i, index in enumerate(indices.tolist())
    ]
    pd.DataFrame(rows).to_csv(run / "nearest_training_neighbors.csv", index=False)
    comparison, titles = [], []
    for i, index in enumerate(indices.tolist()):
        comparison.extend([generated[i], dataset[index]["image"]])
        titles.extend([f"Generated {i + 1}", "Nearest training image"])
    save_grid(comparison, run / "nearest_training_neighbors.png", columns=4, titles=titles)
    report = {
        "generated_samples": samples,
        "feature_space": "RGB average-pooled to 16x16",
        "mean_nearest_training_rmse": float(best_distance.mean()),
        "mean_pairwise_generated_rmse": float(pairwise.mean()),
        "limitations": "A small-sample similarity audit cannot establish privacy, clinical realism or absence of mode collapse.",
    }
    write_json(run / "sample_audit.json", report)
    return report
