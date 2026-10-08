#!/usr/bin/env python3
"""Train F4 with separate Efficient-KAN activation and entropy penalties."""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps
from torch import nn
from torch.autograd import Variable
from torch.utils.data import DataLoader
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    parser.add_argument(
        "--eval-at-final",
        action="store_true",
        help="also evaluate and save a checkpoint at the final short-screen epoch",
    )
    args = parser.parse_args()
    sys.path.insert(0, str((args.repo / "pan-sharpening").resolve()))

    from utils.config import get_config
    import utils.utils as official_utils

    cfg = get_config(str(args.config.resolve()))

    # Keep the upstream PIL bicubic degradation while making its optional
    # geometric augmentation safe.  The upstream 180-degree branch assigns
    # ``pan_image.rotate(180)`` to ``bms_image`` by mistake, contaminating the
    # MS input with PAN.  Patch only that augmentation function for this
    # process; LRMS/BMS creation remains the original PIL bicubic path.
    if bool(cfg["data"].get("data_augmentation", False)):
        from data import dataset as official_dataset

        def safe_augment(ms_image, lms_image, pan_image, bms_image, flip_h=True, rot=True):
            info = {"flip_h": False, "flip_v": False, "trans": False}
            if random.random() < 0.5 and flip_h:
                ms_image = ImageOps.mirror(ms_image)
                lms_image = ImageOps.mirror(lms_image)
                pan_image = ImageOps.mirror(pan_image)
                bms_image = ImageOps.mirror(bms_image)
                info["flip_h"] = True
            if rot:
                if random.random() < 0.5:
                    ms_image = ImageOps.flip(ms_image)
                    lms_image = ImageOps.flip(lms_image)
                    pan_image = ImageOps.flip(pan_image)
                    bms_image = ImageOps.flip(bms_image)
                    info["flip_v"] = True
                quarter_turns = random.randrange(4)
                if quarter_turns:
                    angle = 90 * quarter_turns
                    ms_image = ms_image.rotate(angle)
                    lms_image = lms_image.rotate(angle)
                    pan_image = pan_image.rotate(angle)
                    bms_image = bms_image.rotate(angle)
                    info["trans"] = True
            return ms_image, lms_image, pan_image, bms_image, info

        official_dataset.augment = safe_augment

    # The upstream optimizer factory supports ADAM/SGD/RMSprop only.  Add a
    # process-local AdamW option without editing the vendored Pan-Mamba code.
    if str(cfg["schedule"]["optimizer"]).upper() == "ADAMW":
        def make_adamw(_opt_type, optimizer_cfg, parameters):
            schedule = optimizer_cfg["schedule"]
            return torch.optim.AdamW(
                parameters,
                lr=float(schedule["lr"]),
                betas=(float(schedule["beta1"]), float(schedule["beta2"])),
                eps=float(schedule["epsilon"]),
                weight_decay=float(schedule.get("weight_dency", 0.0)),
            )

        official_utils.maek_optimizer = make_adamw
    if bool(cfg.get("deterministic", False)):
        # Upstream seeds inside check_gpu(), after the network has already been
        # constructed.  Seed here so initialization and the complete training
        # trajectory are reproducible for controlled ablations.
        seed = int(cfg["seed"])
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    log_root = Path(cfg["log_dir"]).resolve()

    def write_text(run_name: str, filename: str, value: object) -> None:
        run_dir = log_root / str(run_name)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / filename).open("a", encoding="utf-8") as handle:
            handle.write(f"{value}\n")

    official_utils.save_config = lambda run_name, value: write_text(
        run_name, "records.txt", value
    )
    official_utils.save_net_config = lambda run_name, value: write_text(
        run_name, "net.txt", value
    )

    from solver.unisolver import Solver as UpstreamSolver
    from solver import unisolver as upstream

    class RegularizedSolver(UpstreamSolver):
        def __init__(self, config):
            super().__init__(config)
            # The released Pan-Mamba loader always uses a fixed sample order.
            # Make the order an explicit experiment option while leaving the
            # historical default unchanged.  Validation/test loaders remain
            # deterministic and ordered in all cases.
            if bool(config.get("train_shuffle", False)):
                self.train_loader = DataLoader(
                    self.train_dataset,
                    config["data"]["batch_size"],
                    shuffle=True,
                    num_workers=self.num_workers,
                )
            initial_state_path = config.get("initial_state_path")
            if initial_state_path:
                initial_payload = torch.load(
                    str(Path(initial_state_path).resolve()),
                    map_location="cpu",
                    weights_only=False,
                )
                if initial_payload.get("algorithm") != config["algorithm"]:
                    raise ValueError(
                        "initial-state algorithm does not match the configured model"
                    )
                self.model.load_state_dict(initial_payload["net"], strict=True)
            if bool(config.get("deterministic", False)):
                # Efficient-KAN initializes spline coefficients through a
                # least-squares solve whose last bits may vary across BLAS
                # executions. Preserve the exact starting point for replay.
                initial_path = Path(config["checkpoint"]) / (
                    f"initial_state_seed{int(config['seed'])}.pth"
                )
                torch.save(
                    {
                        "seed": int(config["seed"]),
                        "algorithm": config["algorithm"],
                        "net": self.model.state_dict(),
                    },
                    initial_path,
                )
            schedule = self.cfg["schedule"]
            if str(schedule.get("scheduler", "")).upper() == "COSINE":
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=self.nEpochs,
                    eta_min=float(schedule.get("min_lr", 0.0)),
                )
            elif str(schedule.get("scheduler", "")).upper() == "CONSTANT":
                # Keep the fine-tuning LR fixed while retaining the upstream
                # training loop's unconditional scheduler.step() call.
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer, lr_lambda=lambda _epoch: 1.0
                )
            elif str(schedule.get("scheduler", "")).upper() == "LINEAR_WARMUP":
                # The optimizer's configured LR is the warmup target. LambdaLR
                # applies lambda(0) immediately, so the first training epoch
                # uses warmup_start_lr and the final warmup epoch reaches the
                # configured target LR exactly.
                target_lr = float(schedule["lr"])
                start_lr = float(schedule["warmup_start_lr"])
                warmup_epochs = int(schedule.get("warmup_epochs", self.nEpochs))
                if target_lr <= 0 or start_lr <= 0:
                    raise ValueError("linear warmup learning rates must be positive")
                if warmup_epochs < 1:
                    raise ValueError("warmup_epochs must be at least one")

                def linear_warmup(epoch_index):
                    if warmup_epochs == 1:
                        return 1.0
                    progress = min(max(epoch_index, 0), warmup_epochs - 1) / (
                        warmup_epochs - 1
                    )
                    lr = start_lr + (target_lr - start_lr) * progress
                    return lr / target_lr

                self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer, lr_lambda=linear_warmup
                )
            elif str(schedule.get("scheduler", "")).upper() == "WARMUP_COSINE":
                # A conventional training-start warmup followed by cosine
                # decay.  Epoch 1 starts at warmup_start_lr, the final warmup
                # epoch reaches schedule.lr, and the final training epoch
                # reaches min_lr.
                target_lr = float(schedule["lr"])
                start_lr = float(schedule["warmup_start_lr"])
                min_lr = float(schedule.get("min_lr", 0.0))
                warmup_epochs = int(schedule["warmup_epochs"])
                if target_lr <= 0 or start_lr <= 0 or min_lr < 0:
                    raise ValueError("warmup-cosine learning rates are invalid")
                if not 1 <= warmup_epochs < self.nEpochs:
                    raise ValueError("warmup_epochs must be in [1, nEpochs)")
                cosine_steps = self.nEpochs - warmup_epochs

                def warmup_cosine(epoch_index):
                    if epoch_index < warmup_epochs:
                        if warmup_epochs == 1:
                            lr = target_lr
                        else:
                            progress = epoch_index / (warmup_epochs - 1)
                            lr = start_lr + (target_lr - start_lr) * progress
                    else:
                        progress = min(epoch_index - warmup_epochs, cosine_steps - 1)
                        progress /= max(cosine_steps - 1, 1)
                        cosine_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
                        lr = min_lr + (target_lr - min_lr) * cosine_scale
                    return lr / target_lr

                self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer, lr_lambda=warmup_cosine
                )
            self.kan_reg_activation = float(schedule["kan_reg_activation"])
            self.kan_reg_entropy = float(schedule["kan_reg_entropy"])
            self.kan_reg_reference_layers = int(
                schedule.get("kan_reg_reference_layers", 0)
            )
            self.kan_smoothness = float(schedule.get("kan_smoothness", 0.0))
            raw_band_weights = schedule.get("band_weights", [1.0, 1.0, 1.0, 1.0])
            if len(raw_band_weights) != 4:
                raise ValueError("band_weights must contain exactly four values")
            self.band_weights = tuple(float(value) for value in raw_band_weights)
            if min(self.band_weights) <= 0:
                raise ValueError("band_weights must be strictly positive")
            if bool(schedule.get("normalize_band_weights", True)):
                mean_weight = sum(self.band_weights) / len(self.band_weights)
                self.band_weights = tuple(
                    value / mean_weight for value in self.band_weights
                )
            raw_smooth_resolutions = schedule.get("kan_smooth_resolutions")
            self.kan_smooth_resolutions = (
                None
                if raw_smooth_resolutions in (None, "all")
                else tuple(int(value) for value in raw_smooth_resolutions)
            )
            if min(self.kan_reg_activation, self.kan_reg_entropy) < 0:
                raise ValueError("KAN regularization weights must be non-negative")
            if self.kan_smoothness < 0:
                raise ValueError("KAN smoothness weight must be non-negative")
            if self.kan_smoothness > 0:
                bare_model = (
                    self.model.module
                    if isinstance(self.model, nn.DataParallel)
                    else self.model
                )
                conditional_unet = getattr(bare_model, "conditional_unet", None)
                if conditional_unet is None or not hasattr(
                    conditional_unet, "kan_smoothness_loss"
                ):
                    raise ValueError(
                        "non-zero KAN smoothness requires a conditional U-Net "
                        "with selective smoothness support"
                    )
            allowed = {
                "panmamba_cnn_f4_kancab",
                "panmamba_cnn_f4_gdfn_kancab4_feature",
                "panmamba_cnn_hin4_f4_kancab",
                "panmamba_cnn_gdfn_kancab4_convfuse",
                "panmamba_cnn_gdfn4_convfuse",
                "panmamba_cnn_gdfn4_f4_kancab",
                "panmamba_cnn_gdfn4_kancab1_convfuse",
                "panmamba_cnn_gdfn4_kancab2_convfuse",
                "panmamba_cnn_gdfn8_kancab1_convfuse",
                "panmamba_cnn_gdfn8_kancab2_convfuse",
                "panmamba_cnn_gdfn8_kancab1_kan1m_gate",
                "panmamba_cnn_gdfn8_kancab1_mlp1m_gate",
                "panmamba_cnn_gdfn8_kancab1_kanlight_gate",
                "panmamba_cnn_gdfn8_kancab1_gppkan_refine",
                "panmamba_cnn_gdfn8_kancab1_local_kan_fusion",
                "panmamba_cnn_gdfn8_kancab1_cond_unet",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_kan_film",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_kan_compat",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_kan_ffn",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_film",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_compat",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_ffn",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_film_all",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_compat_all",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_film_compat_all",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_film_midlow",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite_kan_compat_midlow",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite4",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite4_kan_film16",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite4_kan_compat16",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_film8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_compat8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_wavelet_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint16_8_b4specialist",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_wavelet_kan_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_lowwide_kan_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_deca",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_decb",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_decc",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_decextreme",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_conddeca",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_conddecb",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_joint16_8_conddecc",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_full_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_film16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_film32_16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_compat16_8",
                "panmamba_cnn_hin8_kancab1_cond_unet_lite5_kan_compat16_8",
                "panmamba_cnn_hin8_kancab1_cond_unet_lite5",
                "panmamba_cnn_hin8_kancab1_cond_unet_lite5_kan_compat8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint32_16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint64_32_16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_kan_joint128_64_32_16_8",
                "panmamba_cnn_gdfn8_cond_unet_lite5_kan_joint16_8",
                "panmamba_cnn_gdfn8_convfuse",
                "panmamba_cnn_gdfn8_cond_unet_lite5_plain",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_plain",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_plain_kan_film16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_plain_kan_compat16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_plain_kan_joint16_8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_deep8",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_deep8_kan_film",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_lite5_deep8_kan_compat",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3_kan_film",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3_kan_compat",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3_4",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3_4_kan_film",
                "panmamba_cnn_gdfn8_kancab1_cond_unet_sparse3_4_kan_compat",
                "panmamba_cnn_abl9",
                "panmamba_cnn_f4_fca_low4_kancab",
                "panmamba_cnn_f4_fca_low8_kancab",
                "panmamba_cnn_f4_gdfn_kancab4_direct_patch_gate",
                "panmamba_cnn_gdfn_kancab4_convfuse_direct_patch_gate",
            }
            if self.cfg["algorithm"].lower() not in allowed:
                raise ValueError(f"unsupported regularized model: {self.cfg['algorithm']}")

        def train(self):
            with tqdm(
                total=len(self.train_loader),
                miniters=1,
                desc=f"Initial Training Epoch: [{self.epoch}/{self.nEpochs}]",
            ) as progress:
                totals = torch.zeros(5, device=f"cuda:{self.gpu_ids[0]}")
                for batch in self.train_loader:
                    ms, lms, pan, bms = map(Variable, batch[:4])
                    if self.cuda:
                        device = self.gpu_ids[0]
                        ms, lms, pan, bms = (
                            tensor.cuda(device) for tensor in (ms, lms, pan, bms)
                        )
                    self.optimizer.zero_grad()
                    self.model.train()
                    prediction = self.model(lms, bms, pan)
                    if self.band_weights == (1.0, 1.0, 1.0, 1.0):
                        reconstruction_sum = self.loss(prediction, ms)
                    else:
                        reconstruction_sum = sum(
                            weight
                            * self.loss(
                                prediction[:, index : index + 1],
                                ms[:, index : index + 1],
                            )
                            for index, weight in enumerate(self.band_weights)
                        ) / sum(self.band_weights)
                    reconstruction = reconstruction_sum / (
                        self.cfg["data"]["batch_size"] * 2
                    )
                    bare_model = (
                        self.model.module
                        if isinstance(self.model, nn.DataParallel)
                        else self.model
                    )
                    if hasattr(bare_model, "kan_regularization_terms"):
                        activation, entropy = bare_model.kan_regularization_terms()
                    else:
                        # Selective/lightweight model wrappers do not all expose
                        # a model-level aggregator. Fall back to every KANLinear
                        # so a non-zero configured penalty cannot silently become
                        # a no-op.
                        kan_terms = [
                            module.regularization_terms()
                            for module in bare_model.modules()
                            if module.__class__.__name__ == "KANLinear"
                        ]
                        if kan_terms:
                            activation = torch.stack(
                                [term[0] for term in kan_terms]
                            ).sum()
                            entropy = torch.stack(
                                [term[1] for term in kan_terms]
                            ).sum()
                        else:
                            activation = reconstruction.new_zeros(())
                            entropy = reconstruction.new_zeros(())
                    if hasattr(bare_model, "kan_regularization_layer_count"):
                        kan_layer_count = int(
                            bare_model.kan_regularization_layer_count()
                        )
                    else:
                        kan_layer_count = sum(
                            1
                            for module in bare_model.modules()
                            if module.__class__.__name__ == "KANLinear"
                        )
                    if kan_layer_count == 0 and (
                        self.kan_reg_activation > 0 or self.kan_reg_entropy > 0
                    ):
                        raise ValueError(
                            "non-zero KAN regularization was requested for a model "
                            "without KANLinear layers"
                        )
                    if self.kan_reg_reference_layers > 0 and kan_layer_count > 0:
                        reg_scale = self.kan_reg_reference_layers / kan_layer_count
                        activation = activation * reg_scale
                        entropy = entropy * reg_scale
                    conditional_unet = getattr(bare_model, "conditional_unet", None)
                    if conditional_unet is not None and hasattr(
                        conditional_unet, "kan_smoothness_loss"
                    ):
                        smoothness = conditional_unet.kan_smoothness_loss(
                            self.kan_smooth_resolutions
                        )
                    else:
                        smoothness = reconstruction.new_zeros(())
                    loss = (
                        reconstruction
                        + self.kan_reg_activation * activation
                        + self.kan_reg_entropy * entropy
                        + self.kan_smoothness * smoothness
                    )
                    totals += torch.stack(
                        [
                            loss.detach(), reconstruction.detach(), activation.detach(),
                            entropy.detach(), smoothness.detach(),
                        ]
                    )
                    progress.set_postfix_str(
                        "Total {:.5f} Recon {:.5f} Act {:.3f} Ent {:.3f} Smooth {:.6f}".format(
                            loss.item(), reconstruction.item(), activation.item(),
                            entropy.item(), smoothness.item()
                        )
                    )
                    progress.update()
                    loss.backward()
                    if self.cfg["schedule"]["gclip"] > 0:
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg["schedule"]["gclip"]
                        )
                    self.optimizer.step()

                torch.cuda.empty_cache()
                self.scheduler.step()
                total, recon, activation, entropy, smoothness = totals / len(self.train_loader)
                self.records["Loss"].append(total)
                self.writer.add_image("image1", ms[0], self.epoch)
                self.writer.add_image("image2", prediction[0], self.epoch)
                self.writer.add_image("image3", pan[0], self.epoch)
                upstream.save_config(
                    self.log_name,
                    "Initial Training Epoch {}: Loss={:.6f}, Reconstruction={:.6f}, "
                    "KANActivation={:.6f}, KANEntropy={:.6f}, KANSmoothness={:.8f}, "
                    "WeightedActivation={:.6f}, WeightedEntropy={:.6f}, "
                    "WeightedSmoothness={:.8f}".format(
                        self.epoch,
                        total.item(), recon.item(), activation.item(), entropy.item(),
                        smoothness.item(),
                        (self.kan_reg_activation * activation).item(),
                        (self.kan_reg_entropy * entropy).item(),
                        (self.kan_smoothness * smoothness).item(),
                    ),
                )
                self.writer.add_scalar("Loss_epoch", total, self.epoch)
                self.writer.add_scalar("Loss_reconstruction", recon, self.epoch)
                self.writer.add_scalar("KAN_regularization_activation", activation, self.epoch)
                self.writer.add_scalar("KAN_regularization_entropy", entropy, self.epoch)
                self.writer.add_scalar("KAN_regularization_smoothness", smoothness, self.epoch)

    torch.set_float32_matmul_precision("high")
    solver = RegularizedSolver(cfg)
    if args.stop_after_epoch is None:
        solver.run()
    else:
        if not 1 <= args.stop_after_epoch <= solver.nEpochs:
            raise ValueError("stop-after-epoch must be within the configured training budget")
        # Keep the configured cosine period; only cap execution of the loop.
        solver.check_gpu()
        if cfg["pretrain"]["pretrained"]:
            solver.check_pretrained()
        while solver.epoch <= args.stop_after_epoch:
            solver.train()
            if solver.epoch % 5 == 0 or (
                args.eval_at_final and solver.epoch == args.stop_after_epoch
            ):
                solver.eval()
                solver.save_checkpoint(epoch=solver.epoch)
            solver.epoch += 1
        print(f"Short screening completed at epoch {args.stop_after_epoch}; cosine budget remains {solver.nEpochs}.")


if __name__ == "__main__":
    main()
