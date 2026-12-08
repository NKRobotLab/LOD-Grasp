#!/usr/bin/env python3

# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
"""Language-conditioned grasp evaluator used by LOD-Grasp."""


import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lod_grasp.dataset.dataset import MAPPING_ID2NAME, OBJECT_ID2NAME
from lod_grasp.utils.math_utils import matrix_to_rt
from lod_grasp.models.model_utils import (
    PointNetPlusPlus,
    SinusoidalPosEmb,
    load_pretrained_checkpoint_to_dict,
    offset2batch,
)
from lod_grasp.robot import get_gripper_info
from lod_grasp.utils.logging_config import get_logger
from lod_grasp.models.clip_text_encoder import TextEncoder


logger = get_logger(__name__)


SUPPORTED_LOD_LANGUAGE_MODES = {
    "clip_strict",
    "qwen_anchor",
    "clip_natural",
    "qwen_no_anchor",
    "qwen_no_feature_anchor",
}


def get_lod_language_mode():
    mode = (
        os.environ.get(
            "LODGRASP_LANGUAGE_MODE",
            os.environ.get("LOD_LANGUAGE_MODE", "qwen_anchor"),
        )
        .strip()
        .lower()
    )
    if mode not in SUPPORTED_LOD_LANGUAGE_MODES:
        raise ValueError(
            f"Unsupported LODGRASP_LANGUAGE_MODE/LOD_LANGUAGE_MODE={mode!r}. "
            f"Expected one of {sorted(SUPPORTED_LOD_LANGUAGE_MODES)}."
        )
    return mode


def env_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


class LODGraspEvaluator(nn.Module):
    """Neural network module for discriminating between good and bad grasps.

    This class implements a discriminator that evaluates the quality of generated grasps
    based on object geometry and grasp pose.

    Args:
        num_obs_dim (int): Dimension of observation features. Default: 512
        obs_backbone (str): Type of observation encoder backbone. Default: 'vit'
        grasp_repr (str): Grasp representation type. Default: 'r3_6d'
        grid_size (float): Grid size for point cloud processing. Default: 0.01
        sample_embed_dim (int): Dimension for grasp embeddings. Default: 512
        pose_repr (str): Type of pose representation. Default: False
        topk_ratio (float): Ratio of top grasps to consider. Default: 0.40
        checkpoint_object_encoder_pretrained (str): Path to pretrained encoder. Default: None
        kappa (float): Scale factor for noise. See calculate_dataset_kappa function in dataset.py for more details. Compute for each grasp dataset.
    """

    def __init__(
        self,
        num_obs_dim: int = 512,
        obs_backbone: str = "vit",
        grasp_repr: str = "r3_6d",
        grid_size: float = 0.01,
        sample_embed_dim: int = 512,
        pose_repr: str = False,
        topk_ratio: float = 0.40,
        checkpoint_object_encoder_pretrained: str = None,
        kappa: float = 3.30,
        gripper_name: str = "franka_panda",
        use_language_conditioning: bool = False,
        clip_backbone: str = "ViT-B/32",
        lang_proj_dim: int = 512,
    ):
        super().__init__()

        self.num_obs_dim = num_obs_dim
        self.obs_backbone = obs_backbone
        self.grasp_repr = grasp_repr
        self.grid_size = grid_size
        self.pose_repr = pose_repr
        self.topk_ratio = topk_ratio
        self.checkpoint_object_encoder_pretrained = checkpoint_object_encoder_pretrained
        self.kappa = None if kappa <= 0 else kappa
        self.gripper_name = gripper_name

        self.use_language_conditioning = use_language_conditioning
        self.lang_proj_dim = lang_proj_dim if use_language_conditioning else 0
        self.language_mode = (
            get_lod_language_mode() if self.use_language_conditioning else "none"
        )
        self.disable_clip_anchor = env_bool(
            "LODGRASP_DISABLE_CLIP_ANCHOR",
            default=False,
        )
        self.use_clip_encoder = self.use_language_conditioning and (
            self.language_mode in {"clip_strict", "clip_natural"}
            or (self.language_mode == "qwen_anchor" and not self.disable_clip_anchor)
        )
        self.use_qwen_encoder = (
            self.use_language_conditioning
            and self.language_mode
            in {"qwen_anchor", "qwen_no_anchor", "qwen_no_feature_anchor"}
        )
        self.use_clip_anchor_loss = (
            self.use_language_conditioning
            and self.language_mode == "qwen_anchor"
            and not self.disable_clip_anchor
        )

        if self.use_language_conditioning:
            logger.info(
                "Discriminator unified language conditioning enabled: "
                f"mode={self.language_mode}, clip={self.use_clip_encoder}, "
                f"qwen={self.use_qwen_encoder}, clip_anchor_loss={self.use_clip_anchor_loss}"
            )
            if self.use_clip_encoder:
                self.clip_text_encoder = TextEncoder(clip_backbone)
                self.clip_text_projection = nn.Linear(
                    self.clip_text_encoder.embed_dim,
                    lang_proj_dim,
                )
                for p in self.clip_text_encoder.parameters():
                    p.requires_grad = False
            if self.use_clip_anchor_loss:
                for p in self.clip_text_projection.parameters():
                    p.requires_grad = False

            if self.use_qwen_encoder:
                from lod_grasp.models.qwen_text_encoder import QwenTextEncoder

                self.qwen_text_encoder = QwenTextEncoder(
                    model_id=os.environ.get(
                        "LODGRASP_QWEN_MODEL", "Qwen/Qwen2.5-3B-Instruct"
                    ),
                    target_dim=lang_proj_dim,
                    use_4bit=True,
                )

        if self.grasp_repr == "r3_6d":
            self.output_dim = 9
        elif self.grasp_repr in ["r3_so3", "r3_euler"]:
            self.output_dim = 6
        else:
            raise NotImplementedError(
                f"Rotation representation {grasp_repr} is not implemented!"
            )

        if self.obs_backbone == "pointnet":
            self.object_encoder = PointNetPlusPlus(
                output_embedding_dim=self.num_obs_dim,
                feature_dim=1 if self.pose_repr == "pc_feature" else -1,
            )
        else:
            raise NotImplementedError(
                "The compact artifact retains the formal PointNet++ backbone only."
            )

        gripper_info = get_gripper_info(self.gripper_name)
        self.ctr_pts = gripper_info.control_points

        logger.info(f"Pose representation is {self.pose_repr}")
        total_input_dim = sample_embed_dim + num_obs_dim + self.lang_proj_dim
        if self.pose_repr == "mlp":
            self.sample_encoder = nn.Sequential(
                nn.Linear(self.output_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
            )
        elif self.pose_repr == "grasp_cloud":
            num_input_dim = 3 * self.ctr_pts.shape[1]
            self.sample_encoder = nn.Sequential(
                nn.Linear(num_input_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
            )
        elif self.pose_repr == "grasp_cloud_pe":
            num_input_dim = 3 * self.ctr_pts.shape[1]
            num_embed_dim_per_dim = int(sample_embed_dim / num_input_dim)
            self.sample_encoder = nn.Sequential(
                SinusoidalPosEmb(num_embed_dim_per_dim),
                nn.Linear(num_embed_dim_per_dim * num_input_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
            )
        elif self.pose_repr == "pe":
            num_embed_dim_per_dim = int(sample_embed_dim / self.output_dim)
            self.sample_encoder = nn.Sequential(
                SinusoidalPosEmb(num_embed_dim_per_dim),
                nn.Linear(num_embed_dim_per_dim * self.output_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
                nn.ReLU(),
                nn.Linear(sample_embed_dim, sample_embed_dim),
            )
        elif self.pose_repr == "pc_feature":
            total_input_dim = num_obs_dim + self.lang_proj_dim
        else:
            raise NotImplementedError(
                f"Pose input representation {self.pose_repr} is not implemented"
            )

        self.prediction_head = nn.Sequential(
            nn.Linear(total_input_dim, total_input_dim // 2),
            nn.ReLU(),
            nn.Linear(total_input_dim // 2, total_input_dim // 4),
            nn.ReLU(),
            nn.Linear(total_input_dim // 4, 1),
        )
        # Stage I trains the evaluator end-to-end. Stage II may optionally
        # freeze its geometry and grasp encoders for language-only adaptation.
        self.freeze_discriminator_backbone = env_bool(
            "LODGRASP_FREEZE_DISCRIMINATOR_BACKBONE",
            default=False,
        )
        if self.freeze_discriminator_backbone:
            logger.info(
                "LODGRASP_FREEZE_DISCRIMINATOR_BACKBONE=1: "
                "freezing discriminator object/sample encoders."
            )
            for p in self.object_encoder.parameters():
                p.requires_grad = False
            if hasattr(self, "sample_encoder"):
                for p in self.sample_encoder.parameters():
                    p.requires_grad = False

        if self.checkpoint_object_encoder_pretrained is not None:
            if os.path.exists(self.checkpoint_object_encoder_pretrained):
                model_state_dict_object_encoder = load_pretrained_checkpoint_to_dict(
                    self.checkpoint_object_encoder_pretrained, "object_encoder"
                )
                self.object_encoder.load_state_dict(model_state_dict_object_encoder)
                for param in self.object_encoder.parameters():
                    param.requires_grad = False
                logger.info("Using pretrained object encoder!")
            else:
                logger.info(
                    f"Object encoder checkpoints not found at location {self.checkpoint_object_encoder_pretrained}"
                )

    @classmethod
    def from_config(cls, cfg):
        """Creates a LODGraspEvaluator instance from a configuration object.

        Args:
            cfg: Configuration object containing model parameters

        Returns:
            LODGraspEvaluator: Instantiated model
        """
        args = {
            "num_obs_dim": cfg.num_obs_dim,
            "obs_backbone": cfg.obs_backbone,
            "grasp_repr": cfg.grasp_repr,
            "sample_embed_dim": cfg.num_obs_dim,
            "pose_repr": cfg.pose_repr,
            "topk_ratio": cfg.topk_ratio,
            "checkpoint_object_encoder_pretrained": cfg.checkpoint_object_encoder_pretrained,
            "kappa": cfg.kappa,
            "gripper_name": cfg.gripper_name,
            "use_language_conditioning": getattr(
                cfg, "use_language_conditioning", False
            ),
            "clip_backbone": getattr(cfg, "clip_backbone", "ViT-B/32"),
            "lang_proj_dim": getattr(cfg, "lang_proj_dim", 512),
        }
        return cls(**args)

    def forward(self, data, cfg=None, eval=False):
        """Forward pass of the discriminator.

        Args:
            data: Input data dictionary containing point clouds and grasps
            cfg: Optional configuration object
            eval (bool): Whether to run in evaluation mode

        Returns:
            tuple: (outputs, losses, stats) containing grasp scores, losses and metrics
        """
        device = data["points"].device

        if "grasp_key" not in data:
            grasp_key = "grasps"
        else:
            grasp_key = data["grasp_key"]
        grasps = data[grasp_key]

        num_objects_in_batch = len(data["points"])
        num_grasps_per_batch = data[grasp_key][0].shape[0]
        batch_size = num_objects_in_batch * num_grasps_per_batch
        depth = data["points"]

        num_points = depth.shape[-2]
        depth = depth.reshape([-1, num_points, 3])

        if type(grasps) == list:
            grasps = torch.cat(grasps)

        grasps = grasps.reshape([-1, 4, 4])

        if self.kappa is not None:
            depth = self.kappa * depth

        grasps_input = matrix_to_rt(grasps, self.grasp_repr, kappa=self.kappa)

        offset = (
            torch.tensor([num_grasps_per_batch])
            .repeat(num_objects_in_batch)
            .cumsum(dim=0)
            .to(device)
        )
        mask_batch = offset2batch(offset)

        if self.pose_repr in ["grasp_cloud", "grasp_cloud_pe", "pc_feature"]:
            ctrl_pts = self.ctr_pts.to(device=device)
            grasp_pc = (grasps @ ctrl_pts).transpose(-2, -1)[..., :3]
            grasps_input = grasp_pc.reshape([batch_size, -1])

        if self.pose_repr == "pc_feature":
            depth_full = depth[mask_batch]
            depth_full = torch.cat([depth_full, grasp_pc], dim=1)
            pc_feature = torch.cat(
                [
                    torch.zeros(
                        [num_grasps_per_batch * num_objects_in_batch, num_points, 1]
                    ),
                    torch.ones(
                        [
                            num_grasps_per_batch * num_objects_in_batch,
                            grasp_pc.shape[1],
                            1,
                        ]
                    ),
                ],
                dim=1,
            ).to(device=device)

            total_embedding = torch.cat([depth_full, pc_feature], dim=-1)
            total_embedding = self.object_encoder(total_embedding)
        else:
            sample_embedding = self.sample_encoder(grasps_input)
            object_embedding = self.object_encoder(
                depth
            )  # object_embedding size is [num_objects_in_batch, self.num_obs_dim]
            object_embedding = object_embedding[
                mask_batch
            ]  # Redistribute object embeddings to full batch, result is [batch_size, self.num_obs_dim]

            total_embedding = torch.cat([sample_embedding, object_embedding], axis=-1)

        if self.use_language_conditioning:
            data.pop("temp_anchor_loss", None)

            if self.language_mode == "clip_strict":
                if "strict_text" not in data:
                    raise ValueError(
                        "Discriminator clip_strict mode requires 'strict_text'."
                    )
                text_feat = self.clip_text_encoder(data["strict_text"])
                text_feat = self.clip_text_projection(text_feat)
                text_feat = text_feat[mask_batch]
            elif self.language_mode == "clip_natural":
                if "natural_text" not in data:
                    raise ValueError(
                        "Discriminator clip_natural mode requires 'natural_text'."
                    )
                text_feat = self.clip_text_encoder(data["natural_text"])
                text_feat = self.clip_text_projection(text_feat)
                text_feat = text_feat[mask_batch]
            elif self.language_mode in {
                "qwen_anchor",
                "qwen_no_anchor",
                "qwen_no_feature_anchor",
            }:
                if "natural_text" not in data:
                    raise ValueError(
                        f"Discriminator {self.language_mode} mode requires 'natural_text'."
                    )
                clip_feat = None
                if self.use_clip_anchor_loss:
                    if "strict_text" not in data:
                        raise ValueError(
                            "Discriminator qwen_anchor mode requires 'strict_text'."
                        )
                    with torch.no_grad():
                        clip_feat = self.clip_text_encoder(data["strict_text"])
                        clip_feat = self.clip_text_projection(clip_feat)
                        clip_feat = clip_feat[mask_batch]

                text_feat = self.qwen_text_encoder(data["natural_text"])
                text_feat = text_feat[mask_batch]
                if clip_feat is not None:
                    data["temp_anchor_loss"] = F.mse_loss(text_feat, clip_feat)
            else:
                raise ValueError(
                    f"Unsupported discriminator language mode: {self.language_mode}"
                )

            total_embedding = torch.cat([total_embedding, text_feat], dim=-1)
        logits = self.prediction_head(total_embedding)

        losses, outputs, stats = {}, {}, {}
        if "temp_anchor_loss" in data:
            losses["qwen_anchor_loss"] = (10.0, data["temp_anchor_loss"])

        outputs["logits"] = logits.reshape(
            [num_objects_in_batch, num_grasps_per_batch, 1]
        )
        outputs["grasp_confidence"] = outputs["logits"].sigmoid()

        if "labels" in data:
            labels = data["labels"]
            if type(labels) == list:
                labels = torch.cat(labels)
            bce_loss = F.binary_cross_entropy_with_logits(
                input=logits, target=labels, reduction="none"
            )
            ratio_topk = self.topk_ratio
            num_top_k = int(batch_size * ratio_topk)
            bce_topk, mask = bce_loss.topk(num_top_k, dim=0)
            losses["bce_topk"] = (1.0, bce_topk.mean())

            pred = logits.sigmoid()
            from sklearn.metrics import average_precision_score

            labels = labels.squeeze(1).cpu().numpy()
            score = pred.squeeze(1).detach().cpu().numpy()
            ap = average_precision_score(labels, score)
            stats["ap"] = torch.tensor(ap).to(device)

            if "object_ids" in data:
                object_ids = data["object_ids"]
                if type(object_ids) == list:
                    object_ids = torch.cat(object_ids)

                object_ids = object_ids.reshape(-1).long().detach().cpu().numpy()
                for obj_id, obj_name in OBJECT_ID2NAME.items():
                    obj_mask = object_ids == obj_id
                    if obj_mask.sum() > 0:
                        labels_obj = labels[obj_mask]
                        score_obj = score[obj_mask]
                        pred_obj = (score_obj > 0.5).astype(np.float32)
                        acc_obj = (pred_obj == labels_obj).mean() * 100.0
                        stats[f"acc_obj_{obj_name}"] = torch.tensor(acc_obj).to(device)
            if "grasp_ids" in data:
                grasp_ids = data["grasp_ids"]
                if type(grasp_ids) == list:
                    grasp_ids = torch.cat(grasp_ids)
                    grasp_ids = grasp_ids.cpu().squeeze(1).numpy()

                mask = mask.cpu().numpy()
                grasp_ids_topk = grasp_ids[mask]

                for grasp_id, grasp_name in MAPPING_ID2NAME.items():

                    mask = grasp_ids_topk == grasp_id
                    val = mask.sum() / num_top_k
                    key = f"topk_ratio_{grasp_name}"
                    stats[key] = torch.tensor(val).to(device)

                    mask = grasp_ids == grasp_id

                    if mask.sum() > 0:
                        key = f"loss_{grasp_name}"
                        val = bce_loss[mask].detach().cpu().numpy().mean()
                        stats[key] = torch.tensor(val).to(device)

                        scores_for_this_type = score[mask]

                        stats[f"score_{grasp_name}"] = torch.tensor(
                            scores_for_this_type.mean()
                        ).to(device)

                        if "pos" in grasp_name:

                            acc = (scores_for_this_type > 0.5).mean() * 100.0
                        else:

                            acc = (scores_for_this_type < 0.5).mean() * 100.0

                        stats[f"acc_{grasp_name}"] = torch.tensor(acc).to(device)
        return outputs, losses, stats

    def infer(self, data):
        """Inference method for evaluating grasps.

        Args:
            data: Input data dictionary containing point clouds and grasps

        Returns:
            tuple: (outputs, losses, stats) containing grasp scores and metrics
        """
        outputs, losses, stats = self.forward(data)
        data.update(outputs)
        return data, losses, stats
