from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.augmentation import CenterCrop, RandomAffine, RandomCrop, RandomResizedCrop
from kornia.filters import GaussianBlur2d

from sslrl.agents.pixel_sac_agent import weight_init


@contextmanager
def maybe_no_grad(enabled: bool):
    if enabled:
        with torch.no_grad():
            yield
    else:
        yield


def parse_augmentation_names(augmentation):
    if isinstance(augmentation, str):
        normalized = augmentation.replace(",", "-").replace(" ", "-")
        return [name for name in normalized.split("-") if name]
    if augmentation:
        return list(augmentation)
    return []


def maybe_transform(image, transform, alt_transform, p=1.0):
    processed_images = transform(image)
    if p >= 1:
        return processed_images
    base_images = alt_transform(image)
    mask = torch.rand((processed_images.shape[0], 1, 1, 1), device=processed_images.device)
    mask = (mask < p).float()
    return mask * processed_images + (1 - mask) * base_images


def renormalize(tensor, dim=-1):
    flat_tensor = tensor.flatten(start_dim=dim) if dim >= 0 else tensor.view(*tensor.shape[:dim], -1)
    max_value = flat_tensor.max(dim=-1, keepdim=True).values
    min_value = flat_tensor.min(dim=-1, keepdim=True).values
    denom = (max_value - min_value).clamp_min(1e-6)
    normalized = (flat_tensor - min_value) / denom
    return normalized.view_as(tensor)


def normalized_mse(prediction, target):
    prediction = F.normalize(prediction.float(), p=2.0, dim=-1, eps=1e-3)
    target = F.normalize(target.float(), p=2.0, dim=-1, eps=1e-3)
    return F.mse_loss(prediction, target, reduction="none").sum(dim=-1)


class Intensity(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        noise = torch.randn((x.size(0), 1, 1, 1), device=x.device)
        noise = 1.0 + self.scale * noise.clamp(-2.0, 2.0)
        return x * noise


class SPRAugmentation(nn.Module):
    def __init__(self, image_size, augmentation, aug_prob=1.0):
        super().__init__()
        self.aug_prob = aug_prob
        self.transforms = nn.ModuleList()
        self.eval_transforms = nn.ModuleList()

        aug_names = parse_augmentation_names(augmentation) or ["none"]
        for aug in aug_names:
            if aug == "affine":
                transform = RandomAffine(5, (0.14, 0.14), (0.9, 1.1), (-5, 5))
                eval_transform = nn.Identity()
            elif aug == "crop":
                transform = RandomCrop((image_size, image_size))
                eval_transform = CenterCrop((image_size, image_size))
            elif aug == "rrc":
                transform = RandomResizedCrop((image_size, image_size), (0.8, 1.0))
                eval_transform = nn.Identity()
            elif aug == "blur":
                transform = GaussianBlur2d((5, 5), (1.5, 1.5))
                eval_transform = nn.Identity()
            elif aug == "shift":
                transform = nn.Sequential(nn.ReplicationPad2d(4), RandomCrop((image_size, image_size)))
                eval_transform = nn.Identity()
            elif aug == "intensity":
                transform = Intensity(scale=0.05)
                eval_transform = nn.Identity()
            elif aug in {"none", "identity"}:
                transform = nn.Identity()
                eval_transform = nn.Identity()
            else:
                raise ValueError(f"Unsupported SPR augmentation '{aug}'")
            self.transforms.append(transform)
            self.eval_transforms.append(eval_transform)

    def forward(self, images, augment=True):
        images = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        flat_images = images.reshape(-1, *images.shape[-3:])
        if augment:
            for transform, eval_transform in zip(self.transforms, self.eval_transforms):
                flat_images = maybe_transform(flat_images, transform, eval_transform, p=self.aug_prob)
        else:
            for eval_transform in self.eval_transforms:
                flat_images = eval_transform(flat_images)
        return flat_images.view(*images.shape[:-3], *flat_images.shape[1:])


class RewardPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(weight_init)

    def forward(self, x):
        return self.network(x)


class MLPTransitionModel(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim, hidden_layers=2, residual=False, renormalize_latents=True):
        super().__init__()
        layers = []
        input_dim = latent_dim + action_dim
        for _ in range(max(1, hidden_layers)):
            layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, latent_dim))
        self.network = nn.Sequential(*layers)
        self.reward_predictor = RewardPredictor(latent_dim, hidden_dim)
        self.residual = residual
        self.renormalize_latents = renormalize_latents
        self.apply(weight_init)

    def forward(self, latent, action):
        next_latent = self.network(torch.cat([latent, action], dim=-1))
        if self.residual:
            next_latent = next_latent + latent
        next_latent = F.relu(next_latent)
        if self.renormalize_latents:
            next_latent = renormalize(next_latent, dim=-1)
        reward_prediction = self.reward_predictor(next_latent)
        return next_latent, reward_prediction


class QL1Classifier(nn.Module):
    def __init__(self, input_dim, q_l1_type=None, hidden_dim=256):
        super().__init__()
        q_l1_type = list(q_l1_type or ["value", "advantage"])
        self.use_value = "value" in q_l1_type
        self.use_advantage = "advantage" in q_l1_type
        if not self.use_value and not self.use_advantage:
            self.use_value = True
        self.use_relu = "relu" in q_l1_type

        self.value = nn.Linear(input_dim, hidden_dim) if self.use_value else None
        self.advantage = nn.Linear(input_dim, hidden_dim) if self.use_advantage else None
        self.out_dim = hidden_dim * int(self.use_value) + hidden_dim * int(self.use_advantage)
        self.apply(weight_init)

    def forward(self, x):
        outputs = []
        if self.value is not None:
            outputs.append(self.value(x))
        if self.advantage is not None:
            outputs.append(self.advantage(x))
        representation = torch.cat(outputs, dim=-1)
        if self.use_relu:
            representation = F.relu(representation)
        return representation


def build_classifier(classifier, input_dim, q_l1_type=None):
    if classifier == "mlp":
        module = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )
        module.apply(weight_init)
        return module, 256
    if classifier == "bilinear":
        module = nn.Linear(input_dim, input_dim)
        module.apply(weight_init)
        return module, input_dim
    if classifier == "q_l1":
        module = QL1Classifier(input_dim, q_l1_type=q_l1_type)
        return module, module.out_dim
    if classifier == "q_l2":
        module = nn.Identity()
        return module, input_dim
    if classifier == "none":
        module = nn.Identity()
        return module, input_dim
    raise ValueError(f"Unsupported classifier '{classifier}'")


def build_final_classifier(final_classifier, input_dim):
    if final_classifier == "mlp":
        module = nn.Sequential(
            nn.Linear(input_dim, input_dim * 2),
            nn.BatchNorm1d(input_dim * 2),
            nn.ReLU(),
            nn.Linear(input_dim * 2, input_dim),
        )
    elif final_classifier == "linear":
        module = nn.Linear(input_dim, input_dim)
    elif final_classifier == "none":
        module = nn.Identity()
    else:
        raise ValueError(f"Unsupported final classifier '{final_classifier}'")
    if not isinstance(module, nn.Identity):
        module.apply(weight_init)
    return module
