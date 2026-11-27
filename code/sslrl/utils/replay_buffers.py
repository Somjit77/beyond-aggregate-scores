import torch
import numpy as np
import os, time
from torch.utils.data import Dataset
import kornia
import torch
import torch.nn as nn
from sslrl.models.curl import random_crop, center_crop_image


def center_crop_images(images, output_size):
    """Center crop a batch of images to a square of size output_size."""
    h, w = images.shape[2:]
    top = (h - output_size) // 2
    left = (w - output_size) // 2
    return images[:, :, top:top + output_size, left:left + output_size]

class ReplayBuffer(Dataset):
    """Buffer to store environment transitions."""

    def __init__(self, obs_shape, action_shape, capacity, batch_size, device, image_size=84,transform=None, pre_image_size=84):
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.image_size = image_size
        self.transform = transform
        self.pre_image_size = pre_image_size
        # the proprioceptive obs is stored as float32, pixels obs as uint8
        obs_dtype = np.float32 if len(obs_shape) == 1 else np.uint8

        self.obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.last_save = 0
        self.full = False

    def add(self, obs, action, reward, next_obs, done):

        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample_proprio(self):

        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=self.batch_size
        )

        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]

        obses = torch.as_tensor(obses, device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        next_obses = torch.as_tensor(
            next_obses, device=self.device
        ).float()
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)
        return obses, actions, rewards, next_obses, not_dones

    def sample_cpc(self):
        start = time.time()
        idxs = np.random.randint(
            0, self.capacity if self.full else self.idx, size=self.batch_size
        )

        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]
        pos = obses.copy()

        obses = random_crop(obses, self.image_size)
        next_obses = random_crop(next_obses, self.image_size)
        pos = random_crop(pos, self.image_size)

        obses = torch.as_tensor(obses, device=self.device).float()
        next_obses = torch.as_tensor(
            next_obses, device=self.device
        ).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)

        pos = torch.as_tensor(pos, device=self.device).float()
        cpc_kwargs = dict(obs_anchor=obses, obs_pos=pos,
                          time_anchor=None, time_pos=None)

        return obses, actions, rewards, next_obses, not_dones, cpc_kwargs

    def sample_rad(self, aug_funcs, idxs=None, return_idxs=False):
        
        # augs specified as flags
        # curl_sac organizes flags into aug funcs
        # passes aug funcs into sampler


        if idxs is None:
            idxs = np.random.randint(
                0, self.capacity if self.full else self.idx, size=self.batch_size
            )
      
        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]
        # If no spatial aug is applied later, center-crop the stored 100x100 pixels to 84x84.
        needs_center_crop = (
            self.pre_image_size != self.image_size
            and 'crop' not in (aug_funcs or {})
            and 'translate' not in (aug_funcs or {})
        )
        if needs_center_crop:
            obses = center_crop_images(obses, self.image_size)
            next_obses = center_crop_images(next_obses, self.image_size)
        if aug_funcs:
            for aug,func in aug_funcs.items():
                # apply crop and cutout first
                if 'crop' in aug or 'cutout' in aug:
                    obses = func(obses)
                    next_obses = func(next_obses)
                elif 'translate' in aug: 
                    og_obses = center_crop_images(obses, self.pre_image_size)
                    og_next_obses = center_crop_images(next_obses, self.pre_image_size)
                    obses, rndm_idxs = func(og_obses, self.image_size, return_random_idxs=True)
                    next_obses = func(og_next_obses, self.image_size, **rndm_idxs)                     

        obses = torch.as_tensor(obses, device=self.device).float()
        next_obses = torch.as_tensor(next_obses, device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones = torch.as_tensor(self.not_dones[idxs], device=self.device)

        # augmentations go here
        if aug_funcs:
            # Non-spatial augmentations (e.g. grayscale, color jitter) expect inputs in [0, 1].
            # Keep the replay-buffer contract consistent with CURL (0..255) and let the
            # PixelEncoder handle normalization.
            obses_aug = obses / 255.0
            next_obses_aug = next_obses / 255.0
            for aug,func in aug_funcs.items():
                # skip crop and cutout augs
                if 'crop' in aug or 'cutout' in aug or 'translate' in aug:
                    continue
                obses_aug = func(obses_aug)
                next_obses_aug = func(next_obses_aug)
            obses = obses_aug * 255.0
            next_obses = next_obses_aug * 255.0

        if return_idxs:
            return obses, actions, rewards, next_obses, not_dones, idxs
        return obses, actions, rewards, next_obses, not_dones

    def _sample_sequence_starts(self, sequence_length, idxs=None, batch_size=None):
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        batch_size = self.batch_size if batch_size is None else int(batch_size)
        if idxs is not None:
            starts = np.asarray(idxs, dtype=np.int64).copy()
            if not self.full:
                max_start = self.idx - sequence_length
                if max_start < 0:
                    raise ValueError(
                        f"Not enough replay entries ({self.idx}) for a sequence of length {sequence_length}"
                    )
                starts = np.clip(starts, 0, max_start)
                return starts
            for i, start in enumerate(starts):
                seq_idxs = (start + np.arange(sequence_length)) % self.capacity
                while self.idx in seq_idxs:
                    start = np.random.randint(0, self.capacity)
                    seq_idxs = (start + np.arange(sequence_length)) % self.capacity
                starts[i] = start
            return starts

        if self.full:
            starts = []
            while len(starts) < batch_size:
                candidates = np.random.randint(0, self.capacity, size=max(1, batch_size * 2))
                for start in candidates:
                    seq_idxs = (start + np.arange(sequence_length)) % self.capacity
                    if self.idx in seq_idxs:
                        continue
                    starts.append(start)
                    if len(starts) == batch_size:
                        break
            return np.asarray(starts, dtype=np.int64)

        max_start = self.idx - sequence_length
        if max_start < 0:
            raise ValueError(
                f"Not enough replay entries ({self.idx}) for a sequence of length {sequence_length}"
            )
        return np.random.randint(0, max_start + 1, size=batch_size)

    def sample_sequence(self, horizon, idxs=None, return_idxs=False, batch_size=None):
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        starts = self._sample_sequence_starts(horizon, idxs=idxs, batch_size=batch_size)
        seq_idxs = (starts[:, None] + np.arange(horizon)) % self.capacity

        obs_seq = np.empty((horizon + 1, len(starts), *self.obses.shape[1:]), dtype=self.obses.dtype)
        obs_seq[0] = self.obses[starts]
        obs_seq[1:] = self.next_obses[seq_idxs].transpose(1, 0, 2, 3, 4)

        action_seq = self.actions[seq_idxs].transpose(1, 0, 2)
        reward_seq = self.rewards[seq_idxs].transpose(1, 0, 2)
        not_done_seq = self.not_dones[seq_idxs].transpose(1, 0, 2)

        obs_seq = torch.as_tensor(obs_seq, device=self.device).float()
        action_seq = torch.as_tensor(action_seq, device=self.device)
        reward_seq = torch.as_tensor(reward_seq, device=self.device)
        not_done_seq = torch.as_tensor(not_done_seq, device=self.device)

        if return_idxs:
            return obs_seq, action_seq, reward_seq, not_done_seq, starts
        return obs_seq, action_seq, reward_seq, not_done_seq

    def save(self, save_dir):
        if self.idx == self.last_save:
            return
        path = os.path.join(save_dir, '%d_%d.pt' % (self.last_save, self.idx))
        payload = [
            self.obses[self.last_save:self.idx],
            self.next_obses[self.last_save:self.idx],
            self.actions[self.last_save:self.idx],
            self.rewards[self.last_save:self.idx],
            self.not_dones[self.last_save:self.idx]
        ]
        self.last_save = self.idx
        torch.save(payload, path)

    def load(self, save_dir):
        chunks = os.listdir(save_dir)
        chucks = sorted(chunks, key=lambda x: int(x.split('_')[0]))
        for chunk in chucks:
            start, end = [int(x) for x in chunk.split('.')[0].split('_')]
            path = os.path.join(save_dir, chunk)
            payload = torch.load(path)
            assert self.idx == start
            self.obses[start:end] = payload[0]
            self.next_obses[start:end] = payload[1]
            self.actions[start:end] = payload[2]
            self.rewards[start:end] = payload[3]
            self.not_dones[start:end] = payload[4]
            self.idx = end

    def __getitem__(self, idx):
        idx = np.random.randint(
            0, self.capacity if self.full else self.idx, size=1
        )
        idx = idx[0]
        obs = self.obses[idx]
        action = self.actions[idx]
        reward = self.rewards[idx]
        next_obs = self.next_obses[idx]
        not_done = self.not_dones[idx]

        if self.transform:
            obs = self.transform(obs)
            next_obs = self.transform(next_obs)

        return obs, action, reward, next_obs, not_done

    def __len__(self):
        return self.capacity


class ReplayBufferDRQ(object):
    """Buffer to store environment transitions."""
    def __init__(self, obs_shape, action_shape, capacity, image_pad, device):
        self.capacity = capacity
        self.device = device

        self.aug_trans = nn.Sequential(
            nn.ReplicationPad2d(image_pad),
            kornia.augmentation.RandomCrop((obs_shape[-1], obs_shape[-1])))

        self.obses = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.next_obses = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty((capacity, *action_shape), dtype=np.float32)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones = np.empty((capacity, 1), dtype=np.float32)
        self.not_dones_no_max = np.empty((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.full = False

    def __len__(self):
        return self.capacity if self.full else self.idx

    def add(self, obs, action, reward, next_obs, done, done_no_max):
        np.copyto(self.obses[self.idx], obs)
        np.copyto(self.actions[self.idx], action)
        np.copyto(self.rewards[self.idx], reward)
        np.copyto(self.next_obses[self.idx], next_obs)
        np.copyto(self.not_dones[self.idx], not done)
        np.copyto(self.not_dones_no_max[self.idx], not done_no_max)

        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size):
        idxs = np.random.randint(0,
                                 self.capacity if self.full else self.idx,
                                 size=batch_size)

        obses = self.obses[idxs]
        next_obses = self.next_obses[idxs]
        obses_aug = obses.copy()
        next_obses_aug = next_obses.copy()

        obses = torch.as_tensor(obses, device=self.device).float()
        next_obses = torch.as_tensor(next_obses, device=self.device).float()
        obses_aug = torch.as_tensor(obses_aug, device=self.device).float()
        next_obses_aug = torch.as_tensor(next_obses_aug,
                                         device=self.device).float()
        actions = torch.as_tensor(self.actions[idxs], device=self.device)
        rewards = torch.as_tensor(self.rewards[idxs], device=self.device)
        not_dones_no_max = torch.as_tensor(self.not_dones_no_max[idxs],
                                           device=self.device)

        obses = self.aug_trans(obses)
        next_obses = self.aug_trans(next_obses)

        obses_aug = self.aug_trans(obses_aug)
        next_obses_aug = self.aug_trans(next_obses_aug)

        return obses, actions, rewards, next_obses, not_dones_no_max, obses_aug, next_obses_aug
