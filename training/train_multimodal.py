"""
Training script for the CMAF gaze-decoding model (Chapter 4).

Jointly trains FixSacc classification and (X, Y) gaze regression
using Dynamic Weight Averaging (DWA) for multi-task loss balancing.
"""

import os
import argparse
import yaml
import random
from datetime import datetime

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
from tqdm import tqdm
from sklearn.metrics import f1_score, mean_absolute_error, confusion_matrix
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.multimodal.cmaf_model import CMAFModel


# ── Logger ────────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, 'a', encoding='utf-8')
        self.f.write(f"\n{'='*60}\nTraining started: {datetime.now()}\n{'='*60}\n")

    def log(self, msg):
        print(msg)
        self.f.write(msg + '\n')
        self.f.flush()

    def close(self):
        self.f.write(f"Training ended: {datetime.now()}\n")
        self.f.close()


# ── Dynamic Weight Averaging ──────────────────────────────────────────────────

class DynamicWeightAverage:
    def __init__(self, n_tasks=2, alpha=0.2):
        self.n_tasks     = n_tasks
        self.alpha       = alpha
        self.weights     = torch.ones(n_tasks).float()
        self.init_losses = None
        self.history     = []

    def update(self, losses, device):
        cur = torch.tensor(losses, dtype=torch.float32)
        self.history.append(cur)
        if self.init_losses is None:
            self.init_losses = cur
            return torch.ones(self.n_tasks).to(device)
        if len(self.history) >= 3:
            recent = torch.stack(self.history[-3:]).mean(0)
            ratios = recent / (self.init_losses + 1e-8)
            self.weights = (self.weights * (1 - self.alpha)
                            + self.alpha * ratios)
            w = self.weights / (self.weights.sum() + 1e-8) * self.n_tasks
            return torch.clamp(w, 0.5, 3.0).to(device)
        return torch.ones(self.n_tasks).to(device)


# ── Dataset ───────────────────────────────────────────────────────────────────

def _get_subject_files(root_dir):
    mapping = {}
    if not os.path.exists(root_dir):
        return mapping
    base = os.path.basename(root_dir)
    for subj in os.listdir(root_dir):
        subj_path = os.path.join(root_dir, subj)
        if not os.path.isdir(subj_path):
            continue
        files = [os.path.join(subj_path, f)
                 for f in os.listdir(subj_path) if f.endswith('.h5')]
        if files:
            mapping[f"{base}_{subj}"] = files
    return mapping


class EyeDatasetMultimodal(Dataset):
    def __init__(self, file_list, is_train=False):
        self.file_list = file_list
        self.is_train  = is_train

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        try:
            with h5py.File(path, 'r') as hf:
                img     = hf['data'][:].astype(np.float32)
                lbl     = hf['label'][:].astype(np.float32)
                xyz_raw = hf['xyz'][:].astype(np.float32)

            has_xyz  = not np.all(np.isnan(xyz_raw))
            xyz      = np.nan_to_num(xyz_raw, nan=0.0)
            direction = 1 if 'AP' in os.path.basename(path).upper() else 0

            if self.is_train and random.random() < 0.5:
                img = img[:, :, :, ::-1].copy()
                if has_xyz:
                    xyz[:, list(range(0, 24, 3))] *= -1
                valid = ~np.isnan(lbl[:, 2])
                lbl[valid, 2] *= -1

            img = (img - img.mean()) / (img.std() + 1e-8)
            return (torch.from_numpy(img),
                    torch.from_numpy(lbl),
                    torch.from_numpy(xyz),
                    torch.tensor(direction, dtype=torch.long),
                    torch.tensor(has_xyz,   dtype=torch.bool))
        except Exception:
            return None


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return [], None, None, None, None, None
    imgs, lbls, xyzs, dirs, hxyzs = zip(*batch)
    seq_len = [s.size(0) for s in imgs]
    return (seq_len,
            pad_sequence(imgs, batch_first=True),
            pad_sequence(lbls, batch_first=True,
                         padding_value=float('nan')),
            pad_sequence(xyzs, batch_first=True),
            torch.stack(dirs),
            torch.stack(hxyzs))


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, loader, device, criterion, logger, desc='Eval',
             w_mse=0.7, w_sl1=0.3):
    model.eval()
    all_fs_true, all_fs_pred = [], []
    all_x_true,  all_x_pred  = [], []
    all_y_true,  all_y_pred  = [], []
    run_loss = n_samples = 0

    with torch.no_grad():
        for seq_len, imgs, lbls, xyz, dirs, hxyz in tqdm(
                loader, desc=desc, leave=False, ncols=100):
            if not seq_len:
                continue
            imgs = imgs.to(device); lbls = lbls.to(device)
            xyz  = xyz.to(device);  dirs = dirs.to(device)
            hxyz = hxyz.to(device)

            out_fs, out_x, out_y = model(imgs, xyz, dirs, hxyz, seq_len)

            y_fs = lbls[:, :, 0].clone()
            y_fs[y_fs == 1] = 0; y_fs[y_fs == 2] = 1
            y_fs_l = torch.nan_to_num(y_fs, nan=-100).long()
            l_fs   = criterion(out_fs.permute(0, 2, 1), y_fs_l)

            y_x, y_y = lbls[:, :, 2], lbls[:, :, 3]
            mask = ~torch.isnan(y_x) & ~torch.isnan(y_y)
            l_reg = torch.tensor(0.0, device=device)
            if mask.any():
                px, py = out_x.squeeze(-1)[mask], out_y.squeeze(-1)[mask]
                tx, ty = y_x[mask], y_y[mask]
                l_reg = (w_mse * F.mse_loss(px, tx)
                         + w_sl1 * F.smooth_l1_loss(px, tx)
                         + w_mse * F.mse_loss(py, ty)
                         + w_sl1 * F.smooth_l1_loss(py, ty))

            run_loss  += (l_fs + l_reg).item() * imgs.size(0)
            n_samples += imgs.size(0)

            for i in range(imgs.size(0)):
                fl  = seq_len[i]
                m   = y_fs_l[i, :fl] != -100
                all_fs_true.extend(y_fs_l[i, :fl][m].cpu().numpy())
                all_fs_pred.extend(
                    out_fs[i, :fl][m].argmax(1).cpu().numpy())
                mr = mask[i, :fl]
                if mr.any():
                    all_x_true.extend(y_x[i, :fl][mr].cpu().numpy())
                    all_x_pred.extend(out_x[i, :fl, 0][mr].cpu().numpy())
                    all_y_true.extend(y_y[i, :fl][mr].cpu().numpy())
                    all_y_pred.extend(out_y[i, :fl, 0][mr].cpu().numpy())

    avg_loss = run_loss / n_samples if n_samples else 0.0
    macro_f1 = f1_score(all_fs_true, all_fs_pred,
                        average='macro') if all_fs_true else 0.0
    mae_x = mean_absolute_error(all_x_true, all_x_pred) if all_x_true else 0.0
    mae_y = mean_absolute_error(all_y_true, all_y_pred) if all_y_true else 0.0

    logger.log(f"\n{desc}: Loss={avg_loss:.4f}  F1={macro_f1:.4f}"
               f"  MAE_X={mae_x:.4f}  MAE_Y={mae_y:.4f}")
    if all_fs_true:
        logger.log(f"  CM:\n{confusion_matrix(all_fs_true, all_fs_pred)}")

    return {'loss': avg_loss, 'f1': macro_f1,
            'mae_x': mae_x, 'mae_y': mae_y,
            'mae_avg': (mae_x + mae_y) / 2}


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg):
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')

    log_path = os.path.join(cfg['output']['log_dir'], 'train_cmaf.log')
    logger   = Logger(log_path)

    # Data
    full_map = {
        **_get_subject_files(cfg['dataset']['task_3tr_dir']),
        **_get_subject_files(cfg['dataset']['rest_3tr_dir']),
    }
    all_subjs = list(full_map.keys())
    tr_cfg    = cfg['training']
    train_s, test_s = train_test_split(
        all_subjs, test_size=tr_cfg['test_size'],
        random_state=tr_cfg['random_seed'])

    train_files = [f for s in train_s for f in full_map[s]]
    test_files  = [f for s in test_s  for f in full_map[s]]
    logger.log(f"Subjects — train: {len(train_s)}, test: {len(test_s)}")
    logger.log(f"Files    — train: {len(train_files)}, test: {len(test_files)}")

    bs  = tr_cfg['batch_size']
    nw  = tr_cfg['num_workers']
    train_loader = DataLoader(
        EyeDatasetMultimodal(train_files, is_train=True),
        batch_size=bs, shuffle=True,
        collate_fn=collate_fn, num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(
        EyeDatasetMultimodal(test_files, is_train=False),
        batch_size=bs, shuffle=False,
        collate_fn=collate_fn, num_workers=nw, pin_memory=True)

    # Model
    model = CMAFModel(
        pretrain_ckpt=cfg['data']['pretrain_ckpt'],
        max_frames=cfg['model']['vit_max_frames']).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.AdamW(model.parameters(),
                            lr=tr_cfg['learning_rate'],
                            weight_decay=tr_cfg['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tr_cfg['num_epochs'], eta_min=1e-6)

    fw = cfg['loss']['fixsacc_weights']
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(fw, dtype=torch.float).to(device),
        ignore_index=-100)

    dwa   = DynamicWeightAverage(n_tasks=2)
    w_mse = cfg['loss']['w_mse']
    w_sl1 = cfg['loss']['w_smooth_l1']

    save_dir = cfg['output']['model_save_dir']
    os.makedirs(save_dir, exist_ok=True)
    best_f1 = best_mae = 0.0, float('inf')

    for epoch in range(tr_cfg['num_epochs']):
        logger.log(f"\n{'='*20} Epoch {epoch} {'='*20}")
        model.train()
        run_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[Train E{epoch}]", ncols=120)

        for seq_len, imgs, lbls, xyz, dirs, hxyz in pbar:
            if not seq_len:
                continue
            imgs = imgs.to(device); lbls = lbls.to(device)
            xyz  = xyz.to(device);  dirs = dirs.to(device)
            hxyz = hxyz.to(device)

            out_fs, out_x, out_y = model(imgs, xyz, dirs, hxyz, seq_len)

            y_fs = lbls[:, :, 0].clone()
            y_fs[y_fs == 1] = 0; y_fs[y_fs == 2] = 1
            y_fs_l = torch.nan_to_num(y_fs, nan=-100).long()
            l_fs   = criterion(out_fs.permute(0, 2, 1), y_fs_l)

            y_x, y_y = lbls[:, :, 2], lbls[:, :, 3]
            mask  = ~torch.isnan(y_x) & ~torch.isnan(y_y)
            l_reg = torch.tensor(0.0, device=device)
            if mask.any():
                px, py = out_x.squeeze(-1)[mask], out_y.squeeze(-1)[mask]
                tx, ty = y_x[mask], y_y[mask]
                l_reg = (w_mse * F.mse_loss(px, tx)
                         + w_sl1 * F.smooth_l1_loss(px, tx)
                         + w_mse * F.mse_loss(py, ty)
                         + w_sl1 * F.smooth_l1_loss(py, ty))

            lw    = dwa.update([l_fs.item(), l_reg.item()], device)
            total = lw[0] * l_fs + lw[1] * l_reg
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           tr_cfg['grad_clip'])
            optimizer.step()
            run_loss += total.item()
            pbar.set_postfix(L=f'{total.item():.4f}',
                             fs=f'{l_fs.item():.4f}',
                             reg=f'{l_reg.item():.4f}')

        scheduler.step()
        avg = run_loss / max(len(train_loader), 1)
        logger.log(f"Epoch {epoch} avg loss: {avg:.4f}"
                   f"  LR: {scheduler.get_last_lr()[0]:.2e}")

        v = evaluate(model, test_loader, device, criterion, logger,
                     'Val', w_mse, w_sl1)

        improved = False
        if v['f1'] > best_f1:
            best_f1  = v['f1'];   improved = True
        if v['mae_avg'] < best_mae:
            best_mae = v['mae_avg']; improved = True
        if improved:
            raw   = model.module if hasattr(model, 'module') else model
            sname = (f"best_f1{best_f1:.4f}"
                     f"_mae{best_mae:.4f}_ep{epoch}.pth")
            torch.save(raw.state_dict(),
                       os.path.join(save_dir, sname))
            logger.log(f"Saved best model: {sname}")

    logger.log("Training complete.")
    logger.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)