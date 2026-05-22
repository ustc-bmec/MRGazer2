"""
Training script for the Blink detection stream (Chapter 3).

Three-fold cross-validation over all subjects, optimising a
Longformer-BiLSTM model for three-class eyelid-state classification:
  0 — No Blink, 1 — Blink, 2 — Long Blink.
"""

import os, argparse, yaml, re, time
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
import h5py
from tqdm import tqdm
from sklearn.model_selection import KFold
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.dual_stream.stream_blink_longformer import BlinkStream


# ── Dataset ───────────────────────────────────────────────────────────────────

def _norm(data):
    mask = (data != 0)
    if mask.sum() == 0:
        return data
    mean = data[mask].mean()
    data = data / (mean + 1e-8)
    data[~np.isfinite(data)] = 0
    return data


def _get_subject_files(root_dir):
    mapping = {}
    if not os.path.exists(root_dir):
        return mapping
    base = os.path.basename(root_dir)
    for subj in os.listdir(root_dir):
        p = os.path.join(root_dir, subj)
        if not os.path.isdir(p):
            continue
        files = [os.path.join(p, f)
                 for f in os.listdir(p) if f.endswith('.h5')]
        if files:
            mapping[f"{base}_{subj}"] = files
    return mapping


class BlinkDataset(Dataset):
    def __init__(self, file_list, is_train=False):
        self.file_list = file_list
        self.is_train  = is_train

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        try:
            with h5py.File(path, 'r') as hf:
                img = np.array(hf['data']).copy()
                lbl = np.array(hf['label'])[:, :4].copy()
            img = _norm(img)
            return (torch.from_numpy(img.copy()).float(),
                    torch.from_numpy(lbl.copy()).float(),
                    path)
        except Exception:
            return None, None, None


def collate_fn(batch):
    batch = [b for b in batch if b[0] is not None]
    if not batch:
        return [], torch.zeros(0), torch.zeros(0), []
    imgs, lbls, paths = zip(*batch)
    seq_len = [s.size(0) for s in imgs]
    return (seq_len,
            pad_sequence(imgs, batch_first=True).float(),
            pad_sequence(lbls, batch_first=True,
                         padding_value=float('nan')).float(),
            list(paths))


# ── Training ──────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip):
    model.train()
    run_loss = n = 0
    for seq_len, imgs, lbls, _ in tqdm(loader, ncols=100, leave=False):
        if not seq_len:
            continue
        imgs = imgs.to(device); lbls = lbls.to(device)
        out  = model(imgs, seq_len)

        y = torch.nan_to_num(lbls[:, :, 1], nan=-100.0).long()
        loss = criterion(out.permute(0, 2, 1), y)
        if torch.isnan(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        run_loss += loss.item() * imgs.size(0)
        n        += imgs.size(0)
    return run_loss / n if n else 0.0


@torch.no_grad()
def evaluate(model, loader, criterion, device, csv_dir=None):
    model.eval()
    all_true, all_pred = [], []
    run_loss = n = 0
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    for seq_len, imgs, lbls, paths in tqdm(loader, ncols=100, leave=False):
        if not seq_len:
            continue
        imgs = imgs.to(device); lbls = lbls.to(device)
        out  = model(imgs, seq_len)

        y_f  = lbls[:, :, 1]
        y_l  = torch.nan_to_num(y_f, nan=-100.0).long()
        loss = criterion(out.permute(0, 2, 1), y_l)
        if not torch.isnan(loss):
            run_loss += loss.item() * imgs.size(0)
            n        += imgs.size(0)

        preds = out.argmax(-1)
        for i in range(imgs.size(0)):
            fl  = seq_len[i]
            msk = y_l[i, :fl] != -100
            if msk.sum() == 0:
                continue
            all_true.extend(y_l[i, :fl][msk].cpu().numpy())
            all_pred.extend(preds[i, :fl][msk].cpu().numpy())
            if csv_dir:
                import numpy as np
                fname = os.path.splitext(
                    os.path.basename(paths[i]))[0] + '.csv'
                block = np.stack([
                    y_f[i, :fl].cpu().numpy(),
                    preds[i, :fl].cpu().numpy()
                ], axis=1)
                np.savetxt(os.path.join(csv_dir, fname),
                           block, delimiter=',',
                           header='true_blink,pred_blink',
                           comments='', fmt='%.1f,%d')

    avg_loss = run_loss / n if n else 0.0
    f1_macro = (f1_score(all_true, all_pred, average='macro',
                         zero_division=0)
                if all_true else 0.0)
    return avg_loss, f1_macro, all_true, all_pred


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr_cfg = cfg['training']

    # Load all subjects
    all_map = {
        **_get_subject_files(cfg['dataset']['task_3tr_dir']),
        **_get_subject_files(cfg['dataset']['rest_3tr_dir']),
    }
    subjects = np.array(list(all_map.keys()))
    kf       = KFold(n_splits=3, shuffle=True,
                     random_state=tr_cfg['random_seed'])

    bw  = cfg['loss']['blink_weights']
    bwt = torch.tensor(bw, dtype=torch.float).to(device)

    best_paths, best_metrics = [], []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(subjects)):
        print(f"\n{'#'*30} Fold {fold + 1}/3 {'#'*30}")
        tr_files = [f for s in subjects[tr_idx] for f in all_map[s]]
        va_files = [f for s in subjects[va_idx] for f in all_map[s]]

        bs = tr_cfg['batch_size']
        nw = tr_cfg['num_workers']
        tr_loader = DataLoader(BlinkDataset(tr_files, is_train=True),
                               batch_size=bs, shuffle=True,
                               collate_fn=collate_fn, num_workers=nw)
        va_loader = DataLoader(BlinkDataset(va_files, is_train=False),
                               batch_size=bs, shuffle=False,
                               collate_fn=collate_fn, num_workers=nw)

        model = BlinkStream(
            pretrain_ckpt=cfg['data']['pretrain_ckpt'],
            lstm_hidden=cfg['model']['longformer_hidden'],
            lstm_layers=cfg['model']['longformer_layers']).to(device)
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=tr_cfg['learning_rate'],
            weight_decay=tr_cfg['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-7)
        criterion = nn.CrossEntropyLoss(weight=bwt, ignore_index=-100)

        save_dir   = os.path.join(cfg['output']['model_save_dir'],
                                  f'fold_{fold + 1}')
        os.makedirs(save_dir, exist_ok=True)
        best_f1    = best_path = 0.0, ''

        for epoch in range(tr_cfg['num_epochs']):
            tr_loss = train_one_epoch(model, tr_loader, optimizer,
                                      criterion, device,
                                      tr_cfg['grad_clip'])
            va_loss, va_f1, _, _ = evaluate(model, va_loader,
                                             criterion, device)
            scheduler.step(va_loss)
            print(f"Epoch {epoch:02d} | tr_loss={tr_loss:.4f}"
                  f" | va_loss={va_loss:.4f} | va_f1={va_f1:.4f}")

            if va_f1 > best_f1:
                best_f1   = va_f1
                raw       = (model.module
                             if hasattr(model, 'module') else model)
                best_path = os.path.join(
                    save_dir,
                    f'best_model_epoch{epoch}_f1_{va_f1:.4f}.pth')
                torch.save(raw.state_dict(), best_path)

        best_paths.append(best_path)
        best_metrics.append(best_f1)
        print(f"Fold {fold + 1} best val F1: {best_f1:.4f}")

    print(f"\nCV complete — F1: {np.mean(best_metrics):.4f}"
          f" ± {np.std(best_metrics):.4f}")

    # Final evaluation on task / rest sets
    best_idx  = int(np.argmax(best_metrics))
    best_ckpt = best_paths[best_idx]
    criterion = nn.CrossEntropyLoss(weight=bwt, ignore_index=-100)

    for split, src in [('task', cfg['dataset']['task_3tr_dir']),
                       ('rest', cfg['dataset']['rest_3tr_dir'])]:
        m = BlinkStream(pretrain_ckpt=cfg['data']['pretrain_ckpt'],
                        lstm_hidden=cfg['model']['longformer_hidden'],
                        lstm_layers=cfg['model']['longformer_layers'])
        m.load_state_dict(torch.load(best_ckpt, map_location='cpu'))
        m = m.to(device).eval()

        files  = [f for s in _get_subject_files(src).values()
                  for f in s]
        loader = DataLoader(BlinkDataset(files, is_train=False),
                            batch_size=tr_cfg['batch_size'],
                            shuffle=False, collate_fn=collate_fn,
                            num_workers=tr_cfg['num_workers'])
        csv_dir = (cfg['output']['result_task_dir']
                   if split == 'task'
                   else cfg['output']['result_rest_dir'])
        _, f1, yt, yp = evaluate(m, loader, criterion, device,
                                  csv_dir=csv_dir)
        print(f"{split.upper()} final F1: {f1:.4f}")
        if yt:
            print(classification_report(
                yt, yp, labels=[0, 1, 2],
                target_names=['NoBlink', 'Blink', 'LongBlink'],
                digits=4, zero_division=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)