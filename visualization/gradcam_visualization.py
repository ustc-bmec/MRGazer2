"""
Guided Grad-CAM visualisation for all four decoded eye-movement states:
  Fixation, Saccade, Blink, Long Blink.

Iterates over all subjects in the dataset directory, computes Grad-CAM
heatmaps for high-confidence correctly-predicted frames, and saves
PNG overlays.
"""

import os, sys, glob, pickle, argparse, yaml, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.resnet_attention import SupConResNet
from models.multimodal.cmaf_model import CMAFModel
from models.dual_stream.stream_blink_longformer import BlinkStream

warnings.filterwarnings('ignore')


# ── Label routing ─────────────────────────────────────────────────────────────
# Maps raw label → (model_name, target_class_idx, display_name)
LABEL_ROUTE = {
    0: ('fixsacc', 0, 'Fixation'),
    1: ('fixsacc', 1, 'Saccade'),
    2: ('blink',   1, 'Blink'),
    3: ('blink',   0, 'No_Blink'),
    4: ('blink',   2, 'Long_Blink'),
}
PROB_THRESH = 0.90


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

class GradCAM:
    def __init__(self, model, target_layer):
        self.model       = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, 'activations', o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, 'gradients', go[0].detach()))

    def compute(self, output, frame_idx, target_class, size=(80, 80)):
        self.model.zero_grad()
        grad_t = torch.zeros_like(output)
        grad_t[0, frame_idx, target_class] = 1.0
        output.backward(grad_t)

        act = self.activations[frame_idx]    # (C, H, W)
        grd = self.gradients[frame_idx]
        w   = grd.mean(dim=(1, 2))
        cam = torch.relu((w[:, None, None] * act).sum(0))
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0),
                            size=size, mode='bilinear',
                            align_corners=False).squeeze()
        return cam.cpu().numpy()


# ── Utilities ─────────────────────────────────────────────────────────────────

def _norm(data):
    mask = (data != 0)
    if mask.sum() == 0:
        return data
    mean = data[mask].mean()
    data = data / (mean + 1e-8)
    data[~np.isfinite(data)] = 0
    return data


def _add_orient_labels(ax, H=80, W=80):
    kw = dict(color='white', fontsize=7, fontweight='bold',
              ha='center', va='center', clip_on=False)
    ax.text(W / 2, 5,     'L', **kw)
    ax.text(W - 5, H / 2, 'A', **kw)
    ax.text(W / 2, H - 5, 'R', **kw)
    ax.text(5,     H / 2, 'P', **kw)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg):
    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = cfg['dataset']['task_3tr_dir']
    fig_dir  = cfg['output']['gradcam_fig_dir']
    os.makedirs(fig_dir, exist_ok=True)

    # Load Blink model
    model_blink = BlinkStream(
        pretrain_ckpt=cfg['data']['pretrain_ckpt'],
        lstm_hidden=cfg['model']['longformer_hidden'],
        lstm_layers=cfg['model']['longformer_layers'])
    blink_ckpt = os.path.join(cfg['output']['model_save_dir'],
                              'blink_best.pth')
    if os.path.exists(blink_ckpt):
        model_blink.load_state_dict(
            torch.load(blink_ckpt, map_location='cpu'))
    model_blink.to(device).eval()

    # Load CMAF model
    model_fs = CMAFModel(
        pretrain_ckpt=cfg['data']['pretrain_ckpt'],
        max_frames=cfg['model']['vit_max_frames'])
    fs_ckpt = os.path.join(cfg['output']['model_save_dir'],
                           'cmaf_best.pth')
    if os.path.exists(fs_ckpt):
        model_fs.load_state_dict(
            torch.load(fs_ckpt, map_location='cpu'))
    model_fs.to(device).eval()

    # Register Grad-CAM hooks on layer4
    gradcam_blink = GradCAM(
        model_blink,
        model_blink.backbone.encoder.layer4[0].conv2)
    gradcam_fs = GradCAM(
        model_fs,
        model_fs.backbone.encoder.layer4[0].conv2)

    # Iterate subjects
    subjects = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    for subj in subjects:
        subj_dir = os.path.join(data_dir, subj)
        out_dir  = os.path.join(fig_dir, subj)
        os.makedirs(out_dir, exist_ok=True)

        cache_path = os.path.join(subj_dir, '_gradcam_cache.pkl')
        cache = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    cache = pickle.load(f)
            except Exception:
                pass

        h5_files = glob.glob(os.path.join(subj_dir, '*.h5'))
        n_saved  = 0

        for h5_path in h5_files:
            fname     = os.path.basename(h5_path).replace('.h5', '')
            direction = 1 if '_AP_' in fname.upper() else 0

            try:
                with h5py.File(h5_path, 'r') as hf:
                    img_np = np.array(hf['data'])
                    lbl_np = np.array(hf['label'])
            except Exception:
                continue

            for ch in range(3):
                img_np[:, ch] = _norm(img_np[:, ch])

            n_fr  = min(24, len(lbl_np))
            tensor = (torch.from_numpy(img_np[:n_fr])
                      .unsqueeze(0).float().to(device))

            with torch.no_grad():
                out_blink = model_blink(tensor, seq_len=[n_fr])
                prb_blink = torch.softmax(out_blink, -1)
                prd_blink = out_blink.argmax(-1).squeeze(0).cpu().numpy()

                xyz_z  = torch.zeros(1, n_fr, 24).to(device)
                dir_t  = torch.tensor([direction]).to(device)
                hxyz_t = torch.tensor([False]).to(device)
                out_fs, _, _ = model_fs(tensor, xyz_z, dir_t,
                                        hxyz_t, seq_len=[n_fr])
                prb_fs  = torch.softmax(out_fs, -1)
                prd_fs  = out_fs.argmax(-1).squeeze(0).cpu().numpy()

            for fi in range(n_fr):
                raw_lbl = int(lbl_np[fi]) if not np.isnan(lbl_np[fi]) else -1
                if raw_lbl not in LABEL_ROUTE:
                    continue

                mname, tcls, cname = LABEL_ROUTE[raw_lbl]
                if mname == 'blink':
                    if prd_blink[fi] != tcls:
                        continue
                    prob = prb_blink[0, fi, tcls].item()
                else:
                    if prd_fs[fi] != tcls:
                        continue
                    prob = prb_fs[0, fi, tcls].item()

                if prob < PROB_THRESH:
                    continue

                key = f"{fname}_f{fi}"
                if key not in cache:
                    t_grad = tensor.detach().clone().requires_grad_(True)
                    if mname == 'blink':
                        model_blink.lstm.train()
                        o = model_blink(t_grad, seq_len=[n_fr])
                        cam = gradcam_blink.compute(o, fi, tcls)
                    else:
                        o, _, _ = model_fs(t_grad, xyz_z, dir_t,
                                           hxyz_t, seq_len=[n_fr])
                        cam = gradcam_fs.compute(o, fi, tcls)
                    bg  = img_np[fi, 0]
                    cache[key] = dict(bg=bg, cam=cam,
                                      cname=cname, prob=prob)

                entry = cache[key]
                fig, ax = plt.subplots(figsize=(2, 2))
                ax.imshow(entry['bg'], cmap='gray', aspect='equal')
                vmin, vmax = np.percentile(entry['cam'], [50, 99])
                ax.imshow(entry['cam'], cmap='inferno', alpha=0.5,
                          vmin=vmin, vmax=vmax, aspect='equal')
                _add_orient_labels(ax)
                ax.axis('off')
                ax.set_title(f"{entry['cname']} p={entry['prob']:.2f}",
                             fontsize=8, pad=2)

                save_path = os.path.join(
                    out_dir,
                    f"{subj}_{fname}_f{fi:02d}_{entry['cname']}.png")
                fig.savefig(save_path, dpi=300, bbox_inches='tight',
                            pad_inches=0.01)
                plt.close(fig)
                n_saved += 1

        with open(cache_path, 'wb') as f:
            pickle.dump(cache, f)
        print(f"{subj}: saved {n_saved} figures")

    print(f"Grad-CAM complete. Output: {fig_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)