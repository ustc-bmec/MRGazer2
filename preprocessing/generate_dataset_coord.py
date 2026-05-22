"""
Generate per-TR HDF5 dataset samples with IJK → XYZ coordinate conversion.

For each valid TR in every subject scan, this script:
  1. Extracts three-channel (t-1, t, t+1) eye-patch images per slice.
  2. Aligns multi-label targets (FixSacc, Blink, X, Y, Pupil).
  3. Converts eyeball bounding-box corner coordinates from voxel (IJK)
     space to physical (XYZ) space using scan-specific affine matrices.
  4. Saves image, label, ijk, and xyz arrays to compressed HDF5 files.

Supports both task-fMRI (MOVIE1–4) and resting-state (REST1/REST2)
acquisitions via a unified file-name parsing convention.

Corner index layout (24-dim xyz / ijk vector per frame):
  [ 0- 2]  left-eye  top-left   (i=minc_l, j=minr_l, k=id_z)
  [ 3- 5]  left-eye  top-right  (i=maxc_l, j=minr_l, k=id_z)
  [ 6- 8]  left-eye  bot-left   (i=minc_l, j=maxr_l, k=id_z)
  [ 9-11]  left-eye  bot-right  (i=maxc_l, j=maxr_l, k=id_z)
  [12-14]  right-eye top-left   (i=minc_r, j=minr_r, k=id_z)
  [15-17]  right-eye top-right  (i=maxc_r, j=minr_r, k=id_z)
  [18-20]  right-eye bot-left   (i=minc_r, j=maxr_r, k=id_z)
  [21-23]  right-eye bot-right  (i=maxc_r, j=maxr_r, k=id_z)
"""

import os
import glob
import argparse
import yaml
import traceback
import multiprocessing as mp
from datetime import datetime
from functools import partial

import numpy as np
import h5py
from nibabel import affines
from tqdm import tqdm


# ── Sequence length table (task scans) ───────────────────────────────────────
TASK_PARAMS = {
    '1': (921, 12),
    '2': (918, 12),
    '3': (915, 12),
    '4': (901, 13),
}
REST_LENGTH    = 900
REST_INIT_TIME = 0


# ── Image utilities ───────────────────────────────────────────────────────────

def resize_to_square(image, target=80):
    h, w = image.shape
    ph = (target - h) // 2
    pw = (target - w) // 2
    pad_t = ph + (1 if (target - h) % 2 != 0 else 0)
    pad_l = pw + (1 if (target - w) % 2 != 0 else 0)
    return np.pad(image, ((pad_t, ph), (pad_l, pw)),
                  mode='constant', constant_values=0)


def make_image(bbox_arr, eye_slice_2d, id_time):
    """Crop left + right eye patches and stack vertically → (≤80, 80)."""
    bl = bbox_arr[0][id_time]
    br = bbox_arr[1][id_time]
    minr_l, maxr_l, minc_l, maxc_l = (int(bl[0]), int(bl[1]),
                                       int(bl[2]), int(bl[3]))
    minr_r, maxr_r, minc_r, maxc_r = (int(br[0]), int(br[1]),
                                       int(br[2]), int(br[3]))
    minc = min(minc_l, minc_r)
    maxc = max(maxc_l, maxc_r)
    img_l = eye_slice_2d[minr_l:maxr_l + 1, minc:maxc + 1].astype(np.float32)
    img_r = eye_slice_2d[minr_r:maxr_r + 1, minc:maxc + 1].astype(np.float32)
    return resize_to_square(np.vstack([img_l, img_r]))


# ── Coordinate conversion ─────────────────────────────────────────────────────

def get_8_corner_ijk(bbox_arr, id_time, id_z):
    bl = bbox_arr[0][id_time]
    br = bbox_arr[1][id_time]
    minr_l, maxr_l = int(bl[0]), int(bl[1])
    minc_l, maxc_l = int(bl[2]), int(bl[3])
    minr_r, maxr_r = int(br[0]), int(br[1])
    minc_r, maxc_r = int(br[2]), int(br[3])
    k = float(id_z)
    return np.array([
        [minc_l, minr_l, k], [maxc_l, minr_l, k],
        [minc_l, maxr_l, k], [maxc_l, maxr_l, k],
        [minc_r, minr_r, k], [maxc_r, minr_r, k],
        [minc_r, maxr_r, k], [maxc_r, maxr_r, k],
    ], dtype=np.float32)


def ijk_to_xyz(corners_ijk, affine_mat):
    return affines.apply_affine(affine_mat, corners_ijk).astype(np.float32)


# ── File-name parsing ─────────────────────────────────────────────────────────

def parse_filename(data_filename):
    """
    Returns (label_filename, task_key, is_rest).
    task_key: 'MOVIE1'..'MOVIE4' or 'REST1'/'REST2'.
    """
    base  = os.path.splitext(data_filename)[0]
    parts = base.split('_')
    if len(parts) < 4:
        return None, None, None
    subj_id      = parts[0]
    task_key_raw = parts[3]
    if 'MOVIE' in task_key_raw:
        label_key  = task_key_raw.replace('MOVIE', 'MOV')
        is_rest    = False
    elif 'REST' in task_key_raw:
        label_key  = task_key_raw
        is_rest    = True
    else:
        return None, None, None
    label_fname = f"{subj_id}_7T_{label_key}_eyetrack.h5"
    return label_fname, task_key_raw, is_rest


def find_affine(affine_dir, subj_id, task_key):
    """Search for affine .npy matching either tfMRI or rfMRI prefix."""
    pattern = os.path.join(affine_dir,
                           f"{subj_id}_7T_*MRI_{task_key}_*.npy")
    matches = glob.glob(pattern)
    return np.load(matches[0]) if matches else None


def output_exists(save_dir, h5_file, id_time):
    base     = os.path.splitext(h5_file)[0]
    subj_dir = os.path.join(save_dir, base.split('_')[0])
    return os.path.exists(os.path.join(subj_dir,
                                       f"{base}_{id_time}.h5"))


# ── Per-file worker ───────────────────────────────────────────────────────────

def process_file(h5_file, raw_dir, label_dir, affine_dir, save_dir):
    logs, n_ok, n_skip = [], 0, 0

    label_fname, task_key, is_rest = parse_filename(h5_file)
    if label_fname is None:
        logs.append(f"[SKIP] Cannot parse filename: {h5_file}")
        return h5_file, logs, 0, 0

    label_path = os.path.join(label_dir, label_fname)
    if not os.path.exists(label_path):
        logs.append(f"[SKIP] Label not found: {label_fname}")
        return h5_file, logs, 0, 0

    # Sequence length
    if is_rest:
        length, init_time = REST_LENGTH, REST_INIT_TIME
    else:
        char = task_key[-1]
        if char not in TASK_PARAMS:
            logs.append(f"[SKIP] Unknown task char '{char}' in {h5_file}")
            return h5_file, logs, 0, 0
        length, init_time = TASK_PARAMS[char]

    # Affine matrix
    subj_id    = h5_file.split('_')[0]
    affine_mat = find_affine(affine_dir, subj_id, task_key)
    has_affine = affine_mat is not None
    if not has_affine:
        logs.append(f"[WARN] Affine not found for {h5_file}; xyz → NaN")

    # Load labels
    try:
        with h5py.File(label_path, 'r') as lf:
            if lf['FixSacc'].shape[0] < length:
                logs.append(f"[SKIP] Label too short: {label_fname}")
                return h5_file, logs, 0, 0
            fixsacc = lf['FixSacc'][:]
            blink   = lf['Blink'][:]
            x_lbl   = lf['X'][:]
            y_lbl   = lf['Y'][:]
            pupil   = lf['Pupil'][:]
    except Exception as e:
        logs.append(f"[ERROR] Label read failed {label_fname}: {e}")
        return h5_file, logs, 0, 0

    # Load raw eye data
    try:
        with h5py.File(os.path.join(raw_dir, h5_file), 'r') as rf:
            bbox_arr = rf['bbox'][:]
            t0       = max(0, init_time - 1)
            eye_data = rf['eye'][:, :, :, t0:length]
    except Exception as e:
        logs.append(f"[ERROR] Raw data read failed {h5_file}: {e}")
        return h5_file, logs, 0, 0

    # Per-TR loop
    for id_time in range(init_time, length - 1):
        if output_exists(save_dir, h5_file, id_time):
            n_skip += 1
            continue

        t_prev = max(0, id_time - 1)
        t_next = min(length - 1, id_time + 1)
        loc    = [t - t0 for t in (t_prev, id_time, t_next)]

        l_init = int(bbox_arr[0][id_time][4])
        l_end  = int(bbox_arr[0][id_time][5])
        r_init = int(bbox_arr[1][id_time][4])
        r_end  = int(bbox_arr[1][id_time][5])
        z_min  = max(l_init, r_init) + 2
        z_max  = min(l_end,  r_end)  - 2

        imgs, labels, ijks, xyzs = [], [], [], []
        for id_z in range(z_min, z_max):
            ch = [eye_data[:, :, id_z, l].astype(np.float32) for l in loc]
            patches = [make_image(bbox_arr, c,
                                  [t_prev, id_time, t_next][i])
                       for i, c in enumerate(ch)]
            if any(p.max() == 0 for p in patches):
                continue

            arr = np.stack(patches)                    # (3, 80, 80)
            fs  = fixsacc[id_time, id_z]
            bl  = blink[id_time, id_z]
            lx  = (np.nan if bl in (1, 2) else x_lbl[id_time, id_z])
            ly  = (np.nan if bl in (1, 2) else y_lbl[id_time, id_z])
            lp  = (np.nan if bl in (1, 2) else pupil[id_time, id_z])

            corners_ijk = get_8_corner_ijk(bbox_arr, id_time, id_z)
            xyz_flat = (ijk_to_xyz(corners_ijk, affine_mat).flatten()
                        if has_affine
                        else np.full(24, np.nan, dtype=np.float32))

            imgs.append(arr)
            labels.append([fs, bl, lx, ly, lp])
            ijks.append(corners_ijk.flatten())
            xyzs.append(xyz_flat)

        if not labels:
            continue

        # Interleave even/odd slices
        even = [i for i in range(len(labels)) if i % 2 == 0]
        odd  = [i for i in range(len(labels)) if i % 2 != 0]
        order = even + odd

        data_arr  = np.stack([imgs[i]   for i in order])
        label_arr = np.array([labels[i] for i in order])
        ijk_arr   = np.array([ijks[i]   for i in order], dtype=np.float32)
        xyz_arr   = np.array([xyzs[i]   for i in order], dtype=np.float32)

        base     = os.path.splitext(h5_file)[0]
        subj_dir = os.path.join(save_dir, base.split('_')[0])
        os.makedirs(subj_dir, exist_ok=True)
        out_path = os.path.join(subj_dir, f"{base}_{id_time}.h5")

        with h5py.File(out_path, 'w') as hf:
            hf.create_dataset('data',  data=data_arr,  compression='gzip')
            hf.create_dataset('label', data=label_arr, compression='gzip')
            hf.create_dataset('ijk',   data=ijk_arr,   compression='gzip')
            hf.create_dataset('xyz',   data=xyz_arr,   compression='gzip')
        n_ok += 1

    
    return h5_file, logs, n_ok, n_skip


def _worker(args):
    return process_file(*args)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg):
    raw_dir    = cfg['data']['raw_fmri_dir']
    label_dir  = cfg['data']['label_dir']
    affine_dir = cfg['data']['affine_dir']
    save_dir   = cfg['dataset']['task_coord_dir']
    n_workers  = cfg['preprocessing']['num_workers']
    log_path   = os.path.join(cfg['output']['log_dir'],
                              'generate_dataset_coord.log')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(cfg['output']['log_dir'], exist_ok=True)

    h5_files = sorted(os.listdir(raw_dir))
    print(f"Found {len(h5_files)} files | workers={n_workers}")

    args_list = [(f, raw_dir, label_dir, affine_dir, save_dir)
                 for f in h5_files]

    n_ok = n_skip = 0
    with open(log_path, 'a') as lf:
        lf.write(f"\n{'='*50}\n{datetime.now()}\n{'='*50}\n")
        with mp.Pool(n_workers) as pool:
            for _, msgs, ok, skip in tqdm(
                    pool.imap_unordered(_worker, args_list),
                    total=len(args_list), desc='Generating dataset'):
                n_ok   += ok
                n_skip += skip
                for m in msgs:
                    lf.write(m + '\n')
        lf.write(f"Done — created: {n_ok}, skipped: {n_skip}\n")

    print(f"Done — created: {n_ok} frames, skipped: {n_skip} frames")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)