"""
Merge consecutive single-TR HDF5 samples into 3-TR sequence files.

Input directory structure (per subject):
    <coord_dir>/<subject_id>/<subject>_<scan>_<TR>.h5

Output directory structure:
    <trs_dir>/<subject_id>/<subject>_<scan>_sequence_<idx>.h5

Each output file concatenates data, label, ijk, and xyz arrays
from three consecutive TR samples along the frame axis.
"""

import os
import re
import argparse
import yaml
import numpy as np
import h5py
from tqdm import tqdm


def read_h5(path):
    try:
        with h5py.File(path, 'r') as hf:
            return (hf['data'][:], hf['label'][:],
                    hf['ijk'][:],  hf['xyz'][:])
    except Exception as e:
        print(f"[WARN] Cannot read {path}: {e}")
        return None, None, None, None


def merge_subject(subject_path, subject_out_dir):
    """
    Group files by scan prefix, sort by TR index, merge every 3 TRs.
    """
    all_files = [f for f in os.listdir(subject_path) if f.endswith('.h5')]

    # Group by scan prefix (everything before the trailing _<number>.h5)
    groups: dict[str, list[str]] = {}
    for fname in all_files:
        m = re.match(r'(.*)_(\d+)\.h5$', fname)
        if not m:
            continue
        prefix = m.group(1)
        groups.setdefault(prefix, []).append(fname)

    for prefix, flist in groups.items():
        flist.sort(key=lambda f: int(re.search(r'_(\d+)\.h5$', f).group(1)))

        for i in range(0, len(flist) - 2, 3):
            trio = flist[i:i + 3]
            if len(trio) < 3:
                break

            seq_idx  = i // 3
            out_name = f"{prefix}_sequence_{seq_idx}.h5"
            out_path = os.path.join(subject_out_dir, out_name)

            if os.path.exists(out_path):
                continue

            parts = [read_h5(os.path.join(subject_path, f)) for f in trio]
            if any(p[0] is None for p in parts):
                continue

            merged = {
                'data':  np.concatenate([p[0] for p in parts], axis=0),
                'label': np.concatenate([p[1] for p in parts], axis=0),
                'ijk':   np.concatenate([p[2] for p in parts], axis=0),
                'xyz':   np.concatenate([p[3] for p in parts], axis=0),
            }

            os.makedirs(subject_out_dir, exist_ok=True)
            with h5py.File(out_path, 'w') as hf:
                for key, arr in merged.items():
                    hf.create_dataset(key, data=arr, compression='gzip')


def main(cfg):
    src_dir = cfg['dataset']['task_coord_dir']
    dst_dir = cfg['dataset']['task_3tr_dir']
    os.makedirs(dst_dir, exist_ok=True)

    subjects = sorted([
        d for d in os.listdir(src_dir)
        if os.path.isdir(os.path.join(src_dir, d))
    ])
    print(f"Merging 3-TR sequences for {len(subjects)} subjects …")

    for subj in tqdm(subjects, desc='Subjects'):
        merge_subject(
            os.path.join(src_dir, subj),
            os.path.join(dst_dir, subj)
        )

    print("3-TR merge complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)