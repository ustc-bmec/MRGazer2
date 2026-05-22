"""
Eye region extraction from raw fMRI volumes.

Uses morphological opening operations and connected-component
analysis to localize bilateral eyeball regions in each fMRI volume,
then saves cropped eye patches and bounding-box metadata to HDF5.
"""

import os
import argparse
import yaml
import numpy as np
import h5py
import nibabel as nib
from scipy.ndimage import binary_opening
from skimage import measure
import matplotlib
matplotlib.use('Agg')


# ── Bounding-box utilities ────────────────────────────────────────────────────

def _pad_bbox_z(minz, maxz):
    """Extend z-range by 3–4 slices with boundary protection."""
    if minz - 3 < 0:
        if minz - 2 < 0:
            maxz += 3 if minz - 1 < 0 else (minz := minz - 1, maxz + 3)[1]
        else:
            minz -= 2
            maxz += 3
    else:
        minz -= 3
        maxz += 4
    return minz, maxz


def expand_bbox(bbox):
    """Expand a 3-D bounding box by fixed margins."""
    minr, minc, minz, maxr, maxc, maxz = bbox
    minr -= 11; minc -= 11
    maxr += 11; maxc += 26
    minz, maxz = _pad_bbox_z(minz, maxz)
    return minr, minc, minz, maxr, maxc, maxz


def build_3d_mask(l_bbox, r_bbox, vol_shape=(130, 130, 85)):
    """Create a binary 3-D mask covering both eye bounding boxes."""
    mask = np.zeros(vol_shape, dtype=np.float32)
    for bbox in (l_bbox, r_bbox):
        minr, minc, minz, maxr, maxc, maxz = expand_bbox(bbox)
        mask[minr:maxr, minc + 65:maxc + 65, minz:maxz] = 1
    return mask


# ── Image resizing ────────────────────────────────────────────────────────────

def resize_to_square(image, target=80):
    """Zero-pad a 2-D image to (target × target)."""
    h, w = image.shape
    ph = (target - h) // 2
    pw = (target - w) // 2
    pad_t = ph + (1 if (target - h) % 2 != 0 else 0)
    pad_l = pw + (1 if (target - w) % 2 != 0 else 0)
    return np.pad(image,
                  ((pad_t, ph), (pad_l, pw)),
                  mode='constant', constant_values=0)


# ── Per-volume processing ─────────────────────────────────────────────────────

def _segment_eyes(slice_2d):
    """
    Apply binarisation + morphological opening on a single 2-D slice
    and return region properties of candidate eyeball blobs.
    """
    threshold = np.mean(slice_2d) * 1.2
    binary = (slice_2d > threshold).astype(float)
    opened = binary_opening(binary,
                            structure=np.ones((5, 4))).astype(float)
    labeled, _ = measure.label(opened, connectivity=1, return_num=True)
    props = measure.regionprops(labeled)
    return props


def process_fmri_volume(nifti_path):
    """
    Extract bilateral eye bounding boxes and masked eye voxels for
    every TR in a 4-D fMRI NIfTI file.

    Returns
    -------
    eye_data : np.ndarray, shape (130, 130, 85, T), float16
    l_bboxes, r_bboxes : lists of (minr,maxr,minc,maxc,minz,maxz) per TR
    centroids : list of [(l_centroid), (r_centroid)] per TR
    """
    img = nib.load(nifti_path)
    data = img.get_fdata().astype(np.float32)
    T = data.shape[3]

    eye_data = np.zeros((130, 130, 85, T), dtype=np.float16)
    l_bboxes, r_bboxes, centroids = [], [], []

    # Carry-forward state for failed frames
    prev_mask = np.zeros((130, 130, 85), dtype=np.float32)
    prev_l = prev_r = (0, 0, 0, 0, 0, 0)
    prev_lc = prev_rc = (0.0, 0.0, 0.0)

    for t in range(T):
        vol = data[:, :, :, t]
        ref_slice = vol[:, :, 9]
        try:
            props = _segment_eyes(ref_slice)
            if len(props) < 2:
                raise ValueError("Fewer than 2 regions detected.")

            l_prop, r_prop = props[0], props[1]
            l_bbox_2d = l_prop.bbox          # (minr, minc, maxr, maxc)
            r_bbox_2d = r_prop.bbox

            # Derive z-range from 3-D data (slices 0..84)
            l_bbox = (*l_bbox_2d[:2], 0, *l_bbox_2d[2:], 84)
            r_bbox = (*r_bbox_2d[:2], 0, *r_bbox_2d[2:], 84)

            mask = build_3d_mask(l_bbox, r_bbox)
            lc = l_prop.centroid
            rc = r_prop.centroid

            prev_mask, prev_l, prev_r = mask, l_bbox, r_bbox
            prev_lc, prev_rc = lc, rc
        except Exception:
            mask = prev_mask
            l_bbox, r_bbox = prev_l, prev_r
            lc, rc = prev_lc, prev_rc

        eye_data[:, :, :, t] = (mask * vol).astype(np.float16)
        l_bboxes.append(l_bbox)
        r_bboxes.append(r_bbox)
        centroids.append([lc, rc])

    return eye_data, l_bboxes, r_bboxes, centroids


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg):
    raw_dir  = cfg['data']['raw_fmri_dir']
    save_dir = cfg['dataset']['task_coord_dir']
    os.makedirs(save_dir, exist_ok=True)

    nifti_files = [f for f in os.listdir(raw_dir) if f.endswith('.nii.gz')]
    print(f"Found {len(nifti_files)} NIfTI files.")

    for fname in nifti_files:
        subject_id = fname.split('_')[0]
        out_path = os.path.join(save_dir, fname.replace('.nii.gz', '.h5'))
        if os.path.exists(out_path):
            continue

        print(f"Processing {fname} ...")
        nifti_path = os.path.join(raw_dir, fname)
        try:
            eye_data, l_bboxes, r_bboxes, centroids = \
                process_fmri_volume(nifti_path)
        except Exception as e:
            print(f"  Failed: {e}")
            continue

        with h5py.File(out_path, 'w') as hf:
            hf.create_dataset('eye',      data=eye_data,
                              compression='gzip')
            hf.create_dataset('bbox',     data=[l_bboxes, r_bboxes],
                              compression='gzip')
            hf.create_dataset('centroid', data=centroids,
                              compression='gzip')
        print(f"  Saved → {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default_config.yaml')
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)