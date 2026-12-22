#!/usr/bin/env python3
"""Cache CTransformer's contact voxel masks for later glTF export."""
import argparse
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'Capp'))
from controller.files import StageProgress
from contact_measurement import build_and_write_contact_cache


def precompute_contact_masks(labels, segmentation, cache, progress=None):
    """Write sparse pair masks for one segmentation."""
    pairs, _, _, _ = build_and_write_contact_cache(labels, segmentation, cache, progress)
    print(f'Saved {len(pairs)} contact masks to {cache}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segmentation', type=Path, help='CTransformer SegCell.nii.gz')
    parser.add_argument('cache', type=Path, help='Destination sparse contact-mask cache')
    parser.add_argument('--progress-file', type=Path)
    args = parser.parse_args()
    progress = StageProgress(args.progress_file) if args.progress_file else None
    try:
        labels = np.asanyarray(nib.load(args.segmentation).dataobj)
        precompute_contact_masks(labels, args.segmentation, args.cache, progress)
        if progress:
            progress.update(status='completed', stage='done', percent=100)
    except (OSError, ValueError, RuntimeError) as error:
        if progress:
            progress.update(status='failed', error=str(error))
        parser.exit(1, f'Contact-mask caching failed: {error}\n')


if __name__ == '__main__':
    main()
