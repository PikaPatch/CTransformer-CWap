"""Contact-shell and pair-mask calculation shared by CTransformer workflows."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage


CONTACT_AREA_WEIGHT = 1.2031


def build_contact_shell(segmented_arr, progress=None):
    """Build the union of one-voxel outer shells used in CTransformer statistics."""
    cell_bone_mask = np.zeros(segmented_arr.shape, dtype=bool)
    cell_labels = np.unique(segmented_arr)[1:]
    for index, cell_idx in enumerate(cell_labels, start=1):
        this_cell_arr = segmented_arr == cell_idx
        dilated = ndimage.binary_dilation(this_cell_arr, iterations=1)
        cell_bone_mask |= np.logical_xor(dilated, this_cell_arr)
        if progress is not None:
            progress.update(stage='building_contact_shell', percent=10 * index // len(cell_labels),
                            cells_done=index, cells_total=len(cell_labels))
    return cell_bone_mask


def find_contact_pairs(segmented_arr, cell_bone_mask, progress=None):
    """Find pairs with exactly two labels in a shell voxel's 26-neighborhood."""
    x_max, y_max, z_max = segmented_arr.shape
    boundary_elements = set()
    shell_coordinates = np.argwhere(cell_bone_mask)
    for index, (x, y, z) in enumerate(shell_coordinates):
        x_range = range(max(0, x - 1), min(x_max - 1, x + 1) + 1)
        y_range = range(max(0, y - 1), min(y_max - 1, y + 1) + 1)
        z_range = range(max(0, z - 1), min(z_max - 1, z + 1) + 1)
        neighbors = segmented_arr[np.ix_(x_range, y_range, z_range)]
        neighbor_labels = np.unique(neighbors)[1:]
        if len(neighbor_labels) == 2:
            boundary_elements.add(tuple(sorted(map(int, neighbor_labels))))
        if progress is not None and index % 100000 == 0:
            progress.update(stage='finding_contact_pairs',
                            percent=10 + 10 * index // max(1, len(shell_coordinates)),
                            shell_voxels_done=index, shell_voxels_total=len(shell_coordinates))
    return sorted(boundary_elements)


def pair_contact_mask(segmented_arr, cell_bone_mask, label_a, label_b):
    """Return CTransformer's pairwise contact mask and its voxel count."""
    dilated_a = ndimage.binary_dilation(segmented_arr == label_a, iterations=1)
    dilated_b = ndimage.binary_dilation(segmented_arr == label_b, iterations=1)
    contact_mask = dilated_a & dilated_b & cell_bone_mask
    return contact_mask, int(np.count_nonzero(contact_mask))


def segmentation_checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_contact_cache(path, shape, pairs, offsets, voxel_indices, source_sha256):
    """Atomically save all pair masks as compact flat voxel indices."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pairs = np.asarray(pairs, dtype=np.int32).reshape((-1, 2))
    offsets = np.asarray(offsets, dtype=np.int64)
    voxel_indices = np.asarray(voxel_indices, dtype=np.int32)
    if (len(offsets) != len(pairs) + 1 or offsets[0] != 0
            or offsets[-1] != len(voxel_indices) or np.any(np.diff(offsets) <= 0)
            or np.any(voxel_indices < 0) or np.any(voxel_indices >= np.prod(shape))):
        raise ValueError('Contact cache indices and offsets are inconsistent')
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(file, schema_version=np.asarray(1, dtype=np.uint8),
                                shape=np.asarray(shape, dtype=np.int32), pairs=pairs,
                                offsets=offsets, voxel_indices=voxel_indices,
                                source_sha256=np.asarray(source_sha256))
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_contact_cache(path, expected_shape, expected_sha256):
    """Read a saved mask cache only when it matches the current segmentation."""
    with np.load(path, allow_pickle=False) as archive:
        schema_version = int(archive['schema_version'])
        shape = archive['shape'].astype(int)
        pairs = archive['pairs'].astype(np.int32)
        offsets = archive['offsets'].astype(np.int64)
        voxel_indices = archive['voxel_indices'].astype(np.int32)
        source_sha256 = str(archive['source_sha256'].item())
    if (schema_version != 1 or tuple(shape) != tuple(expected_shape)
            or source_sha256 != expected_sha256 or pairs.ndim != 2 or pairs.shape[1] != 2
            or len(offsets) != len(pairs) + 1 or offsets[0] != 0
            or offsets[-1] != len(voxel_indices) or np.any(np.diff(offsets) <= 0)
            or np.any(pairs <= 0) or np.any(pairs[:, 0] >= pairs[:, 1])
            or np.any(voxel_indices < 0) or np.any(voxel_indices >= np.prod(shape))):
        raise ValueError('Contact cache does not match the current segmentation or has invalid data')
    return pairs, offsets, voxel_indices


def build_contact_cache_data(segmented_arr, progress=None, *, shell=None, candidates=None):
    """Calculate CTransformer contact pairs once and retain each sparse mask."""
    cell_labels = np.unique(segmented_arr)
    cell_labels = cell_labels[cell_labels > 0]
    shell = shell if shell is not None else build_contact_shell(segmented_arr, progress)
    if progress is not None:
        progress.update(stage='finding_contact_pairs', percent=10,
                        cells_done=len(cell_labels), cells_total=len(cell_labels))
    candidates = candidates if candidates is not None else find_contact_pairs(segmented_arr, shell, progress)
    accepted_pairs = []
    offsets = [0]
    sparse_masks = []
    for index, (label_a, label_b) in enumerate(candidates, start=1):
        mask, count = pair_contact_mask(segmented_arr, shell, label_a, label_b)
        if count > 2:
            accepted_pairs.append((label_a, label_b))
            sparse_masks.append(np.flatnonzero(mask).astype(np.int32))
            offsets.append(offsets[-1] + count)
        if progress is not None:
            progress.update(stage='saving_contact_masks',
                            percent=20 + 30 * index // max(1, len(candidates)),
                            pairs_done=index, pairs_total=len(candidates))
    voxel_indices = np.concatenate(sparse_masks) if sparse_masks else np.empty(0, dtype=np.int32)
    return np.asarray(accepted_pairs, dtype=np.int32).reshape((-1, 2)), np.asarray(offsets), voxel_indices


def build_and_write_contact_cache(segmented_arr, segmentation_path, cache_path, progress=None):
    pairs, offsets, voxel_indices = build_contact_cache_data(segmented_arr, progress)
    digest = segmentation_checksum(segmentation_path)
    write_contact_cache(cache_path, segmented_arr.shape, pairs, offsets, voxel_indices, digest)
    return pairs, offsets, voxel_indices, digest
