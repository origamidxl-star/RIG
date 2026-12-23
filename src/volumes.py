"""Preprocess RadGenome volumes and organ masks."""

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from .data import HIERARCHY, RADGENOME

MASK_NAMES = tuple(HIERARCHY["fine_names"]) + tuple(
    group["name"] for group in HIERARCHY["coarse_groups"]
    if group["mask_mode"] == "direct_whole"
)


def mask_sources():
    sources = {name: [name.replace("_", " ")] for name in MASK_NAMES}
    for name in ("kidney", "adrenal_gland", "kidney_cyst", "humerus", "scapula",
                 "clavicula", "subclavian_artery", "common_carotid_artery", "brachiocephalic_vein"):
        organ = "clavicle" if name == "clavicula" else name.replace("_", " ")
        sources[name] = [f"left {organ}", f"right {organ}"]
    for name in MASK_NAMES:
        if name.startswith("lung_"):
            _, level, _, side = name.split("_")
            sources[name] = [f"{side} lung {level} lobe"]
    sources["vertebrae"] = [
        f"{part} vertebrae {i} ({part[0]}{i})"
        for part, count in [("cervical", 7), ("thoracic", 12)] for i in range(1, count + 1)
    ]
    sources["ribs"] = [f"{side} rib {i}" for side in ("left", "right") for i in range(1, 13)]
    sources["costal_cartilages"] = ["costal cartilage"]
    sources["bronchi"] = ["bronchie"]
    sources["thyroid"] = ["thyroid gland"]
    return sources


MASK_SOURCES = mask_sources()


def preprocess(ct_path, mask_dir=None, shape=tuple(RADGENOME["shape_zyx"])):
    image = nib.load(ct_path)
    orient = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(image.affine), nib.orientations.axcodes2ornt("LPS")
    )
    ct = nib.orientations.apply_orientation(np.asarray(image.dataobj), orient)
    scale = tuple(target / size for target, size in zip(shape, ct.shape[::-1]))
    # CT is stored in XYZ order and packed masks in ZYX order.
    arrays = {"ct": zoom(ct.astype(np.float64), scale[::-1], order=1).astype(np.int16)}
    if mask_dir is not None:
        packed = []
        for name in MASK_NAMES:
            mask = np.zeros(image.shape, dtype=bool)
            for source in MASK_SOURCES[name]:
                mask |= np.asarray(nib.load(mask_dir / f"{source}.nii.gz").dataobj, dtype=bool)
            zyx = nib.orientations.apply_orientation(mask, orient).T
            resized = zoom(zyx, scale, order=0)
            packed.append(np.packbits(resized, axis=-1, bitorder="little"))
        arrays["masks"] = np.stack(packed)
    return arrays


def prepare_volume(name, dataset, output):
    patient, exam, _ = name.rsplit("_", 2)
    split = patient.split("_")[0]
    path = dataset / f"{split}_preprocessed" / patient / f"{patient}{exam}" / name
    masks = None
    if split == "train":
        masks = dataset / "train_anatomy_mask" / ("seg_" + name.removesuffix(".nii.gz"))
    np.savez_compressed(output / "volumes" / (name + ".npz"), **preprocess(path, masks))
