"""TIFF output shared by the GUI and CLI. No color transforms on export."""
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms


def _rgb_profile(path):
    # Read headers only. Restrict passthrough to native RGB inputs whose
    # samples the loader keeps in the original encoding (in particular, no RAW).
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.photometric == 2 and page.samplesperpixel == 3 and page.dtype in (np.uint8, np.uint16):
                return page.tags.valueof(34675)
    elif suffix in (".jpg", ".jpeg", ".jpe", ".png", ".webp"):
        with Image.open(path) as image:
            if image.mode == "RGB":
                return image.info.get("icc_profile")
    return None


def common_rgb_profile(paths):
    """Snapshot one verified, byte-identical profile or leave the result untagged."""
    common = None
    for path in paths:
        try:
            profile = _rgb_profile(path)
            if not profile or (common is not None and profile != common):
                return None
            if common is None:
                parsed = ImageCms.getOpenProfile(io.BytesIO(profile))
                if parsed.profile.xcolor_space.strip() != "RGB":
                    return None
                common = profile
        except Exception:
            # Unreadable/invalid optional metadata must not prevent stacking.
            return None
    return common


def write_tiff(path, bgr, compression="none", icc_profile=None):
    """Write already quantized BGR samples as a single interleaved RGB page."""
    if compression not in ("none", "lzw"):
        raise ValueError("TIFF compression must be none or lzw")
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype not in (np.uint8, np.uint16) or not bgr.size:
        raise ValueError("TIFF requires three unsigned 8-bit or 16-bit channels")
    path = Path(path)
    # Preserve an existing destination if encoding fails or the disk fills up.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tif", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        tifffile.imwrite(
            temp, bgr[:, :, ::-1], photometric="rgb", planarconfig="contig",
            byteorder="<", rowsperstrip=64, metadata=None, predictor=False,
            compression=None if compression == "none" else "lzw",
            iccprofile=icc_profile, bigtiff=bgr.nbytes >= 2**32 - 2**25,
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
