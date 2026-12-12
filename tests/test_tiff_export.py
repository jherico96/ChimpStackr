import numpy as np
import pytest
import tifffile
from PIL import ImageCms

from src.tiff_export import common_rgb_profile, write_tiff


def test_profile_consensus(tmp_path):
    rgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
    a, b = tmp_path / "a.TIF", tmp_path / "b.tif"
    data = np.zeros((3, 5, 3), np.uint16)
    write_tiff(a, data, icc_profile=rgb)
    write_tiff(b, data, icc_profile=rgb)
    assert common_rgb_profile([a, b]) == rgb
    for profile in (None, b"broken", lab):
        write_tiff(b, data, icc_profile=profile)
        assert common_rgb_profile([b]) is None
        assert common_rgb_profile([a, b]) is None
    write_tiff(b, data)
    with tifffile.TiffFile(b) as tif:
        assert 34675 not in tif.pages[0].tags


def test_invalid_tiff_preserves_existing_file(tmp_path):
    dest = tmp_path / "result.tif"
    dest.write_bytes(b"original")
    with pytest.raises(ValueError):
        write_tiff(dest, np.zeros((1, 1, 3), np.uint8), "jpeg")
    with pytest.raises(ValueError):
        write_tiff(dest, np.zeros((1, 1, 4), np.uint16))
    assert dest.read_bytes() == b"original"
