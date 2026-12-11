"""Convert the PBGG OME-TIFFs (JPEG-2000, TIFF compression 33004) into standard tiled pyramidal TIFFs (JPEG Q 95,
256-px tiles, resolution kept) that libvips reads with the right colours.

libvips decodes compression 33004 with wrong colours (magenta glass, green nuclei) and OpenSlide refuses it; tifffile +
imagecodecs decode it correctly, so level 0 is decoded with tifffile and re-encoded with libvips (one extra lossy step).
PBGG-1 and PBGG-2 share four file names that are different slides, hence the prefix:

    python datasets/pbgg/convert.py <PBGG>/PBGG-1 <PBGG>/tif --prefix P1_
    python datasets/pbgg/convert.py <PBGG>/PBGG-2 <PBGG>/tif --prefix P2_

Needs `pip install tifffile imagecodecs zarr pyvips`. Idempotent (writes <name>.tmp.tif and renames at the end).
Output name: <prefix><stem without .ome>.tif, e.g. P1_1_003.tif.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import zarr


def convert(src: Path, out_dir: Path, prefix: str = "") -> str:
    import pyvips
    dst = out_dir / (prefix + src.name.replace(".ome.tiff", "") + ".tif")
    if dst.exists():
        return f"{src.name}: exists"
    t0 = time.time()
    with tifffile.TiffFile(src) as tf:
        page = tf.series[0].levels[0].pages[0]
        xres = page.tags["XResolution"].value
        unit = page.tags["ResolutionUnit"].value if "ResolutionUnit" in page.tags else 1
        mpp = (1e4 if int(unit) == 3 else 25400.0) / (xres[0] / xres[1])  # resolution unit 3 = cm, 2 = inch
        arr = np.asarray(zarr.open(tf.series[0].aszarr(level=0), mode="r")[:])
    assert arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8, arr.shape
    im = pyvips.Image.new_from_array(arr).copy(interpretation="srgb", xres=1000.0 / mpp, yres=1000.0 / mpp)
    tmp = dst.with_suffix(".tmp.tif")
    im.tiffsave(str(tmp), tile=True, tile_width=256, tile_height=256, pyramid=True, compression="jpeg", Q=95,
                bigtiff=True, resunit="cm")
    tmp.rename(dst)
    return f"{src.name}: mpp {mpp:.4f} -> {dst.name}, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("in_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(a.in_dir.glob("*.ome.tiff"))
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(convert, files, [a.out_dir] * len(files), [a.prefix] * len(files)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
