"""Pack data/processed/timeseries/*.parquet into several zips, each under GitHub's 25 MB upload limit.

Usage (from the project folder):  python scripts/make_data_zips.py
Output: data/zips/timeseries_part01.zip, timeseries_part02.zip, ...

Uses standard Deflate compression so Windows Explorer, macOS and `unzip` can all open the zips.
To restore: extract every part into data/processed/timeseries/ (they hold different files, no overlap).
"""
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "timeseries"
OUT = ROOT / "data" / "zips"
LIMIT = 24 * 1024 * 1024  # stay safely under 25 MB (zip headers add a little)


def compressed_size(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(path, path.name)
    return len(buf.getvalue())


files = sorted(SRC.glob("*.parquet"))
assert files, f"No Parquet files in {SRC} - run notebook 02 with SAVE = True first"

# 1. Measure each file's zipped size, then fill parts largest-first (first-fit decreasing).
sizes = {f: compressed_size(f) for f in files}
too_big = [f.name for f, s in sizes.items() if s > LIMIT]
assert not too_big, f"These files alone exceed the limit: {too_big}"

parts = []  # each part: [total_size, [files]]
for f in sorted(files, key=sizes.get, reverse=True):
    for part in parts:
        if part[0] + sizes[f] <= LIMIT:
            part[0] += sizes[f]
            part[1].append(f)
            break
    else:
        parts.append([sizes[f], [f]])

# 2. Write the zips (remove old parts first so nothing stale is left behind).
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("timeseries_part*.zip"):
    old.unlink()

for i, (_, members) in enumerate(parts, start=1):
    target = OUT / f"timeseries_part{i:02d}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(members):
            z.write(f, f.name)
    print(f"{target.name}: {len(members):2d} files, {target.stat().st_size / 1024**2:5.1f} MB")

# 3. Check: every file is in exactly one zip, every zip opens and is under 25 MB.
seen = []
for z in sorted(OUT.glob("timeseries_part*.zip")):
    assert z.stat().st_size < 25 * 1024**2, f"{z.name} is over 25 MB"
    with zipfile.ZipFile(z) as zf:
        assert zf.testzip() is None, f"{z.name} is corrupt"
        seen += zf.namelist()
assert sorted(seen) == sorted(f.name for f in files), "zips do not contain exactly the source files"
print(f"OK: {len(files)} files in {len(parts)} zips, all under 25 MB")
