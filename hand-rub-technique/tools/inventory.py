"""List what a downloaded dataset archive holds, without unpacking it.

    python -I tools/inventory.py <archive.zip> [...]

Prints, per archive: size, file count, videos by extension, label-like files, top folders and the
folders that hold videos (often the class names). Archives are untrusted: nothing is extracted or run.
"""
import collections
import sys
import zipfile
from pathlib import PurePosixPath

VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg", ".m4v", ".wmv", ".flv"}
LABEL = {".json", ".csv", ".txt", ".xml", ".xlsx", ".xls", ".tsv", ".yaml", ".yml", ".txt", ".mat", ".pkl", ".npy"}
IMAGE = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    for path in sys.argv[1:]:
        try:
            z = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError) as e:
            print(f"{path}: not a readable zip ({e})")
            continue
        infos = [i for i in z.infolist() if not i.is_dir()]
        ext = collections.Counter(PurePosixPath(i.filename).suffix.lower() for i in infos)
        vids = [i for i in infos if PurePosixPath(i.filename).suffix.lower() in VIDEO]
        labels = [i.filename for i in infos if PurePosixPath(i.filename).suffix.lower() in LABEL]
        top = collections.Counter(PurePosixPath(i.filename).parts[0] for i in infos)
        vid_dirs = collections.Counter(str(PurePosixPath(i.filename).parent) for i in vids)
        size = sum(i.file_size for i in infos)
        print(f"== {path}")
        print(f"   {len(infos)} files, {size / 1e9:.2f} GB unpacked; videos {len(vids)} "
              f"({dict((k, v) for k, v in ext.items() if k in VIDEO)}), images {sum(v for k, v in ext.items() if k in IMAGE)}, "
              f"label-like files {len(labels)} ({dict((k, v) for k, v in ext.items() if k in LABEL)})")
        print(f"   top folders: {dict(top.most_common(8))}")
        print(f"   folders with videos: {dict(vid_dirs.most_common(14))}")
        if labels:
            print(f"   label file examples: {labels[:6]}")
        if vids:
            print(f"   video examples: {[v.filename for v in vids[:4]]}")


if __name__ == "__main__":
    main()
