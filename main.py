"""
CLI entrypoint to construct Pascal-5i splits from SBD + VOC2012 data.

Example:
    python main.py --base_dir data
"""

import argparse
import json
from pathlib import Path

from pascal5i_reader import Pascal5iReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Pascal-5i dataset splits from a base data directory."
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        required=True,
        help="Path to the base data directory containing sbd/ and VOCdevkit/.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        help="Single fold to build. If omitted, all folds (0-3) are built.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val", "both"],
        default="both",
        help="Which split to build for each fold.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="pascal5i_build",
        help="Directory used to save generated split manifests and summary.",
    )
    parser.add_argument(
        "--no_manifest",
        action="store_true",
        help="Do not write split manifest files to disk.",
    )
    parser.add_argument(
        "--check_sample",
        action="store_true",
        help="Load one sample per built split to verify tensor output.",
    )
    return parser.parse_args()


def ensure_base_structure(base_dir: Path) -> None:
    required = [
        base_dir / "sbd" / "train.txt",
        base_dir / "sbd" / "val.txt",
        base_dir / "sbd" / "img",
        base_dir / "sbd" / "cls",
        base_dir / "VOCdevkit" / "VOC2012" / "JPEGImages",
        base_dir / "VOCdevkit" / "VOC2012" / "SegmentationClass",
        base_dir / "VOCdevkit" / "VOC2012" / "ImageSets" / "Segmentation" / "train.txt",
        base_dir / "VOCdevkit" / "VOC2012" / "ImageSets" / "Segmentation" / "val.txt",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        message = "Base data directory is missing required paths:\n- " + "\n- ".join(missing)
        raise FileNotFoundError(message)


def write_manifest(output_dir: Path, fold: int, split_name: str, dataset: Pascal5iReader) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"fold{fold}_{split_name}.tsv"
    with out_file.open("w", encoding="utf-8") as f:
        f.write("image_path\ttarget_path\n")
        for image_path, target_path in zip(dataset.images, dataset.targets):
            f.write(f"{image_path}\t{target_path}\n")
    return out_file


def build_one_split(
    base_dir: Path,
    fold: int,
    is_train: bool,
    output_dir: Path,
    write_files: bool,
    check_sample: bool,
) -> dict:
    split_name = "train" if is_train else "val"
    dataset = Pascal5iReader(root=str(base_dir), fold=fold, train=is_train)

    item = {
        "fold": fold,
        "split": split_name,
        "num_items": len(dataset),
        "labels": list(dataset.label_set),
    }

    if check_sample and len(dataset) > 0:
        image, mask = dataset[0]
        item["sample_image_shape"] = list(image.shape)
        item["sample_mask_shape"] = list(mask.shape)
        item["sample_mask_dtype"] = str(mask.dtype)

    if write_files:
        manifest_path = write_manifest(output_dir, fold, split_name, dataset)
        item["manifest"] = str(manifest_path)

    print(
        f"[fold={fold} split={split_name}] items={item['num_items']} labels={item['labels']}"
    )
    if "manifest" in item:
        print(f"  manifest: {item['manifest']}")
    return item


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    write_files = not args.no_manifest

    ensure_base_structure(base_dir)

    folds = [args.fold] if args.fold is not None else [0, 1, 2, 3]
    splits = []
    if args.split in ("train", "both"):
        splits.append(True)
    if args.split in ("val", "both"):
        splits.append(False)

    summary = {
        "base_dir": str(base_dir),
        "output_dir": str(output_dir),
        "folds": folds,
        "split_mode": args.split,
        "results": [],
    }

    for fold in folds:
        for is_train in splits:
            result = build_one_split(
                base_dir=base_dir,
                fold=fold,
                is_train=is_train,
                output_dir=output_dir,
                write_files=write_files,
                check_sample=args.check_sample,
            )
            summary["results"].append(result)

    if write_files:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_file = output_dir / "summary.json"
        summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Summary saved: {summary_file}")
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
