"""Create a tiny, entirely synthetic ThyQC input package."""
import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from run_gt_qdm_ablation import TASKS


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row) + "\n")


def make_fixture(out):
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    rationale_text = (
        "The synthetic center panel has even contrast",
        "The synthetic target outline occupies the central panel",
        "The synthetic boundary remains aligned across panels",
        "A synthetic bar crosses the lower edge",
        "Move the synthetic target toward the center",
    )
    manifest, teachers, cache, features, labels = [], [], [], [], []
    doctor_labels, doctor_rationales = [], []
    for i, split in enumerate(("train", "train", "train", "val", "val", "test", "test")):
        sample_id = f"SYNTHETIC_{i:02d}"
        frame_paths = []
        sheet = Image.new("RGB", (384, 64), "black")
        for j in range(4):
            frame = Image.new("RGB", (96, 64), (10, 15, 40))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((12 + i, 16 + j, 68 + i, 41 + j), outline=(76, 150, 225), width=3)
            draw.text((7, 49), "SYNTHETIC", fill="white")
            path = images / f"{sample_id}_frame{j}.png"
            frame.save(path)
            frame_paths.append(path.as_posix())
            sheet.paste(frame, (96 * j, 0))
        path = images / f"{sample_id}_sheet.png"
        sheet.save(path)
        paths = [path.as_posix(), *frame_paths]
        states = {
            task: classes[(i + j) % len(classes)]
            for j, (task, classes) in enumerate(TASKS.items())
        }
        teacher_probs = {
            task: {value: 0.7 if value == states[task] else 0.3 / (len(classes) - 1)
                   for value in classes}
            for task, classes in TASKS.items()
        }
        review_id = f"SYNTHETIC_REVIEW_{i:02d}"
        is_pseudo = i == 2
        manifest.append({
            "sample_id": sample_id,
            "review_id": review_id,
            "input_paths": paths,
            "student_label": states,
            "student_training": {"split": split},
            "label_source": "teacher_pseudo_synthetic" if is_pseudo else "doctor_gold_synthetic",
        })
        explanations = {
            task: f"{text} in panel {i + 1}."
            for task, text in zip(TASKS, rationale_text)
        }
        teachers.append({
            "sample_id": sample_id,
            "teacher_probabilities": teacher_probs,
            "teacher_knowledge_usable": True,
            "structured_rationale": explanations,
        })
        if split == "train" and not is_pseudo:
            doctor_labels.append({
                "sample_id": sample_id,
                "review_id": review_id,
                **{f"doctor_{task}": value for task, value in states.items()},
            })
            doctor_rationales.append({
                "review_id": review_id,
                "target_rationale": explanations,
            })
        for j, image in enumerate(paths):
            confidence = 0.50 + 0.05 * j
            predictions = {
                task: [confidence if value == states[task] else (1 - confidence) / (len(classes) - 1)
                       for value in classes]
                for task, classes in TASKS.items()
            }
            cache.append({"path": image, "probs": predictions})
        features.append({
            "anon_id": sample_id,
            "token_probs": [row["probs"] for row in cache[-len(paths):]],
        })
        labels.append({"anon_id": sample_id, **states})

    write_jsonl(out / "manifest.jsonl", manifest)
    write_jsonl(out / "teacher_package.jsonl", teachers)
    write_jsonl(out / "doctor_rationales.jsonl", doctor_rationales)
    with (out / "doctor_labels.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_id", "review_id", *(f"doctor_{task}" for task in TASKS)])
        writer.writeheader()
        writer.writerows(doctor_labels)
    write_jsonl(out / "student_image_prob_cache.jsonl", cache)
    for seed in (41, 42, 43):
        write_jsonl(out / f"seed{seed}_public_features.jsonl", features)
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["anon_id", *TASKS])
        writer.writeheader()
        writer.writerows(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    make_fixture(parser.parse_args().out_dir)
