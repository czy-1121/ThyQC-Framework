"""Build rationale-generation SFT from local physician-authored explanations."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from generate_teacher_structured_rationales import (
    TASKS,
    RAG_KNOWLEDGE,
    derive_rag_visual_observations,
    low_level_information,
    prompt,
    rag_evidence_index,
    rationale_words,
    retrieve_rag_entries,
    summarize_low_level_information,
)


DOCTOR_COLUMNS = {task: f"doctor_{task}" for task in TASKS}
ACTION_LABELS = {
    "hold",
    "repeat_acquisition",
    "reacquire_target",
    "adjust_angle_and_rescan",
}


def resolve_adjudicated_states(source, action_review=None):
    """Keep four physician labels immutable and apply only approved action edits.

    The original physician row remains the authority.  An action review is an
    auditable overlay: pending suggestions do not change supervision, and an
    approved suggestion must identify the original action it reviewed.
    """
    states = {task: source[DOCTOR_COLUMNS[task]] for task in TASKS}
    review = action_review or {}
    forbidden = [
        f"revised_{task}"
        for task in TASKS[:-1]
        if str(review.get(f"revised_{task}") or "").strip()
    ]
    if forbidden:
        raise ValueError(
            "Only recommended_action may be revised; found " + ", ".join(forbidden)
        )

    provenance = {
        "review_status": str(review.get("review_status") or "not_reviewed"),
        "changed_fields": [],
        "original_recommended_action": states["recommended_action"],
        "reviewer": str(review.get("reviewer") or ""),
        "review_evidence": str(review.get("evidence") or ""),
    }
    if provenance["review_status"] != "approved":
        return states, provenance

    reviewed_original = str(review.get("original_action") or "").strip()
    if reviewed_original != states["recommended_action"]:
        raise ValueError(
            f"original action mismatch for {source.get('sample_id')}: "
            f"review={reviewed_original!r}, source={states['recommended_action']!r}"
        )
    revised = str(review.get("revised_action") or "").strip()
    if revised not in ACTION_LABELS:
        raise ValueError(f"invalid revised action for {source.get('sample_id')}: {revised!r}")
    if revised != states["recommended_action"]:
        states["recommended_action"] = revised
        provenance["changed_fields"] = ["recommended_action"]
    return states, provenance


def action_review_index(path):
    if not path:
        return {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            raise ValueError("action review row is missing sample_id")
        if sample_id in index:
            raise ValueError(f"duplicate action review for {sample_id}")
        index[sample_id] = row
    return index


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def resolve_rag_supervision(states, metrics, archived=None):
    """Prefer the original sample-level ThyQC RAG record; derive only if absent."""
    archived = archived or {}
    observations = list(archived.get("visual_observation") or [])
    if not observations:
        observations = derive_rag_visual_observations(states, metrics)
    archived_rule_ids = list(archived.get("retrieved_rule_ids") or [])
    rag_entries = retrieve_rag_entries(states, metrics, archived_rule_ids)
    rule_ids = [entry["id"] for entry in rag_entries]
    source_ids = list(archived.get("source_ids") or [])
    if not source_ids:
        source_ids = sorted({
            source_id
            for entry in rag_entries
            for source_id in entry.get("source_ids", [])
        })
    return observations, rule_ids, source_ids


def manifest_index(path):
    index = {}
    for row in read_jsonl(path):
        for key in ("review_id", "sample_id", "segment_id"):
            if row.get(key):
                index[str(row[key])] = row
    return index


def physician_rationale_index(path):
    index = {}
    for row in read_jsonl(path):
        aliases = [(key, str(row.get(key) or "").strip()) for key in ("review_id", "sample_id", "segment_id")]
        identity = next((alias for alias in aliases if alias[1]), None)
        if identity is None:
            raise ValueError("A physician rationale row is missing review_id, sample_id or segment_id")
        if identity in index:
            raise ValueError(f"Duplicate physician rationale for {identity[0]}={identity[1]}")
        rationale = row.get("target_rationale")
        if not isinstance(rationale, dict):
            raise ValueError(f"Missing target_rationale for {identity[0]}={identity[1]}")
        missing = [task for task in TASKS if not isinstance(rationale.get(task), str) or not rationale[task].strip()]
        if missing:
            raise ValueError(f"Missing physician rationale for {identity[0]}={identity[1]}: {', '.join(missing)}")
        index[identity] = {task: rationale[task] for task in TASKS}
    return index


def build_rows(csv_path, manifest_path, rag_evidence_path="", action_review_path="", *, doctor_rationales_path):
    manifest = manifest_index(manifest_path)
    physician_rationales = physician_rationale_index(doctor_rationales_path)
    historical_rag = rag_evidence_index(rag_evidence_path)
    action_reviews = action_review_index(action_review_path)
    rag_by_id = {entry["id"]: entry for entry in RAG_KNOWLEDGE}
    rows = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        for source in csv.DictReader(handle):
            image_row = manifest.get(source["review_id"]) or manifest.get(source["sample_id"])
            if not image_row:
                raise KeyError(f"missing image for {source['review_id']}")
            aliases = (
                ("review_id", source.get("review_id")), ("sample_id", source.get("sample_id")),
                ("segment_id", image_row.get("segment_id")), ("sample_id", image_row.get("sample_id")),
            )
            keys = [(kind, str(value).strip()) for kind, value in aliases if value]
            rationale = next((physician_rationales[key] for key in keys if key in physician_rationales), None)
            if rationale is None:
                raise ValueError(f"Missing physician rationale for review {source['review_id']!r}")
            image_path = (image_row.get("contact_sheet") or source.get("contact_sheet")
                          or (image_row.get("input_paths") or [None])[0])
            if not image_path:
                raise ValueError(f"Missing window image path for review {source['review_id']!r}")
            states, label_provenance = resolve_adjudicated_states(
                source, action_reviews.get(source["sample_id"])
            )
            metrics = low_level_information(image_path, image_row.get("auxiliary_context", ""))
            aliases = (
                source.get("review_id"), source.get("sample_id"),
                image_row.get("segment_id"), image_row.get("sample_id"),
            )
            archived = next(
                (historical_rag[str(alias)] for alias in aliases if alias and str(alias) in historical_rag),
                {},
            )
            observations, rule_ids, source_ids = resolve_rag_supervision(
                states, metrics, archived
            )
            rag_entries = [rag_by_id[rule_id] for rule_id in rule_ids if rule_id in rag_by_id]
            low_summary = summarize_low_level_information(metrics)
            sample_id = source["sample_id"]
            rows.append({
                "review_id": source["review_id"],
                "sample_id": sample_id,
                "image_path": image_path,
                "teacher_states": states,
                "label_provenance": label_provenance,
                "low_level_information": metrics,
                "low_level_summary": low_summary,
                "rag_visual_observations": observations,
                "retrieved_rule_ids": rule_ids,
                "rag_source_ids": source_ids,
                "user_prompt": prompt(states, low_summary, rag_entries, observations),
                "target_rationale": rationale,
                "target_json": json.dumps([rationale[task] for task in TASKS], ensure_ascii=False),
                "supervision_provenance": "physician_authored_rationale",
                "prompt_provenance": (
                    "archived_original_thyqc_rag_plus_objective_visual_metrics"
                    if archived else
                    "original_thyqc_rag_vocabulary_fallback_plus_objective_visual_metrics"
                ),
            })
    return rows


def audit(rows):
    task_counts = {task: Counter(row["target_rationale"][task] for row in rows) for task in TASKS}
    return {
        "n": len(rows),
        "unique_per_task": {task: len(task_counts[task]) for task in TASKS},
        "max_duplicate_fraction_per_task": {
            task: max(task_counts[task].values()) / max(1, len(rows)) for task in TASKS
        },
        "word_count_range_per_task": {
            task: [
                min(len(rationale_words(row["target_rationale"][task])) for row in rows),
                max(len(rationale_words(row["target_rationale"][task])) for row in rows),
            ]
            for task in TASKS
        },
        "unique_full_packages": len({row["target_json"] for row in rows}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--doctor-rationales-jsonl", required=True)
    parser.add_argument("--rag-evidence-jsonl", default="")
    parser.add_argument("--action-review-csv", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit-out", required=True)
    args = parser.parse_args()
    rows = build_rows(
        args.csv,
        args.manifest,
        args.rag_evidence_jsonl,
        args.action_review_csv,
        doctor_rationales_path=args.doctor_rationales_jsonl,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = audit(rows)
    Path(args.audit_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
