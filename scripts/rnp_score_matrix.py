"""Reconcile RNP score sidecars with the observed benchmark snapshot."""

import argparse
import csv
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

METHODS = ("gnina", "alphafold3", "protenix", "boltz2", "chai1")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def number(value):
    if value == "":
        return ""
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid RMSD {value!r}")
    return result


def collect(directory):
    alternatives = defaultdict(list)
    for path in sorted(directory.glob("rnp40_*-rmsd.tsv")):
        for row in read(path):
            method = row["method"]
            digest = row["source_input_sha256"]
            if method not in METHODS or (digest and not re.fullmatch("[0-9a-f]{64}", digest)):
                raise ValueError(f"Invalid archive metadata in {path}")
            if digest and int(row["scored"]) > 0:
                alternatives[row["uid"], method].append(row)
    return alternatives


def reconcile(directory):
    alternatives = collect(directory)
    observed = read(directory / "rnp-2494-status.tsv")
    audit_rows = read(directory / "protocol-repair" / "input-audit.tsv")
    audit = {r["uid"]: r for r in audit_rows}
    if len(audit) != len(audit_rows):
        raise ValueError("Duplicate UID in input audit")
    uids = {r["uid"] for r in observed}
    if len(observed) != len(uids) or uids != set(audit):
        raise ValueError("UIDs in input audit and score matrix must match one to one")
    for r in observed:
        uid = r["uid"]
        if r["id"] != audit[uid]["id"]:
            raise ValueError(f"Conflicting benchmark labels for {uid}")
        for method in METHODS:

            src = r[f"{method}_source"]
            state = r[f"{method}_state"]
            top = number(r[f"{method}_top1_rmsd_A"])
            best = number(r[f"{method}_best_rmsd_A"])
            scored = r[f"{method}_scored_poses"]
            expected = r[f"{method}_expected_poses"]
            error = r[f"{method}_error"]
            digest = ""
            evidence = "no_score" if top == "" and best == "" else "run_input_unverified"
            if method == "gnina":
                issue = ""
            else:
                issue = audit[uid]["boltz_error" if method == "boltz2" else "plain_error"]
            candidates = alternatives.get((uid, method), ())
            # Select a complete top-ranked archive observation as a unit, preserving provenance.
            if candidates:
                row = max(
                    candidates, key=lambda x: (x["top1"] != "", int(x["scored"]), x["archive"])
                )
                if row["top1"] != "" or top == "":
                    top, best = number(row["top1"]), number(row["best"])
                    scored, expected = int(row["scored"]), 25
                    state = "all_poses_scored" if scored == expected else "partial_rmsd"
                    src, digest, error = row["archive"], row["source_input_sha256"], row["error"]
                    evidence = "archive_input_matched"
            if evidence != "archive_input_matched" and src.startswith("rnp40_abcfold"):
                raise ValueError(f"Score without matching archive evidence for {uid} {method}")
            if scored and expected and not 0 <= int(scored) <= int(expected):
                raise ValueError(f"Invalid counts for {uid} {method}")
            yield dict(
                uid=uid,
                id=r["id"],
                method=method,
                state=state,
                source=src,
                top1_rmsd_A=top,
                best_rmsd_A=best,
                scored_poses=scored,
                expected_poses=expected,
                input_evidence=evidence,
                source_input_sha256=digest,
                prepared_input_issue=issue,
                error=error,
            )


def write(directory, destination):
    rows = list(reconcile(directory))
    if not rows:
        raise ValueError("Empty benchmark")
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=destination.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.chmod(tmp, 0o644)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score_directory", type=Path)
    parser.add_argument("output_tsv", type=Path)
    args = parser.parse_args()
    write(args.score_directory, args.output_tsv)
