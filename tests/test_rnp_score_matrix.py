import csv
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "rnp_score_matrix", Path(__file__).resolve().parents[1] / "scripts/rnp_score_matrix.py"
)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("archive_top,source", [("0", "archive"), ("", "local")])
def test_preserve_candidate_identity(tmp_path, archive_top, source):
    observed = dict(uid="u", id="case")
    for m in matrix.METHODS:
        for k, v in dict(
            source="local",
            state="all_poses_scored",
            top1_rmsd_A="4",
            best_rmsd_A="1",
            scored_poses=25,
            expected_poses=25,
            error="",
        ).items():
            observed[m + "_" + k] = v
    table(tmp_path / "rnp-2494-status.tsv", [observed])
    (tmp_path / "protocol-repair").mkdir()
    table(
        tmp_path / "protocol-repair/input-audit.tsv",
        [dict(uid="u", id="case", boltz_error="receptor", plain_error="")],
    )
    archive = dict(
        uid="u",
        method="boltz2",
        scored="24",
        source_input_sha256="f" * 64,
        top1=archive_top,
        best="0",
        archive="archive",
        error="one pose failed",
    )
    table(tmp_path / "rnp40_fixture-rmsd.tsv", [archive])
    result = list(matrix.reconcile(tmp_path))
    assert len(result) == 5
    boltz = next(r for r in result if r["method"] == "boltz2")
    assert boltz["source"] == source
    assert boltz["prepared_input_issue"] == "receptor"
    if archive_top:
        assert boltz["top1_rmsd_A"] == 0 and boltz["scored_poses"] == 24
        assert boltz["source_input_sha256"] == "f" * 64
    else:
        assert boltz["best_rmsd_A"] == 1 and boltz["source_input_sha256"] == ""
