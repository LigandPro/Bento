# RNP score matrix

Run `python scripts/rnp_score_matrix.py SCORE_DIRECTORY OUTPUT.tsv` after refreshing
the RNP observation snapshot. The input directory contains `rnp-2494-status.tsv`,
the archived score sidecars matching `rnp40_*-rmsd.tsv`, and
`protocol-repair/input-audit.tsv`. Each eligible UID produces one row per method.
Scores are in ångströms. A blank score means unavailable. Zero is a valid measurement.

For an archived result, the archive scorer checks the source receptor chains, ligand,
seeds and, for Boltz-2, the pocket definition. When a checked archive has a top-ranked
score, the export takes all measurements from that same candidate. A checked archive
with only lower-ranked scores can supply a best score when the current top score is
missing. Prefer more scored poses among equally eligible archived candidates.
The SHA-256 identifies the source JSON. It does not certify executable versions.

The prepared-input audit describes the staged JSON. Its findings alone do not establish
which input a local run consumed. Use the input-evidence column when selecting a cohort
and inspect engine-specific run records before comparing protocols. GNINA sources include
local, archived and supplemental-conformer runs. The archive JSON check applies to the
cofold engines only.
