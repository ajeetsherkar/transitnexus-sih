# Day 10 — S5.3 Results Backup Log

Date: 2026-12-03

## Backup destination

`~/eth-ssrf-2027-preparation/backups/day10_transitnexus_results/`

## Source directories backed up

1. `benchmark/onnx/graph_optimization/results`
2. `benchmark/results`
3. `research/benchmark/transitnexus-s1/results`
4. `research/transitnexus/results`
5. `runs/detect/benchmark/results`
6. `project-studies/transitnexus/benchmark/results`

## Verification

- Source files: 133
- Backup files: 133
- Source size: approximately 3.2 MB
- Backup size: approximately 3.2 MB
- SHA-256 comparison: PASS — all checksums match
- Empty results directory: preserved
- Original directory structure: preserved

## Limitation

The backup is stored in a separate repository on the same Mac.
It protects against accidental changes in the TransitNexus repository,
but it is not an off-device or cloud backup.

## S5.3 Output

All six results directories copied and verified using SHA-256 checksums.
