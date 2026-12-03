# Day 10 — S5.1 Experiment Inventory

Date: 2026-12-03

## Scope

The two BENCH_PLAN.md copies describe the same seven experiment families.
They are counted once, not as fourteen experiments.

Completion criteria:
- E1 and E2: three process launches.
- E3: three launches per graph-optimization configuration.
- E4–E7: one screening run per configuration, followed by three launches
  for selected configurations.
- A valid run requires 20 warm-up iterations and at least 200 timed iterations.

## Experiment checklist

| ID | Experiment | Status | Evidence and outstanding work |
|---|---|---|---|
| E1 | PyTorch CPU FP32 baseline | PARTLY DONE | Baseline and repeated-run evidence exists. Three comparable required process launches are not yet established. |
| E2 | ONNX Runtime CPU FP32 | PARTLY DONE | ORT measurements exist, including two visible end-to-end launches. A third comparable launch is not established. |
| E3 | ORT graph optimizations ON vs OFF | PARTLY DONE | ON/OFF result artifacts exist. Three launches per configuration have not been conclusively established. |
| E4 | FP32, FP16 and INT8 precision | PARTLY DONE | FP32 and INT8 evidence exists. FP16 conversion encountered validation failure. INT8 Day 10 validation produced zero precision, recall and mAP metrics. |
| E5 | Resolution 320, 416 and 640 | PARTLY DONE | Results exist for 320, 480, 640 and 960. Planned 416 is missing; 480 and 960 are additional configurations, not substitutes. |
| E6 | Batch size 1, 4 and 8 | PARTLY DONE | Screening evidence exists. Required repeat coverage for selected configurations remains to be confirmed. |
| E7 | CPU threads 1, 2, 4 and 8 | DONE | Thread sweep and three repeated sessions for the selected four-thread configuration are documented in the Day 8 report. Preserve the recorded variability. |

## Summary

- DONE: E7
- PARTLY DONE: E1, E2, E3, E4, E5, E6
- MISSING: No experiment family has been classified as entirely missing.
- Outstanding configurations/repetitions are recorded above.

## Important interpretation notes

1. A result directory alone does not establish a completed experiment.
2. Screening runs and selected repeated runs are different requirements.
3. The planned 416 resolution must not be treated as completed by a 480 run.
4. FP16 validation failure and INT8 zero validation metrics must remain visible.
5. Do not discard anomalous or slower runs from the record.
6. No experiment is rerun or removed by this inventory.

## S5.1 Output

Experiment inventory and preliminary evidence-gap checklist recorded.
