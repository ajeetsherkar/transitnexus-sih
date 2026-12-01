# Day 7 S1 — Failure and Skip Notes

## Resolution sweep
- 320, 480, 640 and 960: all completed successfully.
- No resolution configuration was skipped.
- 960 was feasible and measured.

## Batch sweep
- Batch sizes 1, 2, 4 and 8 at 640: all completed successfully.
- No batch configuration was skipped.
- No out-of-memory failure occurred.

## Runtime and precision exclusions
- FP32 with ONNX Runtime CPUExecutionProvider was selected.
- INT8 was excluded because accuracy equivalence has not been validated.
- FP16 was excluded because the previous conversion failed ONNX validation.
- These were deliberate precision exclusions, not failed Day 7 sweep configurations.

## Measurement notes
- All sweep configurations used 20 warm-up and 200 timed iterations.
- Timing covers preprocessed input to ONNX inference, not full video-to-detection latency.
- RSS was measured for 960/batch 1 and 640/batch 8 only.
- The two 640/batch 1 results are separate resolution-sweep and batch-sweep runs.
- The metadata inspection emitted raw-CSV lookup warnings because its filename assumption did not match the benchmark output naming; saved metadata summaries were used for the summary CSV.

## Final outcome
- 4/4 resolution configurations completed.
- 4/4 batch configurations completed.
- 2/2 peak RSS measurements completed and audited.
- Summary CSV created and audited.
- No planned Day 7 S1 sweep configuration failed or was skipped.
