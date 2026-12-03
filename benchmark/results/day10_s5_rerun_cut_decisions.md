# Day 10 — S5.2 Rerun or Cut Decisions

Date: 2026-12-03

## Appendix G policy

- Keep the PyTorch versus ONNX Runtime comparison.
- Keep resolution experiments.
- Keep stage profiling.
- Cut the FP16/INT8 sweep when behind.
- Report FP16/INT8 failures or slower results honestly.

The original December 1 rerun window has passed.
No rerun is claimed to have occurred.

## Decisions

| ID | Experiment | Decision | Rationale |
|---|---|---|---|
| E1 | PyTorch CPU FP32 baseline | RERUN missing launches only | Core baseline retained. |
| E2 | ONNX Runtime CPU FP32 | RERUN missing launches only | Core comparison retained. |
| E3 | ORT graph optimization ON/OFF | RERUN missing required launches only | Retain comparison; verify exact launch gaps before execution. |
| E4 | FP16/INT8 sweep | CUT additional sweep | Appendix G explicitly prioritizes cutting this sweep. Preserve existing failures and results. |
| E5 | Resolution 320/416/640 | RERUN missing 416 screening run only | Resolution experiments are retained. |
| E6 | Batch size 1/4/8 | CUT incomplete additional sweep | Lower priority; this is a prioritization decision, not an explicit Appendix G instruction naming batch size. |
| E7 | CPU threads 1/2/4/8 | DONE — no rerun | Existing sweep and selected repeated sessions documented. |

## Execution safeguards

1. Do not rerun E1, E2 or E3 until actual comparable launch counts and configuration metadata are checked.
2. Rerun only missing required launches.
3. Do not launch the FP16/INT8 sweep as part of this checkpoint.
4. Preserve all existing raw results, including failed and anomalous runs.
5. December 1 has passed. Set a new rerun date before execution.
6. No reruns have been executed as part of this decision record.

## S5.2 Output

RERUN/CUT decisions recorded for E1–E7 using Appendix G priorities.
