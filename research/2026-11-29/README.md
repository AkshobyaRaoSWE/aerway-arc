# Actual public-data evaluation

Read [results and limits](../../repo/docs/public-data-results.md). Reports contain aggregate public-data metrics; no raw recordings, embeddings or trained heads are redistributed. UCL reports omit per-person and per-record rows. KCL public-summary uses an explicit aggregate-field allowlist.

The code supports reproduction from the cited licensed downloads. Local frozen split files and detailed participant-level diagnostics remain outside this public release. UCL uses `arc.evaluation.make_splits` with seed 42 over the imported participant identifiers; regenerating it was checked against the frozen local split file. The resulting counts are 7/2/2.

All `../../evidence/` fixtures remain synthetic software checks. Do not confuse them with these real-data reports. Neither experiment includes labelled palate presses or confirmed rest. No hardware, exercise-quality, mobile or apnea claim is supported.
