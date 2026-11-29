# Experiment record

The experiment is complete. Both jobs exited with code 0.
Independent review accepted descriptive development results.
The runs are not official comparisons under the tracking policy.

- Job 19919 ran the primary search and seven selected test evaluations.
- Job 19920 ran the extra validation trial at lambda 0.03.
- The jobs used one GPU in sequence for 31 minutes and 47 seconds in total.
- The original allocation limit was eight GPU-hours. No retries occurred.
- The extra trial was requested before primary test evaluation.
- The primary selection remained frozen at lambda 0.01.

The archive contains the original code, manifests, checkpoints, ranking exports,
preparation audits and independent reviews. Its location and hashes are in
[provenance.json](provenance.json). Do not add those large artifacts to Git.

The PR ports the graph and pairwise loss to the maintained package.
It keeps the historical checkpoint class name in the experiment runner.
It does not change the existing barycentre loss or rerun the experiment.
Independent PR review accepted the port and the report with no blockers.
The review checked the loss, graph, TRAIN boundary, checkpoint links and all
ranking metrics from the seven test exports.
The full test suite passed: 289 tests. One optional Modal test was skipped.
The focused preparation, graph, model and runtime tests passed separately.

The portable runner also passed a one-epoch CPU check with a small dataset.
Both embedding tensors changed. The checkpoint restored exactly. Test was not read.
Ruff lint and format checks passed. Changed files passed Pyright.
The full Pyright check has nine errors that also occur on origin/main in the same
environment. This includes the absent Transformers package in the run environment.
