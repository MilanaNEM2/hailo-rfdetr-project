# Thread-pool control and first small speedup, 6 December 2026

The latest combined configuration is faster than the original full CPU model
on this development workload. Both modes use four CPU threads with inactive
ONNX Runtime pools allowed to sleep. The hybrid also uses CPU parts prepared
without onnxsim QKV fusion; the already calibrated first-MLP HEF is unchanged.
This is a combined configuration result, not a pure measurement of NPU benefit.

| Measurement | Original CPU | Hybrid |
|---|---:|---:|
| 100-image mean model + box decoding | 400.49 ms | 389.56 ms |
| AP@[.50:.95], 100 images | 54.5152% | 54.6954% |
| AP50, 100 images | 72.5070% | 72.9897% |
| Balanced mean, 20 images x 3 repeats | 399.84 ms | 388.48 ms |

Balanced paired difference: -11.36 ms, image-cluster bootstrap 95% CI
[-13.26, -8.41] ms, or about 2.84% less time. Order alternates by image and
repeat; two warmups per mode are excluded. Hybrid stages average CPU pre
14.80 ms, Hailo API 3.13 ms, CPU back 361.07 ms and decoding 9.44 ms.
CPU back remains the dominant bottleneck. Reported throttle flags were zero.

Timings start with frozen preprocessed tensors and exclude JPEG IO, resizing,
normalization, model loading and rendering. This is a fixed small development
set, not an unseen final benchmark. Small AP changes are not evidence of a
general accuracy improvement. Power and energy were not measured.

## Why the earlier partition was slower

A CPU-only control holds five ORT sessions in memory: original, simplified,
and the three split parts. It cycles execution order across three repeats
on 20 images, and checks recomposed outputs against the simplified full graph.

| Model-only mean | Default spinning | Spinning disabled |
|---|---:|---:|
| Original | 413.26 ms | 389.63 ms |
| Simplified | 434.17 ms | 413.18 ms |
| Three CPU parts | 492.70 ms | 412.81 ms |

Within the no-spin run, split and simplified execution have nearly identical
mean time and their checked outputs match. The default run shows a large split
penalty. These separate runs support contention from active waiting as an
important contributor; they are not a randomized cross-run causal estimate.
The five-session diagnostic also has a different session population from the
three-session hardware comparison, so its absolute times must not be directly
subtracted from the hardware times.

The flag sets `session.intra_op.allow_spinning=0` and
`session.inter_op.allow_spinning=0` for all timed ORT sessions. Defaults are
preserved for reproducing historical runs. The previous QKV-disabled variant
was timing-only; this new combined variant now has its own 100-image accuracy
evaluation. Calibration is still the original 128 disjoint train images through
the original frozen pre-part; no new HEF was built for the changed CPU graph.

## Repeat

On the Pi, use `.venv-hailo/bin/python` before each script command:

```text
scripts/profile_cpu_partition_cost.py
scripts/profile_cpu_partition_cost.py --disable-spinning
scripts/run_rfdetr_hybrid.py --pre models/rfdetr-noqkvfusion/pre-cut/front.onnx --back models/rfdetr-noqkvfusion/post-cut/back.onnx --hef models/rfdetr-mlp0.hef --alternate-order --disable-spinning --limit 100 --output-dir artifacts/rfdetr-mlp0-no-spin
scripts/profile_rfdetr_hybrid.py --pre models/rfdetr-noqkvfusion/pre-cut/front.onnx --back models/rfdetr-noqkvfusion/post-cut/back.onnx --hef models/rfdetr-mlp0.hef --disable-spinning --output-dir artifacts/rfdetr-mlp0-no-spin-profile
```

Prepare the QKV-disabled CPU graph in the DFC environment with
`scripts/prepare_cpu_fusion_control.py`. Other artifacts follow the preceding
`partition-search.md` guide. Evidence, exact model hashes, raw timing rows,
both prediction sets and a contact sheet are in
`experiments/rfdetr-thread-control/`. Model binaries remain local.

Next: compare QKV-disabled full CPU and recomposed CPU under the same settings
before attributing savings to Hailo, then investigate additional MLP segments.

## Follow-up: isolated Hailo contribution

A four-way control now compares the original CPU graph, the QKV-disabled full CPU graph, those same CPU pre/middle/back parts, and the hybrid replacing only the middle with the existing HEF. All five resident ORT sessions use four threads with spinning disabled. Twenty fixed images, four repeats, 80 trials per mode; each mode occupies each execution position once per image. Two warmups per mode are excluded.

| Model-only mean | Time |
|---|---:|
| Original CPU | 389.22 ms |
| QKV-disabled full CPU | 389.35 ms |
| QKV-disabled CPU pre + float middle + back | 389.00 ms |
| Same pre/back + Hailo middle | 377.61 ms |

Hybrid minus CPU split: -11.39 ms, image-cluster bootstrap 95% CI [-11.86,-10.82] ms, about 2.93% less time. Hybrid minus original: -11.61 ms, CI [-12.07,-11.10] ms. The full rewritten graph and the CPU split are numerically close for every checked output in all 80 trials. Their mean execution times are nearly identical. This supports a real offload benefit for this MLP on this fixed workload, rather than a speed improvement caused solely by the CPU rewrite. The quantized hybrid is not expected to match raw float outputs; its separate 100-image AP is recorded above.

CPU and hybrid split paths share identical pre/back binaries. Exact hashes, 320 timing rows and telemetry are in `experiments/rfdetr-thread-control/hailo-contribution.json`. Temperature before/after 41.7/65.9 C; throttle flags zero. Timing here excludes box decoding, so absolute numbers differ from earlier model-plus-decoding measurements. Confidence intervals are exploratory and apply to this development subset, not unseen images or other devices. No power claim.

Repeat on Pi: `.venv-hailo/bin/python scripts/profile_hailo_contribution.py`. Models follow the preceding preparation guides. The next optimization can investigate other MLP blocks while retaining these CPU controls.
