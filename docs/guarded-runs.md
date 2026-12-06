# Short guarded runs after unexpected power loss

The board unexpectedly stopped during the old unguarded scheduler batch. The cause is unconfirmed: earlier logs do not establish overheating, PSU failure, or a software fault. After restart CPU was29C, Hailo sensors about28-29C, current throttle flags0x0. These post-reboot readings do not explain the earlier event. Only two old ABBA blocks have complete reports; no final ABBA result is claimed.

## New default workflow

The old scheduler entry point now starts only ONE short guarded chunk per invocation. Default3 images, one profile repeat, both CPU and two-MLP hybrid, with two warmups per mode. It does not automatically start the next chunk. The four planned blocks remain manual, round-robin, round-robin, manual. All blocks must use the same image count for collection.

On Pi in `/home/project/hailo-rfdetr-project`:

```bash
.venv-hailo/bin/python scripts/compare_hailo_schedulers.py --block 0 --images 3
```

Review its guard report and telemetry, then invoke blocks1,2,3 individually with the same image count. `--collect` produces a comparison only if all four workload and guard reports are complete. Existing directories are never overwritten. The validation run used one image; do not aggregate it with three-image chunks. Preserve it as evidence and use consistent counts for a new comparison rather than silently deleting it.

## Supervisor behavior

- CPU stop65C; both Hailo temperature sensors stop65C. These are conservative project choices, NOT manufacturer safety ratings.
- Before launch, all three sensors must be at or below45C.
- Workload deadline20seconds, including model loading and warmups. Allowed CLI maximum30seconds. The monitor polls about every0.5second; sensor reads have a2second timeout, so stopping is not instantaneous.
- Current undervoltage/frequency-cap/throttle flags, new historical fault flags, missing/nonfinite sensor readings, missing fan telemetry, or sustained commanded fan PWM with zero RPM trigger a stop. A cold fan at zero PWM is allowed. A fan-start grace period is3seconds.
- The watchdog reads CPU sysfs, two Hailo chip sensors through the installed HailoRT API, Pi throttle flags and fan PWM/RPM. Potentially blocking firmware reads run in a separate process; a read timeout stops the workload.
- A stop sends SIGINT to the entire workload process group for normal Python/Hailo cleanup; if necessary it escalates to SIGTERM and SIGKILL. It stops the workload, not the board, leaving OS cooling active. It never automatically restarts a stopped workload.
- After a successful chunk, rest is at least20seconds and all three temperatures must fall to45C or below. Cooling timeout180seconds. Failed/stopped chunks cannot be collected as complete.
- Telemetry is flushed/fsynced to JSONL at each sample. Workload checkpoints persist completed images outside timing; interrupted checkpoints remain PARTIAL. An abrupt electrical power cut can still lose the newest data.

For a custom short command:

```bash
.venv-hailo/bin/python scripts/guarded_run.py --output-dir artifacts/my-new-guard -- .venv-hailo/bin/python scripts/run_dual_mlp.py --limit 1 --output-dir artifacts/my-new-one-image
```

`run_dual_mlp.py` now refuses unguarded execution by default. `--allow-unguarded` exists only for explicitly reproducing older reports; do not use it to bypass this workflow after the incident. Guarded runs set an environment marker automatically. Other legacy benchmark scripts are not magically protected: wrap them in `guarded_run.py` if used.

The tiny guarded chunks and monitoring/checkpoint overhead change the experiment. They are suitable for diagnostics and must not be presented as equivalent to earlier long unguarded performance measurements. A CPU65C limit cannot guarantee that all physical components are safe, and monitoring cannot prevent power-supply faults, loose connections, or all hardware failures. If the board shuts down again, stop further load tests and check power/cooling with the equipment provider.

## Verification

21 unit tests pass, including each temperature threshold, invalid telemetry and throttle-flag policy. Hardware validation deliberately did not heat the board to a limit: a benign sleep command was stopped at a one-second workload deadline. A real one-image two-HEF workload completed under continuous CPU/NPU monitoring in about10.7seconds, then cooled. One-image short-chunk entry-point validation is recorded separately. Fan stall and real overtemperature were not deliberately induced. The fan was not driven to a forced setting; firmware cooling settings were unchanged.

Evidence is saved in `experiments/thermal-guard/`. The latest scheduler100-image quality evaluation had the same AP as manual scheduling, but the interrupted old ABBA comparison is incomplete and is not a scheduler speed result.

Raspberry Pi documents automatic thermal/fan control here: https://www.raspberrypi.com/documentation/computers/raspberry-pi.html . A stopped fan at idle is not by itself proof of a fault; PWM/RPM and temperature must be considered together.

Validated short chunk0 (one image): workload4.61seconds, maximum observed CPU45.75C, Hailo35.80C, guard COMPLETE. All workload processes were stopped/completed before finishing this change. This does not validate behavior under a deliberately induced fan stall or real power fault.
