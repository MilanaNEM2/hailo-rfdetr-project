# Remaining external power measurement

The supplied project description explicitly asks for power draw in its honest-benchmarking section. The user confirmed that an external meter is not available. Whole-board power and energy have therefore NOT been measured; this requirement remains open. Temperature, firmware throttle flags and inference time do not replace a power measurement. Do not label reduced latency as energy savings.

Ask the supervisor for a suitable calibrated laboratory instrument or an inline USB-C measurement setup compatible with the Pi5 supply and required current/negotiation. Do not introduce an unknown adapter into the power path while running tests, especially after the unexplained shutdown. Shut down the Pi normally before changing the power wiring; confirm the measurement path does not cause undervoltage.

Use the frozen model/HEF hashes from `experiments/final-evaluation/frozen-config.json`. Measure at least idle, full CPU and the selected two-MLP hybrid, with the same supply, cooling, images and temperature limits. Record meter model, accuracy, sampling rate, ambient temperature and firmware power flags. Repeat at least three times per mode.

Capture a timestamped power trace aligned to a defined inference interval. Loading, warmups and cooling pauses must be identified separately; use an instrumented measurement run to mark the interval rather than guessing from whole-process duration. Report mean active-window power in watts and integrate the trace to obtain joules per image. Keep the CPU/hybrid latency scope identical. A slow display-only meter may not resolve these short guarded windows; discuss suitable instrumentation with the supervisor.

The CSV template in `experiments/final-evaluation/power-measurement-template.csv` is intentionally empty. No electrical values have been fabricated. The present results report accuracy, model/decoding latency and observed temperature only.
