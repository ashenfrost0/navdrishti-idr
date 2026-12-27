# NavDrishti-IDR

## One-line pitch

NavDrishti-IDR turns a phone or external IMU into a **portable virtual odometer**: a physics-first, AI-assisted navigation engine that keeps estimating position when GNSS is degraded or absent, while honestly reporting its confidence.

The central design decision is deliberate: do **not** ask a neural network to hallucinate latitude/longitude. Let ML estimate the things it can learn from noisy motion—speed correction, IMU residuals, vibration/mount quality, and uncertainty—then let an error-state filter, vehicle physics, and a road graph maintain a valid trajectory.

```text
Phone / external IMU + GNSS
            |
timestamp and coordinate-frame adapter
            |
alignment + calibration + motion-quality detector
            |
tiny causal ML model --> speed / residuals / uncertainty / motion class
            |                         |
            +--> adaptive error-state EKF <--- GNSS integrity gate
                         |
                   NHC / ZUPT
                         |
offline road graph --> confidence-gated HMM map factor
                         |
position, speed, heading, covariance, road ID, confidence, mode
```

## What makes it strong

- **No OBD/CAN dependency.** The phone can be dashboard-mounted or held in a mobile mount. The same core accepts Android sensor streams, low-cost external MEMS, or a 200 Hz FOG IMU through a common `TimedImu` adapter.
- **Self-calibrating mount pose.** A stationary window estimates gravity and gyro bias; GNSS course during reliable driving estimates yaw; non-holonomic residuals keep refining the phone-to-vehicle transform. A sudden mount movement is detected and triggers re-alignment rather than corrupting the path.
- **AI as a bounded pseudo-sensor.** A compact causal TCN (or a MATLAB ridge/ensemble baseline) consumes a 2–4 s IMU window and predicts forward-speed correction, accelerometer/gyro residuals, stop/shock/mount probabilities, and uncertainty. Its output is a weighted filter measurement, never an unquestioned truth.
- **Adaptive fusion instead of GPS on/off switching.** The filter always runs. GNSS integrity is scored from reported accuracy, GNSS–INS innovation, course/speed disagreement, and outage duration. GNSS covariance fades smoothly up or down, avoiding icon jumps.
- **Map constraints that do not lie.** HMM candidates are scored by position, heading, and graph-consistent travel distance. A confident road match contributes a soft **cross-road** factor; it does not force the estimate along the road or snap at ambiguous intersections.
- **Integrity is part of the output.** Every solution has covariance, road-match confidence, and a health mode: `AVAILABLE`, `SUSPECT`, `OUTAGE`, or `RECOVERY`.

## Core algorithms

### 1. Alignment, calibration, and quality gate

Use the vehicle frame Forward–Left–Up and a local East–North–Up frame.

1. Detect a stationary segment from gyro norm and acceleration variance. Estimate gyro bias and the gravity vector.
2. Remove gravity and estimate pitch/roll from the gravity vector.
3. During trusted GNSS motion, estimate the yaw offset between phone and vehicle heading. Refine it by minimizing lateral/vertical velocity, using the fact that a road vehicle does not normally slide sideways or fly.
4. Run a mount-change detector using gravity-direction change, jerk RMS, gyro energy, and heading disagreement. If triggered, pause map factors, inflate uncertainty, and realign.
5. Treat the magnetometer as optional and low-trust. Use it only after a magnetic magnitude/variance test; tunnels and urban canyons are hostile magnetic environments.

### 2. TinyML virtual odometer

At 10–20 Hz, derive causal features from the previous 2–4 s:

\[
[a_x,a_y,a_z,\omega_x,\omega_y,\omega_z,\|a\|,\|\omega\|,\text{jerk},\text{band energy},\text{filter speed}]
\]

The deployable model outputs:

\[
[\mu_v,\log\sigma_v^2,\Delta a_f,\Delta\omega_z,p_{stop},p_{shock},p_{mount},\gamma_Q]
\]

- \(\mu_v,\sigma_v\): forward-speed pseudo-measurement and uncertainty.
- \(\Delta a_f,\Delta\omega_z\): learned residual corrections for the calibrated IMU.
- \(p_{stop}\): enables zero-velocity updates (ZUPT) only when stationary evidence agrees.
- \(p_{shock},p_{mount}\): inflate noise or gate updates during potholes and mount disturbances.
- \(\gamma_Q\): adaptive multiplier for process covariance.

A phone IMU cannot observe absolute speed while travelling straight at a perfectly constant speed forever. The system therefore treats ML speed as a **state-conditioned, uncertain estimate** anchored by the last good GNSS state, vehicle constraints, and map geometry. That makes the claim physically credible.

### 3. Adaptive error-state filter

For the final implementation, use an ESKF nominal state:

\[
\mathbf{x}=[E,N,v_E,v_N,\psi,b_{a_x},b_{a_y},b_{\omega_z}]^T
\]

Propagate at native IMU rate. On a phone, publish at 10 Hz; on the edge engine, propagate up to 200 Hz.

Updates are applied in this order when available:

1. learned acceleration/yaw-rate residuals;
2. virtual-odometer speed pseudo-measurement;
3. non-holonomic constraint, \(v_{lateral}\approx0\);
4. ZUPT only for high-confidence stationary periods;
5. innovation-gated GNSS position/velocity/course;
6. a confidence-weighted soft map factor.

For GNSS, reject or downweight implausible updates using normalized innovation squared:

\[
\mathrm{NIS}=\mathbf r^T\mathbf S^{-1}\mathbf r
\]

This handles a bad but technically present GNSS fix better than a binary “GPS available” flag.

### 4. Offline HMM map matching

Preprocess an OpenStreetMap extract into a directed graph with geometry, directionality, speed limit, and road class. For each candidate road edge:

\[
\log P(z_k|e)=
-\frac{d_\perp^2}{2\sigma_d^2}
-\frac{\Delta\psi^2}{2\sigma_\psi^2}
\]

and score transitions from the previous edge by legal network distance versus predicted travel distance. Run a short fixed-lag Viterbi window. Apply a road factor only when the leading posterior is clearly dominant.

Important honesty rule: ordinary OSM usually provides road centre lines, not lane geometry. It can deliver road-level constraints; **lane-level claims require an HD/lane map, vision, or another lane-level source**. The UI should show lower confidence where that coverage does not exist.

## Seamless GNSS-deficit state machine

```text
AVAILABLE --> SUSPECT --> OUTAGE --> RECOVERY --> AVAILABLE
     ^           |           |           |             |
     +-----------+-----------+-----------+-------------+
```

- `AVAILABLE`: normal adaptive GNSS+INS updates.
- `SUSPECT`: GNSS is present but inconsistent; expand its covariance rather than trusting a jump.
- `OUTAGE`: use IMU, virtual odometer, NHC/ZUPT, and only high-confidence map factors.
- `RECOVERY`: require a short sequence of accepted GNSS fixes, then correct with a fixed-lag smoother and visually ease the marker to the corrected solution.

## IO-VNBD training and evaluation protocol

Use the synchronized smartphone–vehicle pairs from IO-VNBD. Smartphone data are deployment inputs; vehicle speed/odometry and vehicle GPS are training labels/reference only.

1. Split by complete trip/route/country, not random time windows. This prevents nearly identical adjacent windows entering both train and test sets.
2. Train the velocity/residual/quality model with clean periods. Augment with mount yaw/pitch perturbations, bias random walks, colored noise, vibration bursts, pothole impulses, sensor-rate changes, and timestamp jitter.
3. Mask GNSS by **travelled distance**, not simply time: 50 m, 100 m, 500 m, and 1 km. Include braking, curves, roundabouts, and intersections.
4. During masked inference, permit only phone IMU, previously available GNSS state, and preloaded map data. Do not leak phone GPS, vehicle GPS, wheel speed, odometry, or CAN data into the model.
5. Report separate results with and without map assistance. Otherwise map-constrained performance can disguise poor inertial performance.

The simulation in `run_idr_simulation.m` is intentionally synthetic so it runs without an external download. It demonstrates the pipeline and produces the required trajectory/error/drift plots. Regenerate all proposal accuracy claims from a held-out IO-VNBD replay before submitting them.

## What to show judges

| Area | Evidence |
|---|---|
| Dead reckoning | endpoint error, relative drift %, along/cross-track error, RMSE, P95, time until 5 m error |
| Fusion | horizontal RMSE/P95, GNSS-recovery time, GNSS rejection rate |
| Map matching | correct-edge rate, wrong-turn rate, ambiguity/abstention rate |
| Integrity | 95% covariance coverage, calibration of predicted uncertainty |
| Mobile feasibility | model size, RAM, p50/p95 inference latency, battery consumption, update rate |
| Ablation | raw INS → +NHC/ZUPT → +ML odometer → +adaptive GNSS → +map factor |

Use this benchmark exactly:

\[
\text{drift percent}=100\frac{\|\hat p_T-p_T^{ref}\|}{\text{reference distance during blackout}}
\]

Target under 10% on held-out blackouts, and explicitly report the 50 m / 5 m and 1 km / 100 m scenarios requested in the problem statement.

## Delivery architecture

- **Common core:** C++17 ESKF, map matcher, sensor adapters, and feature extractor.
- **Android app:** Kotlin UI + foreground sensor service + NDK core + INT8 TensorFlow Lite or ONNX Runtime model. Keep the model below ~1 MB where validation permits.
- **External IMU engine:** CSV/ROS2/Protobuf adapters; configurable sensor axes, rates, calibration, and scale factors; ONNX Runtime for ML inference.
- **Maps:** preprocessed regional OSM tiles with appropriate attribution and versioning, stored offline.
- **Privacy:** navigation and inference stay on device by default; any telemetry is opt-in.

## Demo storyline

1. Start with healthy GNSS and show automatic alignment confidence.
2. Enter a simulated tunnel: GNSS marker disappears but the vehicle icon continues smoothly.
3. Display sensor quality, ML speed confidence, and `OUTAGE` mode rather than hiding uncertainty.
4. On a turn, show the map factor retaining the route without a hard snap.
5. Re-enter GNSS: recover smoothly after innovation checks, then show endpoint error and drift percentage.

That story makes the solution feel like a deployable navigation integrity product—not just a plot-generating ML project.
