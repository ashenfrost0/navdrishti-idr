# MATLAB simulation quick start

The included [`run_idr_simulation.m`](run_idr_simulation.m) is a self-contained, toolbox-light demonstration of the proposed Intelligent Dead Reckoning pipeline.

## Run it

1. Open MATLAB and set the Current Folder to this directory.
2. Run:

   ```matlab
   results = run_idr_simulation;
   ```

3. MATLAB prints endpoint error, RMSE, P95 error, and drift percentage for the GNSS-denied segment, then opens a four-panel figure.

The simulation is deterministic (`rng(26168)`) and uses only core MATLAB functions. It has no Deep Learning Toolbox, Mapping Toolbox, Sensor Fusion Toolbox, or downloaded dataset dependency.

## What the code demonstrates

- 100 Hz phone IMU and 10 Hz GNSS.
- A 75 s GNSS blackout covering roughly 1.1 km.
- Unknown 32-degree phone mount yaw, estimated during reliable GNSS motion.
- MEMS-style bias, engine vibration, and sparse pothole shocks.
- Offline-learned ridge residual model as a TinyML stand-in.
- A planar error-state EKF with estimated accelerometer and gyro bias.
- Innovation-gated GNSS updates.
- A confidence-gated, HMM-style road candidate and **soft cross-road** map factor.
- A fair ablation: raw GNSS-aided INS, INS plus learned residuals, and the hybrid model.

It does not use a hard snap-to-road; map data correct only the perpendicular component when a road match is plausible. This is intentional.

## Reading the outputs

| Plot | Interpretation |
|---|---|
| Trajectory | The road centreline, reference, GNSS, and three estimates. |
| Position error | Error growth before, during, and after the shaded GNSS blackout. |
| Virtual odometer | How learned residual correction stabilizes forward speed. |
| Drift bar chart | Endpoint drift divided by distance travelled during blackout; the red line is the 10% target. |

The printed drift definition is:

```matlab
100 * endpoint_error_m / blackout_distance_m
```

## Important evidence boundary

The default route and training data are synthetic. Its figure demonstrates that the algorithm executes end-to-end; it is **not** evidence of performance on IO-VNBD or real roads. Do not copy its resulting values into a proposal as benchmark results.

For a credible submission, train and evaluate on disjoint IO-VNBD trips and retain the same blackout masking/evaluation procedure. Use vehicle speed/GPS only as offline labels/reference, never as an input while replaying a phone-only outage.

The public repository's manually synchronized tree contains paired `S-*.csv`
(smartphone) and `V-*.csv` (vehicle/ECU) logs; it is the right starting
point, rather than the unsynchronised tree. The CSV assets use Git LFS, so
clone/download their actual data rather than only the pointer files. See the
[IO-VNBD repository](https://github.com/onyekpeu/IO-VNBD) and its associated
[dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7907232/). Do not
hard-code CSV column positions: inspect `T.Properties.VariableNames` and map
the column names to the normalized contract below.

## IO-VNBD replay adapter contract

Normalize a synchronized phone/vehicle pair into this struct before passing it into an extracted replay version of `runFilter`:

```matlab
data.t            % Nx1 seconds, strictly increasing
data.phoneAcc     % Nx3 m/s^2, phone-frame accelerometer
data.phoneGyro    % Nx3 rad/s, phone-frame gyroscope
data.gravity      % Nx3 m/s^2, if available
data.gnssXY       % Nx2 local ENU metres, phone GNSS (NaN while hidden)
data.gnssSpeed    % Nx1 m/s
data.gnssHeading  % Nx1 radians
ref.xy            % Nx2 local ENU metres, vehicle/reference trajectory
ref.speed          % Nx1 m/s, vehicle/reference speed
ref.heading        % Nx1 radians
road.xy            % Mx2 independent OSM/HD-map road geometry in the same ENU frame
```

Recommended preprocessing:

1. Convert timestamp to seconds and sort/deduplicate it.
2. Convert longitude/latitude to a local ENU frame around the first reference fix.
3. Convert speed from km/h to m/s, and accelerations in `g` to m/s2 if needed.
4. Cross-correlate yaw rate/longitudinal acceleration to correct any phone–vehicle timestamp offset.
5. Estimate the phone-to-vehicle alignment only from healthy-GNSS calibration data.
6. Generate GNSS blackouts by **distance travelled** and set GNSS fields to `NaN` inside each interval.
7. Keep entire trips separate between training, validation, and test sets.

For each held-out blackout, report endpoint error, RMSE, P95 error, cross-track error, speed RMSE, heading error, relative drift, road-edge accuracy, and GNSS recovery time. Include results with and without map factors.

## Moving from MATLAB demo to the final app

- Replace `trainResidualModels` with a causal TCN/GRU trained offline on phone IMU windows and vehicle/reference labels.
- Predict speed, residual corrections, shock/mount probabilities, and uncertainty; insert them as probabilistic EKF measurements.
- Implement the full 3-D ESKF in the mobile/edge core, with NHC, ZUPT, and a mount-change state.
- Replace the synthetic road centreline with a preprocessed offline OSM graph and fixed-lag HMM/Viterbi map matcher.
- Keep map factors soft and confidence-gated. OSM road centre lines alone cannot prove lane-level position; lane geometry/HD maps or another lane source is required for that claim.
