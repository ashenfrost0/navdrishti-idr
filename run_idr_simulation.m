function results = run_idr_simulation()
% RUN_IDR_SIMULATION  Self-contained AI-assisted intelligent dead-reckoning demo.
%
% This file deliberately uses only core MATLAB functions.  It simulates a
% smartphone mounted at an unknown yaw angle, realistic MEMS bias/vibration,
% GNSS at 10 Hz, and a 75 s GNSS blackout.  It compares:
%   1) GNSS-aided raw INS,
%   2) GNSS-aided INS with an offline-trained lightweight residual model, and
%   3) the proposed hybrid: ML residuals + error-state EKF + soft map factors.
%
% It is a pipeline demonstration, NOT an IO-VNBD benchmark result.  Use the
% adapter contract in README_IDR_MATLAB.md to replay a held-out IO-VNBD trip.
%
% Run from MATLAB:
%   results = run_idr_simulation;

clc;
close all;
rng(26168, 'twister');

cfg = defaultConfig();
[truth, road] = makeTruthAndRoad(cfg);
imu = simulatePhoneImu(truth, cfg);
gnss = simulateGnss(truth, cfg);

% Alignment is estimated only from the GNSS-available calibration interval.
% In a product this is extended to a full 3-D gravity/NHC quaternion estimate.
mountYawHat = estimateMountYaw(imu, gnss, cfg);

% This compact ridge model stands in for the trained causal TCN/GRU deployed
% on-device.  It predicts IMU residuals and their uncertainty from local
% features; no ground truth is used while the filter is running.
model = trainResidualModels(cfg);

rawIns = runFilter(imu, gnss, road, cfg, mountYawHat, model, false, false);
mlIns = runFilter(imu, gnss, road, cfg, mountYawHat, model, true, false);
hybrid = runFilter(imu, gnss, road, cfg, mountYawHat, model, true, true);

metricsRaw = computeMetrics(rawIns, truth, cfg);
metricsMl = computeMetrics(mlIns, truth, cfg);
metricsHybrid = computeMetrics(hybrid, truth, cfg);

results = struct();
results.config = cfg;
results.truth = truth;
results.road = road;
results.imu = imu;
results.gnss = gnss;
results.mountYawTrueDeg = cfg.trueMountYaw * 180 / pi;
results.mountYawEstimatedDeg = mountYawHat * 180 / pi;
results.rawIns = rawIns;
results.mlIns = mlIns;
results.hybrid = hybrid;
results.metrics = struct('rawIns', metricsRaw, 'mlIns', metricsMl, ...
    'hybrid', metricsHybrid);

printMetrics(results);
plotResults(results);

end

function cfg = defaultConfig()
cfg.fs = 100;                         % Smartphone IMU rate [Hz]
cfg.dt = 1 / cfg.fs;
cfg.duration = 210;                   % Simulated route duration [s]
cfg.gnssPeriod = 0.1;                 % 10 Hz GNSS output
cfg.blackout = [65, 140];             % GNSS-denied interval [s]
cfg.mapPeriod = 0.5;                  % Map factor rate [s]
cfg.trueMountYaw = 32 * pi / 180;     % Phone-to-vehicle yaw misalignment
cfg.gnssPositionSigma = 1.2;          % Horizontal GNSS sigma [m]
cfg.gnssSpeedSigma = 0.10;            % GNSS speed sigma [m/s]
cfg.gnssHeadingSigma = 0.012;         % GNSS course sigma [rad]
cfg.mapDistanceScale = 3.0;           % HMM-style emission scale [m]
cfg.mapHeadingScale = 0.35;           % HMM-style emission scale [rad]
cfg.mapGate = 18;                     % Reject an implausible road candidate [m]
cfg.saveFigure = false;
end

function [truth, road] = makeTruthAndRoad(cfg)
% A speed-varying urban/tunnel route with a mixture of gentle and sharp turns.
t = 0:cfg.dt:cfg.duration;
n = numel(t);

speed = 15.0 + 1.25 * sin(0.037 * t) + 0.70 * sin(0.113 * t);
speed = max(speed, 4.0);
aForward = [diff(speed) / cfg.dt, 0];

yawRate = zeros(1, n);
yawRate = yawRate + raisedTurn(t, 31, 11,  0.070);
yawRate = yawRate + raisedTurn(t, 79, 14, -0.058);
yawRate = yawRate + raisedTurn(t, 121, 10, 0.082);
yawRate = yawRate + raisedTurn(t, 169, 18, -0.046);
yawRate = yawRate + 0.006 * sin(0.071 * t);

heading = zeros(1, n);
heading(1) = 18 * pi / 180;
for k = 2:n
    heading(k) = wrapAngle(heading(k - 1) + yawRate(k - 1) * cfg.dt);
end

xy = zeros(2, n);
for k = 2:n
    xy(:, k) = xy(:, k - 1) + speed(k - 1) * ...
        [cos(heading(k - 1)); sin(heading(k - 1))] * cfg.dt;
end

truth = struct('t', t, 'xy', xy, 'speed', speed, 'aForward', aForward, ...
    'heading', heading, 'yawRate', yawRate);

% The map is an offline road centreline, sampled more coarsely than truth.
stride = round(0.25 / cfg.dt);
road.xy = xy(:, 1:stride:end);
if norm(road.xy(:, end) - xy(:, end)) > 0.1
    road.xy(:, end + 1) = xy(:, end);
end
segment = diff(road.xy, 1, 2);
road.length = sqrt(sum(segment .^ 2, 1));
road.heading = atan2(segment(2, :), segment(1, :));
road.s = [0, cumsum(road.length)];
end

function y = raisedTurn(t, startTime, duration, peakRate)
% A smooth finite turn with zero yaw rate at the start/end.
y = zeros(size(t));
idx = t >= startTime & t <= startTime + duration;
phase = (t(idx) - startTime) / duration;
y(idx) = peakRate * sin(pi * phase);
end

function imu = simulatePhoneImu(truth, cfg)
% Smartphone accelerometer/gyro data after horizontal mount misalignment.
t = truth.t;
n = numel(t);

% Low-frequency engine vibration plus sparse pothole shocks.
vibration = 0.18 * sin(2 * pi * 17.5 * t) + ...
    0.10 * sin(2 * pi * 31 * t + 0.7);
shockTimes = [23, 52, 88, 102, 128, 156, 186];
for s = shockTimes
    vibration = vibration + 1.2 * exp(-((t - s) / 0.045) .^ 2) .* ...
        sign(sin(2 * pi * 22 * (t - s)));
end

% Vehicle-frame horizontal acceleration: longitudinal plus centripetal.
aVehicle = [truth.aForward; truth.speed .* truth.yawRate];

% Bias and vibration characteristics representative of a consumer MEMS IMU.
biasA = 0.055 + 0.018 * sin(0.018 * t) + 0.006 * (t / max(t));
biasG = 0.0038 + 0.0014 * sin(0.023 * t);
aVehicle(1, :) = aVehicle(1, :) + biasA + vibration + 0.045 * randn(1, n);
aVehicle(2, :) = aVehicle(2, :) + 0.30 * vibration + 0.055 * randn(1, n);

% Phone axes are yaw-rotated relative to the vehicle axes.
RvehicleToPhone = rot2(-cfg.trueMountYaw);
accPhone = RvehicleToPhone * aVehicle;
gyroZ = truth.yawRate + biasG + 0.0025 * abs(vibration) + ...
    0.0022 * randn(1, n);

imu = struct();
imu.accPhone = accPhone;
imu.gyroZ = gyroZ;
imu.vibrationTruth = abs(vibration);
end

function gnss = simulateGnss(truth, cfg)
n = numel(truth.t);
sampleStride = round(cfg.gnssPeriod / cfg.dt);
valid = false(1, n);
valid(1:sampleStride:end) = true;
denied = truth.t >= cfg.blackout(1) & truth.t <= cfg.blackout(2);
valid = valid & ~denied;

xy = nan(2, n);
speed = nan(1, n);
heading = nan(1, n);
idx = find(valid);
xy(:, idx) = truth.xy(:, idx) + cfg.gnssPositionSigma * randn(2, numel(idx));
speed(idx) = truth.speed(idx) + cfg.gnssSpeedSigma * randn(1, numel(idx));
heading(idx) = wrapAngle(truth.heading(idx) + ...
    cfg.gnssHeadingSigma * randn(1, numel(idx)));

gnss = struct('valid', valid, 'xy', xy, 'speed', speed, ...
    'heading', heading);
end

function mountYaw = estimateMountYaw(imu, gnss, cfg)
% Estimate phone-to-vehicle yaw from a GNSS-available calibration drive.
% The real product additionally uses gravity for pitch/roll and NHC residuals.
idx = find(gnss.valid & (1:numel(gnss.valid)) * cfg.dt < cfg.blackout(1) - 5);
if numel(idx) < 25
    error('Not enough GNSS observations to estimate phone alignment.');
end

speed = gnss.speed(idx);
time = (idx - 1) * cfg.dt;
speedSmoothed = causalMean(speed(:), 9);
accRef = [0; diff(speedSmoothed) ./ diff(time(:))];
accRef = causalMean(accRef, 5);

phoneX = causalMean(imu.accPhone(1, :)', 45);
phoneY = causalMean(imu.accPhone(2, :)', 45);
X = [phoneX(idx), phoneY(idx)];

% Acceleration excitation avoids estimating a yaw angle while coasting.
use = abs(accRef) > 0.025;
if sum(use) < 20
    use = true(size(accRef));
end
w = (X(use, :)' * X(use, :) + 0.04 * eye(2)) \ (X(use, :)' * accRef(use));
w = w / max(norm(w), eps);
mountYaw = wrapAngle(atan2(-w(2), w(1)));
end

function model = trainResidualModels(cfg)
% Offline learning surrogate.  Replace this synthetic training set with
% train/validation trips from IO-VNBD for a real submission.
n = 30000;
t = (0:n - 1)' / cfg.fs;
aTrue = 0.70 * sin(0.059 * t) + 0.32 * sin(0.20 * t + 0.4);
gTrue = 0.055 * sin(0.031 * t + 0.2) + 0.026 * sin(0.15 * t);
vib = abs(0.14 * sin(2 * pi * 18 * t) + 0.08 * sin(2 * pi * 31 * t));
vib = vib + 0.06 * abs(randn(n, 1));

% Error patterns are intentionally feature-dependent, hence learnable.
aRaw = aTrue + 0.050 + 0.048 * aTrue + 0.095 * vib + ...
    0.018 * gTrue + 0.018 * randn(n, 1);
gRaw = gTrue + 0.0035 + 0.0030 * vib + 0.0014 * abs(aTrue) + ...
    0.0008 * randn(n, 1);

X = makeFeatures(aRaw, gRaw, vib);
lambda = 0.12;
reg = lambda * eye(size(X, 2));
reg(1, 1) = lambda * 0.05; % Do not unnecessarily penalise the intercept.
model.wA = (X' * X + reg) \ (X' * (aTrue - aRaw));
model.wG = (X' * X + reg) \ (X' * (gTrue - gRaw));
resA = (aTrue - aRaw) - X * model.wA;
resG = (gTrue - gRaw) - X * model.wG;
model.sigmaA = max(std(resA), 0.025);
model.sigmaG = max(std(resG), 0.0010);
end

function X = makeFeatures(aForward, gyroZ, vibration)
aForward = aForward(:);
gyroZ = gyroZ(:);
vibration = vibration(:);
X = [ones(size(aForward)), aForward, gyroZ, vibration, ...
    aForward .^ 2, gyroZ .^ 2, aForward .* vibration, ...
    gyroZ .* vibration, abs(aForward)];
end

function est = runFilter(imu, gnss, road, cfg, mountYaw, model, useMl, useMap)
n = numel(gnss.valid);
dt = cfg.dt;
firstGnss = find(gnss.valid, 1, 'first');
if isempty(firstGnss)
    error('The filter needs an initial GNSS fix.');
end

% Error-state EKF nominal state: [x, y, speed, heading, accelBias, gyroBias].
x = [gnss.xy(:, firstGnss); gnss.speed(firstGnss); ...
    gnss.heading(firstGnss); 0; 0];
P = diag([2.5 ^ 2, 2.5 ^ 2, 0.6 ^ 2, 0.10 ^ 2, 0.08 ^ 2, 0.01 ^ 2]);

xy = nan(2, n);
speed = nan(1, n);
heading = nan(1, n);
mapConfidence = zeros(1, n);

RphoneToVehicle = rot2(mountYaw);
accVehicle = RphoneToVehicle * imu.accPhone;
rawForward = accVehicle(1, :)';
vibration = onlineVibrationFeature(rawForward);

lastMapTime = -inf;
lastProgress = 0;
for k = firstGnss:n
    aObs = rawForward(k);
    gObs = imu.gyroZ(k);
    if useMl
        feature = makeFeatures(aObs, gObs, vibration(k));
        learnedA = max(-0.35, min(0.35, feature * model.wA));
        learnedG = max(-0.020, min(0.020, feature * model.wG));
        sigmaA = model.sigmaA;
        sigmaG = model.sigmaG;
    else
        learnedA = 0;
        learnedG = 0;
        sigmaA = 0.11;
        sigmaG = 0.0060;
    end

    [x, P] = predictState(x, P, aObs, gObs, learnedA, learnedG, ...
        sigmaA, sigmaG, dt);

    if gnss.valid(k)
        z = [gnss.xy(:, k); gnss.speed(k); gnss.heading(k)];
        innovation = [z(1:2) - x(1:2); z(3) - x(3); ...
            wrapAngle(z(4) - x(4))];
        H = zeros(4, 6);
        H(1, 1) = 1;
        H(2, 2) = 1;
        H(3, 3) = 1;
        H(4, 4) = 1;
        R = diag([cfg.gnssPositionSigma ^ 2, cfg.gnssPositionSigma ^ 2, ...
            cfg.gnssSpeedSigma ^ 2, cfg.gnssHeadingSigma ^ 2]);

        % Innovation gating is the GNSS integrity check in miniature.
        S = H * P * H' + R;
        mahal = innovation' * (S \ innovation);
        if mahal < 25
            [x, P] = kalmanUpdate(x, P, innovation, H, R);
        end
    elseif useMap && ((k - 1) * dt - lastMapTime >= cfg.mapPeriod)
        match = mapCandidate(road, x(1:2), x(4), lastProgress, cfg);
        lastMapTime = (k - 1) * dt;
        if match.distance < cfg.mapGate && match.headingError < 0.85
            % Soft perpendicular road factor: never hard-snap along the road.
            normal = [-sin(match.heading); cos(match.heading)];
            innovation = -normal' * (x(1:2) - match.point);
            H = zeros(1, 6);
            H(1, 1:2) = normal';
            Rmap = (1.25 + 0.12 * match.distance) ^ 2;
            [x, P] = kalmanUpdate(x, P, innovation, H, Rmap);

            % Road tangent weakly limits heading drift only for unambiguous matches.
            if match.headingError < 0.35
                Hpsi = zeros(1, 6);
                Hpsi(4) = 1;
                [x, P] = kalmanUpdate(x, P, ...
                    wrapAngle(match.heading - x(4)), Hpsi, 0.13 ^ 2);
            end
            lastProgress = max(lastProgress - 3, match.progress);
            mapConfidence(k) = exp(-0.5 * match.score ^ 2);
        end
    end

    xy(:, k) = x(1:2);
    speed(k) = x(3);
    heading(k) = x(4);
end

% Fill values before the initial GNSS observation for clean plotting.
xy(:, 1:firstGnss - 1) = repmat(xy(:, firstGnss), 1, firstGnss - 1);
speed(1:firstGnss - 1) = speed(firstGnss);
heading(1:firstGnss - 1) = heading(firstGnss);
est = struct('xy', xy, 'speed', speed, 'heading', heading, ...
    'mapConfidence', mapConfidence);
end

function [x, P] = predictState(x, P, aObs, gObs, learnedA, learnedG, sigmaA, sigmaG, dt)
psi = x(4);
a = aObs - x(5) + learnedA;
w = gObs - x(6) + learnedG;
c = cos(psi);
s = sin(psi);

x(1) = x(1) + x(3) * c * dt + 0.5 * a * c * dt ^ 2;
x(2) = x(2) + x(3) * s * dt + 0.5 * a * s * dt ^ 2;
x(3) = max(0, x(3) + a * dt);
x(4) = wrapAngle(x(4) + w * dt);

F = eye(6);
F(1, 3) = c * dt;
F(2, 3) = s * dt;
F(1, 4) = -x(3) * s * dt;
F(2, 4) = x(3) * c * dt;
F(1, 5) = -0.5 * c * dt ^ 2;
F(2, 5) = -0.5 * s * dt ^ 2;
F(3, 5) = -dt;
F(4, 6) = -dt;

Q = diag([0.001, 0.001, (sigmaA * dt) ^ 2, (sigmaG * dt) ^ 2, ...
    (0.0020 * sqrt(dt)) ^ 2, (0.00025 * sqrt(dt)) ^ 2]);
P = F * P * F' + Q;
end

function [x, P] = kalmanUpdate(x, P, innovation, H, R)
S = H * P * H' + R;
K = (P * H') / S;
x = x + K * innovation;
x(4) = wrapAngle(x(4));
I = eye(size(P));
P = (I - K * H) * P * (I - K * H)' + K * R * K';
P = 0.5 * (P + P'); % Numerical symmetry.
end

function vibration = onlineVibrationFeature(a)
% Causal short-window RMS of high-frequency longitudinal acceleration.
slow = causalMean(a, 21);
high = a - slow;
vibration = sqrt(causalMean(high .^ 2, 21));
end

function match = mapCandidate(road, position, heading, lastProgress, cfg)
% One-step HMM-style road candidate: emission (distance/heading) plus a
% transition penalty against implausible backward progress.
bestScore = inf;
match = struct('point', [nan; nan], 'heading', nan, 'distance', inf, ...
    'headingError', inf, 'progress', 0, 'score', inf);
for i = 1:numel(road.length)
    p1 = road.xy(:, i);
    d = road.xy(:, i + 1) - p1;
    length2 = d' * d;
    fraction = max(0, min(1, ((position - p1)' * d) / max(length2, eps)));
    point = p1 + fraction * d;
    distance = norm(position - point);
    segmentHeading = road.heading(i);
    headingError = abs(wrapAngle(heading - segmentHeading));
    progress = road.s(i) + fraction * road.length(i);
    backwards = max(0, lastProgress - progress - 4);
    score = distance / cfg.mapDistanceScale + ...
        headingError / cfg.mapHeadingScale + backwards / 8;
    if score < bestScore
        bestScore = score;
        match = struct('point', point, 'heading', segmentHeading, ...
            'distance', distance, 'headingError', headingError, ...
            'progress', progress, 'score', score);
    end
end
end

function metrics = computeMetrics(est, truth, cfg)
outage = truth.t >= cfg.blackout(1) & truth.t <= cfg.blackout(2);
error = sqrt(sum((est.xy - truth.xy) .^ 2, 1));
distance = sum(truth.speed(outage)) * cfg.dt;
outageError = error(outage);
metrics = struct();
metrics.blackoutDistanceM = distance;
metrics.endpointErrorM = outageError(end);
metrics.rmseM = sqrt(mean(outageError .^ 2));
metrics.p95M = percentile(outageError, 95);
metrics.maxErrorM = max(outageError);
metrics.driftPercent = 100 * metrics.endpointErrorM / max(distance, eps);
end

function value = percentile(x, p)
x = sort(x(:));
location = 1 + (numel(x) - 1) * p / 100;
lower = floor(location);
upper = ceil(location);
if lower == upper
    value = x(lower);
else
    value = x(lower) + (location - lower) * (x(upper) - x(lower));
end
end

function printMetrics(results)
fprintf('\nAI-assisted Intelligent Dead Reckoning simulation\n');
fprintf('GNSS blackout: %.0f s to %.0f s; travelled distance: %.1f m\n', ...
    results.config.blackout(1), results.config.blackout(2), ...
    results.metrics.hybrid.blackoutDistanceM);
fprintf('Phone yaw: true %.1f deg, estimated %.1f deg\n\n', ...
    results.mountYawTrueDeg, results.mountYawEstimatedDeg);
fprintf('%-27s %10s %10s %10s %10s\n', 'Method', 'End (m)', 'RMSE (m)', ...
    'P95 (m)', 'Drift (%)');
fprintf('%-27s %10.2f %10.2f %10.2f %10.2f\n', 'Raw GNSS-aided INS', ...
    results.metrics.rawIns.endpointErrorM, results.metrics.rawIns.rmseM, ...
    results.metrics.rawIns.p95M, results.metrics.rawIns.driftPercent);
fprintf('%-27s %10.2f %10.2f %10.2f %10.2f\n', 'INS + ML residuals', ...
    results.metrics.mlIns.endpointErrorM, results.metrics.mlIns.rmseM, ...
    results.metrics.mlIns.p95M, results.metrics.mlIns.driftPercent);
fprintf('%-27s %10.2f %10.2f %10.2f %10.2f\n', 'Hybrid ML + soft map', ...
    results.metrics.hybrid.endpointErrorM, results.metrics.hybrid.rmseM, ...
    results.metrics.hybrid.p95M, results.metrics.hybrid.driftPercent);
if results.metrics.hybrid.driftPercent < 10
    fprintf('Synthetic benchmark status: PASS (<10%% endpoint drift).\n\n');
else
    fprintf('Synthetic benchmark status: tune model/map settings before claiming PASS.\n\n');
end
end

function plotResults(results)
cfg = results.config;
t = results.truth.t;
outage = t >= cfg.blackout(1) & t <= cfg.blackout(2);
rawError = sqrt(sum((results.rawIns.xy - results.truth.xy) .^ 2, 1));
mlError = sqrt(sum((results.mlIns.xy - results.truth.xy) .^ 2, 1));
hybridError = sqrt(sum((results.hybrid.xy - results.truth.xy) .^ 2, 1));

figure('Color', 'w', 'Name', 'AI-assisted IDR simulation', ...
    'Position', [80, 80, 1180, 760]);

subplot(2, 2, 1);
plot(results.road.xy(1, :), results.road.xy(2, :), 'k:', 'LineWidth', 1.2); hold on;
plot(results.truth.xy(1, :), results.truth.xy(2, :), 'k', 'LineWidth', 1.8);
plot(results.rawIns.xy(1, :), results.rawIns.xy(2, :), 'Color', [0.85 0.33 0.10]);
plot(results.mlIns.xy(1, :), results.mlIns.xy(2, :), 'Color', [0.20 0.50 0.85]);
plot(results.hybrid.xy(1, :), results.hybrid.xy(2, :), 'Color', [0.10 0.60 0.30], 'LineWidth', 1.4);
gnssIdx = find(results.gnss.valid);
plot(results.gnss.xy(1, gnssIdx), results.gnss.xy(2, gnssIdx), '.', 'Color', [0.55 0.55 0.55]);
axis equal; grid on;
xlabel('East [m]'); ylabel('North [m]');
title('Trajectory during GNSS blackout');
legend({'Offline road centreline', 'Reference', 'Raw INS', 'INS + ML', ...
    'Hybrid', 'GNSS'}, 'Location', 'best');

subplot(2, 2, 2);
plot(t, rawError, 'Color', [0.85 0.33 0.10]); hold on;
plot(t, mlError, 'Color', [0.20 0.50 0.85]);
plot(t, hybridError, 'Color', [0.10 0.60 0.30], 'LineWidth', 1.4);
yl = ylim;
patch([cfg.blackout(1) cfg.blackout(2) cfg.blackout(2) cfg.blackout(1)], ...
    [0 0 yl(2) yl(2)], [0.93 0.93 0.93], 'EdgeColor', 'none', 'FaceAlpha', 0.55);
uistack(findobj(gca, 'Type', 'line'), 'top');
grid on; xlabel('Time [s]'); ylabel('Horizontal error [m]');
title('Error growth through the GNSS-denied interval');
legend({'Raw INS', 'INS + ML', 'Hybrid', 'GNSS denied'}, 'Location', 'northwest');

subplot(2, 2, 3);
plot(t, results.truth.speed, 'k', 'LineWidth', 1.5); hold on;
plot(t, results.rawIns.speed, 'Color', [0.85 0.33 0.10]);
plot(t, results.hybrid.speed, 'Color', [0.10 0.60 0.30]);
grid on; xlabel('Time [s]'); ylabel('Forward speed [m/s]');
title('Virtual-odometer effect');
legend({'Reference', 'Raw INS', 'Hybrid'}, 'Location', 'best');

subplot(2, 2, 4);
bar([results.metrics.rawIns.driftPercent, results.metrics.mlIns.driftPercent, ...
    results.metrics.hybrid.driftPercent]); hold on;
plot([0.5 3.5], [10 10], 'r--', 'LineWidth', 1.2);
set(gca, 'XTick', 1:3, 'XTickLabel', {'Raw INS', 'ML', 'Hybrid'});
ylabel('Endpoint drift / blackout distance [%]'); grid on;
title('Dead-reckoning benchmark');
legend({'Measured drift', '10% target'}, 'Location', 'best');

if cfg.saveFigure
    saveas(gcf, 'idr_simulation_results.png');
end
end

function R = rot2(theta)
R = [cos(theta), -sin(theta); sin(theta), cos(theta)];
end

function y = causalMean(x, window)
% Causal moving mean with no future samples, suitable for live inference.
x = x(:);
n = numel(x);
sumX = cumsum([0; x]);
y = zeros(n, 1);
for k = 1:n
    first = max(1, k - window + 1);
    y(k) = (sumX(k + 1) - sumX(first)) / (k - first + 1);
end
end

function a = wrapAngle(a)
a = mod(a + pi, 2 * pi) - pi;
end
