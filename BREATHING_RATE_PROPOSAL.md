# Breathing-Rate Detection Proposal (Visual, OpenCV, Chest Motion)

## 1) Repo review: how current code works

This repository currently estimates **heart rate** from a webcam stream using remote photoplethysmography (rPPG)-style intensity analysis.

- `get_pulse.py` initializes camera(s), a processing pipeline (`findFaceGetPulse`), keyboard controls, UI windows, and optional UDP output of BPM. 
- `lib/processors.py` contains the main signal pipeline:
  - Face detection via Haar cascade (`haarcascade_frontalface_alt.xml`).
  - Forehead ROI extraction from a detected face box.
  - Per-frame mean intensity collection from ROI.
  - Time resampling + windowing + FFT.
  - Dominant spectral peak in a fixed BPM band (50–180) as pulse estimate.
  - Overlay rendering and optional plotting.
- `lib/device.py` and `lib/interface.py` abstract camera capture and plotting/UI utility wrappers.
- `tests/test_processors.py` contains unit tests around processor behavior.

### Current architecture strengths

- Existing frame loop, ROI processing, and frequency-domain estimation are directly reusable.
- Existing visualization hooks (`frame_out`, overlays, optional plot window) can support breathing diagnostics.
- Existing lock/unlock interaction model is good for reducing motion artifacts.

### Current architecture gaps for breathing

- ROI is fixed to forehead (good for pulse, not for chest motion).
- Frequency search band targets heart rate, not respiratory rate.
- Motion handling is currently simplistic (data spike reset) and not tailored to gross body movement.
- Face-only detection may fail if chest ROI cannot be inferred reliably from face box in some poses.

## 2) Proposal: chest-motion breathing-rate detector

## Goal
Estimate respiratory rate (breaths per minute) from **visual chest motion** in real time using OpenCV and provide confidence and diagnostics overlays.

## Signal approach (recommended)
Use **motion-derived displacement signal** from a chest ROI rather than color intensity.

1. Detect upper body anchor (face + torso inference).
2. Define chest ROI below face (configurable ratio-based box).
3. Track micro-motion in ROI over time using one of:
   - Sparse optical flow (Lucas-Kanade) on good features in chest ROI.
   - Or phase correlation / block matching fallback.
4. Reduce per-frame motion field to scalar breathing waveform:
   - Emphasize vertical displacement (or normal-to-chest axis after pose correction).
   - Robust aggregation (median over tracked points).
5. Band-pass filter to respiration range (e.g., 0.1–0.7 Hz = 6–42 BPM, configurable).
6. Estimate rate via FFT or autocorrelation with quality metrics.
7. Render overlays (ROI box, waveform trend, rate + confidence).

## 3) Suggested module additions

### A) New processor class
Add a parallel processor class, e.g. `findChestGetBreathing`, in `lib/processors.py` (or a new `lib/breathing.py` to keep concerns separated).

Responsibilities:
- ROI initialization from face box.
- Feature-point selection and optical-flow tracking.
- Motion signal generation, filtering, spectral estimation.
- Confidence scoring and stability gating.
- Annotated output frame and optional debug traces.

### B) Mode selection in app entrypoint
In `get_pulse.py`, add CLI mode:
- `--mode pulse` (default, current behavior)
- `--mode breath`

When `breath`, instantiate breathing processor and update labels/plot titles accordingly.

### C) Config parameters
Add tunable parameters (CLI + defaults):
- `resp_bpm_min`, `resp_bpm_max` (e.g., 6, 30)
- `roi_face_to_chest_offset`, `roi_scale`
- `min_track_points`, `feature_refresh_interval`
- `motion_snr_threshold`, `stability_seconds`

## 4) Chest ROI design

Initial heuristic (simple and practical):
- Use detected face rect `(x, y, w, h)`.
- Chest ROI center at `(x + 0.5w, y + 2.0h)`.
- ROI size around `(1.2w, 1.0h)` clipped to frame.

Enhancements:
- If available, replace with OpenCV DNN/person keypoints (shoulders) for more robust ROI anchoring.
- Add user-adjustable ROI via mouse drag fallback.

## 5) Motion extraction details

Primary option: **Sparse optical flow**
- Convert ROI to grayscale.
- Detect features (`cv2.goodFeaturesToTrack`) every N frames or when track count drops.
- Track with `cv2.calcOpticalFlowPyrLK`.
- Compute per-feature displacement `dy` each frame.
- Aggregate with median/trimmed mean to reject outliers.
- Accumulate into a breathing waveform.

Signal conditioning:
- Detrend (high-pass at ~0.05 Hz).
- Band-pass at respiration band.
- Optional smoothing (Savitzky-Golay / moving average).

Rate estimation:
- FFT peak in resp band + peak prominence.
- Cross-check with autocorrelation period.
- Only publish value when confidence > threshold.

## 6) Visualization UX

On-frame overlays:
- Chest ROI rectangle (cyan).
- Track points (small dots), optional flow arrows.
- Text: `Resp: 14.2 BrPM (conf 0.81)`.
- Status states: `Acquiring`, `Stable`, `Low confidence`, `Motion artifact`.

Plot window (reuse existing `plotXY` pattern):
- Raw displacement signal.
- Filtered respiratory waveform.
- PSD with selected respiration peak.

## 7) Artifact handling strategy

Major failure modes:
- Whole-body movement, talking, camera shake, loose clothing motion.

Mitigations:
- Global motion compensation: subtract background/global affine flow component.
- Confidence gating + hold-last-valid output.
- Reset/reacquire on sudden amplitude spikes or low track-point count.
- Prompt user for setup quality (“sit upright, torso visible, steady lighting”).

## 8) Validation plan

1. Offline replay testing with recorded webcam clips and manual breath counts.
2. Controlled breathing protocol (metronome-paced 8, 12, 18 BrPM).
3. Compare estimated BrPM vs. ground truth (manual or reference belt sensor).
4. Metrics:
   - MAE (BrPM)
   - Time-to-first-stable-estimate
   - Availability (% time with confidence above threshold)

## 9) Incremental implementation roadmap

### Phase 1 (MVP)
- Add breathing mode + chest ROI heuristic from face.
- Optical flow displacement signal + FFT estimate.
- Basic overlay + confidence from spectral peak ratio.

### Phase 2 (robustness)
- Feature reinitialization logic + outlier rejection.
- Artifact detection/reset logic.
- Optional global-motion subtraction.

### Phase 3 (UX and tests)
- Add unit tests for signal-processing functions.
- Add fixture clips for regression checks.
- Improve docs and tuning guidance.

## 10) Why this fits the existing repo

- Reuses current real-time frame loop and plotting conventions.
- Reuses the “collect signal over time → frequency estimate” design pattern.
- Adds a second physiological mode without disrupting pulse functionality.

