# 🛸 Vision-Guided Precision Docking System
### Homography-Driven Aerial Spatial Tracking & Stochastic MDP Control Framework
**Vision-Guided Precision Docking System** is a multimodal aerial perception and supervisory control prototype engineered specifically for autonomous drone precision landing under aerodynamic turbulence. Combining a **perspective-invariant geometric `'H'` pad tracker**, a **4D spatial telemetry pipeline**, and a **Stochastic Markov Decision Process (MDP) solved via Bellman Optimality Value Iteration**, the system computes safe, oscillation-damped thrust recommendations across orthogonal axes (**`LEFT` / `RIGHT`**, **`FORWARD` / `BACK`**, and **`HOLD`**).

---

## 🎯 Project Vision & Motivation

Standard visual servoing and PID-based drone landing controllers frequently suffer from spatial drift and high-frequency control oscillations caused by wind gusts, ground effects, and camera latency. Rapid corrective actions near the landing pad often trigger overshoot and control flutter. **Vision-Guided Precision Docking System** bridges geometric computer vision and sequential optimal decision-making through a two-tier architecture:

1. **Perception ("Eye"):** Extracts rotation- and tilt-invariant `'H'` landing pad geometry from downward-facing aerial camera frames to compute real-time positional error and drift velocity telemetry.
2. **Decision Engine ("Brain"):** Formulates precision hover and descent alignment as a pair of separable discrete **Markov Decision Processes (MDPs)** and solves the **Bellman Optimality Equation** under stochastic wind disturbances to output damped, minimum-effort thrust commands.

---

## 🏗️ 6-Stage System Architecture

The end-to-end perception, control, and benchmarking workflow is structured into six cooperating stages:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. Aerial Video Ingestion & Frame Standardization                           │
│     (Downward Camera / Video Feed ──► 640×360 Resize + 5×5 Gaussian Blur)    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  2. Dual-Mode Binarization & Contour Candidate Filtering                     │
│     (Global Otsu + Polarity Inversion + Adaptive Mean ──► Solidity/Corners)  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  3. Perspective Homography Rectification & 'H'-Pad Verification              │
│     (Convex Hull 4-Point Quad ──► 90×90 Warp ──► Pillar/Crossbar Verification)│
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  4. 4D Spatial State Extraction & Discrete Grid Quantization                 │
│     (State: S_t = [e_x, e_y, e_dot_x, e_dot_y] ──► 5.0 px/step MDP Grid)     │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  5. Stochastic Bellman Optimality Control Solver                             │
│     (Wind Transition Kernel P + Value Iteration ──► V*(s) & Policy π*(s))    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  6. Live Streamlit HUD Telemetry & Offline CSV/Curve Benchmarking            │
│     (Annotated Video + frames.csv / summary.csv + Convergence Plots)         │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Stage Breakdown

| Stage | Module / Focus | Core Responsibilities |
| :--- | :--- | :--- |
| **Stage 1** | **Video Ingestion & Preprocessing (`spatial_tracker.py`)** | Captures downward-facing camera or aerial video frames, standardizes resolution to `640 × 360`, converts to grayscale, and applies `5 × 5` Gaussian smoothing to suppress high-frequency sensor noise prior to segmentation. |
| **Stage 2** | **Dual-Mode Binarization & Contour Filtering (`spatial_tracker.py`)** | Evaluates three complementary binary masks—global **Otsu thresholding**, **inverted Otsu** (supporting both light and dark landing pads), and **Adaptive Mean Thresholding** (`blockSize=101`, `C=-20`)—filtering candidate contours by area (`> 400 px`), polygon corner count (`9–16`), and solidity (`0.25–0.85`). |
| **Stage 3** | **Homography Rectification & `'H'` Verification (`spatial_tracker.py`)** | Approximates the contour's convex hull into a 4-point quadrilateral (`cv2.approxPolyDP`), warps it onto a canonical `90 × 90` top-down plane (`cv2.warpPerspective`), and verifies both vertical side pillars (`> 0.70`), top/bottom gaps (`< 0.15`), and the horizontal crossbar (`> 0.90`) across upright and rotated orientations. |
| **Stage 4** | **4D Spatial State & Telemetry Extraction (`spatial_tracker.py`)** | Computes image moments (`cv2.moments`) to locate the `'H'` centroid $(c_x, c_y)$, derives pixel offsets $(e_x, e_y)$ relative to the optical center $(320, 180)$, and computes discrete inter-frame drift velocities $(\dot{e}_x, \dot{e}_y)$ to assemble $S_t = [e_x, e_y, \dot{e}_x, \dot{e}_y]$. |
| **Stage 5** | **Stochastic Bellman Control Solver (`mdp_solver.py`)** | Models orthogonal X and Y axes as separable MDPs over discretized position ($e \in [-64, 64]$ steps at `5.0 px/step`) and velocity ($v \in [-4, 4]$) grids. Incorporates wind perturbations $\Delta v_{\text{wind}} \in \{-1, 0, +1\}$ with probabilities $\{0.1, 0.8, 0.1\}$ and solves $V(s) = \max_a \left[ R(s,a,s') + \gamma \sum_{s'} P(s' \mid s,a) V(s') \right]$ until $\Delta < 10^{-4}$ ($\gamma = 0.95$). |
| **Stage 6** | **Live HUD & Offline Benchmarking (`webdash.py` & `record_results.py`)** | Renders real-time contour overlays, optical center reticles, and drift vectors in **Streamlit**, while `record_results.py` executes deterministic batch evaluation to export frame-level CSV logs (`frames.csv`), summary metrics (`summary.csv`), annotated video (`annotated.mp4`), and convergence plots (`curves.png`). |

---

## 📐 Mathematical Formulation & Evaluation Benchmarks

### Quadratic Dual-Penalty & Control Effort Reward
To balance rapid target convergence against oscillatory overshoot, the solver optimizes a separable quadratic cost function with explicit velocity damping and actuation penalties:

$$R(s, a, s') = -\left( \alpha \left(\frac{e'}{2}\right)^2 + \beta (v')^2 + 0.1 |a| \right)$$

- **Position Error Weight ($\alpha = 0.5$):** Drives the UAV centroid smoothly toward the optical center.
- **Oscillation Damping Weight ($\beta = 1.2$):** Penalizes squared drift velocity to suppress overshoot and high-frequency flutter.
- **Actuation Effort Penalty ($0.1 |a|$):** Discourages unnecessary thruster switching ($a \in \{-1, 0, +1\}$) near equilibrium.

### Empirical Benchmark Specifications (`Top View H Pad` Evaluation)
Evaluated across **414 frames** of aerial top-view landing footage using `record_results.py`:

- **Target Detection Rate:** **84.78%** across all frames (**351** valid geometric `'H'` locks).
- **Spatial Convergence Accuracy:** **14.83 px** mean tracking error (**14.42 px** median error) across the full sequence.
- **Operational Flight Regimes:**
  - **Stable Equilibrium (`STABLE`):** **35.02%** of total frames (**41.31%** of valid detections) maintained within $e < 15.0\text{ px}$ and $|\dot{e}_x| < 3.0\text{ px/frame}$.
  - **Damped Trajectory Correction (`DRIFT`):** **48.79%** of total frames (**57.55%** of valid detections) undergoing smooth, non-oscillatory approach ($15.0 \le e < 45.0\text{ px}$).
  - **High Oscillation Rate (`HIGH_OSCILLATION`):** Restricted to **0.97%** of total frames (**1.14%** of valid detections), confirming strong suppression of control overshoot.

---

## 📂 Repository Structure

```text
vision-guided-precision-docking/
├── mdp_solver.py          # Stochastic MDP & Bellman Value Iteration control engine
├── spatial_tracker.py     # Homography-rectified 'H'-pad detector & 4D telemetry extractor
├── record_results.py      # Offline batch video evaluator, CSV logger & curve plotter
├── webdash.py             # Interactive Streamlit HUD & real-time telemetry visualizer
├── .streamlit/
│   └── config.toml        # Custom Streamlit UI theme configuration
├── .gitignore             # Excludes virtual environments, cache, and temporary files
└── README.md              # Project documentation & mathematical overview
```

---

## ⚙️ Environment Setup & Installation (macOS / Linux)

1. **Clone the repository and navigate into the project folder:**
   ```bash
   git clone https://github.com/minahiliftikhar14/vision-guided-precision-docking.git
   cd vision-guided-precision-docking
   ```

2. **Create and activate a Python virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Upgrade `pip` and install dependencies:**
   ```bash
   python3 -m ensurepip --upgrade
   python3 -m pip install --upgrade pip
   python3 -m pip install streamlit opencv-python numpy matplotlib
   ```

---

## 🚀 Usage

1. **Launch the Interactive Streamlit Telemetry HUD:**
   Start the live web dashboard to test aerial landing footage and inspect real-time state vectors and Bellman convergence curves:
   ```bash
   streamlit run webdash.py
   ```

2. **Run Deterministic Offline Evaluation & Export Benchmarks:**
   Execute batch processing on a target video to generate `frames.csv`, `summary.csv`, `annotated.mp4`, and `curves.png`:
   ```bash
   python3 record_results.py sample_video.mp4 --gamma 0.95 --alpha 0.5 --beta 1.2 --out results
   ```
   > **Tip:** Adjust `--alpha` (position error weight), `--beta` (oscillation damping weight), and `--gamma` (discount factor) via CLI flags to benchmark controller stiffness under varying wind conditions.

---

## 🛠️ Tech Stack

- **Computer Vision & Image Processing:** OpenCV (`cv2` — Otsu & Adaptive Thresholding, Convex Hull, 4-Point Perspective Homography Warp, Spatial Image Moments)
- **Control & Sequential Decision-Making:** Markov Decision Processes (MDP), Dynamic Programming (Stochastic Bellman Optimality Value Iteration)
- **Scientific Computing & Data Logging:** Python, NumPy, CSV Telemetry Pipelines
- **Interactive HUD & Visualization:** Streamlit, Matplotlib