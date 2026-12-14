"""
Har video ko ek baar chala kar results save karta hai.
Isay mdp_solver.py aur spatial_tracker.py wale folder mein rakhein.

    python record_results.py sample.mp4 drone_landing.mp4
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mdp_solver import MDPOscillationSolver
from spatial_tracker import SpatialTracker


def has_edges(tracker, frame):
    """Tracker wala hi ROI check: koi edge na mile to tracker error 0 deta hai."""
    _, blurred = tracker.preprocess_frame(frame)
    edges = cv2.Canny(blurred, 50, 150)
    mask = np.zeros_like(edges)
    cv2.rectangle(mask, (80, 80), (tracker.width - 80, tracker.height - 20), 255, -1)
    return cv2.countNonZero(cv2.bitwise_and(edges, mask)) > 0


def status_of(error, ex_dot):
    # webdash.py wali hi conditions
    if error < 15.0 and abs(ex_dot) < 3.0:
        return "STABLE"
    return "DRIFT" if error < 45.0 else "HIGH_OSCILLATION"


def process(path, out_root, args):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"SKIP: video open nahi hui: {path}")
        return None

    tracker = SpatialTracker()
    solver = MDPOscillationSolver(args.gamma, args.alpha, args.beta)
    out = out_root / path.stem
    out.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (tracker.width, tracker.height))
    rows = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        detected = has_edges(tracker, frame)
        image, state = tracker.extract_spatial_telemetry(frame)
        ex, ey, ex_dot, ey_dot = (float(v) for v in state)
        _, action, reward, q = solver.solve_bellman_action(state)
        error = float(np.hypot(ex, ey))
        status = status_of(error, ex_dot) if detected else "NO_DETECTION"
        rows.append(dict(frame=len(rows), time_s=round(len(rows) / fps, 3),
                         detected=int(detected), ex=ex, ey=ey,
                         ex_dot=ex_dot, ey_dot=ey_dot, error_px=round(error, 2),
                         action=action, reward=round(reward, 2),
                         q_value=round(float(q), 2), status=status))
        cv2.putText(image, f"{action} | {status}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        writer.write(image)

    cap.release()
    writer.release()
    if not rows:
        print(f"SKIP: koi frame read nahi hua: {path}")
        return None

    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, key, title in zip(axes, ["error_px", "reward"], ["Error (px)", "Reward"]):
        ax.plot([r[key] for r in rows])
        ax.set_title(title)
    axes[1].set_xlabel("Frame")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)

    n = len(rows)
    valid = [r for r in rows if r["detected"]]
    pct = lambda s: round(100 * sum(r["status"] == s for r in rows) / n, 1)
    return dict(video=path.name, frames=n,
                gamma=args.gamma, alpha=args.alpha, beta=args.beta,
                mean_error_px=round(float(np.mean([r["error_px"] for r in valid])), 2) if valid else "",
                max_error_px=max((r["error_px"] for r in valid), default=""),
                mean_reward=round(float(np.mean([r["reward"] for r in valid])), 2) if valid else "",
                stable_pct=pct("STABLE"), drift_pct=pct("DRIFT"),
                high_oscillation_pct=pct("HIGH_OSCILLATION"),
                no_detection_pct=pct("NO_DETECTION"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    summary = [s for v in args.videos if (s := process(v, args.out, args))]
    if summary:
        with open(args.out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=summary[0].keys())
            w.writeheader()
            w.writerows(summary)
        for s in summary:
            print(s)


if __name__ == "__main__":
    main()