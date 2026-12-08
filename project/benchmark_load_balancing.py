"""
3-Way Comparison Benchmark: Baseline vs Stage 1 (Static) vs Stage 2 (Dynamic Load Balancing).

Runs multi-camera Phase 1 inference on project/sample2.mp4 using temporary alert
directories so project/alerts and project/chroma_db remain untouched.

Usage:
    python project/benchmark_load_balancing.py
    python project/benchmark_load_balancing.py --streams 3 --end-frame 72 --imgsz 416
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import numpy as np
from ultralytics.engine.results import Boxes

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as phase1_main  # noqa: E402


@dataclass
class BenchmarkMetrics:
    name: str
    wall_sec: float
    total_read: int
    total_inferred: int
    num_batches: int
    avg_batch_size: float
    skipped_cap: int
    p95_step_ms: float
    avg_step_ms: float
    stride_summary: str
    adaptations: int
    read_fps: float
    infer_fps: float
    headroom_idle_pct: float
    alerts_triggered: int


def _parse_summary(name: str, output: str, fallback_wall_sec: float) -> BenchmarkMetrics:
    def _match(pattern: str, default: str = "0") -> str:
        m = re.search(pattern, output)
        return m.group(1) if m else default

    wall_sec = float(_match(r"Wall-clock time\s*:\s*([0-9.]+)s", f"{fallback_wall_sec:.2f}"))
    total_read = int(_match(r"Total frames read\s*:\s*(\d+)"))
    m_inf = re.search(r"Total frames inferred\s*:\s*(\d+)\s*\(across\s*(\d+)\s*batch", output)
    total_inferred = int(m_inf.group(1)) if m_inf else 0
    num_batches = int(m_inf.group(2)) if m_inf else 0
    avg_batch_size = float(_match(r"Average batch size\s*:\s*([0-9.]+)"))
    skipped_cap = int(_match(r"skipped_due_to_cap=(\d+)\s+turn"))
    p95_step_ms = float(_match(r"Step latency \(ms\)\s*:\s*p95=([0-9.]+)"))
    avg_step_ms = float(_match(r"Step latency \(ms\)\s*:\s*p95=[0-9.]+\s*\|\s*avg=([0-9.]+)"))
    stride_summary = _match(r"stride\(min/max/final\)=([0-9]+/[0-9]+/[0-9]+)", "1/1/1")
    adaptations = int(_match(r"adaptations=(\d+)"))
    m_fps = re.search(
        r"Effective aggregate FPS\s*:\s*([0-9.]+)\s*read FPS\s*\|\s*([0-9.]+)\s*inference FPS",
        output,
    )
    read_fps = float(m_fps.group(1)) if m_fps else (total_read / wall_sec if wall_sec > 0 else 0.0)
    infer_fps = float(m_fps.group(2)) if m_fps else (total_inferred / wall_sec if wall_sec > 0 else 0.0)
    headroom_idle_pct = float(_match(r"slept=[0-9.]+s\s*\(([0-9.]+)%\s*idle\)", "0.0"))
    alerts_triggered = int(_match(r"Total alerts triggered\s*:\s*(\d+)"))

    return BenchmarkMetrics(
        name=name,
        wall_sec=wall_sec,
        total_read=total_read,
        total_inferred=total_inferred,
        num_batches=num_batches,
        avg_batch_size=avg_batch_size,
        skipped_cap=skipped_cap,
        p95_step_ms=p95_step_ms,
        avg_step_ms=avg_step_ms,
        stride_summary=stride_summary,
        adaptations=adaptations,
        read_fps=read_fps,
        infer_fps=infer_fps,
        headroom_idle_pct=headroom_idle_pct,
        alerts_triggered=alerts_triggered,
    )


def _run_phase1_arm(name: str, argv: list[str], echo_dyn_logs: bool = False) -> BenchmarkMetrics:
    stdout_buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(stdout_buf):
        phase1_main.main(argv)
    wall = time.perf_counter() - t0
    output = stdout_buf.getvalue()
    if echo_dyn_logs:
        for line in output.splitlines():
            if line.startswith("[DYN-LB]"):
                print(f"  {line}")
    return _parse_summary(name, output, wall)


def _print_comparison_table(title: str, results: list[BenchmarkMetrics]) -> None:
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)
    header = (
        f"{'Mode':<22} {'Wall(s)':>7} {'Read':>6} {'Infer':>6} {'Batches':>7} "
        f"{'AvgBS':>6} {'p95(ms)':>8} {'Stride':>8} {'Adapt':>6} {'ReadFPS':>8} {'Idle%':>6}"
    )
    print(header)
    print("-" * 96)
    for m in results:
        print(
            f"{m.name:<22} {m.wall_sec:>7.2f} {m.total_read:>6d} {m.total_inferred:>6d} "
            f"{m.num_batches:>7d} {m.avg_batch_size:>6.2f} {m.p95_step_ms:>8.1f} "
            f"{m.stride_summary:>8} {m.adaptations:>6d} {m.read_fps:>8.2f} {m.headroom_idle_pct:>6.1f}"
        )
    print("-" * 96)

    baseline = results[0]
    for m in results[1:]:
        read_speedup = (m.read_fps / baseline.read_fps) if baseline.read_fps > 0 else 0.0
        infer_reduction = (
            ((baseline.total_inferred - m.total_inferred) / baseline.total_inferred) * 100.0
            if baseline.total_inferred > 0
            else 0.0
        )
        print(
            f"  {m.name} vs {baseline.name}: "
            f"read_fps_ratio={read_speedup:.2f}x | "
            f"yolo_frames_saved={infer_reduction:.1f}% | "
            f"p95_step_ms={m.p95_step_ms:.1f}ms (vs {baseline.p95_step_ms:.1f}ms)"
        )


def run_real_video_benchmark(
    video_path: str,
    num_streams: int,
    end_frame: int,
    imgsz: int,
    max_batch_size: int,
    target_fps: float,
    compute_headroom: float,
    max_frame_stride: int,
) -> list[BenchmarkMetrics]:
    sources = [video_path] * num_streams
    camera_ids = [f"cam_{idx + 1}" for idx in range(num_streams)]
    common_args = [
        "--sources",
        *sources,
        "--camera-ids",
        *camera_ids,
        "--start-frame",
        "0",
        "--end-frame",
        str(end_frame),
        "--imgsz",
        str(imgsz),
        "--headless",
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        alerts_base = os.path.join(tmp_dir, "alerts_base")
        alerts_s1 = os.path.join(tmp_dir, "alerts_s1")
        alerts_s2 = os.path.join(tmp_dir, "alerts_s2")

        print(
            f"\n[Benchmark A] Real YOLOv8m Multi-Cam ({num_streams} streams, frames=0..{end_frame}, imgsz={imgsz})"
        )
        m_base = _run_phase1_arm(
            "Baseline (Default)",
            [*common_args, "--alerts-dir", alerts_base],
        )
        m_s1 = _run_phase1_arm(
            "Stage 1 (Static)",
            [
                *common_args,
                "--max-batch-size",
                str(max_batch_size),
                "--target-fps",
                str(target_fps),
                "--compute-headroom",
                str(compute_headroom),
                "--pending-alert-warn-threshold",
                "5",
                "--alerts-dir",
                alerts_s1,
            ],
        )
        print("  [Stage 2 transition log]")
        m_s2 = _run_phase1_arm(
            "Stage 2 (Dynamic LB)",
            [
                *common_args,
                "--max-batch-size",
                str(max_batch_size),
                "--target-fps",
                str(target_fps),
                "--compute-headroom",
                str(compute_headroom),
                "--pending-alert-warn-threshold",
                "5",
                "--dynamic-load-balance",
                "--max-frame-stride",
                str(max_frame_stride),
                "--alert-backlog-threshold",
                "5",
                "--alerts-dir",
                alerts_s2,
            ],
            echo_dyn_logs=True,
        )

    results = [m_base, m_s1, m_s2]
    _print_comparison_table(
        f"3-Way Comparison — Real YOLOv8m ({num_streams}x {end_frame} frames, imgsz={imgsz})",
        results,
    )
    return results


def run_backlog_contention_benchmark() -> list[BenchmarkMetrics]:
    """Compare Baseline vs Stage 1 vs Stage 2 under simulated latency spike + VLM backlog."""
    import cv2

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        vid_paths: list[str] = []
        cam_ids: list[str] = []
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        for idx in range(4):
            path = os.path.join(tmp_dir, f"stream_{idx + 1}.avi")
            writer = cv2.VideoWriter(path, fourcc, 15.0, (320, 240))
            for frame_idx in range(48):
                frame = np.full((240, 320, 3), (idx * 50 + 20) % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            vid_paths.append(path)
            cam_ids.append(f"cam_{idx + 1}")

        def _run_controlled_arm(name: str, extra_args: list[str], alerts_dir: str) -> BenchmarkMetrics:
            os.makedirs(alerts_dir, exist_ok=True)
            seeded: list[str] = []
            for j in range(6):
                p = os.path.join(alerts_dir, f"alert_seed_20261207_00000{j}_metadata_{j}.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({"camera_id": "seed", "status": "pending_vlm_review"}, f)
                seeded.append(p)

            step_idx = {"n": 0}

            class _ContentionYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    step_idx["n"] += 1
                    # Simulate per-frame GPU/CPU cost (~12ms * batch_size) plus backlog pressure early.
                    per_frame_sec = 0.012 if step_idx["n"] <= 14 else 0.002
                    target_sec = per_frame_sec * len(frames)
                    deadline = time.perf_counter() + target_sec
                    while time.perf_counter() < deadline:
                        pass

                    # Simulate downstream VLM clearing backlog after tick 10.
                    if step_idx["n"] == 10:
                        for p in seeded:
                            with open(p, "w", encoding="utf-8") as f:
                                json.dump({"camera_id": "seed", "status": "vlm_completed"}, f)

                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [SimpleNamespace(boxes=Boxes(empty, f.shape[:2])) for f in frames]

            argv = [
                "--sources",
                *vid_paths,
                "--camera-ids",
                *cam_ids,
                "--alerts-dir",
                alerts_dir,
                "--headless",
                *extra_args,
            ]
            with mock.patch.object(phase1_main, "YOLO", _ContentionYOLO):
                return _run_phase1_arm(name, argv, echo_dyn_logs=("Stage 2" in name))

        print("\n[Benchmark B] Controlled Contention (4 streams, backlog spike + latency shift)")
        m_base = _run_controlled_arm("Baseline (Default)", [], os.path.join(tmp_dir, "b_base"))
        m_s1 = _run_controlled_arm(
            "Stage 1 (Static)",
            [
                "--max-batch-size",
                "4",
                "--target-fps",
                "40",
                "--compute-headroom",
                "0.20",
                "--pending-alert-warn-threshold",
                "3",
            ],
            os.path.join(tmp_dir, "b_s1"),
        )
        print("  [Stage 2 transition log]")
        m_s2 = _run_controlled_arm(
            "Stage 2 (Dynamic LB)",
            [
                "--max-batch-size",
                "4",
                "--target-fps",
                "40",
                "--compute-headroom",
                "0.20",
                "--pending-alert-warn-threshold",
                "3",
                "--dynamic-load-balance",
                "--max-frame-stride",
                "4",
                "--alert-backlog-threshold",
                "3",
            ],
            os.path.join(tmp_dir, "b_s2"),
        )

    results = [m_base, m_s1, m_s2]
    _print_comparison_table(
        "3-Way Comparison — Controlled Contention (4 streams, VLM backlog + latency shift)",
        results,
    )
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="3-Way Comparison Benchmark: Baseline vs Stage 1 vs Stage 2"
    )
    parser.add_argument(
        "--video",
        default=os.path.join(PROJECT_ROOT, "sample2.mp4"),
        help="Path to benchmark video (default: project/sample2.mp4)",
    )
    parser.add_argument("--streams", type=int, default=3, help="Concurrent stream count (default: 3)")
    parser.add_argument("--end-frame", type=int, default=60, help="Bounded frame limit per stream (default: 60)")
    parser.add_argument("--imgsz", type=int, default=416, help="YOLO imgsz for real benchmark (default: 416)")
    parser.add_argument("--max-batch-size", type=int, default=2, help="Stage 1/2 max batch size (default: 2)")
    parser.add_argument("--target-fps", type=float, default=5.0, help="Stage 1/2 target FPS (default: 5.0)")
    parser.add_argument("--compute-headroom", type=float, default=0.20, help="Stage 1/2 compute headroom (default: 0.20)")
    parser.add_argument("--max-frame-stride", type=int, default=6, help="Stage 2 max frame stride (default: 6)")
    parser.add_argument(
        "--scenario",
        choices=["all", "real", "backlog"],
        default="all",
        help="Which benchmark scenario(s) to run (default: all)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.scenario in ("all", "real"):
        run_real_video_benchmark(
            video_path=args.video,
            num_streams=args.streams,
            end_frame=args.end_frame,
            imgsz=args.imgsz,
            max_batch_size=args.max_batch_size,
            target_fps=args.target_fps,
            compute_headroom=args.compute_headroom,
            max_frame_stride=args.max_frame_stride,
        )
    if args.scenario in ("all", "backlog"):
        run_backlog_contention_benchmark()


if __name__ == "__main__":
    main()
