#!/usr/bin/env python3
"""
K9 Sentinel — Video health signal analyzer.
Runs the YOLO model + PantingScorer against a video file and prints a
per-frame breakdown of every distress signal. Use this to calibrate
scoring thresholds before touching any live code.

Usage:
  python3 analyze_video.py <video_path> [frame_step] [temp_c]

Arguments:
  video_path  Path to any .mp4 / .MP4 / .mov file
  frame_step  Process every Nth frame (default: 5 — fast pass)
              Use 1 for full-resolution analysis, 15 for a quick skim
  temp_c      Simulated ambient temperature in °C (default: 22.0)
              Set to 40.0 to test heat-stress scoring contribution

Examples:
  python3 analyze_video.py test_dog.MP4
  python3 analyze_video.py test_dog_health.mp4 1 38.5
  python3 analyze_video.py annotated_k9_test.mp4 10
"""

import sys
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.vision.detector import YoloPoseDetector
from src.domain.panting_scorer import PantingScorer
from src.utils.config import load_config


def initialize_video_capture(video_path: str):
    """Initialize video capture and return video properties."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)
    
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / src_fps
    
    return cap, src_fps, total_frames, duration_s


def print_video_info(video_path: str, src_fps: float, total_frames: int, 
                     duration_s: float, frame_step: int, temp_c: float, 
                     conf_threshold: float):
    """Print video information and analysis parameters."""
    print(f"Video : {video_path}")
    print(f"  {src_fps:.1f} fps  |  {total_frames} frames  |  {duration_s:.1f}s duration")
    print(f"  Sampling every {frame_step} frames  |  Simulated temp: {temp_c}°C")
    print(f"  Conf threshold: {conf_threshold}\n")


def print_header():
    """Print and return the analysis table header."""
    hdr = f"{'Time':>7}  {'Frame':>6}  {'Level':>8}  {'Score':>6}  " \
          f"{'Panting':>8}  {'Posture':>8}  {'Head':>6}  {'TongExt':>8}  {'Dogs':>4}"
    print(hdr)
    print("─" * len(hdr))
    return hdr


def format_frame_output(ts: float, frame_idx: int, health: dict, dogs: int, 
                        prev_level: str, transitions: list):
    """Format and print frame analysis output, track transitions."""
    sig = health["signals"]
    ext = health.get("tongue_ext")
    ext_str = f"{ext:.2f}" if ext is not None else "  --"
    level = health["level"]

    flag = ""
    if level != prev_level:
        flag = f"  ◄ {prev_level} → {level}"
        transitions.append((ts, prev_level, level, health["score"]))

    print(f"{ts:>6.1f}s  {frame_idx:>6}  {level:>8}  {health['score']:>6.1f}  "
          f"{sig['panting']:>8.1f}  {sig['posture']:>8.1f}  {sig['head_droop']:>6.1f}  "
          f"{ext_str:>8}  {dogs:>4}{flag}")
    
    return level


def print_summary(hdr: str, processed: int, frame_step: int, src_fps: float, 
                  transitions: list, scorer: PantingScorer):
    """Print analysis summary and final state."""
    print("\n" + "═" * len(hdr))
    print(f"Analyzed {processed} frames "
          f"({processed * frame_step / src_fps:.1f}s effective  |  "
          f"{processed * frame_step} source frames)\n")

    if transitions:
        print("Level transitions:")
        for ts, frm, to, score in transitions:
            print(f"  {ts:6.1f}s  {frm:>8} → {to:<8}  score={score:.1f}")
    else:
        print("No level transitions — dog stayed NORMAL throughout.")

    final = scorer._emit()
    print(f"\nFinal state: {final['level']}  Score: {final['score']:.1f}")
    print(f"Final signals: panting={final['signals']['panting']:.1f}  "
          f"posture={final['signals']['posture']:.1f}  "
          f"head_droop={final['signals']['head_droop']:.1f}")


def analyze(video_path: str, frame_step: int = 5, temp_c: float = 22.0):
    config = load_config()

    print(f"\nLoading model: {config['model']['path']} ...")
    detector = YoloPoseDetector(
        model_path=config["model"]["path"],
        conf_threshold=config["model"]["conf_threshold"]
    )
    scorer = PantingScorer(
        hold_frames=config["alert"]["hold_frames"],
        alpha=config["alert"]["alpha"],
        scoring=config.get("scoring", {})
    )

    cap, src_fps, total_frames, duration_s = initialize_video_capture(video_path)
    
    print_video_info(video_path, src_fps, total_frames, duration_s, 
                     frame_step, temp_c, config['model']['conf_threshold'])
    
    hdr = print_header()

    transitions = []
    prev_level = "NORMAL"
    frame_idx = 0
    processed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        ts = frame_idx / src_fps
        result = detector.detect(frame)
        health = scorer.update(frame, result, temp_c)

        dogs = (len(result.boxes)
                if result is not None and result.boxes is not None else 0)

        prev_level = format_frame_output(ts, frame_idx, health, dogs, 
                                         prev_level, transitions)

        processed += 1
        frame_idx += 1

    cap.release()

    print_summary(hdr, processed, frame_step, src_fps, transitions, scorer)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    path       = sys.argv[1]
    step       = int(sys.argv[2])   if len(sys.argv) > 2 else 5
    sim_temp   = float(sys.argv[3]) if len(sys.argv) > 3 else 22.0

    analyze(path, step, sim_temp)