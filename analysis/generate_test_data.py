#!/usr/bin/env python3
"""
Generate synthetic trip data that mimics real sensor readings.

Creates realistic trips for each activity type with proper sensor profiles,
adds controlled noise and misclassifications to test the evaluation pipeline.

Usage:
  python generate_test_data.py [output_dir] [--trips N]
"""

import argparse
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path

# Realistic sensor profiles per activity
# Based on published HAR research + the app's trapezoidal classifier ranges
PROFILES = {
    "Walking": {
        "speed_kmh": (3.5, 6.0),
        "accel_x": (0.0, 0.4),   "accel_y": (0.0, 0.6),   "accel_z": (0.0, 0.3),
        "accel_mag": (0.8, 2.0),  "accel_std": (0.8, 2.0),
        "gyro_x": (0.0, 0.3),    "gyro_y": (0.0, 0.2),    "gyro_z": (0.0, 0.2),
        "gyro_mag": (0.3, 0.8),   "gyro_std": (0.3, 0.8),
        "peak_hz": (1.5, 2.5),    "zcr": (0.3, 0.6),
        "duration_s": (120, 600),
    },
    "Running": {
        "speed_kmh": (8.0, 14.0),
        "accel_x": (0.0, 0.8),   "accel_y": (0.0, 1.2),   "accel_z": (0.0, 0.6),
        "accel_mag": (1.5, 4.0),  "accel_std": (1.5, 4.0),
        "gyro_x": (0.0, 0.5),    "gyro_y": (0.0, 0.4),    "gyro_z": (0.0, 0.3),
        "gyro_mag": (0.8, 2.0),   "gyro_std": (0.8, 2.0),
        "peak_hz": (2.5, 3.5),    "zcr": (0.4, 0.7),
        "duration_s": (60, 300),
    },
    "Cycling": {
        "speed_kmh": (12.0, 28.0),
        "accel_x": (0.0, 0.3),   "accel_y": (0.0, 0.2),   "accel_z": (0.0, 0.4),
        "accel_mag": (0.3, 1.2),  "accel_std": (0.3, 1.5),
        "gyro_x": (0.0, 0.15),   "gyro_y": (0.0, 0.2),    "gyro_z": (0.0, 0.1),
        "gyro_mag": (0.1, 0.5),   "gyro_std": (0.1, 0.5),
        "peak_hz": (0.8, 1.5),    "zcr": (0.15, 0.35),
        "duration_s": (180, 900),
    },
    "Vehicle": {
        "speed_kmh": (25.0, 70.0),
        "accel_x": (0.0, 0.05),  "accel_y": (0.0, 0.05),  "accel_z": (0.0, 0.05),
        "accel_mag": (0.0, 0.15), "accel_std": (0.0, 0.2),
        "gyro_x": (0.0, 0.02),   "gyro_y": (0.0, 0.02),   "gyro_z": (0.0, 0.02),
        "gyro_mag": (0.0, 0.06),  "gyro_std": (0.0, 0.08),
        "peak_hz": (0.0, 0.3),    "zcr": (0.0, 0.1),
        "duration_s": (60, 300),
    },
    "Standing": {
        "speed_kmh": (0.0, 0.8),
        "accel_x": (0.0, 0.05),  "accel_y": (0.0, 0.05),  "accel_z": (0.0, 0.05),
        "accel_mag": (0.0, 0.2),  "accel_std": (0.0, 0.3),
        "gyro_x": (0.0, 0.02),   "gyro_y": (0.0, 0.02),   "gyro_z": (0.0, 0.02),
        "gyro_mag": (0.0, 0.04),  "gyro_std": (0.0, 0.05),
        "peak_hz": (0.0, 0.2),    "zcr": (0.0, 0.08),
        "duration_s": (30, 120),
    },
}

EMOJIS = {
    "Standing": "\U0001f9cd",  # person standing
    "Walking": "\U0001f6b6",   # person walking
    "Running": "\U0001f3c3",   # person running
    "Cycling": "\U0001f6b4",   # person biking
    "Vehicle": "\U0001f697",   # car
}

# What the classifier tends to confuse (for realistic misclassification)
CONFUSION_MAP = {
    "Walking":  [("Running", 0.08), ("Cycling", 0.03)],
    "Running":  [("Walking", 0.06), ("Cycling", 0.04)],
    "Cycling":  [("Walking", 0.05), ("Vehicle", 0.07)],
    "Vehicle":  [("Cycling", 0.04)],
    "Standing": [("Walking", 0.05)],
}


def rand_range(lo, hi):
    return random.uniform(lo, hi)


def sensor_block(prefix, profile, noise=0.15):
    """Generate one sensor feature block with realistic values + noise."""
    x_mean = rand_range(*profile[f"{prefix}_x"]) * random.choice([-1, 1])
    y_mean = rand_range(*profile[f"{prefix}_y"]) * random.choice([-1, 1])
    z_mean = rand_range(*profile[f"{prefix}_z"]) * random.choice([-1, 1])
    mag_mean = rand_range(*profile[f"{prefix}_mag"])
    mag_std = rand_range(*profile[f"{prefix}_std"])

    def n(v, scale=None):
        s = scale or abs(v) * noise + 0.01
        return max(0, v + random.gauss(0, s))

    return {
        f"{prefix}_x_mean": round(x_mean, 4),
        f"{prefix}_x_std": round(n(abs(x_mean) * 0.5, 0.05), 4),
        f"{prefix}_x_min": round(x_mean - abs(x_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_x_max": round(x_mean + abs(x_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_y_mean": round(y_mean, 4),
        f"{prefix}_y_std": round(n(abs(y_mean) * 0.5, 0.05), 4),
        f"{prefix}_y_min": round(y_mean - abs(y_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_y_max": round(y_mean + abs(y_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_z_mean": round(z_mean, 4),
        f"{prefix}_z_std": round(n(abs(z_mean) * 0.5, 0.05), 4),
        f"{prefix}_z_min": round(z_mean - abs(z_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_z_max": round(z_mean + abs(z_mean) * rand_range(0.5, 1.5), 4),
        f"{prefix}_mag_mean": round(mag_mean, 4),
        f"{prefix}_mag_std": round(mag_std, 4),
        f"{prefix}_mag_min": round(max(0, mag_mean - mag_std * rand_range(1, 2)), 4),
        f"{prefix}_mag_max": round(mag_mean + mag_std * rand_range(1, 2), 4),
        f"{prefix}_mag_p25": round(max(0, mag_mean - mag_std * 0.67), 4),
        f"{prefix}_mag_p75": round(mag_mean + mag_std * 0.67, 4),
        f"{prefix}_zcr": round(rand_range(*profile["zcr"]), 4),
        f"{prefix}_peak_hz": round(rand_range(*profile["peak_hz"]), 4),
    }


def pick_live_activity(ground_truth):
    """Pick a live activity label, sometimes wrong based on confusion rates."""
    r = random.random()
    cumulative = 0.0
    for wrong_label, prob in CONFUSION_MAP.get(ground_truth, []):
        cumulative += prob
        if r < cumulative:
            return f"{EMOJIS[wrong_label]} {wrong_label}"
    return f"{EMOJIS[ground_truth]} {ground_truth}"


def generate_trip(activity, trip_index, base_time):
    """Generate a single trip with realistic sensor data."""
    profile = PROFILES[activity]
    duration_s = random.randint(*profile["duration_s"])
    n_samples = duration_s  # 1 sample per second

    start_time = base_time + timedelta(minutes=trip_index * 20)
    base_lat = 52.52 + random.gauss(0, 0.01)
    base_lng = 13.405 + random.gauss(0, 0.01)

    # Base speed for this trip (consistent with some drift)
    base_speed = rand_range(*profile["speed_kmh"])

    samples = []
    for i in range(n_samples):
        ts = start_time + timedelta(seconds=i)

        # Speed drifts over time
        speed = max(0, base_speed + random.gauss(0, base_speed * 0.1))

        # GPS position drifts
        lat = base_lat + (speed / 3600 / 111) * i * random.uniform(0.8, 1.2)
        lng = base_lng + (speed / 3600 / 111) * i * 0.5 * random.uniform(0.8, 1.2)

        sample = {
            "timestamp": ts.isoformat(),
            "latitude": round(lat, 6),
            "longitude": round(lng, 6),
            "speed_kmh": round(speed, 4),
            **sensor_block("accel", profile),
            **sensor_block("gyro", profile),
            "live_activity": pick_live_activity(activity),
        }
        samples.append(sample)

    # Determine final classification (majority vote of live activities)
    from collections import Counter
    live_labels = [s["live_activity"] for s in samples]
    final_activity = Counter(live_labels).most_common(1)[0][0]

    end_time = start_time + timedelta(seconds=duration_s)
    avg_speed = sum(s["speed_kmh"] for s in samples) / len(samples)
    max_speed = max(s["speed_kmh"] for s in samples)
    distance_km = avg_speed * duration_s / 3600

    avg_accel_std = sum(s["accel_mag_std"] for s in samples) / len(samples)
    avg_gyro_std = sum(s["gyro_mag_std"] for s in samples) / len(samples)

    # Confidence based on how well it fits the profile
    confidence = rand_range(0.6, 0.95)

    metadata = {
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": duration_s,
        "final_activity": final_activity,
        "ground_truth": activity,
        "distance_km": round(distance_km, 3),
        "avg_speed_kmh": round(avg_speed, 2),
        "max_speed_kmh": round(max_speed, 2),
        "avg_accel_std_dev": round(avg_accel_std, 4),
        "avg_gyro_std_dev": round(avg_gyro_std, 4),
        "confidence": round(confidence, 3),
        "sample_count": n_samples,
    }

    trust = {
        "activity_score": round(confidence * 100, 1),
        "confidence": round(confidence * 95 + random.gauss(0, 5), 1),
        "fraud_risk": round(max(0, random.gauss(8, 6)), 1),
        "quality": "High" if n_samples > 60 else "Medium",
        "flags": [],
    }

    return {
        "metadata": metadata,
        "trust": trust,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic trip test data")
    parser.add_argument("output_dir", nargs="?", default="./trip_data")
    parser.add_argument("--trips", type=int, default=5,
                        help="Trips per activity (default: 5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_time = datetime(2026, 5, 26, 8, 0, 0)
    trip_idx = 0
    total = 0

    for activity in PROFILES:
        for i in range(args.trips):
            trip = generate_trip(activity, trip_idx, base_time)
            ts = base_time + timedelta(minutes=trip_idx * 20)
            filename = f"trip_{ts.strftime('%Y%m%d_%H%M%S')}.json"
            filepath = out / filename

            with open(filepath, "w") as f:
                json.dump(trip, f, indent=2)

            n = trip["metadata"]["sample_count"]
            gt = trip["metadata"]["ground_truth"]
            pred = trip["metadata"]["final_activity"]
            match = "OK" if gt in pred else "MISS"
            # Strip emoji for console output (Windows cp1252 can't handle them)
            pred_clean = pred.split(" ", 1)[-1] if " " in pred else pred
            print(f"  {filename}  {gt:10s} -> {pred_clean:12s}  ({n:3d} samples) [{match}]")

            trip_idx += 1
            total += 1

    print(f"\nGenerated {total} trips in {out}/")
    print(f"Activities: {list(PROFILES.keys())}")
    print(f"Trips per activity: {args.trips}")


if __name__ == "__main__":
    main()
