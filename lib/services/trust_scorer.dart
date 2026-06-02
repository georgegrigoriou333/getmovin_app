import 'dart:math';

import 'activity_classifier.dart';
import 'trip_recorder.dart';

enum TripQuality { high, medium, low, insufficient }

class TrustResult {
  /// How well sensor data matches the claimed activity (0-100%)
  final double activityScore;

  /// Overall classifier confidence (0-100%)
  final double confidence;

  /// Likelihood of spoofing/cheating (0-100%, lower = more trustworthy)
  final double fraudRisk;

  /// Trip data quality label
  final TripQuality quality;

  /// Individual fraud flag details (for debugging / export)
  final List<String> flags;

  const TrustResult({
    required this.activityScore,
    required this.confidence,
    required this.fraudRisk,
    required this.quality,
    required this.flags,
  });

  String get qualityLabel {
    switch (quality) {
      case TripQuality.high:
        return 'High';
      case TripQuality.medium:
        return 'Medium';
      case TripQuality.low:
        return 'Low';
      case TripQuality.insufficient:
        return 'Insufficient';
    }
  }

  Map<String, dynamic> toJson() => {
        'activity_score': activityScore,
        'confidence': confidence,
        'fraud_risk': fraudRisk,
        'quality': qualityLabel,
        'flags': flags,
      };
}

class TrustScorer {
  static TrustResult evaluate({
    required List<TripSample> samples,
    required ActivityResult finalResult,
    required double distanceKm,
    required double avgSpeedKmh,
    required double maxSpeedKmh,
  }) {
    final flags = <String>[];

    // ── 1. Trip quality ──
    final quality = _assessQuality(samples, distanceKm, flags);

    // ── 2. Activity score (from classifier confidence) ──
    final activityScore = (finalResult.confidence * 100).clamp(0.0, 100.0);

    // ── 3. Sensor agreement ──
    final sensorAgreement = _sensorAgreement(finalResult, flags);

    // ── 4. Consistency over time ──
    final consistency = _temporalConsistency(samples, finalResult.activity, flags);

    // ── 5. Anomaly detection (fraud signals) ──
    final anomalyPenalty = _detectAnomalies(
      samples, avgSpeedKmh, maxSpeedKmh, distanceKm, flags,
    );

    // ── Combine into confidence and fraud risk ──
    // Confidence = weighted blend of activity score, sensor agreement, consistency
    final confidence = (
      activityScore * 0.4 +
      sensorAgreement * 0.3 +
      consistency * 0.3
    ).clamp(0.0, 100.0);

    // Fraud risk = anomaly penalty, boosted if confidence is low
    final confidencePenalty = (100 - confidence) * 0.15;
    final fraudRisk = (anomalyPenalty + confidencePenalty).clamp(0.0, 100.0);

    return TrustResult(
      activityScore: activityScore,
      confidence: confidence,
      fraudRisk: fraudRisk,
      quality: quality,
      flags: flags,
    );
  }

  // ── Quality assessment ──

  static TripQuality _assessQuality(
    List<TripSample> samples, double distanceKm, List<String> flags,
  ) {
    if (samples.length < 10) {
      flags.add('too_few_samples (${samples.length})');
      return TripQuality.insufficient;
    }

    int issues = 0;

    // Check GPS coverage
    final gpsCount = samples.where((s) => s.latitude != null).length;
    final gpsCoverage = gpsCount / samples.length;
    if (gpsCoverage < 0.5) {
      flags.add('low_gps_coverage (${(gpsCoverage * 100).round()}%)');
      issues += 2;
    } else if (gpsCoverage < 0.8) {
      flags.add('partial_gps_coverage (${(gpsCoverage * 100).round()}%)');
      issues++;
    }

    // Check sensor coverage (accel/gyro producing nonzero values)
    final accelActive = samples.where((s) => s.accelStdDev > 0).length;
    final gyroActive = samples.where((s) => s.gyroStdDev > 0).length;
    if (accelActive / samples.length < 0.5) {
      flags.add('low_accel_coverage');
      issues++;
    }
    if (gyroActive / samples.length < 0.5) {
      flags.add('low_gyro_coverage');
      issues++;
    }

    // Trip too short in distance
    if (distanceKm < 0.05) {
      flags.add('very_short_distance (${(distanceKm * 1000).round()}m)');
      issues += 2;
    } else if (distanceKm < 0.2) {
      flags.add('short_distance (${(distanceKm * 1000).round()}m)');
      issues++;
    }

    // Duration check
    if (samples.length >= 2) {
      final duration = samples.last.timestamp.difference(samples.first.timestamp);
      if (duration.inSeconds < 30) {
        flags.add('very_short_duration (${duration.inSeconds}s)');
        issues += 2;
      } else if (duration.inSeconds < 60) {
        flags.add('short_duration (${duration.inSeconds}s)');
        issues++;
      }
    }

    if (issues >= 3) return TripQuality.low;
    if (issues >= 1) return TripQuality.medium;
    return TripQuality.high;
  }

  // ── Sensor agreement ──
  // Do GPS, accel, and gyro all point to the same activity?

  static double _sensorAgreement(ActivityResult result, List<String> flags) {
    final scores = [result.gpsScore, result.accelScore, result.gyroScore];
    final active = scores.where((s) => s > 0).toList();

    if (active.isEmpty) {
      flags.add('no_active_sensors');
      return 0;
    }

    if (active.length == 1) return active.first * 100;

    // Measure how close the scores are to each other
    final avg = active.reduce((a, b) => a + b) / active.length;
    double maxDeviation = 0;
    for (final s in active) {
      maxDeviation = max(maxDeviation, (s - avg).abs());
    }

    // If all sensors agree perfectly, deviation = 0 -> agreement = 100
    // Large disagreement (0.5+) -> penalize heavily
    final agreement = ((1.0 - maxDeviation * 2) * avg * 100).clamp(0.0, 100.0);

    if (maxDeviation > 0.4) {
      flags.add('sensor_disagreement (spread=${maxDeviation.toStringAsFixed(2)})');
    }

    return agreement;
  }

  // ── Temporal consistency ──
  // What % of samples agree with the final classification?

  static double _temporalConsistency(
    List<TripSample> samples, String finalActivity, List<String> flags,
  ) {
    if (samples.isEmpty) return 0;

    // Extract label without emoji for comparison
    final finalLabel = _extractLabel(finalActivity);
    int matching = 0;

    for (final s in samples) {
      if (_extractLabel(s.liveActivity) == finalLabel) {
        matching++;
      }
    }

    final consistency = (matching / samples.length) * 100;

    if (consistency < 40) {
      flags.add('erratic_activity (${consistency.round()}% match)');
    } else if (consistency < 60) {
      flags.add('unstable_activity (${consistency.round()}% match)');
    }

    return consistency;
  }

  static String _extractLabel(String activity) {
    // Activity strings look like "emoji Label" — extract just the label
    final parts = activity.trim().split(' ');
    return parts.length > 1 ? parts.sublist(1).join(' ') : activity;
  }

  // ── Anomaly detection ──
  // Returns a fraud penalty 0-100

  static double _detectAnomalies(
    List<TripSample> samples,
    double avgSpeedKmh,
    double maxSpeedKmh,
    double distanceKm,
    List<String> flags,
  ) {
    double penalty = 0;

    // 1. Sudden impossible speed jumps
    int speedSpikes = 0;
    for (int i = 1; i < samples.length; i++) {
      final diff = (samples[i].speedKmh - samples[i - 1].speedKmh).abs();
      // >30 km/h change in 1 second is suspicious for non-vehicle
      if (diff > 30 && !samples[i].liveActivity.contains('Vehicle')) {
        speedSpikes++;
      }
    }
    if (speedSpikes > 0) {
      final spikePct = speedSpikes / max(1, samples.length - 1);
      penalty += (spikePct * 200).clamp(0.0, 30.0);
      flags.add('speed_spikes ($speedSpikes)');
    }

    // 2. Frozen sensors (constant accel/gyro = phone not on person, possible spoofing)
    if (samples.length >= 20) {
      int frozenAccel = 0;
      int frozenGyro = 0;
      for (int i = 1; i < samples.length; i++) {
        if ((samples[i].accelStdDev - samples[i - 1].accelStdDev).abs() < 0.001 &&
            samples[i].accelStdDev > 0) {
          frozenAccel++;
        }
        if ((samples[i].gyroStdDev - samples[i - 1].gyroStdDev).abs() < 0.001 &&
            samples[i].gyroStdDev > 0) {
          frozenGyro++;
        }
      }
      final frozenRatio = max(frozenAccel, frozenGyro) / (samples.length - 1);
      if (frozenRatio > 0.8) {
        penalty += 25;
        flags.add('frozen_sensors (${(frozenRatio * 100).round()}%)');
      } else if (frozenRatio > 0.5) {
        penalty += 10;
        flags.add('mostly_frozen_sensors (${(frozenRatio * 100).round()}%)');
      }
    }

    // 3. GPS teleportation (large distance jump between consecutive samples)
    int teleports = 0;
    for (int i = 1; i < samples.length; i++) {
      final prev = samples[i - 1];
      final curr = samples[i];
      if (prev.latitude != null && curr.latitude != null) {
        // Rough distance in meters using equirectangular approximation
        final dlat = (curr.latitude! - prev.latitude!) * 111320;
        final dlng = (curr.longitude! - prev.longitude!) *
            111320 *
            cos(prev.latitude! * pi / 180);
        final dist = sqrt(dlat * dlat + dlng * dlng);
        // >500m in 1 second = teleport
        if (dist > 500) {
          teleports++;
        }
      }
    }
    if (teleports > 0) {
      penalty += (teleports * 15.0).clamp(0.0, 30.0);
      flags.add('gps_teleport ($teleports)');
    }

    // 4. Speed vs sensors mismatch over trip
    // High speed but zero accel+gyro over the whole trip is suspicious
    if (avgSpeedKmh > 5) {
      final avgAccel = samples.isEmpty
          ? 0.0
          : samples.map((s) => s.accelStdDev).reduce((a, b) => a + b) /
              samples.length;
      final avgGyro = samples.isEmpty
          ? 0.0
          : samples.map((s) => s.gyroStdDev).reduce((a, b) => a + b) /
              samples.length;

      if (avgAccel < 0.05 && avgGyro < 0.01) {
        penalty += 20;
        flags.add('moving_without_body_motion');
      }
    }

    return penalty.clamp(0.0, 100.0);
  }
}
