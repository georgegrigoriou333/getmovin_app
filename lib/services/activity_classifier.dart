class ActivityResult {
  final String activity;
  final double gpsScore;
  final double accelScore;
  final double gyroScore;
  final double confidence;

  const ActivityResult({
    required this.activity,
    required this.gpsScore,
    required this.accelScore,
    required this.gyroScore,
    required this.confidence,
  });
}

class _ActivityProfile {
  final String label;
  final String emoji;

  // GPS speed range (km/h)
  final double speedMin;
  final double speedIdealMin;
  final double speedIdealMax;
  final double speedMax;

  // Accelerometer stdDev range
  final double accelMin;
  final double accelIdealMin;
  final double accelIdealMax;
  final double accelMax;

  // Gyroscope stdDev range (rad/s)
  final double gyroMin;
  final double gyroIdealMin;
  final double gyroIdealMax;
  final double gyroMax;

  const _ActivityProfile({
    required this.label,
    required this.emoji,
    required this.speedMin,
    required this.speedIdealMin,
    required this.speedIdealMax,
    required this.speedMax,
    required this.accelMin,
    required this.accelIdealMin,
    required this.accelIdealMax,
    required this.accelMax,
    required this.gyroMin,
    required this.gyroIdealMin,
    required this.gyroIdealMax,
    required this.gyroMax,
  });
}

class ActivityClassifier {
  static const _profiles = [
    // Standing: near zero speed, minimal accel, minimal rotation
    _ActivityProfile(
      label: "Standing", emoji: "🧍",
      speedMin: 0, speedIdealMin: 0, speedIdealMax: 1, speedMax: 2,
      accelMin: 0, accelIdealMin: 0, accelIdealMax: 0.3, accelMax: 0.8,
      gyroMin: 0, gyroIdealMin: 0, gyroIdealMax: 0.05, gyroMax: 0.15,
    ),
    // Walking: 3-7 km/h, high body bounce, moderate rhythmic rotation (~0.3-0.8 rad/s stdDev)
    _ActivityProfile(
      label: "Walking", emoji: "🚶",
      speedMin: 1, speedIdealMin: 3, speedIdealMax: 6, speedMax: 10,
      accelMin: 0.5, accelIdealMin: 0.8, accelIdealMax: 2.0, accelMax: 3.5,
      gyroMin: 0.1, gyroIdealMin: 0.3, gyroIdealMax: 0.8, gyroMax: 1.5,
    ),
    // Running: 7-15 km/h, very high body bounce, high rotation from arm/torso swing
    _ActivityProfile(
      label: "Running", emoji: "🏃",
      speedMin: 5, speedIdealMin: 8, speedIdealMax: 14, speedMax: 20,
      accelMin: 1.0, accelIdealMin: 1.5, accelIdealMax: 4.0, accelMax: 8.0,
      gyroMin: 0.5, gyroIdealMin: 0.8, gyroIdealMax: 2.0, gyroMax: 4.0,
    ),
    // Cycling: 10-35 km/h, moderate vibration, low-moderate rotation (steady lean, periodic pedal)
    _ActivityProfile(
      label: "Cycling", emoji: "🚴",
      speedMin: 8, speedIdealMin: 12, speedIdealMax: 30, speedMax: 45,
      accelMin: 0.2, accelIdealMin: 0.3, accelIdealMax: 1.5, accelMax: 3.0,
      gyroMin: 0.05, gyroIdealMin: 0.1, gyroIdealMax: 0.5, gyroMax: 1.0,
    ),
    // Vehicle: 15+ km/h, very smooth, very low rotation except turns
    _ActivityProfile(
      label: "Vehicle", emoji: "🚗",
      speedMin: 10, speedIdealMin: 20, speedIdealMax: 80, speedMax: 200,
      accelMin: 0, accelIdealMin: 0, accelIdealMax: 0.2, accelMax: 0.5,
      gyroMin: 0, gyroIdealMin: 0, gyroIdealMax: 0.08, gyroMax: 0.3,
    ),
  ];

  /// Score how well a value fits a trapezoidal range [min, idealMin, idealMax, max].
  /// Returns 1.0 inside the ideal range, 0.0 outside min/max, linear ramp between.
  static double _trapezoidScore(
    double value,
    double min,
    double idealMin,
    double idealMax,
    double max,
  ) {
    if (value < min || value > max) return 0.0;
    if (value >= idealMin && value <= idealMax) return 1.0;

    if (value < idealMin) {
      return (value - min) / (idealMin - min);
    }

    // value > idealMax
    return (max - value) / (max - idealMax);
  }

  static ActivityResult classify({
    required double avgSpeedKmh,
    required double maxSpeedKmh,
    double? accelStdDev,
    double? gyroStdDev,
  }) {
    return _score(avgSpeedKmh, accelStdDev, gyroStdDev);
  }

  static ActivityResult liveClassify(
    double speedKmh, {
    double? accelStdDev,
    double? gyroStdDev,
  }) {
    return _score(speedKmh, accelStdDev, gyroStdDev);
  }

  static ActivityResult _score(
    double speedKmh,
    double? accelStdDev,
    double? gyroStdDev,
  ) {
    String bestActivity = "Unknown";
    double bestGps = 0;
    double bestAccel = 0;
    double bestGyro = 0;
    double bestCombined = -1;

    final hasAccel = accelStdDev != null && accelStdDev > 0;
    final hasGyro = gyroStdDev != null && gyroStdDev > 0;

    // Distribute weights based on available sensors
    // All three: 40% GPS, 30% accel, 30% gyro
    // GPS + accel only: 50% / 50%
    // GPS + gyro only: 50% / 50%
    // GPS only: 100%
    final sensorCount = (hasAccel ? 1 : 0) + (hasGyro ? 1 : 0);
    final double gpsWeight;
    final double accelWeight;
    final double gyroWeight;

    if (sensorCount == 2) {
      gpsWeight = 0.4;
      accelWeight = 0.3;
      gyroWeight = 0.3;
    } else if (sensorCount == 1) {
      gpsWeight = 0.5;
      accelWeight = hasAccel ? 0.5 : 0.0;
      gyroWeight = hasGyro ? 0.5 : 0.0;
    } else {
      gpsWeight = 1.0;
      accelWeight = 0.0;
      gyroWeight = 0.0;
    }

    for (final p in _profiles) {
      final gpsScore = _trapezoidScore(
        speedKmh,
        p.speedMin,
        p.speedIdealMin,
        p.speedIdealMax,
        p.speedMax,
      );

      double accelScore = 0;
      if (hasAccel) {
        accelScore = _trapezoidScore(
          accelStdDev,
          p.accelMin,
          p.accelIdealMin,
          p.accelIdealMax,
          p.accelMax,
        );
      }

      double gyroScore = 0;
      if (hasGyro) {
        gyroScore = _trapezoidScore(
          gyroStdDev,
          p.gyroMin,
          p.gyroIdealMin,
          p.gyroIdealMax,
          p.gyroMax,
        );
      }

      final combined = (gpsWeight * gpsScore) +
          (accelWeight * accelScore) +
          (gyroWeight * gyroScore);

      if (combined > bestCombined) {
        bestCombined = combined;
        bestGps = gpsScore;
        bestAccel = accelScore;
        bestGyro = gyroScore;
        bestActivity = "${p.emoji} ${p.label}";
      }
    }

    return ActivityResult(
      activity: bestActivity,
      gpsScore: bestGps,
      accelScore: bestAccel,
      gyroScore: bestGyro,
      confidence: bestCombined,
    );
  }
}
