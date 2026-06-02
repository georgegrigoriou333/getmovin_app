import 'dart:async';

import 'sensor_features.dart';

class TripSample {
  final DateTime timestamp;
  final double? latitude;
  final double? longitude;
  final double speedKmh;
  final SensorFeatures accel;
  final SensorFeatures gyro;
  final String liveActivity;

  const TripSample({
    required this.timestamp,
    this.latitude,
    this.longitude,
    required this.speedKmh,
    required this.accel,
    required this.gyro,
    required this.liveActivity,
  });

  // Convenience accessors for backward compat with classifier / trust scorer
  double get accelMagnitude => accel.magMean;
  double get accelStdDev => accel.magStd;
  double get gyroMagnitude => gyro.magMean;
  double get gyroStdDev => gyro.magStd;

  Map<String, dynamic> toJson() => {
        'timestamp': timestamp.toIso8601String(),
        'latitude': latitude,
        'longitude': longitude,
        'speed_kmh': speedKmh,
        ...accel.toMap('accel'),
        ...gyro.toMap('gyro'),
        'live_activity': liveActivity,
      };

  String toCsvRow() {
    final buf = StringBuffer();
    buf.write(timestamp.toIso8601String());
    buf.write(',');
    buf.write('${latitude ?? ""},');
    buf.write('${longitude ?? ""},');
    buf.write(speedKmh.toStringAsFixed(4));

    final accelMap = accel.toMap('accel');
    for (final v in accelMap.values) {
      buf.write(',${v.toStringAsFixed(4)}');
    }
    final gyroMap = gyro.toMap('gyro');
    for (final v in gyroMap.values) {
      buf.write(',${v.toStringAsFixed(4)}');
    }

    buf.write(',$liveActivity');
    return buf.toString();
  }

  static String get csvHeader {
    final accelKeys = SensorFeatures.zero.toMap('accel').keys;
    final gyroKeys = SensorFeatures.zero.toMap('gyro').keys;
    return [
      'timestamp', 'latitude', 'longitude', 'speed_kmh',
      ...accelKeys,
      ...gyroKeys,
      'live_activity',
    ].join(',');
  }
}

class TripMetadata {
  final DateTime startTime;
  final DateTime endTime;
  final String finalActivity;
  final String? groundTruth;
  final double distanceKm;
  final double avgSpeedKmh;
  final double maxSpeedKmh;
  final double avgAccelStdDev;
  final double avgGyroStdDev;
  final double confidence;
  final int sampleCount;

  const TripMetadata({
    required this.startTime,
    required this.endTime,
    required this.finalActivity,
    this.groundTruth,
    required this.distanceKm,
    required this.avgSpeedKmh,
    required this.maxSpeedKmh,
    required this.avgAccelStdDev,
    required this.avgGyroStdDev,
    required this.confidence,
    required this.sampleCount,
  });

  Map<String, dynamic> toJson() => {
        'start_time': startTime.toIso8601String(),
        'end_time': endTime.toIso8601String(),
        'duration_seconds': endTime.difference(startTime).inSeconds,
        'final_activity': finalActivity,
        'ground_truth': groundTruth,
        'distance_km': distanceKm,
        'avg_speed_kmh': avgSpeedKmh,
        'max_speed_kmh': maxSpeedKmh,
        'avg_accel_std_dev': avgAccelStdDev,
        'avg_gyro_std_dev': avgGyroStdDev,
        'confidence': confidence,
        'sample_count': sampleCount,
      };

  String toCsvComment() =>
      '# final_activity=$finalActivity\n'
      '# ground_truth=${groundTruth ?? ""}\n'
      '# start=${startTime.toIso8601String()}\n'
      '# end=${endTime.toIso8601String()}\n'
      '# duration_s=${endTime.difference(startTime).inSeconds}\n'
      '# distance_km=${distanceKm.toStringAsFixed(3)}\n'
      '# avg_speed_kmh=${avgSpeedKmh.toStringAsFixed(2)}\n'
      '# max_speed_kmh=${maxSpeedKmh.toStringAsFixed(2)}\n'
      '# avg_accel_std_dev=${avgAccelStdDev.toStringAsFixed(4)}\n'
      '# avg_gyro_std_dev=${avgGyroStdDev.toStringAsFixed(4)}\n'
      '# confidence=${confidence.toStringAsFixed(3)}\n'
      '# samples=$sampleCount';
}

typedef SampleProvider = TripSample Function();

class TripRecorder {
  final List<TripSample> _samples = [];
  Timer? _timer;
  SampleProvider? _provider;
  DateTime? _startTime;

  List<TripSample> get samples => List.unmodifiable(_samples);
  int get sampleCount => _samples.length;
  bool get active => _timer != null;

  void start(SampleProvider provider, {Duration interval = const Duration(seconds: 1)}) {
    _samples.clear();
    _startTime = DateTime.now();
    _provider = provider;

    // Take an immediate first sample
    _record();

    _timer = Timer.periodic(interval, (_) => _record());
  }

  void _record() {
    if (_provider == null) return;
    _samples.add(_provider!());
  }

  void stop() {
    _timer?.cancel();
    _timer = null;
    _provider = null;
  }

  DateTime? get startTime => _startTime;

  void reset() {
    stop();
    _samples.clear();
    _startTime = null;
  }
}
