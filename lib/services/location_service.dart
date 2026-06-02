import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:geolocator/geolocator.dart';

import 'accelerometer_service.dart';
import 'activity_classifier.dart';
import 'gyroscope_service.dart';
import 'trip_exporter.dart';
import 'trip_recorder.dart';
import 'trust_scorer.dart';

class LocationService extends ChangeNotifier {
  Position? position;
  Position? _lastPosition;

  StreamSubscription<Position>? _subscription;
  final AccelerometerService _accel = AccelerometerService();
  final GyroscopeService _gyro = GyroscopeService();
  final TripRecorder tripRecorder = TripRecorder();

  bool tracking = false;
  bool inCommute = false;

  DateTime? _lastMovementTime;
  DateTime? commuteStartTime;

  double distance = 0;
  double smoothedSpeed = 0;

  double _totalSpeed = 0;
  int _speedSamples = 0;
  double maxSpeed = 0;

  ActivityResult? finalResult;
  TrustResult? trustResult;
  String get finalActivity => finalResult?.activity ?? "Unknown";
  bool get isVehicle => finalActivity.contains("Vehicle");

  int _vehicleSamples = 0;
  static const int _vehicleThreshold = 3;

  VoidCallback? onAutoStop;

  /// Ground truth label set by user before/after trip for evaluation
  String? groundTruth;

  double get currentSpeedKmh => smoothedSpeed * 3.6;
  double get avgSpeed => _speedSamples > 0 ? _totalSpeed / _speedSamples : 0;
  double get avgSpeedKmh => avgSpeed * 3.6;
  double get maxSpeedKmh => maxSpeed * 3.6;

  double get accelStdDev => _accel.stdDev;
  double get accelMagnitude => _accel.magnitude;
  double get sessionAvgAccelStdDev => _accel.sessionAvgStdDev;

  double get gyroStdDev => _gyro.stdDev;
  double get gyroMagnitude => _gyro.magnitude;
  double get sessionAvgGyroStdDev => _gyro.sessionAvgStdDev;

  ActivityResult get liveResult => ActivityClassifier.liveClassify(
        currentSpeedKmh,
        accelStdDev: _accel.stdDev,
        gyroStdDev: _gyro.stdDev,
      );

  String get liveActivityGuess => liveResult.activity;

  Duration get commuteDuration => commuteStartTime != null
      ? DateTime.now().difference(commuteStartTime!)
      : Duration.zero;

  Future<bool> _ensurePermission() async {
    LocationPermission permission = await Geolocator.checkPermission();

    if (permission == LocationPermission.denied) {
      permission = await Geolocator.requestPermission();
    }

    if (permission == LocationPermission.denied ||
        permission == LocationPermission.deniedForever) {
      return false;
    }

    return true;
  }

  Future<bool> startTracking() async {
    final hasPermission = await _ensurePermission();
    if (!hasPermission) return false;

    tracking = true;
    inCommute = false;
    distance = 0;
    _lastPosition = null;
    smoothedSpeed = 0;
    _totalSpeed = 0;
    _speedSamples = 0;
    maxSpeed = 0;
    finalResult = null;
    trustResult = null;
    groundTruth = null;
    commuteStartTime = null;
    _lastMovementTime = null;
    _vehicleSamples = 0;
    notifyListeners();

    _accel.addListener(_onSensorUpdate);
    _accel.start();

    _gyro.addListener(_onSensorUpdate);
    _gyro.start();

    tripRecorder.start(_takeSample);

    _subscription = Geolocator.getPositionStream(
      locationSettings: const LocationSettings(
        accuracy: LocationAccuracy.high,
        distanceFilter: 5,
      ),
    ).listen(_onPosition);

    return true;
  }

  void _onSensorUpdate() {
    notifyListeners();
  }

  TripSample _takeSample() {
    final live = liveResult;
    return TripSample(
      timestamp: DateTime.now(),
      latitude: position?.latitude,
      longitude: position?.longitude,
      speedKmh: currentSpeedKmh,
      accel: _accel.features,
      gyro: _gyro.features,
      liveActivity: live.activity,
    );
  }

  TripMetadata? get tripMetadata {
    if (finalResult == null || tripRecorder.startTime == null) return null;
    return TripMetadata(
      startTime: tripRecorder.startTime!,
      endTime: DateTime.now(),
      finalActivity: finalActivity,
      groundTruth: groundTruth,
      distanceKm: distance / 1000,
      avgSpeedKmh: avgSpeedKmh,
      maxSpeedKmh: maxSpeedKmh,
      avgAccelStdDev: sessionAvgAccelStdDev,
      avgGyroStdDev: sessionAvgGyroStdDev,
      confidence: finalResult!.confidence,
      sampleCount: tripRecorder.sampleCount,
    );
  }

  void _onPosition(Position pos) {
    position = pos;

    final rawSpeed = pos.speed.clamp(0.0, double.infinity);
    smoothedSpeed = (smoothedSpeed * 0.7) + (rawSpeed * 0.3);

    if (_lastPosition != null) {
      final segmentDistance = Geolocator.distanceBetween(
        _lastPosition!.latitude,
        _lastPosition!.longitude,
        pos.latitude,
        pos.longitude,
      );

      if (segmentDistance > 3) {
        distance += segmentDistance;
      }
    }

    _lastPosition = pos;

    // Start commute when movement is detected
    if (!inCommute && smoothedSpeed > 1.5) {
      inCommute = true;
      commuteStartTime = DateTime.now();
    }

    if (inCommute) {
      if (smoothedSpeed >= 0.5) {
        _lastMovementTime = DateTime.now();
      }

      _totalSpeed += smoothedSpeed;
      _speedSamples++;

      if (smoothedSpeed > maxSpeed) {
        maxSpeed = smoothedSpeed;
      }

      // Auto-stop when vehicle is detected consistently
      if (liveResult.activity.contains("Vehicle")) {
        _vehicleSamples++;
        if (_vehicleSamples >= _vehicleThreshold) {
          stopTracking();
          onAutoStop?.call();
          return;
        }
      } else {
        _vehicleSamples = 0;
      }

      // Auto-stop after 120s of no movement
      if (smoothedSpeed < 0.5 && _lastMovementTime != null) {
        final stoppedFor =
            DateTime.now().difference(_lastMovementTime!).inSeconds;

        if (stoppedFor > 120) {
          stopTracking();
          onAutoStop?.call();
          return;
        }
      }
    }

    notifyListeners();
  }

  void stopTracking() {
    _subscription?.cancel();
    _accel.removeListener(_onSensorUpdate);
    _accel.stop();
    _gyro.removeListener(_onSensorUpdate);
    _gyro.stop();

    tripRecorder.stop();

    finalResult = ActivityClassifier.classify(
      avgSpeedKmh: avgSpeedKmh,
      maxSpeedKmh: maxSpeedKmh,
      accelStdDev: _accel.sessionAvgStdDev,
      gyroStdDev: _gyro.sessionAvgStdDev,
    );

    trustResult = TrustScorer.evaluate(
      samples: tripRecorder.samples,
      finalResult: finalResult!,
      distanceKm: distance / 1000,
      avgSpeedKmh: avgSpeedKmh,
      maxSpeedKmh: maxSpeedKmh,
    );

    _autoExport();

    tracking = false;
    inCommute = false;
    notifyListeners();
  }

  Future<void> _autoExport() async {
    final metadata = tripMetadata;
    if (metadata == null) return;

    try {
      final csvPath = await TripExporter.exportCsv(
        samples: tripRecorder.samples,
        metadata: metadata,
        trust: trustResult,
      );
      final jsonPath = await TripExporter.exportJson(
        samples: tripRecorder.samples,
        metadata: metadata,
        trust: trustResult,
      );
      debugPrint('=== TRIP AUTO-EXPORTED ===');
      debugPrint('CSV:  $csvPath');
      debugPrint('JSON: $jsonPath');
      debugPrint('Samples: ${tripRecorder.sampleCount}');
      debugPrint('Activity: $finalActivity');
      debugPrint('Ground truth: ${groundTruth ?? "not set"}');
      debugPrint('=========================');
      lastExportPath = csvPath;
    } catch (e) {
      debugPrint('Auto-export failed: $e');
    }
  }

  String? lastExportPath;

  void toggleTracking() {
    if (tracking) {
      stopTracking();
    } else {
      startTracking();
    }
  }

  void reset() {
    _subscription?.cancel();
    _accel.removeListener(_onSensorUpdate);
    _accel.stop();
    _gyro.removeListener(_onSensorUpdate);
    _gyro.stop();

    tripRecorder.reset();

    tracking = false;
    inCommute = false;
    position = null;
    _lastPosition = null;
    distance = 0;
    smoothedSpeed = 0;
    _totalSpeed = 0;
    _speedSamples = 0;
    maxSpeed = 0;
    finalResult = null;
    trustResult = null;
    groundTruth = null;
    commuteStartTime = null;
    _lastMovementTime = null;
    _vehicleSamples = 0;
    notifyListeners();
  }

  @override
  void dispose() {
    _subscription?.cancel();
    _accel.dispose();
    _gyro.dispose();
    super.dispose();
  }
}
