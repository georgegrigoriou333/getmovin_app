import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:sensors_plus/sensors_plus.dart';

import 'sensor_features.dart';

class AccelerometerService extends ChangeNotifier {
  StreamSubscription<UserAccelerometerEvent>? _subscription;

  // Rolling window of raw 3-axis samples
  final List<AxisSample> _window = [];
  static const int _windowSize = 50; // 50 samples @ 20Hz = 2.5s window
  static const double _sampleRateHz = 20.0;

  double magnitude = 0;
  double stdDev = 0;
  SensorFeatures features = SensorFeatures.zero;

  // Session-wide average stdDev (for final classification)
  double _stdDevSum = 0;
  int _stdDevSamples = 0;
  double get sessionAvgStdDev =>
      _stdDevSamples > 0 ? _stdDevSum / _stdDevSamples : 0;

  bool get active => _subscription != null;

  void start() {
    _window.clear();
    magnitude = 0;
    stdDev = 0;
    features = SensorFeatures.zero;
    _stdDevSum = 0;
    _stdDevSamples = 0;

    _subscription = userAccelerometerEventStream(
      samplingPeriod: const Duration(milliseconds: 50),
    ).listen(_onEvent);
  }

  void stop() {
    _subscription?.cancel();
    _subscription = null;
  }

  void _onEvent(UserAccelerometerEvent event) {
    final sample = AxisSample(event.x, event.y, event.z);
    magnitude = sample.magnitude;

    _window.add(sample);
    if (_window.length > _windowSize) {
      _window.removeAt(0);
    }

    if (_window.length >= 10) {
      features = SensorFeatures.compute(_window, _sampleRateHz);
      stdDev = features.magStd;

      _stdDevSum += stdDev;
      _stdDevSamples++;
    }

    notifyListeners();
  }

  @override
  void dispose() {
    stop();
    super.dispose();
  }
}
