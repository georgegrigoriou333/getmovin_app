import 'dart:math';

/// 3-axis sample stored in a rolling window.
class AxisSample {
  final double x, y, z;
  const AxisSample(this.x, this.y, this.z);

  double get magnitude => sqrt(x * x + y * y + z * z);
}

/// Windowed statistical features computed from a rolling buffer of 3-axis samples.
/// This is the ML feature vector for one sensor at one point in time.
class SensorFeatures {
  // Per-axis stats
  final double xMean, xStd, xMin, xMax;
  final double yMean, yStd, yMin, yMax;
  final double zMean, zStd, zMin, zMax;

  // Magnitude stats
  final double magMean, magStd, magMin, magMax;

  // Percentiles of magnitude
  final double magP25, magP75;

  // Zero-crossing rate of magnitude (around mean)
  final double zeroCrossingRate;

  // Estimated dominant frequency (Hz) via peak counting
  final double peakFrequency;

  const SensorFeatures({
    required this.xMean, required this.xStd,
    required this.xMin, required this.xMax,
    required this.yMean, required this.yStd,
    required this.yMin, required this.yMax,
    required this.zMean, required this.zStd,
    required this.zMin, required this.zMax,
    required this.magMean, required this.magStd,
    required this.magMin, required this.magMax,
    required this.magP25, required this.magP75,
    required this.zeroCrossingRate,
    required this.peakFrequency,
  });

  static const SensorFeatures zero = SensorFeatures(
    xMean: 0, xStd: 0, xMin: 0, xMax: 0,
    yMean: 0, yStd: 0, yMin: 0, yMax: 0,
    zMean: 0, zStd: 0, zMin: 0, zMax: 0,
    magMean: 0, magStd: 0, magMin: 0, magMax: 0,
    magP25: 0, magP75: 0,
    zeroCrossingRate: 0,
    peakFrequency: 0,
  );

  /// Compute features from a window of axis samples.
  /// [sampleRateHz] is the sensor sampling rate (e.g. 20 for 50ms period).
  static SensorFeatures compute(List<AxisSample> window, double sampleRateHz) {
    if (window.isEmpty) return zero;

    // Collect per-axis and magnitude arrays
    final xs = window.map((s) => s.x).toList();
    final ys = window.map((s) => s.y).toList();
    final zs = window.map((s) => s.z).toList();
    final mags = window.map((s) => s.magnitude).toList();

    return SensorFeatures(
      xMean: _mean(xs), xStd: _std(xs),
      xMin: _min(xs), xMax: _max(xs),
      yMean: _mean(ys), yStd: _std(ys),
      yMin: _min(ys), yMax: _max(ys),
      zMean: _mean(zs), zStd: _std(zs),
      zMin: _min(zs), zMax: _max(zs),
      magMean: _mean(mags), magStd: _std(mags),
      magMin: _min(mags), magMax: _max(mags),
      magP25: _percentile(mags, 0.25),
      magP75: _percentile(mags, 0.75),
      zeroCrossingRate: _zeroCrossingRate(mags),
      peakFrequency: _peakFrequency(mags, sampleRateHz),
    );
  }

  Map<String, double> toMap(String prefix) => {
    '${prefix}_x_mean': xMean, '${prefix}_x_std': xStd,
    '${prefix}_x_min': xMin, '${prefix}_x_max': xMax,
    '${prefix}_y_mean': yMean, '${prefix}_y_std': yStd,
    '${prefix}_y_min': yMin, '${prefix}_y_max': yMax,
    '${prefix}_z_mean': zMean, '${prefix}_z_std': zStd,
    '${prefix}_z_min': zMin, '${prefix}_z_max': zMax,
    '${prefix}_mag_mean': magMean, '${prefix}_mag_std': magStd,
    '${prefix}_mag_min': magMin, '${prefix}_mag_max': magMax,
    '${prefix}_mag_p25': magP25, '${prefix}_mag_p75': magP75,
    '${prefix}_zcr': zeroCrossingRate,
    '${prefix}_peak_hz': peakFrequency,
  };

  // ── helpers ──

  static double _mean(List<double> v) {
    double s = 0;
    for (final x in v) { s += x; }
    return s / v.length;
  }

  static double _std(List<double> v) {
    final m = _mean(v);
    double s = 0;
    for (final x in v) { s += (x - m) * (x - m); }
    return sqrt(s / v.length);
  }

  static double _min(List<double> v) {
    double m = v.first;
    for (final x in v) {
      if (x < m) m = x;
    }
    return m;
  }

  static double _max(List<double> v) {
    double m = v.first;
    for (final x in v) {
      if (x > m) m = x;
    }
    return m;
  }

  static double _percentile(List<double> v, double p) {
    final sorted = List<double>.from(v)..sort();
    final idx = (p * (sorted.length - 1)).round();
    return sorted[idx];
  }

  static double _zeroCrossingRate(List<double> v) {
    if (v.length < 2) return 0;
    final m = _mean(v);
    int crossings = 0;
    for (int i = 1; i < v.length; i++) {
      if ((v[i] - m).sign != (v[i - 1] - m).sign) crossings++;
    }
    return crossings / (v.length - 1);
  }

  /// Estimate dominant frequency by counting peaks above the mean.
  /// peaks per window / window duration = Hz
  static double _peakFrequency(List<double> v, double sampleRateHz) {
    if (v.length < 3) return 0;
    final m = _mean(v);
    int peaks = 0;
    for (int i = 1; i < v.length - 1; i++) {
      if (v[i] > m && v[i] > v[i - 1] && v[i] > v[i + 1]) peaks++;
    }
    final windowDuration = v.length / sampleRateHz;
    return peaks / windowDuration;
  }
}
