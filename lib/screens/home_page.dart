import 'package:flutter/material.dart';
import 'package:share_plus/share_plus.dart';

import '../services/location_service.dart';
import '../services/trip_exporter.dart';
import '../services/trust_scorer.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

const _groundTruthOptions = [
  'Walking',
  'Running',
  'Cycling',
  'Vehicle',
  'Standing',
];

class _HomePageState extends State<HomePage> {
  final LocationService _locationService = LocationService();

  @override
  void initState() {
    super.initState();
    _locationService.addListener(_onServiceUpdate);
    _locationService.onAutoStop = _showSummaryDialog;
  }

  void _onServiceUpdate() {
    setState(() {});
  }

  @override
  void dispose() {
    _locationService.removeListener(_onServiceUpdate);
    _locationService.dispose();
    super.dispose();
  }

  Future<void> _toggleTracking() async {
    if (_locationService.tracking) {
      _locationService.stopTracking();
      _showSummaryDialog();
    } else {
      final started = await _locationService.startTracking();
      if (!started && mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text("Location permission is required")),
        );
      }
    }
  }

  Future<void> _exportTrip(String format) async {
    final svc = _locationService;
    final metadata = svc.tripMetadata;
    if (metadata == null) return;

    try {
      final String path;
      if (format == 'csv') {
        path = await TripExporter.exportCsv(
          samples: svc.tripRecorder.samples,
          metadata: metadata,
          trust: svc.trustResult,
        );
      } else {
        path = await TripExporter.exportJson(
          samples: svc.tripRecorder.samples,
          metadata: metadata,
          trust: svc.trustResult,
        );
      }

      if (!mounted) return;

      final result = await Share.shareXFiles([XFile(path)]);

      if (mounted && result.status == ShareResultStatus.dismissed) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text("Saved to: $path")),
        );
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text("Export failed: $e")),
        );
      }
    }
  }

  void _showSummaryDialog() {
    final svc = _locationService;
    final result = svc.finalResult;

    showDialog(
      context: context,
      builder: (_) => AlertDialog(
        title: Text(
          svc.isVehicle ? "Vehicle Detected!" : "Commute Summary",
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (svc.isVehicle)
              Container(
                padding: const EdgeInsets.all(10),
                margin: const EdgeInsets.only(bottom: 12),
                decoration: BoxDecoration(
                  color: Colors.red.shade50,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(color: Colors.red.shade200),
                ),
                child: const Row(
                  children: [
                    Icon(Icons.warning, color: Colors.red),
                    SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        "This trip was rejected. Vehicle activity is not allowed.",
                        style: TextStyle(color: Colors.red),
                      ),
                    ),
                  ],
                ),
              ),
            Text(
              "Predicted: ${svc.finalActivity}",
              style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
            ),
            if (svc.groundTruth != null)
              Text(
                "Ground Truth: ${svc.groundTruth}",
                style: TextStyle(fontSize: 14, color: Colors.blue.shade700),
              ),
            if (result != null) ...[
              const SizedBox(height: 8),
              _buildScoreBar("GPS Score", result.gpsScore),
              const SizedBox(height: 4),
              _buildScoreBar("Accel Score", result.accelScore),
              const SizedBox(height: 4),
              _buildScoreBar("Gyro Score", result.gyroScore),
              const SizedBox(height: 4),
              _buildScoreBar("Combined", result.confidence),
            ],
            const SizedBox(height: 12),
            Text("Distance: ${(svc.distance / 1000).toStringAsFixed(2)} km"),
            Text("Avg Speed: ${svc.avgSpeedKmh.toStringAsFixed(1)} km/h"),
            Text("Max Speed: ${svc.maxSpeedKmh.toStringAsFixed(1)} km/h"),
            Text("Avg Accel StdDev: ${svc.sessionAvgAccelStdDev.toStringAsFixed(3)}"),
            Text("Avg Gyro StdDev: ${svc.sessionAvgGyroStdDev.toStringAsFixed(3)}"),
            Text("Duration: ${svc.commuteDuration.inMinutes} min"),
            Text("Samples: ${svc.tripRecorder.sampleCount}"),
            if (svc.trustResult != null) ...[
              const SizedBox(height: 12),
              _buildTrustCard(svc.trustResult!),
            ],
          ],
        ),
        actions: [
          TextButton(
            onPressed: () {
              Navigator.pop(context);
              _exportTrip('csv');
            },
            child: const Text("Export CSV"),
          ),
          TextButton(
            onPressed: () {
              Navigator.pop(context);
              _exportTrip('json');
            },
            child: const Text("Export JSON"),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text("OK"),
          ),
        ],
      ),
    );
  }

  Widget _buildTrustCard(TrustResult trust) {
    final fraudColor = trust.fraudRisk < 15
        ? Colors.green
        : trust.fraudRisk < 40
            ? Colors.orange
            : Colors.red;

    final qualityColor = switch (trust.quality) {
      TripQuality.high => Colors.green,
      TripQuality.medium => Colors.orange,
      TripQuality.low => Colors.red,
      TripQuality.insufficient => Colors.grey,
    };

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.blueGrey.shade50,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.blueGrey.shade200),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            "Trustworthiness",
            style: TextStyle(fontSize: 15, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 8),
          _buildTrustRow("Activity", "${trust.activityScore.round()}%", Colors.blue),
          const SizedBox(height: 4),
          _buildTrustRow("Confidence", "${trust.confidence.round()}%", Colors.blue),
          const SizedBox(height: 4),
          _buildTrustRow("Fraud Risk", "${trust.fraudRisk.round()}%", fraudColor),
          const SizedBox(height: 4),
          _buildTrustRow("Trip Quality", trust.qualityLabel, qualityColor),
          if (trust.flags.isNotEmpty) ...[
            const SizedBox(height: 8),
            Wrap(
              spacing: 4,
              runSpacing: 4,
              children: trust.flags
                  .map((f) => Container(
                        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                        decoration: BoxDecoration(
                          color: Colors.grey.shade200,
                          borderRadius: BorderRadius.circular(4),
                        ),
                        child: Text(f, style: const TextStyle(fontSize: 10, color: Colors.black54)),
                      ))
                  .toList(),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildTrustRow(String label, String value, Color color) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Text(label, style: const TextStyle(fontSize: 13)),
        Text(
          value,
          style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold, color: color),
        ),
      ],
    );
  }

  Widget _buildScoreBar(String label, double score) {
    final percent = (score * 100).round();
    final color = score > 0.7
        ? Colors.green
        : score > 0.4
            ? Colors.orange
            : Colors.red;

    return Row(
      children: [
        SizedBox(width: 90, child: Text(label, style: const TextStyle(fontSize: 13))),
        Expanded(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(4),
            child: LinearProgressIndicator(
              value: score,
              backgroundColor: Colors.grey.shade200,
              color: color,
              minHeight: 10,
            ),
          ),
        ),
        const SizedBox(width: 8),
        Text("$percent%", style: const TextStyle(fontSize: 13)),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final svc = _locationService;
    final live = svc.liveResult;

    return Scaffold(
      appBar: AppBar(title: const Text('getMovin')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              svc.inCommute ? "🟢 Commute Active" : "⚪ Idle",
              style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 10),
            Text(svc.tracking ? "📡 Tracking ON" : "📡 Tracking OFF"),
            const SizedBox(height: 20),
            Text(
              "Distance: ${(svc.distance / 1000).toStringAsFixed(2)} km",
              style: const TextStyle(fontSize: 18),
            ),
            const SizedBox(height: 20),
            Text("Latitude: ${svc.position?.latitude ?? '--'}"),
            Text("Longitude: ${svc.position?.longitude ?? '--'}"),
            const SizedBox(height: 20),
            Text("Speed: ${svc.currentSpeedKmh.toStringAsFixed(1)} km/h"),
            Text("Accel StdDev: ${svc.accelStdDev.toStringAsFixed(3)}"),
            Text("Gyro StdDev: ${svc.gyroStdDev.toStringAsFixed(3)}"),
            const SizedBox(height: 16),
            Text(
              "Activity: ${live.activity}",
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 8),
            _buildScoreBar("GPS", live.gpsScore),
            const SizedBox(height: 4),
            _buildScoreBar("Accel", live.accelScore),
            const SizedBox(height: 4),
            _buildScoreBar("Gyro", live.gyroScore),
            const SizedBox(height: 4),
            _buildScoreBar("Combined", live.confidence),
            const SizedBox(height: 20),
            Row(
              children: [
                const Text("Ground Truth: ", style: TextStyle(fontSize: 14)),
                const SizedBox(width: 8),
                Expanded(
                  child: DropdownButton<String>(
                    value: svc.groundTruth,
                    isExpanded: true,
                    hint: const Text("Select actual activity"),
                    items: _groundTruthOptions
                        .map((a) => DropdownMenuItem(value: a, child: Text(a)))
                        .toList(),
                    onChanged: (v) => setState(() => svc.groundTruth = v),
                  ),
                ),
                if (svc.groundTruth != null)
                  IconButton(
                    icon: const Icon(Icons.clear, size: 18),
                    onPressed: () => setState(() => svc.groundTruth = null),
                  ),
              ],
            ),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: ElevatedButton(
                onPressed: _toggleTracking,
                child: Text(
                  svc.tracking ? "Stop Tracking" : "Start Tracking",
                ),
              ),
            ),
            if (svc.finalResult != null && !svc.tracking) ...[
              const SizedBox(height: 24),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: svc.isVehicle ? Colors.red.shade50 : Colors.green.shade50,
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(
                    color: svc.isVehicle ? Colors.red.shade300 : Colors.green.shade300,
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      svc.isVehicle ? "REJECTED" : "VERIFIED",
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.bold,
                        color: svc.isVehicle ? Colors.red : Colors.green.shade700,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      svc.finalActivity,
                      style: const TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
                    ),
                    const SizedBox(height: 8),
                    _buildScoreBar("GPS", svc.finalResult!.gpsScore),
                    const SizedBox(height: 4),
                    _buildScoreBar("Accel", svc.finalResult!.accelScore),
                    const SizedBox(height: 4),
                    _buildScoreBar("Gyro", svc.finalResult!.gyroScore),
                    const SizedBox(height: 4),
                    _buildScoreBar("Combined", svc.finalResult!.confidence),
                    const SizedBox(height: 12),
                    Text("Distance: ${(svc.distance / 1000).toStringAsFixed(2)} km"),
                    Text("Avg Speed: ${svc.avgSpeedKmh.toStringAsFixed(1)} km/h"),
                    Text("Max Speed: ${svc.maxSpeedKmh.toStringAsFixed(1)} km/h"),
                    Text("Duration: ${svc.commuteDuration.inMinutes} min"),
                  ],
                ),
              ),
              if (svc.trustResult != null) ...[
                const SizedBox(height: 12),
                _buildTrustCard(svc.trustResult!),
              ],
              const SizedBox(height: 12),
              Row(
                children: [
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: () => _exportTrip('csv'),
                      icon: const Icon(Icons.table_chart, size: 18),
                      label: const Text("CSV"),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: OutlinedButton.icon(
                      onPressed: () => _exportTrip('json'),
                      icon: const Icon(Icons.data_object, size: 18),
                      label: const Text("JSON"),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              SizedBox(
                width: double.infinity,
                child: OutlinedButton(
                  onPressed: () => _locationService.reset(),
                  child: const Text("Reset"),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
