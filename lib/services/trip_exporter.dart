import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';

import 'trip_recorder.dart';
import 'trust_scorer.dart';

class TripExporter {
  static Future<String> _tripsDir() async {
    final dir = await getApplicationDocumentsDirectory();
    final tripsDir = Directory('${dir.path}/getmovin_trips');
    if (!await tripsDir.exists()) {
      await tripsDir.create(recursive: true);
    }
    return tripsDir.path;
  }

  static String _fileTimestamp(DateTime dt) =>
      '${dt.year}'
      '${dt.month.toString().padLeft(2, '0')}'
      '${dt.day.toString().padLeft(2, '0')}'
      '_'
      '${dt.hour.toString().padLeft(2, '0')}'
      '${dt.minute.toString().padLeft(2, '0')}'
      '${dt.second.toString().padLeft(2, '0')}';

  static Future<String> exportCsv({
    required List<TripSample> samples,
    required TripMetadata metadata,
    TrustResult? trust,
  }) async {
    final dir = await _tripsDir();
    final ts = _fileTimestamp(metadata.startTime);
    final path = '$dir/trip_$ts.csv';

    final buffer = StringBuffer();

    // Metadata as comment header
    buffer.writeln(metadata.toCsvComment());
    if (trust != null) {
      buffer.writeln('# activity_score=${trust.activityScore.toStringAsFixed(1)}');
      buffer.writeln('# confidence=${trust.confidence.toStringAsFixed(1)}');
      buffer.writeln('# fraud_risk=${trust.fraudRisk.toStringAsFixed(1)}');
      buffer.writeln('# trip_quality=${trust.qualityLabel}');
      if (trust.flags.isNotEmpty) {
        buffer.writeln('# flags=${trust.flags.join(";")}');
      }
    }
    buffer.writeln(TripSample.csvHeader);

    for (final s in samples) {
      buffer.writeln(s.toCsvRow());
    }

    await File(path).writeAsString(buffer.toString());
    return path;
  }

  static Future<String> exportJson({
    required List<TripSample> samples,
    required TripMetadata metadata,
    TrustResult? trust,
  }) async {
    final dir = await _tripsDir();
    final ts = _fileTimestamp(metadata.startTime);
    final path = '$dir/trip_$ts.json';

    final data = {
      'metadata': metadata.toJson(),
      if (trust != null) 'trust': trust.toJson(),
      'samples': samples.map((s) => s.toJson()).toList(),
    };

    final json = const JsonEncoder.withIndent('  ').convert(data);
    await File(path).writeAsString(json);
    return path;
  }
}
