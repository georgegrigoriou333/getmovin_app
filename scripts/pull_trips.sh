#!/bin/bash
# Pull trip CSV/JSON files from Android emulator to laptop
# Usage: bash scripts/pull_trips.sh [output_dir]

PACKAGE="com.example.getmovin_app"
OUTPUT_DIR="${1:-./trip_data}"

mkdir -p "$OUTPUT_DIR"

echo "Pulling trip files from emulator..."

# List files in the app's documents directory
FILES=$(adb shell run-as "$PACKAGE" ls files/getmovin_trips/ 2>/dev/null)

if [ -z "$FILES" ]; then
  echo "No trip files found."
  exit 0
fi

COUNT=0
for FILE in $FILES; do
  # Copy from app-private storage to sdcard, then pull
  adb shell run-as "$PACKAGE" cat "files/getmovin_trips/$FILE" > "$OUTPUT_DIR/$FILE"
  echo "  -> $OUTPUT_DIR/$FILE"
  COUNT=$((COUNT + 1))
done

echo "Done. Pulled $COUNT file(s) to $OUTPUT_DIR/"
