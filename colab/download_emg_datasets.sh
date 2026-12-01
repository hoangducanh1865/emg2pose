#!/usr/bin/env bash
# Download extra sEMG gesture datasets into MyDrive/it/fpt/work/data/datasets/<name>.
#   ninapro_db5 : NinaPro DB5 preprocessed, 10 subjects (https://ninapro.hevs.ch/files/DB5_Preproc/)
#   epn612      : EMG-EPN-612 v2.1 (https://zenodo.org/records/4421500)
#   uci_emg     : UCI "EMG Data for Gestures" (https://archive.ics.uci.edu/dataset/481)
# Zips are fetched to local disk, verified, then extracted to Drive. Re-running skips finished datasets.
# Usage: bash download_emg_datasets.sh [ninapro_db5 epn612 uci_emg]
set -euo pipefail

OUT=/content/drive/MyDrive/it/fpt/work/data/datasets
TMP=/content/dl
mkdir -p "$OUT" "$TMP"

fetch() {  # url dest
  curl -fL --retry 5 --retry-delay 10 -C - -o "$2" "$1"
}

done_mark() { [ -f "$OUT/$1/.download_complete" ]; }
mark_done() { date -u +%FT%TZ > "$OUT/$1/.download_complete"; echo "[$1] done: $(du -sh "$OUT/$1" | cut -f1)"; }

ninapro_db5() {
  local n=ninapro_db5 base=https://ninapro.hevs.ch/files/DB5_Preproc
  done_mark $n && { echo "[$n] already complete"; return; }
  mkdir -p "$OUT/$n" "$TMP/$n"
  for i in $(seq 1 10); do
    fetch "$base/s$i.zip" "$TMP/$n/s$i.zip"
    unzip -tq "$TMP/$n/s$i.zip"
    unzip -oq "$TMP/$n/s$i.zip" -d "$OUT/$n"
  done
  mark_done $n
}

epn612() {
  local n=epn612 md5=98bd3c315efab607cc54b2ed2f8f3ada
  local url="https://zenodo.org/api/records/4421500/files/EMG-EPN612%20Dataset.zip/content"
  done_mark $n && { echo "[$n] already complete"; return; }
  mkdir -p "$OUT/$n" "$TMP/$n"
  fetch "$url" "$TMP/$n/epn612.zip"
  echo "$md5  $TMP/$n/epn612.zip" | md5sum -c -
  unzip -oq "$TMP/$n/epn612.zip" -d "$OUT/$n"
  mark_done $n
}

uci_emg() {
  local n=uci_emg url="https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"
  done_mark $n && { echo "[$n] already complete"; return; }
  mkdir -p "$OUT/$n" "$TMP/$n"
  fetch "$url" "$TMP/$n/uci_emg.zip"
  unzip -tq "$TMP/$n/uci_emg.zip"
  unzip -oq "$TMP/$n/uci_emg.zip" -d "$OUT/$n"
  mark_done $n
}

for d in "${@:-ninapro_db5 uci_emg epn612}"; do
  for x in $d; do "$x"; done
done
