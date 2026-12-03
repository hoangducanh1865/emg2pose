#!/usr/bin/env bash
# Download extra sEMG gesture datasets into MyDrive/it/fpt/work/data/datasets/<name>.
#   ninapro_db5 : NinaPro DB5 preprocessed, 10 subjects (https://ninapro.hevs.ch/files/DB5_Preproc/)
#   epn612      : EMG-EPN-612 v2.1 (https://zenodo.org/records/4421500)
#   uci_emg     : UCI "EMG Data for Gestures" (https://archive.ics.uci.edu/dataset/481)
#   ninapro_db8 : NinaPro DB8, 12 subjects x 3 acquisitions, 2 kHz (https://ninapro.hevs.ch/files/DB8/) — TinyMyo DB8
#   gaddy_silent_speech : Gaddy & Klein silent-speech EMG (https://zenodo.org/records/4064409) — TinyMyo EMG-to-text
#   tinymyo_ckpt : TinyMyo weights (huggingface.co/PulpBio/TinyMyo) -> work/data/tinymyo/checkpoints, plus KenLM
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

ninapro_db8() {  # .mat files are written straight to Drive (no unzip), throttled
  local n=ninapro_db8 base=https://ninapro.hevs.ch/files/DB8
  done_mark $n && { echo "[$n] already complete"; return; }
  mkdir -p "$OUT/$n"
  for i in $(seq 1 12); do for a in 1 2 3; do
    f=S${i}_E1_A${a}.mat
    size=$(curl -sfIL "$base/$f" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
    [ -f "$OUT/$n/$f" ] && [ "$(stat -c %s "$OUT/$n/$f")" = "$size" ] && continue
    curl -fL --retry 5 --retry-delay 10 --limit-rate 40M -o "$OUT/$n/$f.part" "$base/$f"
    [ "$(stat -c %s "$OUT/$n/$f.part")" = "$size" ] && mv "$OUT/$n/$f.part" "$OUT/$n/$f"
    echo "[$n] $f $(du -h "$OUT/$n/$f" | cut -f1)"
  done; done
  mark_done $n
}

gaddy_silent_speech() {
  local n=gaddy_silent_speech md5=7f97d2182b896652999b1b2d0c69fd7b
  done_mark $n && { echo "[$n] already complete"; return; }
  mkdir -p "$OUT/$n" "$TMP/$n"
  local url
  url=$(curl -sfL -A "dataset-downloader/1.0" https://zenodo.org/api/records/4064409 | python3 -c \
    "import json,sys; print([f['links']['self'] for f in json.load(sys.stdin)['files'] if f['key']=='emg_data.tar.gz'][0])")
  fetch "$url" "$TMP/$n/emg_data.tar.gz"
  echo "$md5  $TMP/$n/emg_data.tar.gz" | md5sum -c -
  tar -xzf "$TMP/$n/emg_data.tar.gz" -C "$OUT/$n"
  rm -f "$TMP/$n/emg_data.tar.gz"
  mark_done $n
}

tinymyo_ckpt() {  # all TinyMyo weights at a pinned revision + the KenLM 4-gram used by the EMG-to-text decoder
  local d=$OUT/../tinymyo/checkpoints rev=bc14906a46f74e77d44a14062e696bbb4bf72ae5
  mkdir -p "$d"
  python3 -c "from huggingface_hub import snapshot_download as s; s('PulpBio/TinyMyo', revision='$rev', local_dir='$d')"
  local lm=$OUT/../tinymyo/KenLM
  if [ ! -f "$lm/.download_complete" ]; then
    mkdir -p "$lm"
    # same file as silent_speech/download_kenlm.py (torchaudio's librispeech-4-gram), fetched directly
    fetch https://download.pytorch.org/torchaudio/decoder-assets/librispeech-4-gram/lm.bin "$lm/lm.bin"
    date -u +%FT%TZ > "$lm/.download_complete"
  fi
  du -sh "$d" "$lm"
}

for d in "${@:-ninapro_db5 uci_emg epn612}"; do
  for x in $d; do "$x"; done
done
