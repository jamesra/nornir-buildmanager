#!/usr/bin/env bash
# TEMBuild-import.sh
#
# Imports SerialEM .idoc trees with TEMImport.sh (crushed, into Quantized), then builds every section's mosaic
# with TEMBuild.sh. Sections imported with -NoCrush (Raw8) need TEMBuildLegacy.sh instead.
#
# Prompts for:
#   1) Output folder for the new volume (VolumeData.xml root)
#   2) Import folder containing SerialEM .idoc trees
#
# Usage:
#   ./TEMBuild-import.sh
#   ./TEMBuild-import.sh /storage4/MyVolume /data/idoc
#   IMPORT_DIR=/data/idoc VOLUME_DIR=/storage4/MyVolume ./TEMBuild-import.sh
#   ./TEMBuild-import.sh /storage4/MyVolume /data/idoc -start-at Mosaic
#   ./TEMBuild-import.sh /storage4/MyVolume /data/idoc -Sections 696
#
# -Sections <list> after the two folders goes to the import and to TEMBuild.sh, so only those sections are
# imported and built. The other arguments are passed to TEMBuild.sh (not to the import) as nornir-build
# global options, e.g. -start-at / -stop-after; see TEMBuild.sh.
#
# Environment (optional overrides):
#   NORNIR_HEADLESS, PYTHONUNBUFFERED, NORNIR_MQTT_* ,
#   NORNIR_COMPUTATIONAL_LIBRARY (default: cupy when a GPU is usable, else numpy),
#   NORNIR_BUILD_PYTHON (python executable; default: python3 then python)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_nornir_tem_common.sh
source "$SCRIPT_DIR/_nornir_tem_common.sh"
preprocess_script_args "$@"
set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}

# First two arguments are the volume and import (capture) folders unless they are options;
# the rest are passed to TEMBuild.sh (e.g. -start-at Mosaic), and -Sections to the import as well.
IMPORT_DIR="${IMPORT_DIR:-}"
VOLUME_DIR="${VOLUME_DIR:-}"
FIRST_DIR=""
SECOND_DIR=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  FIRST_DIR="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
  SECOND_DIR="$1"
  shift
fi
volume_then_capture "$FIRST_DIR" "$SECOND_DIR"

if [[ -z "$VOLUME_DIR" ]]; then
  VOLUME_DIR="$(prompt_path "Output volume folder")"
fi
if [[ -z "$IMPORT_DIR" ]]; then
  IMPORT_DIR="$(prompt_path "Import folder (SerialEM .idoc root)")"
fi

if [[ -z "$IMPORT_DIR" || -z "$VOLUME_DIR" ]]; then
  echo "error: import folder and output volume folder are required" >&2
  exit 1
fi

require_existing_dir "import folder" "$IMPORT_DIR"
mkdir -p "$VOLUME_DIR"

split_sections_args "$@"
bash "$(tem_script "$SCRIPT_DIR" TEMImport)" "$VOLUME_DIR" "$IMPORT_DIR" ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"}
exec bash "$(tem_script "$SCRIPT_DIR" TEMBuild)" "$VOLUME_DIR" "$@"
