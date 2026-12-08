#!/usr/bin/env bash
# TEMImport.sh
#
# Import SerialEM .idoc trees into a volume (ImportIDoc only).
#
# Prompts for:
#   1) Output folder for the new volume (VolumeData.xml root)
#   2) Import folder containing SerialEM .idoc trees
#
# Usage:
#   ./TEMImport.sh
#   ./TEMImport.sh /storage4/MyVolume /data/idoc
#   IMPORT_DIR=/data/idoc VOLUME_DIR=/storage4/MyVolume ./TEMImport.sh
#   ./TEMImport.sh /storage4/MyVolume /data/idoc -no-delete
#   ./TEMImport.sh /storage4/MyVolume /data/idoc -NoCrush -CameraBpp 14 -Sections 1-10
#
# Arguments after the volume and import folders: nornir-build global options (-debug, -verbose,
# -lowpriority/-lp, -no-delete, -computational_library, -start-at, -stop-after) go to nornir-build;
# everything else (-NoCrush, -CrushK, -CameraBpp, -Sections, ...) goes to ImportIDoc.
#
# Environment (optional overrides; defaults match launch configs):
#   NORNIR_HEADLESS, PYTHONUNBUFFERED, NORNIR_MQTT_* ,
#   NORNIR_COMPUTATIONAL_LIBRARY (default: cupy when a GPU is usable, else numpy),
#   NORNIR_BUILD_PYTHON (python executable; default: python3 then python)

set -euo pipefail

# shellcheck source=_nornir_tem_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_nornir_tem_common.sh"
preprocess_script_args "$@"
set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}

# First two arguments are the volume and import (capture) folders unless they are options;
# the rest are split below into nornir-build global options and ImportIDoc options.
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

# nornir-build's own flags (build.py _ROOT_FLAGS_NO_VALUE / _ROOT_FLAGS_WITH_VALUE) must come before the volume;
# ImportIDoc's options (-NoCrush, -CrushK, -Sections, ...) must come after it, or nornir-build rejects them.
GLOBAL_OPTS=()
IMPORT_OPTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -debug|-verbose|-lowpriority|-lp|-no-delete)
      GLOBAL_OPTS+=("$1")
      shift
      ;;
    -computational_library|-start-at|-stop-after)
      GLOBAL_OPTS+=("$1")
      shift
      if [[ $# -gt 0 ]]; then
        GLOBAL_OPTS+=("$1")
        shift
      fi
      ;;
    *)
      IMPORT_OPTS+=("$1")
      shift
      ;;
  esac
done

PYTHON="$(resolve_python)"
COMP_LIB="${NORNIR_COMPUTATIONAL_LIBRARY:-$(default_computational_library "$PYTHON")}"
export_nornir_tem_env

echo "Import folder : $IMPORT_DIR"
echo "Volume folder : $VOLUME_DIR"
echo "Python        : $PYTHON"
echo "Compute lib   : $COMP_LIB"
echo "Options       : ${GLOBAL_OPTS[*]:-(none)}"
echo "Import options: ${IMPORT_OPTS[*]:-(none)}"
echo

# ImportDir is a positional argparse arg — pass the path alone (not ImportDir=...).
# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" ${GLOBAL_OPTS[@]+"${GLOBAL_OPTS[@]}"} \
  "$VOLUME_DIR" \
  ImportIDoc "${IMPORT_DIR}" ${IMPORT_OPTS[@]+"${IMPORT_OPTS[@]}"}
