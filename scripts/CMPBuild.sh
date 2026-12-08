#!/usr/bin/env bash
# CMPBuild.sh
#
# Linux equivalent of CMPBuild.cmd: imports a folder of PMG light-microscopy (CMP) captures into a volume and
# builds their mosaics. Every channel except DAPI, TEM and SEM (any case) is shade-corrected as brightfield.
#
# Prompts for:
#   1) Volume folder (created if missing)
#   2) PMG folder to import
#   3) Pixel size in nm (ImportPMG -Scale)
#
# Usage:
#   ./CMPBuild.sh
#   ./CMPBuild.sh /storage4/MyVolume /data/pmg 100
#   VOLUME_DIR=/storage4/MyVolume IMPORT_DIR=/data/pmg ./CMPBuild.sh
#   ./CMPBuild.sh /storage4/MyVolume /data/pmg 100 -start-at Mosaic
#
# Arguments after the volume folder, PMG folder and pixel size are passed to nornir-build as global options,
# e.g. -start-at / -stop-after to run part of the chain (step number, Name#k, or a Name that occurs once).
#
# Environment (optional overrides):
#   NORNIR_HEADLESS, PYTHONUNBUFFERED, NORNIR_MQTT_* ,
#   NORNIR_COMPUTATIONAL_LIBRARY (default: cupy when a GPU is usable, else numpy),
#   NORNIR_BUILD_PYTHON (python executable; default: python3 then python)

set -euo pipefail

# shellcheck source=_nornir_tem_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_nornir_tem_common.sh"
preprocess_script_args "$@"
set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}

# The first three arguments are the volume folder, PMG folder and pixel size unless they are options; the rest are
# global nornir-build options.
VOLUME_DIR="${VOLUME_DIR:-}"
IMPORT_DIR="${IMPORT_DIR:-}"
SCALE_NM=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  VOLUME_DIR="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
  IMPORT_DIR="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != -* ]]; then
  SCALE_NM="$1"
  shift
fi

if [[ -z "$VOLUME_DIR" ]]; then
  VOLUME_DIR="$(prompt_path "Volume folder")"
fi
if [[ -z "$IMPORT_DIR" ]]; then
  IMPORT_DIR="$(prompt_path "PMG folder")"
fi
if [[ -z "$SCALE_NM" ]]; then
  read -r -p "Pixel size in nm: " SCALE_NM
fi

if [[ -z "$VOLUME_DIR" || -z "$SCALE_NM" ]]; then
  echo "error: volume folder and pixel size are required" >&2
  exit 1
fi

require_existing_dir "PMG folder" "$IMPORT_DIR"
mkdir -p "$VOLUME_DIR"

PYTHON="$(resolve_python)"
COMP_LIB="${NORNIR_COMPUTATIONAL_LIBRARY:-$(default_computational_library "$PYTHON")}"
export_nornir_tem_env

echo "Volume folder : $VOLUME_DIR"
echo "PMG folder    : $IMPORT_DIR"
echo "Pixel size nm : $SCALE_NM"
echo "Python        : $PYTHON"
echo "Compute lib   : $COMP_LIB"
echo "Options       : ${*:-(none)}"
echo

# Same steps as CMPBuild.cmd. Darkfield DAPI channels are not built; CMPBuild.cmd keeps the command, commented out:
#   ShadeCorrect -Channels '(?i:DAPI$)' -Filters Raw8 -OutputFilter ShadingCorrected -Correction darkfield
# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" "$@" \
  "$VOLUME_DIR" \
  ImportPMG "$IMPORT_DIR" -Scale "$SCALE_NM" \
  --then ShadeCorrect -Channels '(?!(?i:DAPI|TEM|SEM)$)' -Filters Raw8 -OutputFilter ShadingCorrected -Correction brightfield \
  --then Prune -Channels '(?!(?i:DAPI|TEM|SEM)$)' -InputFilter ShadingCorrected -Downsample 2 -DefaultThreshold 1.0 \
  --then Histogram -Channels '(?!(?i:DAPI|TEM|SEM)$)' -Filters ShadingCorrected -InputTransform Prune -Downsample 2 \
  --then AdjustContrast -Channels '(?!(?i:DAPI|TEM|SEM)$)' -InputFilter ShadingCorrected -OutputFilter LeveledShadingCorrected -InputTransform Prune -Gamma 1 \
  --then Mosaic -Channels '(?!(?i:DAPI|TEM|SEM)$)' -InputFilter LeveledShadingCorrected -RegistrationDownsample 2 -InputTransform Prune -OutputTransform Grid \
  --then Assemble -Channels '(?!(?i:DAPI|TEM|SEM)$)' -Filters ShadingCorrected -Downsample 1 -NoInterlace -Transform Grid \
  --then ExportImages -Filters ShadingCorrected -Downsample 1 -Output "${VOLUME_DIR}_Mosaic" \
  --then MosaicReport -PruneFilter ShadingCorrected -ContrastFilter Raw8 -AssembleFilter ShadingCorrected -AssembleDownsample 1 -Output ImageReport
