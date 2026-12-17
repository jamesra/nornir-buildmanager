#!/usr/bin/env bash
# CMPIntoTEMAlign.sh
#
# Linux equivalent of CMPIntoTEMAlign.cmd: registers CMP sections into a TEM volume that TEMAlign has aligned.
# TEMAlign builds the volume from Grid16 and SliceToVolume chains the pairs in FinalStosMap, so each CMP section's
# .stos is added to the CMP16 group (copied into Grid16) and its pair is added to FinalStosMap. The rest is
# TEMAlign's chain from SliceToVolume, so the CMP sections are composed as the TEM sections are.
# TEMAlign registers only TEM sections and keeps the CMP pairs in FinalStosMap (its RefineSectionAlignment warns
# "No transform found" for them). Run this script again from CopyStosGroup after every TEMAlign
# (-start-at CopyStosGroup), so the CMP sections are composed onto the new TEM transforms; AddStos and
# AddToStosMap need not be repeated.
#
# Run it in two parts, adding the .stos files and pairs in between:
#   ./CMPIntoTEMAlign.sh /storage4/MyVolume -stop-after CreateStosGroup
#   For each CMP section; the .stos must register the CMP image onto the TEM section's Leveled image at
#   downsample 16 (AddStos rescales the mapped side from -MappedDownsample):
#     nornir-build AddStos /storage4/MyVolume -File <path> -Block TEM -StosGroup CMP -ControlSection #### \
#       -ControlChannel TEM -ControlFilter Leveled -ControlDownsample 16 -MappedSection #### -MappedChannel ## \
#       -MappedFilter ShadingCorrected -MappedDownsample 1 -Type Grid
#     nornir-build AddToStosMap /storage4/MyVolume -Name FinalStosMap -ControlSection #### -MappedSection ####
#   ./CMPIntoTEMAlign.sh /storage4/MyVolume -start-at CopyStosGroup
#
# Prompts for a volume folder (or accept $1 / VOLUME_DIR).
#
# Usage:
#   ./CMPIntoTEMAlign.sh
#   ./CMPIntoTEMAlign.sh /storage4/MyVolume
#   VOLUME_DIR=/storage4/MyVolume ./CMPIntoTEMAlign.sh
#   ./CMPIntoTEMAlign.sh /storage4/MyVolume -start-at CopyStosGroup
#
# Arguments after the volume folder are passed to nornir-build as global options,
# e.g. -start-at / -stop-after to run part of the chain (step number, Name#k, or a
# Name that occurs once).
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

# First argument is the volume folder unless it is an option; the rest are global
# nornir-build options (e.g. -start-at 2 -stop-after 9).
VOLUME_ARG=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  VOLUME_ARG="$1"
  shift
fi
VOLUME_DIR="$(resolve_volume_dir "$VOLUME_ARG")"
PYTHON="$(resolve_python)"
COMP_LIB="${NORNIR_COMPUTATIONAL_LIBRARY:-$(default_computational_library "$PYTHON")}"
export_nornir_tem_env

echo "Volume folder : $VOLUME_DIR"
echo "Python        : $PYTHON"
echo "Compute lib   : $COMP_LIB"
echo "Options       : ${*:-(none)}"
echo

# Same steps as CMPIntoTEMAlign.cmd.
# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" "$@" \
  "$VOLUME_DIR" \
  CreateStosGroup -StosGroup CMP -Downsample 16 \
  --then CopyStosGroup -InputGroup CMP -OutputGroup Grid -Downsample 16 \
  --then SliceToVolume -Downsample 16 -InputGroup Grid -OutputGroup SliceToVolume -NoLinearBlend \
  --then ScaleVolumeTransforms -InputGroup SliceToVolume -InputDownsample 16 -OutputDownsample 1 \
  --then LinearizeVolume -InputGroup SliceToVolume -InputDownsample 1 -OutputGroup SliceToVolumeLinear -min_blend 0.005 -max_blend 0.05 -travel_limit 512 -reblend_iterations 8 -reblend_tolerance 0.5 \
  --then CreateVikingXML -Output SliceToVolume -StosGroup SliceToVolume1 -StosGroup SliceToVolumeLinear1 -StosMap SliceToVolume
