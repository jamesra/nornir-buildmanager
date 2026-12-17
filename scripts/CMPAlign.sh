#!/usr/bin/env bash
# CMPAlign.sh
#
# Linux equivalent of CMPAlign.cmd: aligns the sections of a CMP (light-microscopy) volume to each other and
# assembles the registered channels. Assumes CMPBuild.sh has built the mosaics (LeveledShadingCorrected / Grid).
#
# Prompts for a volume folder (or accept $1 / VOLUME_DIR).
#
# Usage:
#   ./CMPAlign.sh
#   ./CMPAlign.sh /storage4/MyVolume
#   VOLUME_DIR=/storage4/MyVolume ./CMPAlign.sh
#   ./CMPAlign.sh /storage4/MyVolume -start-at SliceToVolume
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

# Same steps as CMPAlign.cmd.
# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" "$@" \
  "$VOLUME_DIR" \
  Assemble -Filters LeveledShadingCorrected -Downsample 2 -NoInterlace -Transform Grid \
  --then CreateBlobFilter -InputFilter LeveledShadingCorrected -OutputFilter Blob -Downsample 2,4,8 -Radius 7 -Median 5 -Max 3 \
  --then AlignSections -Downsample 8 -Filters Blob -OutputStosMap PotentialRegistrationChain \
  --then AssembleStosOverlays -StosGroup StosBrute -Downsample 8 -StosMap PotentialRegistrationChain \
  --then SelectBestRegistrationChain -StosGroup StosBrute -Downsample 8 -InputStosMap PotentialRegistrationChain -OutputStosMap FinalStosMap \
  --then RefineSectionAlignment -Filters LeveledShadingCorrected -InputGroup StosBrute -InputDownsample 8 -OutputGroup Grid -OutputDownsample 8 \
  --then RefineSectionAlignment -Filters LeveledShadingCorrected -InputGroup Grid -InputDownsample 8 -OutputGroup Grid -OutputDownsample 2 \
  --then SliceToVolume -Downsample 2 -InputGroup Grid -OutputGroup SliceToVolume -min_blend 0.05 -travel_limit 512 -reblend_iterations 8 -reblend_tolerance 0.5 \
  --then ScaleVolumeTransforms -InputGroup SliceToVolume -InputDownsample 2 -OutputDownsample 1 \
  --then MosaicToVolume -InputTransform Grid -OutputTransform ChannelToVolume \
  --then Assemble -ChannelPrefix Registered_ -Filters ShadingCorrected -Downsample 1 -NoInterlace -Transform ChannelToVolume -Channels '(?!Registered)' \
  --then ExportImages -Channels Registered -Filters ShadingCorrected -Downsample 1 -Output "${VOLUME_DIR}_Registered"
