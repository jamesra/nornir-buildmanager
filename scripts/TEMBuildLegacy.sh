#!/usr/bin/env bash
# TEMBuildLegacy.sh
#
# The mosaic build for legacy sections: contrast-stretched tiles in Raw8 (imports with -NoCrush and imports made
# before crushing). Sections without Raw8 (crushed sections, in Quantized) are skipped; TEMBuild.sh builds those.
# Linux equivalent of the VS Code launch config
# "TEM Build: full sequence (sequential)".
# Assumes the volume is already imported (VolumeData.xml present).
#
# Prompts for a volume folder (or accept $1 / VOLUME_DIR).
#
# Usage:
#   ./TEMBuildLegacy.sh
#   ./TEMBuildLegacy.sh /storage4/MyVolume
#   VOLUME_DIR=/storage4/MyVolume ./TEMBuildLegacy.sh
#   ./TEMBuildLegacy.sh /storage4/MyVolume -start-at Mosaic
#   ./TEMBuildLegacy.sh /storage4/MyVolume -Sections 696 -start-at Mosaic
#
# -Sections <list> (e.g. 696 or 1,3,5-7) builds only those sections: it is passed to every step of the chain.
# CreateVikingXML and MosaicReport accept it and still cover the whole volume.
# The other arguments after the volume folder are passed to nornir-build as global options,
# e.g. -start-at / -stop-after to run part of the chain (step number, Name#k, or a
# Name that occurs once).
#
# Environment (optional overrides; defaults match the launch config):
#   NORNIR_HEADLESS, PYTHONUNBUFFERED, NORNIR_MQTT_* ,
#   NORNIR_COMPUTATIONAL_LIBRARY (default: cupy when a GPU is usable, else numpy),
#   NORNIR_BUILD_PYTHON (python executable; default: python3 then python)

set -euo pipefail

# shellcheck source=_nornir_tem_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_nornir_tem_common.sh"
preprocess_script_args "$@"
set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}

# First argument is the volume folder unless it is an option; -Sections goes to every step, the rest are global
# nornir-build options (e.g. -start-at 2 -stop-after 9).
VOLUME_ARG=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  VOLUME_ARG="$1"
  shift
fi
split_sections_args "$@"
set -- ${OTHER_ARGS[@]+"${OTHER_ARGS[@]}"}
VOLUME_DIR="$(resolve_volume_dir "$VOLUME_ARG")"
PYTHON="$(resolve_python)"
COMP_LIB="${NORNIR_COMPUTATIONAL_LIBRARY:-$(default_computational_library "$PYTHON")}"
export_nornir_tem_env

echo "Volume folder : $VOLUME_DIR"
echo "Python        : $PYTHON"
echo "Compute lib   : $COMP_LIB"
echo "Sections      : ${SECTIONS_ARGS[*]:-(all)}"
echo "Options       : ${*:-(none)}"
echo

# Same sequential chain as launch.json "TEM Build: full sequence (sequential)".
# Volume path is first positional (legacy launch order); build reorders to subcommand-first.
# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" "$@" \
  "$VOLUME_DIR" \
  Prune -InputFilter Raw8 -Downsample 4 -Channels TEM -DefaultThreshold 10.0 ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then Histogram -Filters Raw8 -InputTransform Prune -Downsample 4 -Channels TEM ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then AdjustContrast -InputFilter Raw8 -OutputFilter Leveled -InputTransform Prune -Channels TEM ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then Mosaic -InputFilter Leveled -RegistrationDownsample 4 -InputTransform Prune -OutputTransform Grid -Channels TEM ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then Assemble -Channels TEM -Filters Leveled -Downsample 8,16,32 -NoInterlace -Transform Grid ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then MosaicReport -PruneFilter Raw8 -ContrastFilter Raw8 -AssembleFilter Leveled -AssembleDownsample 16 -Output MosaicReport ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then CreateVikingXML -OutputFile Mosaic ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"}
