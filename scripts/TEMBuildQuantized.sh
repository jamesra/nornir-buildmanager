#!/usr/bin/env bash
# TEMBuildQuantized.sh
#
# The mosaic build for crushed sections: noise-step codes in the Quantized filter (the ImportIDoc / ImportMRC
# default, i.e. without -NoCrush). Sections without Quantized (legacy sections, in Raw8) are skipped;
# TEMBuildLegacy.sh builds those. TEMBuild.sh runs this script.
# Assumes the volume is already imported (VolumeData.xml present), without -CameraBpp.
#
# The mosaic is built and assembled on Quantized. AdjustAssembledContrast then writes the Leveled filter from the
# assembled Quantized images (8-bit, mapped linearly over the display range CrushDisplayMin/Max the import recorded),
# so TEMAlign reads Leveled images for crushed and legacy sections alike. Leveled has no tiles in crushed sections.
#
# Differences from TEMBuildLegacy.sh:
#   Prune/Mosaic     read Quantized instead of Raw8 / Leveled (NCC is insensitive to the code scale)
#   Histogram, AdjustContrast   not run; the import stores the code histogram and display range
#   Assemble         -Filters Quantized
#   AdjustAssembledContrast     Quantized assembled images -> Leveled assembled images, same -Downsample levels
#   BuildTilePyramids           Quantized tile level 32, before CreateVikingXML: TEMAlign's registered Assemble
#                    -Downsample 32 reads it. Assemble builds only the tile level of its finest -Downsample (16) and
#                    shrinks the assembled image for 32, so without this step TEMAlign added level 032 and the next
#                    Mosaic.VikingXML listed it. Legacy Leveled has every level (AdjustContrast builds the pyramid).
#   Prune            -DefaultThreshold 400 instead of 10.0 (James, 2026-11-16). Crushed scores are in noise steps
#                    (level-1 codes, one per noise step, whatever level is scored; PruneObj.CrushedScoreUnits,
#                    Level1NoiseSteps since 2026-12-03), not the legacy 8-bit scale. On 7 RC3
#                    sections blank, resin and fold tiles scored 130-510 and full tissue at least 686; 400 keeps
#                    the low-contrast tissue of 1005 (median 579).
#
# Prompts for a volume folder (or accept $1 / VOLUME_DIR).
#
# Usage:
#   ./TEMBuildQuantized.sh
#   ./TEMBuildQuantized.sh /storage4/MyVolume
#   VOLUME_DIR=/storage4/MyVolume ./TEMBuildQuantized.sh
#   ./TEMBuildQuantized.sh /storage4/MyVolume -start-at Mosaic
#   ./TEMBuildQuantized.sh /storage4/MyVolume -Sections 696 -start-at Mosaic
#
# -Sections <list> (e.g. 696 or 1,3,5-7) builds only those sections: it is passed to every step of the chain.
# CreateVikingXML and MosaicReport accept it and still cover the whole volume.
# The other arguments after the volume folder are passed to nornir-build as global options,
# e.g. -start-at / -stop-after to run part of the chain (step number, Name#k, or a
# Name that occurs once).
#
# Environment (optional overrides; defaults match TEMBuildLegacy.sh):
#   NORNIR_HEADLESS, PYTHONUNBUFFERED, NORNIR_MQTT_* ,
#   NORNIR_COMPUTATIONAL_LIBRARY (default: cupy when a GPU is usable, else numpy),
#   NORNIR_BUILD_PYTHON (python executable; default: python3 then python)

set -euo pipefail

# shellcheck source=_nornir_tem_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_nornir_tem_common.sh"
preprocess_script_args "$@"
set -- ${TEM_ARGS[@]+"${TEM_ARGS[@]}"}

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

# Use -m nornir_buildmanager (not .build) to avoid runpy RuntimeWarning from package __init__ importing build.
exec "$PYTHON" -Xfrozen_modules=off -m nornir_buildmanager \
  -debug -computational_library "$COMP_LIB" "$@" \
  "$VOLUME_DIR" \
  Prune -InputFilter Quantized -Downsample 4 -Channels TEM -DefaultThreshold 400 ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then Mosaic -InputFilter Quantized -RegistrationDownsample 4 -InputTransform Prune -OutputTransform Grid -Channels TEM ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then Assemble -Channels TEM -Filters Quantized -Downsample 16,32 -NoInterlace -Transform Grid ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then AdjustAssembledContrast -InputFilter Quantized -OutputFilter Leveled -Downsample 16,32 -Channels TEM ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then AssembleTiles -Filters Quantized -Transform Grid -Channels TEM -Shape 512,512 ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then MosaicReport -PruneFilter Quantized -ContrastFilter Quantized -AssembleFilter Leveled -AssembleDownsample 16 -Output MosaicReport ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then BuildTilePyramids -Channels TEM -Filters Quantized -Downsample 32 ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"} \
  --then CreateVikingXML -OutputFile Mosaic ${SECTIONS_ARGS[@]+"${SECTIONS_ARGS[@]}"}
