rem TEMBuildQuantized.cmd <volume> [-Sections <list>]: -Sections builds only those sections; every step gets it, and
rem CreateVikingXML and MosaicReport still cover the whole volume. Quote a list with commas: -Sections "1,3,5-7".
setlocal
set "SECTIONS_ARG="
if /I "%~2"=="-Sections" set "SECTIONS_ARG=-Sections %~3"
title Prune
nornir-build %1 Prune -InputFilter Quantized -Downsample 4 -Channels TEM -DefaultThreshold 400 %SECTIONS_ARG%
title Mosaic
nornir-build %1 Mosaic -InputFilter Quantized -RegistrationDownsample 4 -InputTransform Prune -OutputTransform Grid -Channels TEM %SECTIONS_ARG%
title Assemble
nornir-build %1 Assemble -Channels TEM -Filters Quantized -Downsample 16,32 -NoInterlace -Transform Grid %SECTIONS_ARG%
title AdjustAssembledContrast
nornir-build %1 AdjustAssembledContrast -InputFilter Quantized -OutputFilter Leveled -Downsample 16,32 -Channels TEM %SECTIONS_ARG%
title AssembleTiles
nornir-build %1 AssembleTiles -Filters Quantized -Transform Grid -Channels TEM -Shape 512,512 %SECTIONS_ARG%
title MosaicReport
nornir-build %1 MosaicReport -PruneFilter Quantized -ContrastFilter Quantized -AssembleFilter Leveled -AssembleDownsample 16 -Output MosaicReport %SECTIONS_ARG%
title BuildTilePyramids
nornir-build %1 BuildTilePyramids -Channels TEM -Filters Quantized -Downsample 32 %SECTIONS_ARG%
title CreateVikingXML
nornir-build %1 CreateVikingXML -OutputFile Mosaic %SECTIONS_ARG%