rem TEMBuildLegacy.cmd <volume> [-Sections <list>]: -Sections builds only those sections; every step gets it, and
rem CreateVikingXML and MosaicReport still cover the whole volume. Quote a list with commas: -Sections "1,3,5-7".
setlocal
set "SECTIONS_ARG="
if /I "%~2"=="-Sections" set "SECTIONS_ARG=-Sections %~3"
title Prune
nornir-build %1 Prune -InputFilter Raw8 -Downsample 4 -Channels TEM -DefaultThreshold 10.0 %SECTIONS_ARG%
title Histogram
nornir-build %1 Histogram -Filters Raw8 -InputTransform Prune -Downsample 4 -Channels TEM %SECTIONS_ARG%
title AdjustContrast 
nornir-build %1 AdjustContrast -InputFilter Raw8 -OutputFilter Leveled -InputTransform Prune -Channels TEM %SECTIONS_ARG%
title Mosaic
nornir-build %1 Mosaic -InputFilter Leveled -RegistrationDownsample 4 -InputTransform Prune -OutputTransform Grid -Channels TEM %SECTIONS_ARG%
title Assemble 
nornir-build %1 Assemble -Channels TEM -Filters Leveled -Downsample 8,16,32 -NoInterlace -Transform Grid %SECTIONS_ARG%
title MosaicReport
nornir-build %1 MosaicReport -PruneFilter Raw8 -ContrastFilter Raw8 -AssembleFilter Leveled -AssembleDownsample 16 -Output MosaicReport %SECTIONS_ARG%
title CreateVikingXML
nornir-build %1 CreateVikingXML -OutputFile Mosaic %SECTIONS_ARG%