title Prune
nornir-build %1 Prune -InputFilter Quantized -Downsample 4 -Channels TEM -DefaultThreshold 400
title Mosaic
nornir-build %1 Mosaic -InputFilter Quantized -RegistrationDownsample 4 -InputTransform Prune -OutputTransform Grid -Channels TEM
title Assemble
nornir-build %1 Assemble -Channels TEM -Filters Quantized -Downsample 16,32 -NoInterlace -Transform Grid
title AdjustAssembledContrast
nornir-build %1 AdjustAssembledContrast -InputFilter Quantized -OutputFilter Leveled -Downsample 16,32 -Channels TEM
title AssembleTiles
nornir-build %1 AssembleTiles -Filters Quantized -Transform Grid -Channels TEM -Shape 512,512
title MosaicReport
nornir-build %1 MosaicReport -PruneFilter Quantized -ContrastFilter Quantized -AssembleFilter Leveled -AssembleDownsample 16 -Output MosaicReport
title BuildTilePyramids
nornir-build %1 BuildTilePyramids -Channels TEM -Filters Quantized -Downsample 32
title CreateVikingXML
nornir-build %1 CreateVikingXML -OutputFile Mosaic