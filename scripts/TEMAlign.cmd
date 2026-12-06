title CreateBlobFilter
nornir-build %1 CreateBlobFilter -Channels TEM -InputFilter Leveled -Levels 16,32,64 -OutputFilter Blob -Radius 9 -Median 7 -Max 3
title AlignSections
nornir-build %1 AlignSections -NumAdjacentSections 1 -Filters Blob -UseMasks -Downsample 64 -Channels TEM 
title AssembleStosOverlays
nornir-build %1 AssembleStosOverlays -StosGroup StosBrute -Downsample 64 -StosMap PotentialRegistrationChain
title SelectBestRegistrationChain
nornir-build %1 SelectBestRegistrationChain -StosGroup StosBrute -Downsample 64 -InputStosMap PotentialRegistrationChain -OutputStosMap FinalStosMap
title RefineSectionAlignment
nornir-build %1 RefineSectionAlignment -InputGroup StosBrute -InputDownsample 64 -OutputGroup Grid -OutputDownsample 32 -Filters Leveled
title AssembleStosOverlays
nornir-build %1 AssembleStosOverlays -StosGroup Grid -Downsample 32 -StosMap FinalStosMap
title CreateVikingXML
nornir-build %1 CreateVikingXML -StosGroup Grid32 -StosMap FinalStosMap -OutputFile Grid32
title RefineSectionAlignment
nornir-build %1 RefineSectionAlignment -InputGroup Grid -InputDownsample 32 -OutputGroup Grid -OutputDownsample 16 -Filters Leveled
title SliceToVolume
nornir-build %1 SliceToVolume -Downsample 16 -InputGroup Grid -OutputGroup SliceToVolume -NoLinearBlend
title ScaleVolumeTransforms
nornir-build %1 ScaleVolumeTransforms -InputGroup SliceToVolume -InputDownsample 16 -OutputDownsample 1
title LinearizeVolume
nornir-build %1 LinearizeVolume -InputGroup SliceToVolume -InputDownsample 1 -OutputGroup SliceToVolumeLinear -min_blend 0.005 -max_blend 0.05 -travel_limit 512 -reblend_iterations 8 -reblend_tolerance 0.5
title CreateVikingXML
nornir-build %1 CreateVikingXML -OutputFile SliceToVolume -StosGroup SliceToVolume1 -StosGroup SliceToVolumeLinear1 -StosMap SliceToVolume
title MosaicToVolume
nornir-build %1 MosaicToVolume -InputTransform Grid -OutputTransform ChannelToVolume -Channels (?!Registered)
title Assemble
nornir-build %1 Assemble -Channels (?!Registered) -Filters "^(Leveled|Quantized)$" -Downsample 32 -NoInterlace -Transform ChannelToVolume -ChannelPrefix Registered_
title AdjustAssembledContrast
nornir-build %1 AdjustAssembledContrast -Channels Registered -InputFilter Quantized -OutputFilter Leveled -Downsample 32
title MosaicReport
nornir-build %1 MosaicReport -PruneFilter Raw8 -ContrastFilter Raw8 -AssembleFilter Leveled -AssembleDownsample 32 -Output VolumeReport
title ExportImages
nornir-build %1 ExportImages -Channels Registered -Filters Leveled -Downsample 32 -Output %1\Registered