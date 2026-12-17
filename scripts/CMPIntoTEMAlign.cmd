REM Usage: CMPIntoTEMAlign.cmd <volume folder>, after TEMAlign has aligned the TEM sections.
REM TEMAlign builds the volume from Grid16 and SliceToVolume chains the pairs in FinalStosMap, so each CMP
REM section's .stos is added at downsample 16 and its pair is added to FinalStosMap.
REM TEMAlign registers only TEM sections and keeps the CMP pairs in FinalStosMap (its RefineSectionAlignment
REM warns "No transform found" for them). Run this script's steps from CopyStosGroup again after every TEMAlign,
REM so the CMP sections are composed onto the new TEM transforms; AddStos and AddToStosMap need not be repeated.

title Create CMP Slice-to-slice alignment Group
nornir-build %1 CreateStosGroup -StosGroup CMP -Downsample 16

title TODO: Add .stos transforms to the Slice-to-slice alignment group and their pairs to FinalStosMap
REM Below is a template.  Add both lines for each CMP section.  The .stos must register the CMP image onto the
REM TEM section's Leveled image at downsample 16; AddStos rescales the mapped side from -MappedDownsample.
REM nornir-build %1 AddStos -File <path> -Block TEM -StosGroup CMP -ControlSection #### -ControlChannel TEM -ControlFilter Leveled -ControlDownsample 16 -MappedSection #### -MappedChannel ## -MappedFilter ShadingCorrected -MappedDownsample 1 -Type Grid
REM nornir-build %1 AddToStosMap -Name FinalStosMap -ControlSection #### -MappedSection ####
REM Example from RPC1:
REM nornir-build %1 AddStos -File D:\Volumes\RPC1_YYAlignment\565-564.stos -Block TEM -StosGroup CMP -ControlSection 564 -ControlChannel TEM -ControlFilter Leveled -ControlDownsample 16 -MappedSection 565 -MappedChannel yy -MappedFilter ShadingCorrected -MappedDownsample 1 -Type Grid
REM nornir-build %1 AddToStosMap -Name FinalStosMap -ControlSection 564 -MappedSection 565

title Merge CMP transforms into TEM transforms
nornir-build %1 CopyStosGroup -InputGroup CMP -OutputGroup Grid -Downsample 16

REM The rest is TEMAlign's chain from SliceToVolume, so the CMP sections are composed as the TEM sections are.
title SliceToVolume
nornir-build %1 SliceToVolume -Downsample 16 -InputGroup Grid -OutputGroup SliceToVolume -NoLinearBlend

title ScaleVolumeTransforms
nornir-build %1 ScaleVolumeTransforms -InputGroup SliceToVolume -InputDownsample 16 -OutputDownsample 1

title LinearizeVolume
nornir-build %1 LinearizeVolume -InputGroup SliceToVolume -InputDownsample 1 -OutputGroup SliceToVolumeLinear -min_blend 0.005 -max_blend 0.05 -travel_limit 512 -reblend_iterations 8 -reblend_tolerance 0.5

title CreateVikingXML
nornir-build %1 CreateVikingXML -Output SliceToVolume -StosGroup SliceToVolume1 -StosGroup SliceToVolumeLinear1 -StosMap SliceToVolume