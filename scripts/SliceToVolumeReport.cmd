@nornir-build %1 CreateBlobFilter -InputFilter Leveled -Downsample 16,32

@nornir-build %1 AlignSections -NumAdjacentSections 1 -Filters Blob -Downsample 32

@nornir-build %1 RefineSectionAlignment -InputGroup StosBrute -InputDownsample 32 -OutputGroup Grid -OutputDownsample 32 -Filters Leveled

nornir-build %1 SliceToVolume -Downsample 32 -InputGroup Grid -OutputGroup SliceToVolume

nornir-build %1 VolumeImage -InputDownsample 32 -InputGroup SliceToVolume

nornir-build %1 StosReport -StosGroup SliceToVolume32