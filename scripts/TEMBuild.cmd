rem Builds the crushed (Quantized) sections, as TEMBuild.sh does. Raw8 sections: TEMBuildLegacy.cmd.
rem TEMBuild.cmd <volume> [-Sections <list>]: the arguments go to TEMBuildQuantized.cmd.
call "%~dp0TEMBuildQuantized.cmd" %*