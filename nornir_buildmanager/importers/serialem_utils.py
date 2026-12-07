import glob
import os
import pickle
import shutil
import sys
from collections.abc import Sequence

import nornir_buildmanager.importers
import nornir_buildmanager.importers.serialemlog
from nornir_buildmanager.exceptions import NornirUserException
from nornir_buildmanager.importers import cache_key
from nornir_shared import files
import nornir_shared.prettyoutput as prettyoutput

#: Keys of the dict ``PickleSave`` writes: the parsed object and the SHA-256 of the file it was parsed from.
_PICKLE_OBJECT_KEY = 'object'
_PICKLE_SOURCE_DIGEST_KEY = 'source_sha256'


def get_import_cache_path(source_path: str) -> str:
    """Return the path to use for import cache files.

    When NORNIR_IMPORT_CACHE_PATH is set, mirrors source_path under that root
    (relative to TESTINPUTPATH when available, otherwise relative to the
    filesystem root). When the env var is absent, returns source_path unchanged
    so existing behaviour is preserved.
    """
    cache_root = os.environ.get('NORNIR_IMPORT_CACHE_PATH')
    if not cache_root:
        return source_path

    input_root = os.environ.get('TESTINPUTPATH')
    if input_root:
        try:
            rel = os.path.relpath(source_path, input_root)
            if not rel.startswith('..'):
                return os.path.join(cache_root, rel)
        except ValueError:
            pass  # different drives on Windows

    # Fallback: mirror from filesystem root (strip drive letter / leading sep)
    _, path_no_drive = os.path.splitdrive(os.path.abspath(source_path))
    return os.path.join(cache_root, path_no_drive.lstrip(os.sep))


def remove_spaces_from_dirname(directory: str) -> str:
    """Rename *directory* so its own name has no spaces; return the path to import from.

    Spaces once broke tools and Viking URLs downstream (James, q001062), so a capture folder whose name has a space is
    renamed with underscores. Only the folder's own name changes: a space in a parent folder is left alone, so the
    folder never moves into another tree. A name without a space costs no I/O.

    A read-only source, or a rename that fails, is imported from where it is, with one warning.

    :raises NornirUserException: the name without spaces is already taken; neither folder is touched.
    """
    (parent, name) = os.path.split(os.path.normpath(directory))
    if ' ' not in name:
        return directory
    directory = os.path.join(parent, name)

    target = os.path.join(parent, name.replace(' ', '_'))
    if os.path.exists(target):
        raise NornirUserException(
            f"Cannot rename '{directory}' to remove spaces: '{target}' already exists. "
            f"Rename or remove one of the two folders, then import again.")

    try:
        os.rename(directory, target)  # never shutil.move: it would copy the raw data, or move into an existing folder
    except OSError as e:
        prettyoutput.Log(f"Warning: could not rename '{directory}' to '{target}' to remove spaces "
                         f"(read-only source?); importing from '{directory}': {e}")
        return directory

    prettyoutput.Log(f"Renamed '{directory}' to '{target}' to remove spaces")
    return target


def GetPathsWithoutSpaces(file_paths: Sequence[str]) -> list[str]:
    """Rename each folder holding one of *file_paths* whose name has a space; return the paths to import from.

    Each folder is renamed once (``remove_spaces_from_dirname``), however many files it holds, so the caller uses the
    returned paths for the whole run, including folders nested in one another. Order follows *file_paths*.
    """
    directories = {os.path.normpath(os.path.dirname(p)) for p in file_paths}
    renamed: dict[str, str] = {}
    # Deepest first: renaming a folder changes only its own name, so its parent's old path is still valid.
    for directory in sorted(directories, key=lambda d: d.count(os.sep), reverse=True):
        renamed[directory] = remove_spaces_from_dirname(directory)

    def resolve(directory: str) -> str:
        """The current path of *directory*, after its own rename and those of the folders it is in."""
        current = renamed[directory]
        ancestors = [d for d in renamed if d != renamed[d] and directory.startswith(d + os.sep)]
        for ancestor in sorted(ancestors, key=lambda d: d.count(os.sep), reverse=True):
            current = renamed[ancestor] + current[len(ancestor):]
        return current

    result = []
    for path in file_paths:
        directory = os.path.normpath(os.path.dirname(path))
        current = resolve(directory)
        result.append(path if current == directory else os.path.join(current, os.path.basename(path)))
    return result


def GetPathWithoutSpaces(file_fullpath: str) -> str:
    """``GetPathsWithoutSpaces`` for one file: the path to import *file_fullpath* from."""
    return GetPathsWithoutSpaces([file_fullpath])[0]


def TryAddLogs(containerObj, InputPath, logger):
    """Copy log files to output directories, and store select meta-data in the containerObj if it exists"""
    LogsFiles = glob.glob(os.path.join(InputPath, '*.log'))
    LogsAdded = False
    if len(LogsFiles) == 0:
        print(f"NO LOG FILE FOUND FOR CAPTURE: {InputPath}")
    elif len(LogsFiles) > 0:
        for filename in LogsFiles:
            NotesFilename = os.path.basename(filename)
            CopiedLogsFullPath = os.path.join(containerObj.FullPath, NotesFilename)
            removed = files.RemoveOutdatedFile(filename, CopiedLogsFullPath)
            if removed or removed is None or not os.path.exists(CopiedLogsFullPath):
                os.makedirs(containerObj.FullPath, exist_ok=True)

                shutil.copyfile(filename, CopiedLogsFullPath)
                LogsAdded = True
            else:
                print(f"Log file found and current, not recopied: {InputPath}")
                # Still parse remaining / current logs for meta-data below.
                pass

            # OK, try to parse the logs
            try:
                LogData = nornir_buildmanager.importers.serialemlog.SerialEMLog.Load(filename)
                if LogData is None:
                    continue

                if LogData.NumTiles == 0:
                    continue

                # Create a Notes node to save the logs into
                LogNodeObj = nornir_buildmanager.volumemanager.DataNode.Create(Path=NotesFilename,
                                                                               attrib={'Name': 'Log'})

                containerObj.RemoveOldChildrenByAttrib('Data', 'Name', 'Log')
                [added, LogNodeObj] = containerObj.UpdateOrAddChildByAttrib(LogNodeObj, 'Name')
                LogsAdded = LogsAdded or added

                if LogData.AverageTileTime is not None:
                    LogNodeObj.AverageTileTime = '%g' % LogData.AverageTileTime

                if LogData.AverageSettleTime is not None:
                    LogNodeObj.AverageSettleTime = '%g' % LogData.AverageSettleTime

                if LogData.AverageAcquisitionTime is not None:
                    LogNodeObj.AverageAcquisitionTime = '%g' % LogData.AverageAcquisitionTime

                if LogData.FastestTileTime is not None:
                    LogNodeObj.FastestTileTime = '%g' % LogData.FastestTileTime

                if LogData.FastestSettleTime is not None:
                    LogNodeObj.FastestSettleTime = '%g' % LogData.FastestSettleTime

                if LogData.FastestAcquisitionTime is not None:
                    LogNodeObj.FastestAcquisitionTime = '%g' % LogData.FastestAcquisitionTime

                if LogData.AverageTileDrift is not None:
                    LogNodeObj.AverageTileDrift = '%g' % LogData.AverageTileDrift

                if LogData.MaxTileDrift is not None:
                    LogNodeObj.MaxTileDrift = '%g' % LogData.MaxTileDrift

                if LogData.MinTileDrift is not None:
                    LogNodeObj.MinTileDrift = '%g' % LogData.MinTileDrift

                LogNodeObj.FilamentStabilizationTime = '%g' % LogData.FilamentStabilizationTime
                LogNodeObj.LowMagCookTime = '%g' % LogData.LowMagCookTime
                LogNodeObj.HighMagCookTime = '%g' % LogData.HighMagCookTime
                LogNodeObj.TileAcquisitionTime = '%g' % LogData.TotalTileAcquisitionTime
                LogNodeObj.CaptureTime = '%g' % LogData.TotalTime
                LogNodeObj.SetupTime = '%g' % LogData.CaptureSetupTime

                LogNodeObj.HighMagCookDone = '%i' % LogData.HighMagCookDone
                LogNodeObj.LowMagCookDone = '%i' % LogData.LowMagCookDone
                LogNodeObj.StableFilamentChecked = '%i' % LogData.StableFilamentChecked
                LogNodeObj.ISCalibrationDone = '%i' % LogData.ISCalibrationDone

            except Exception:
                (etype, evalue, etraceback) = sys.exc_info()
                prettyoutput.Log("Attempt to include logs from " + filename + " failed.\n" + str(evalue))
                prettyoutput.Log(str(etraceback))

    return LogsAdded


def PickleLoad(logfullPath, version_func):
    """Load the parsed form of *logfullPath* (an .idoc or .log) cached by ``PickleSave``, or None.

    The pickle holds the SHA-256 of the file it was parsed from and is used only for a file with the same contents:
    under ``NORNIR_IMPORT_CACHE_PATH`` another capture imported from the same path finds this capture's pickle.
    A pickle without the hash (written before it was stored) is removed and parsed again.
    :param version_func: Raises OldVersionException for an object from an older parser
    """

    obj = None
    picklePath = get_import_cache_path(logfullPath) + ".pickle"

    removed = files.RemoveOutdatedFile(logfullPath, picklePath)
    if removed is True:
        return None

    try:
        with open(picklePath, 'rb') as filehandle:
            stored = pickle.load(filehandle)

        if not isinstance(stored, dict) or stored.get(_PICKLE_SOURCE_DIGEST_KEY) != \
                cache_key.source_digest(logfullPath):
            raise nornir_buildmanager.importers.OldVersionException(
                f"{picklePath} was not parsed from the current {os.path.basename(logfullPath)}")
        obj = stored[_PICKLE_OBJECT_KEY]
        version_func(obj)  # Should raise OldVersionException if the file is stale
            # if obj.__SerialEMLogVersion != SerialEMLog._SerialEMLog__ObjVersion():
            #    raise OldVersionException("Version mismatch in pickled file: " + picklePath)
    except nornir_buildmanager.importers.OldVersionException as e:
        try:
            prettyoutput.Log("Removing stale .pickle file: " + str(e))
            os.remove(picklePath)
        except Exception:
            pass

        obj = None
    except FileNotFoundError as e:
        return None
    except Exception as e:
        try:
            prettyoutput.Log("Unexpected exception loading .pickle file: " + picklePath)
            prettyoutput.Log(str(e))
            os.remove(picklePath)
        except Exception:
            pass

        obj = None

    return obj


def PickleSave(obj, logfullPath):
    """Cache *obj*, parsed from *logfullPath*, with the hash of that file (see ``PickleLoad``)."""
    picklePath = get_import_cache_path(logfullPath) + ".pickle"

    try:
        stored = {_PICKLE_SOURCE_DIGEST_KEY: cache_key.source_digest(logfullPath), _PICKLE_OBJECT_KEY: obj}
        os.makedirs(os.path.dirname(picklePath), exist_ok=True)
        with open(picklePath, 'wb') as filehandle:
            pickle.dump(stored, filehandle)
    except Exception as e:
        prettyoutput.Log(str.format("Could not cache {0}: {1}", picklePath, str(e)))
        try:
            os.remove(picklePath)
        except Exception:
            pass
