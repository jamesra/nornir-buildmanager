from __future__ import annotations

from nornir_buildmanager.volumemanager import (
    InputTransformHandler,
    XFileElementWrapper,
    fs_checks,
)


class TransformDataNode(InputTransformHandler, XFileElementWrapper):
    """
    Represents visualization data associated with a specific transform
    """

    @classmethod
    def Create(cls, Path: str, attrib: dict | None = None, **extra) -> TransformDataNode:
        return cls(tag='TransformData', Path=Path, attrib=attrib or {}, **extra)

    def IsValid(self) -> tuple[bool, str]:

        '''Checking the last modified time also checks if the file exists, so we just check file existence'''
        if not fs_checks.path_exists(self.FullPath):  # Raises, rather than "does not exist", on a failed read
            return False, 'File does not exist'
        #if self.FileSystemModifiedSinceLastValidation:
        #    if not os.path.exists(self.FullPath):
        #        return False, 'File does not exist'

        #    self.UpdateValidationTime() # Record the last time we checked the file

        #Always check input transform, since changes to inputs not reflected in the file system changes
        (valid, reason) = self.InputTransformIsValid()
        if not valid:
            return valid, reason

        return super(TransformDataNode, self).IsValid()
