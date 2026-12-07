from nornir_buildmanager.volumemanager import ITransform
import nornir_shared.misc


class InputTransformHandler:
    """This can be added as a base class to another element.  It
       adds InputTransformChecksum and various option helper attributes.
    """

    def __init__(self, *args, **kwargs):
        super(InputTransformHandler, self).__init__(*args, **kwargs)

    @property
    def HasInputTransform(self) -> bool:
        return self.InputTransformChecksum is not None

    @property
    def InputTransform(self) -> str | None:
        return self.attrib.get('InputTransform', None)  # type: ignore[attr-defined]

    @InputTransform.setter
    def InputTransform(self, value):
        if value is None:
            if 'InputTransform' in self.attrib:  # type: ignore[attr-defined]
                del self.attrib['InputTransform']  # type: ignore[attr-defined]
        else:
            assert (isinstance(value, str))
            self.attrib['InputTransform'] = value  # type: ignore[attr-defined]

    @property
    def InputTransformChecksum(self) -> str | None:
        return self.attrib.get('InputTransformChecksum', None)  # type: ignore[attr-defined]

    @InputTransformChecksum.setter
    def InputTransformChecksum(self, value: str | None):
        if value is None:
            if 'InputTransformChecksum' in self.attrib:  # type: ignore[attr-defined]
                del self.attrib['InputTransformChecksum']  # type: ignore[attr-defined]
        else:
            self.attrib['InputTransformChecksum'] = value  # type: ignore[attr-defined]

    @property
    def InputTransformType(self) -> str | None:
        return self.attrib.get('InputTransformType', None)  # type: ignore[attr-defined]

    @InputTransformType.setter
    def InputTransformType(self, value: str | None):
        if value is None:
            if 'InputTransformType' in self.attrib:  # type: ignore[attr-defined]
                del self.attrib['InputTransformType']  # type: ignore[attr-defined]
        else:
            assert (isinstance(value, str))
            self.attrib['InputTransformType'] = value  # type: ignore[attr-defined]

    @property
    def InputTransformCropBox(self):
        """Returns boundaries of transform output if available, otherwise none
           :rtype tuple:
           :return (Xo, Yo, Width, Height):
        """

        if 'InputTransformCropBox' in self.attrib:  # type: ignore[attr-defined]
            return nornir_shared.misc.ListFromAttribute(self.attrib['InputTransformCropBox'])  # type: ignore[attr-defined]
        else:
            return None

    @InputTransformCropBox.setter
    def InputTransformCropBox(self, bounds: tuple[float] | None):
        """Sets boundaries in fixed space for output from the transform.
        :param bounds:  (Xo, Yo, Width, Height) or (Width, Height)
        """
        if bounds is None:
            if 'InputTransformCropBox' in self.attrib:  # type: ignore[attr-defined]
                del self.attrib['InputTransformCropBox']  # type: ignore[attr-defined]
        elif len(bounds) == 4:
            self.attrib['InputTransformCropBox'] = ",".join([f'{v:g}' for v in bounds])  # type: ignore[attr-defined]
        elif len(bounds) == 2:
            self.attrib['InputTransformCropBox'] = "0,0," + ",".join([f'{v:g}' for v in bounds])  # type: ignore[attr-defined]
        else:
            raise Exception(
                "Invalid argument passed to InputTransformCropBox %s.  Expected 2 or 4 element tuple." % str(bounds))

    def SetTransform(self, transform_node):
        if transform_node is None:
            self.InputTransformChecksum = None
            self.InputTransformType = None
            self.InputTransform = None
            self.InputTransformCropBox = None
        else:
            self.InputTransformChecksum = transform_node.Checksum
            self.InputTransformType = transform_node.Type
            self.InputTransform = transform_node.Name
            self.InputTransformCropBox = transform_node.CropBox

    def IsInputTransformMatched(self, transform_node) -> bool:
        """Return true if the transform node matches our input transform"""
        if not self.HasInputTransform:
            return transform_node is None

        return self.InputTransform == transform_node.Name and \
            self.InputTransformType == transform_node.Type and \
            self.InputTransformChecksum == transform_node.Checksum and \
            self.InputTransformCropBox == transform_node.CropBox

    def CleanIfInputTransformMismatched(self, transform_node) -> bool:
        """Remove this element from its parent if the transform node does not match our input transform attributes
        :return: True if element removed from parent, otherwise false
        :rtype: bool
        """
        if not self.IsInputTransformMatched(transform_node):
            self.Clean("Input transform %s did not match" % transform_node.FullPath)  # type: ignore[attr-defined]
            return True

        return False

    def InputTransformNeedsValidation(self) -> tuple[bool, str]:
        """
        :return: True if the MetaData indicates the input transform has changed
        and InputTransformIsValid should be called.
        """
        InputTransformType = self.attrib.get('InputTransformType', None)  # type: ignore[attr-defined]
        if InputTransformType is None:
            return False, "No input transform to validate"

        if self.InputTransformType is None:
            return False, "No input transform to validate"

        if len(self.InputTransformType) == 0:  # type: ignore[arg-type]
            return False, "No input transform to validate"

        for it in self._InputTransformCandidates():
            if it.NeedsValidation:
                return True, f"Potential Input Transform needs validation: {it.FullPath}"

        return False, "No Input Transforms found requiring validation"

    def _InputTransformCandidates(self) -> list:
        """Return the transforms near this element that can be its recorded input transform.

        These are the nearest parent's transforms of our InputTransformType, other than ourselves, and, when we
        recorded the input's name, only those with that name. A section mapping holds one transform per control
        section, all of one type; the stos transforms of a slice-to-slice or slice-to-volume group also record
        that type as their input's, though the input lives in another group. Without the name check the first
        sibling stood in for the input: after a center change gave a section a second control, every run cleaned
        the second transform's overlay, diff and warped images, Cleanup deleted the second transform itself (Docs
        RC, 2026-12-07), and two such sibling transforms recursed through each other's NeedsValidation.
        """
        input_type = self.InputTransformType
        if not input_type:
            return []

        candidates = self.FindAllFromParent("Transform[@Type='" + input_type + "']")  # type: ignore[attr-defined]
        if candidates is None:
            return []

        input_name = self.InputTransform
        return [t for t in candidates
                if t is not None and t is not self and (input_name is None or t.Name == input_name)]

    def InputTransformIsValid(self) -> tuple[bool, str]:
        """ Verify that the input transform matches the checksum recorded for the input.

        An input that cannot be found here is not called invalid: it may live in another channel or group.
        """

        InputTransformType = self.attrib.get('InputTransformType', None)  # type: ignore[attr-defined]
        if InputTransformType is None:
            return True, "No input transform"

        candidates = self._InputTransformCandidates()
        if not candidates:
            return True, "Input transform not found beside this element"

        for InputTransformNode in candidates:
            if self.IsInputTransformMatched(InputTransformNode):
                return InputTransformNode.IsValid()

        return False, "Input Transform cleaned because of Input Transform mismatch"

    @classmethod
    def EnumerateTransformDependents(cls, parent_node, checksum: str, type_name: str, recursive: bool,
                                     child_element_name: str = '*'):
        """Yield the elements under parent_node naming our checksum and type as their input transform.

        Defaults to every child rather than to transforms alone, because six node
        types mix in InputTransformHandler and so can declare a dependency:
        TransformNode, ImageNode, ImageSetBaseNode, TilesetNode, HistogramBase and
        TransformDataNode. The attribute checks below do the real selecting.
        """

        # WORKAROUND: The etree implementation has a serious shortcoming in that it cannot handle the 'and' operator in XPath queries.  This function is a workaround for a multiple criteria find query
        if parent_node is None:
            return

        for t in parent_node.findall(child_element_name):
            if recursive:
                # Forward child_element_name; dropping it searched with findall(None).
                for c in cls.EnumerateTransformDependents(t, checksum, type_name, recursive,
                                                          child_element_name):
                    yield c

            if 'InputTransformChecksum' not in t.attrib:
                continue

            if not t.InputTransformChecksum == checksum:
                continue

            if 'InputTransformType' in t.attrib:
                if not t.InputTransformType == type_name:
                    continue

            yield t

        return
