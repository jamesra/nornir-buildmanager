from __future__ import annotations

from xml.etree import ElementTree as ElementTree


class DuplicateElementError(Exception):
    """Exception thrown when a unique element is duplicated"""
    element: ElementTree.Element

    def __init__(self, element: ElementTree.Element, message):
        self.element = element
        super().__init__(message)

    def __str__(self):
        # super().__str__() is the message; {self} here would call this method again, forever
        return f"{getattr(self.element, 'FullPath', self.element)} had a duplicate element\n{super().__str__()}"


class MissingElementError(Exception):
    """Exception thrown when an expected element is missing"""
    element: ElementTree.Element

    def __init__(self, element: ElementTree.Element, message: str):
        self.element = element
        super().__init__(message)

    def __str__(self):
        return f"Missing element {self.element}\n{super().__str__()}"


class MissingAttributeError(Exception):
    """Exception thrown when an expected attribute is missing"""

    element: ElementTree.Element
    _attribute: str

    def __init__(self, element: ElementTree.Element, attribute: str, message: str):
        self.element = element
        self._attribute = attribute
        super().__init__(message)

    def __str__(self):
        return f"Missing attribute {self._attribute} on element {self.element}\n{super().__str__()}"
