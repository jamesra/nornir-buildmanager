"""Page files and next/prev links of a paged report (GenerateTableReport -RowsPerPage)."""

from __future__ import annotations

import os
import re

from nornir_buildmanager.operations import reporting
from nornir_buildmanager.operations.reporting import HTMLPaths


def _pages(tmp_path: str, num_rows: int, rows_per_page: int) -> tuple[HTMLPaths, list[str]]:
    """Page a report of sections 690.. and return the paths and each page's HTML."""
    paths = HTMLPaths(str(tmp_path), os.path.join(str(tmp_path), "VolumeReport.html"))
    rows = {690 + i: f"row {690 + i}" for i in range(num_rows)}
    pages = reporting.DictToPages(rows, paths, rows_per_page)
    return paths, [str(p) for p in pages]


def _link(html: str, label: str) -> tuple[str, str] | None:
    """Return (href, body) of the anchor whose body starts with ``label``, or None."""
    for href, body in re.findall(r'<a href="([^"]+)">([^<]*)</a>', html):
        if body.replace("&nbsp;", "").startswith(label):
            return href, body.replace("&nbsp;", "").strip()
    return None


def test_page_file_names(tmp_path: str) -> None:
    """The first page keeps the report's name; later pages take a single underscore."""
    paths = HTMLPaths(str(tmp_path), os.path.join(str(tmp_path), "VolumeReport.html"))
    assert paths.OutputPage(0) == "VolumeReport.html"
    assert paths.OutputPage(1) == "VolumeReport_1.html"
    assert paths.OutputPage(2) == "VolumeReport_2.html"


def test_next_and_prev_links(tmp_path: str) -> None:
    """Nine sections at four per page: 698-695, 694-691, 690."""
    paths, pages = _pages(tmp_path, 9, 4)
    assert len(pages) == 3
    page_files = {paths.OutputPage(i) for i in range(3)}

    # Every link points at a page that is written.
    for html in pages:
        for href in re.findall(r'<a href="([^"]+)">', html):
            assert href in page_files, href

    assert _link(pages[0], "Next") == ("VolumeReport_1.html", "Next 694 - 691")
    assert _link(pages[0], "Prev") is None

    assert _link(pages[1], "Next") == ("VolumeReport_2.html", "Next 690 - 690")
    assert _link(pages[1], "Prev") == ("VolumeReport.html", "Prev 698 - 695")

    assert _link(pages[2], "Next") is None
    assert _link(pages[2], "Prev") == ("VolumeReport_1.html", "Prev 694 - 691")
