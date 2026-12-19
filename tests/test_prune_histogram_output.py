"""Characterization of PruneObj.CreateHistogram and WritePruneMap output for fixed scores."""
import os
import random
import tempfile

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nornir_buildmanager.operations.pruneobj import PruneObj


def _scores(count: int) -> dict[str, float]:
    """Return deterministic scores keyed by tile name."""
    rng = random.Random(count)
    return {f"{i:05d}.png": rng.uniform(0.0, 100.0) for i in range(count)}


@pytest.mark.parametrize("count", [1, 2, 50, 400])
def test_histogram_xml_is_a_pure_function_of_the_scores(tmp_path, count):
    """Dict order and the score-file path to the same scores give the same histogram XML."""
    scores = _scores(count)
    direct = tmp_path / "direct.xml"
    PruneObj.CreateHistogram(scores, str(direct))
    assert direct.is_file()

    shuffled = dict(reversed(list(scores.items())))
    other = tmp_path / "shuffled.xml"
    PruneObj.CreateHistogram(shuffled, str(other))
    assert other.read_text() == direct.read_text()


def test_histogram_empty_scores_writes_nothing(tmp_path):
    """Empty scores and no score file: no histogram file is created."""
    out = tmp_path / "h.xml"
    PruneObj.CreateHistogram({}, str(out))
    assert not out.exists()


def test_histogram_empty_scores_reads_the_score_file(tmp_path):
    """Empty scores fall back to the score file, matching a histogram built directly."""
    scores = _scores(60)
    score_file = tmp_path / "scores.txt"
    PruneObj(scores).WritePruneMap(str(score_file))

    from_file = tmp_path / "from_file.xml"
    PruneObj.CreateHistogram({}, str(from_file), str(score_file))
    direct = tmp_path / "direct.xml"
    read_back = PruneObj.ReadPruneMap(str(score_file))
    assert read_back is not None
    PruneObj.CreateHistogram(read_back.MapImageToScore, str(direct))
    assert from_file.read_text() == direct.read_text()


def test_histogram_nonempty_scores_ignore_the_score_file(tmp_path):
    """Scores passed in win over the score file (it is not even opened)."""
    scores = _scores(30)
    with_missing_file = tmp_path / "a.xml"
    PruneObj.CreateHistogram(scores, str(with_missing_file), str(tmp_path / "missing.txt"))
    plain = tmp_path / "b.xml"
    PruneObj.CreateHistogram(scores, str(plain))
    assert with_missing_file.read_text() == plain.read_text()


def test_write_prune_map_sorted_lines(tmp_path):
    """Score file lines are 'name<TAB>score' sorted by name."""
    out = tmp_path / "scores.txt"
    PruneObj({"b.png": 2.5, "a.png": 1.0, "c.png": 0.0}).WritePruneMap(str(out))
    assert out.read_text() == "a.png\t1.0\nb.png\t2.5\nc.png\t0.0\n"


def test_write_prune_map_empty_writes_no_file(tmp_path):
    """No scores: nothing is written."""
    out = tmp_path / "scores.txt"
    PruneObj({}).WritePruneMap(str(out))
    assert not os.path.exists(out)


#: Tile keys: any text a path can hold except the tab and line breaks the file format uses as separators.
_score_keys = st.text(st.characters(exclude_categories=("Cs",), exclude_characters="\t\n\r"), min_size=1)


@given(st.dictionaries(_score_keys, st.floats(allow_nan=False), min_size=1, max_size=20))
def test_prune_map_round_trips_any_key(scores):
    """WritePruneMap then ReadPruneMap returns the same scores, whatever the locale encoding."""
    with tempfile.TemporaryDirectory() as folder:
        score_file = os.path.join(folder, "scores.txt")
        PruneObj(scores).WritePruneMap(score_file)
        read_back = PruneObj.ReadPruneMap(score_file)
    assert read_back is not None
    assert read_back.MapImageToScore == scores


def test_prune_map_is_utf8(tmp_path):
    """The score file is UTF-8 on every platform, so a file written on Windows reads on Linux."""
    out = tmp_path / "scores.txt"
    PruneObj({"\u00e9.png": 1.0, "\u03a9.png": 2.0}).WritePruneMap(str(out))
    assert out.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") == "\u00e9.png\t1.0\n\u03a9.png\t2.0\n"


def test_read_prune_map_missing_file_raises(tmp_path):
    """A missing score file raises FileNotFoundError, also under python -O."""
    with pytest.raises(FileNotFoundError):
        PruneObj.ReadPruneMap(str(tmp_path / "missing.txt"))


def test_read_prune_map_empty_file_names_it(tmp_path):
    """An empty score file (an interrupted write) raises ValueError naming the file, also under python -O."""
    empty = tmp_path / "scores.txt"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="scores.txt"):
        PruneObj.ReadPruneMap(str(empty))
