"""Characterization of PruneObj.CreateHistogram and WritePruneMap output for fixed scores."""
import os
import random

import pytest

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
