"""Every frozen eval seed range is refused by the shared seed guard and by each recorder / builder that uses it."""
import pytest

from learning.data import seed_guard as SG

FROZEN = [(900000, 900049), (910000, 910191), (920000, 920309)]


@pytest.mark.parametrize("lo,hi", FROZEN)
def test_frozen_ranges_refused(lo, hi):
    for s in (lo, (lo + hi) // 2, hi):
        assert SG.refusal(s) and SG.refusal(s, dev_ok=False)
        with pytest.raises(ValueError):
            SG.check(s)


def test_reserved_and_holdout_files_refused():
    for s in (900999, 925000, 939999, 950000):
        assert SG.refusal(s)
    for s in SG.holdout_file_seeds():
        assert SG.refusal(s)


def test_recording_ranges_allowed():
    for s in (3000, 3999, 5000, 400000, 499999, 600000, 699999, 700000, 799999, 899999):
        assert SG.refusal(s) is None and SG.refusal(s, dev_ok=False) is None
    assert SG.refusal(7) is None and SG.refusal(7, dev_ok=False)


def test_recorders_use_it():
    from learning.data.dagger import run as DR
    from learning.data.labday_rec import run as LR
    from learning.data.aggregate import refusal

    for s in (900025, 910100, 920305):
        with pytest.raises(SystemExit):
            DR.check_seeds([s])
        with pytest.raises(SystemExit):
            LR.check_seeds([s])
        assert refusal({"seed": s, "split": "train"}, 1000, set(), None, 10)
