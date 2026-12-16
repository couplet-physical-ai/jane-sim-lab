"""pytest learning/vla/common/test_rig20.py: rot6d, joint-space and FK/IK round trips of the shared 20-D rig."""
import numpy as np

from learning.vla.common.rig20 import Rig20, matrix_from_rot6d, rot6d_from_matrix


def test_rot6d_roundtrip():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(50, 3, 3)))
    q = q * np.sign(np.linalg.det(q))[:, None, None]
    assert np.abs(matrix_from_rot6d(rot6d_from_matrix(q)) - q).max() < 1e-12


def test_joints_bench_roundtrip_and_fk_ik():
    rig = Rig20.from_description()
    rng = np.random.default_rng(1)
    home = np.array([0.0, 0.55, 0.573, 0.2, 0.0, 0.0])
    j = np.zeros((20, 14))
    for k in (0, 7):
        j[:, k : k + 6] = home + np.cumsum(rng.normal(scale=0.02, size=(20, 6)), axis=0)
        j[:, k + 6] = rng.uniform(0, 1, 20)
    assert np.abs(rig.bench_to_joints14(rig.joints14_to_bench(j)) - j).max() < 1e-12
    e = rig.joints14_to_eef20(j)
    j2, err = rig.eef20_to_joints14(e, j[0])
    e2 = rig.joints14_to_eef20(j2)
    assert err.max() < 0.2
    assert np.abs(e2[:, [0, 1, 2, 10, 11, 12]] - e[:, [0, 1, 2, 10, 11, 12]]).max() < 2e-4
    # rig frame: origin at the base mid-point, so the two arms at the same q are mirror images in y
    jm = np.tile(np.r_[home, 0.0], 2)[None]
    em = rig.joints14_to_eef20(jm)[0]
    assert abs(em[1] + em[11]) < 2e-3 and abs(em[0] - em[10]) < 1e-9


def test_ik_follows_a_path_through_the_wrist_singularity():
    """A teacher-like joint path where j5 crosses 0 (wrist singular) while j4 / j6 turn: the branch-continuous IK stays
    on the path (mod 2pi)."""
    rig = Rig20.from_description()
    n = 40
    j = np.zeros((n, 14))
    s = np.linspace(0, 1, n)
    for k in (0, 7):
        j[:, k : k + 6] = np.stack([-0.6 + 1.2 * s, 0.9 - 0.4 * s, 1.4 - 0.3 * s, 0.2 + 0.9 * s, 0.35 - 0.7 * s, 0.5 - 1.1 * s], 1)
    e = rig.joints14_to_eef20(j)
    j2, err = rig.eef20_to_joints14(e, j[0])
    d = np.abs((j2 - j + np.pi) % (2 * np.pi) - np.pi)[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
    assert err.max() < 0.2
    assert d.max() < 0.05, d.max()


def test_ik_no_runaway_from_the_singular_home_wrist():
    """vla-cosmos repro (2026-11-15): smooth model rows from the T2/T3 home pose [0, 0.3, 1.0, 0.3, 0, 0] (wrist j5 = 0,
    singular). The velocity-extrapolated seed used to carry a one-off branch flip into every following row (2pi per row,
    up to 47 rad). Now every solution stays within a turn of the start and reaches the commanded TCP."""
    import json
    from pathlib import Path

    rig = Rig20.from_description()
    d = json.loads((Path(__file__).parent / "testdata" / "a1_runaway_first_chunks.json").read_text())
    assert len(d["chunks"]) >= 3
    for name, c in d["chunks"].items():
        a, j0 = np.asarray(c["actions"], float), np.asarray(c["joints14"], float)
        j, err = rig.eef20_to_joints14(a, j0)
        assert np.abs(j[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]).max() < 4.0, name
        assert err.max() < 1.0, name
        fk = rig.joints14_to_eef20(j)
        assert max(np.linalg.norm(fk[:, s : s + 3] - a[:, s : s + 3], axis=1).max() for s in (0, 10)) < 0.002, name
