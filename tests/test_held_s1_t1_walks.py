"""An S1 and a T1 walk of one launch, both held in the start's point group, on
states of different irreps.

Formaldehyde/cc-pVDZ in C2v: S1 is n -> pi* (A2), the second triplet
pi -> pi* (A1). The T1 stage starts on a view of the surface the S1 walk ended
on; that view follows a state of its own, so its irrep is set at its first
evaluation and is not compared with the singlet's.

SLOW: two walks, a few minutes each on two threads.

Run: python -m pytest -q tests/test_held_s1_t1_walks.py
"""
import warnings

import numpy as np

from src.gradients.surface import driven_chain
from src.photophysics import stages
from tests.photophysics_cases import declaration, run_at_r0


def test_both_walks_run_on_their_own_irrep(tmp_path, monkeypatch):
    warnings.simplefilter('ignore')
    run = run_at_r0(tmp_path, declaration('--hold-point-group', '--triplet', '2', '--properties', 'energies',
                                          '--qp-states', 'admitted'))
    walk, irreps = run.walk, {}

    def spy(surface, mol, stage=None, **kwargs):
        out = walk(surface, mol, stage, **kwargs)
        irreps[stage] = {e['irrep'] for e in driven_chain(out[3]).follow_log if 'irrep' in e}
        return out
    monkeypatch.setattr(run, 'walk', spy)
    s1 = stages.s1_minimum(run)
    assert 't1' in run.first, 'the T1 walk starts on the surface of this launch'
    t1 = stages.t1_minimum(run)
    assert irreps == {'s1': {'A2'}, 't1': {'A1'}}
    for record in (s1, t1):
        x = np.asarray(record['props']['coords_bohr'])
        # planar, and the two C-H bonds equal: the group is kept
        assert np.abs(x[:, 0]).max() < 1e-8
        bonds = np.linalg.norm(x[2:] - x[0], axis=1)
        assert abs(bonds[0] - bonds[1]) < 1e-8
