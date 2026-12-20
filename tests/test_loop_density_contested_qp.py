"""A solvation loop's GW-BSE state flags a relaxed density that rests on a
contested quasiparticle (src.gradients.gwbse.state_model.contested_density).

WHAT BREAKS IF THIS FAILS. A scheme-B loop builds its charges on the
followed state's relaxed density dOmega/dh, which folds through the
quasiparticle equation's adjoint and so carries Z dSigma/dh of every orbital
in the exciton. Where an orbital's branch flipped or was lost at the geometry
(its root kept on a branch the largest weight has left), that derivative is
ill-conditioned near the pole crossing. Benzene-TCNE's bright CT state in
water (cc-pVDZ, G0W0-BSE, scheme-b-noneq) built its charges on QP 49/50
(Z 0.61, the largest weight on another root) and its loop dropped 0.94 eV in
one cycle, with no flag on the density. Now:

- a contested orbital holding at least LOOP_DENSITY_CONTESTED_QP_WEIGHT of
  the followed exciton: warned and flagged 'loop_density_on_contested_qp' in
  the call's flags (the loop's LoopResult.flags take the call's);
- one holding less, or contested at another geometry: nothing;
- `GWBSEState._evaluate` hands the flag out with the call's flags.

A fake chain: nocc 2, nvir 2, one Casida root; its branch log names orbitals.

Run: python -m pytest -q tests/test_loop_density_contested_qp.py
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from pyscf import gto

from src.Base.numerics.constants import LOOP_DENSITY_CONTESTED_QP_WEIGHT
from src.gradients.evaluation import geometry_hash
from src.gradients.gwbse.state_model import GWBSEState, contested_density

MOL = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
# one root: 0.9 on i=1 -> a=0 (orbital 1 -> 2), 0.1 on i=0 -> a=1 (0 -> 3)
X = np.array([[0.0, np.sqrt(0.1)], [np.sqrt(0.9), 0.0]]).reshape(-1, 1)


def chain(entries):
    return SimpleNamespace(
        nocc=2, qp_branch_log=entries,
        follower=SimpleNamespace(
            tracked=lambda mol, mf: (0, None, SimpleNamespace(x=X, y=None))))


def entry(index, geometry=None, z=0.61):
    return {'orbital': index, 'index': index, 'z': z,
            'geometry': geometry_hash(MOL) if geometry is None else geometry}


def run(entries):
    flags = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        got = contested_density(chain(entries), MOL, None, flags)
    return got, flags, w


def names(flags):
    return [f['flag'] for f in flags]


def test_a_heavy_contested_orbital_is_flagged():
    got, flags, w = run([entry(1)])
    assert [p for p, _, _ in got] == [1]
    assert abs(got[0][1] - 0.9) < 1e-12
    assert names(flags) == ['loop_density_on_contested_qp']
    assert any('contested quasiparticles' in str(x.message) for x in w)


def test_a_virtual_contested_orbital_reads_its_column():
    got, flags, _ = run([entry(3)])
    assert abs(got[0][1] - 0.1) < 1e-12
    assert names(flags) == ['loop_density_on_contested_qp']


def test_a_light_or_distant_contest_is_not_flagged():
    light = 0.5 * LOOP_DENSITY_CONTESTED_QP_WEIGHT
    x = np.array([[0.0, np.sqrt(light)], [np.sqrt(1 - light), 0.0]]).reshape(-1, 1)
    c = chain([entry(0)])
    c.follower.tracked = lambda mol, mf: (0, None, SimpleNamespace(x=x, y=None))
    flags = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert contested_density(c, MOL, None, flags) == []
    assert flags == []
    got, flags, _ = run([entry(1, geometry='elsewhere')])
    assert got == [] and flags == []
    assert run([])[1] == []


def test_the_state_model_hands_the_flag_out_with_its_call():
    """The call's flags include the state model's, not the reference's alone."""
    c = chain([entry(1)])
    c.excitation = lambda mol, mf: 0.1
    c.excitation_density = lambda mol, mf, relaxed, frozen_field: np.zeros((2, 2))
    model = GWBSEState.__new__(GWBSEState)
    model.mol, model.spin, model.mf = MOL, 'singlet', None
    model._scf = lambda h, e: SimpleNamespace(info={'flags': []})
    model._chain = lambda mf: c
    model._ground_state = lambda r, e: (0.0, np.zeros((2, 2)), {})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = model._evaluate(np.zeros((2, 2)), 0.0)
    assert 'loop_density_on_contested_qp' in names(r.info['flags'])
