"""The refreeze loop past its first pass keeps the outside curve's layout
(`Base.curve_layout`, `properties.optimize.refreeze_pass`,
`GW.qp_states.fit_outside_curve`).

WHAT BROKE. The outside curve is fitted at every rebuild from its probes'
corrections: binned by their distance from the window edge, each bin's
median the knot, a satellite probe dropped. All three are discrete, so two
rebuilds a hundredth of a Bohr apart can put the knots tenths of an eV
apart (oxalyl fluoride's first excited singlet, dRPA@PBE0 BSE-TDA
def2-TZVPP gas: the first virtual knot 0.31 eV between two passes 8e-3
Bohr apart). A refreeze loop
that lays the curve out afresh at every pass has no fixed point: its drift
swung in sign over all REFREEZE_MAX_PASSES passes (-56.7, +11.3, -8.2,
+9.0 meV) while each walk moved under 1e-2 Bohr.

  * a toy surface whose rebuild lays its convention out afresh, stepping
    its energy every time, oscillates through the loop unless the rebuild
    keeps the layout; kept from pass 2 the loop converges there, the first
    pass's drift measured as before;
  * the curve: a probe that crosses a bin edge between two nearby
    geometries moves a knot by the jump of a median; with the layout kept
    the knot moves with the probes' own corrections;
  * water/cc-pVDZ (the record's water, `outside_scissor='curve'`): a chain
    refrozen at a displaced geometry inside `curve_layout_carried` keeps the
    bins of the chain it is rebuilt from, records the layout, and lays the
    curve out afresh outside it.
"""
import warnings

import numpy as np
import pytest
from pyscf import gto

from src.Base.curve_layout import curve_layout_carried, curve_layout_is_carried
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (HARTREE_TO_EV, HARTREE_TO_MEV,
                                         OUTSIDE_CURVE_BIN_EV,
                                         REFREEZE_MAX_PASSES, REFREEZE_TOL_MEV)
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.qp_states import fit_outside_curve
from src.gradients.gwbse.excited_state import ExcitedStateChain
from src.properties.optimize import RefreezeNotConverged, optimize

from test_outside_scissor import molecule, scf_factory, at_coords
from test_outside_scissor_curve import DISPLACED
from tests.isdf_test_grid import g1_numerics

#: meV: the step a rebuild laid out afresh puts into the toy's energy, the
#: size of the oscillation the loop met
STEP_MEV = 10.0
STIFFNESS, R_E = 0.4, 2.2
TIGHT = {'opt_grad_max': 1e-7, 'grad_rms': 1e-7, 'step_max': 1e-6,
         'step_rms': 1e-6}


class RelaidSurface:
    """E = k (r - r_e)^2 / 2 + level in the bond length, `level` a frozen
    convention: a rebuild laid out afresh steps it by STEP_MEV, up and down
    in turn (a layout re-decided at every rebuild), one that keeps the
    layout (`curve_layout_carried`) keeps it."""

    def __init__(self, mol, sign=1.0, level=0.0):
        self.mol0, self.sign, self.level = mol, sign, level

    def mean_field(self, mol=None, mf=None):
        return (self.mol0 if mol is None else mol), mf

    def _bond(self, mol):
        mol = self.mol0 if mol is None else mol
        d = mol.atom_coords()[1] - mol.atom_coords()[0]
        r = float(np.linalg.norm(d))
        return r, d / r

    def total_energy(self, mol=None, mf=None):
        r, _ = self._bond(mol)
        return 0.5 * STIFFNESS * (r - R_E) ** 2 + self.level

    def total_gradient(self, mol=None, mf=None):
        mol = self.mol0 if mol is None else mol
        r, u = self._bond(mol)
        grad = np.zeros((mol.natm, 3))
        grad[1] = STIFFNESS * (r - R_E) * u
        grad[0] = -grad[1]
        return grad, self.total_energy(mol), {}

    def refreeze(self, mol, mf=None):
        if curve_layout_is_carried():
            return type(self)(mol, self.sign, self.level)
        return type(self)(mol, -self.sign,
                          self.level + self.sign * STEP_MEV / HARTREE_TO_MEV)

    def label(self):
        return 'relaid toy'

    def identity(self):
        return None


@pytest.fixture
def n2():
    return gto.M(atom='N 0 0 0; N 0 0 2.0', unit='Bohr', basis='sto-3g',
                 verbose=0)


def test_a_layout_relaid_at_every_rebuild_is_kept_from_the_second_pass(n2):
    with warnings.catch_warnings():
        warnings.filterwarnings('error', '.*REFREEZE_TOL_MEV', RuntimeWarning)
        _, info = optimize(RelaidSurface(n2), n2, verbose=False, nudge=0,
                           conv=TIGHT, refreeze=1)
    drifts = [p['drift_meV'] for p in info['refreeze_passes']]
    # pass 1 lays it out afresh and measures that step; pass 2 keeps it
    assert drifts[0] == pytest.approx(STEP_MEV, abs=1e-6)
    assert len(drifts) == 2 and abs(drifts[1]) <= 1e-6
    assert info['refreeze_converged'] is True


def test_relaid_at_every_pass_the_loop_oscillates(n2, monkeypatch):
    """What the loop did before: every pass lays the layout out afresh."""
    import src.properties.optimize as optimize_module
    monkeypatch.setattr(optimize_module, 'curve_layout_carried',
                        lambda npass: curve_layout_carried(1))
    with pytest.warns(RefreezeNotConverged, match='REFREEZE_TOL_MEV'):
        _, info = optimize(RelaidSurface(n2), n2, verbose=False, nudge=0,
                           conv=TIGHT, refreeze=1)
    drifts = [p['drift_meV'] for p in info['refreeze_passes']]
    assert len(drifts) == REFREEZE_MAX_PASSES
    assert all(abs(d) > REFREEZE_TOL_MEV for d in drifts)
    assert np.all(np.sign(drifts[1:]) == -np.sign(drifts[:-1]))


# ------------------------------------------------------------- the curve
#: Hartree: the probes of a virtual curve anchored at 0, one bin wide apart
#: but for 11 and 12, which sit either side of the edge of the second bin
WIDTH = OUTSIDE_CURVE_BIN_EV / HARTREE_TO_EV


def probes(shift):
    """(eps, corrections, Z) with orbital 12 moved by `shift` Hartree: 10 in
    the first bin past the edge's, 11 and 12 across the next bin edge."""
    eps = np.zeros(13)
    eps[9] = 0.0
    eps[10] = 1.5 * WIDTH
    eps[11] = 2.4 * WIDTH
    eps[12] = 2.5 * WIDTH - 1e-4 + shift
    ac = {10: -0.010, 11: -0.012, 12: -0.030}
    return eps, ac, {p: 0.9 for p in ac}


def fit(shift, layout=None, npass=1):
    eps, ac, z = probes(shift)
    return fit_outside_curve(eps, 'virtual', 9, -0.008, (10, 11, 12), ac, z,
                             layout=layout, npass=npass)


def test_a_probe_across_a_bin_edge_moves_a_knot_by_a_jump():
    near, far = fit(0.0), fit(2e-4)
    assert near.bins == ((10, 11, 12),) and far.bins == ((10, 11), (12,))
    # 2e-4 Hartree of probe motion moves the curve at probe 11 by the jump
    # of a median (11's own correction against the mean of 10 and 11)
    e11 = probes(0.0)[0][11]
    assert abs(far(e11)[0] - near(e11)[0]) * HARTREE_TO_EV > 0.02
    # kept, the curve moves with the probes alone, and says which pass
    # decided its structure
    kept = fit(2e-4, layout=dict(near.structure(), decided_at=2), npass=3)
    assert kept.bins == near.bins and kept.decided_at == 2
    assert [k[1] for k in kept.knots] == [k[1] for k in near.knots]
    assert max(abs(a[0] - b[0]) for a, b in zip(near.knots, kept.knots)) < 2e-4
    assert abs(kept(e11)[0] - near(e11)[0]) * HARTREE_TO_EV < 1e-3
    assert kept.as_record()['knots_decided_at_pass'] == [2] * len(kept.knots)


def test_a_dropped_probe_keeps_its_verdict():
    eps, ac, z = probes(0.0)
    z[12] = 0.3  # a satellite where the structure is decided
    first = fit_outside_curve(eps, 'virtual', 9, -0.008, (10, 11, 12), ac, z,
                              npass=1)
    assert first.probes[12]['dropped'].startswith('a satellite')
    # a quasiparticle again here: it stays dropped, the structure carried
    kept = fit_outside_curve(eps, 'virtual', 9, -0.008, (10, 11, 12), ac,
                             {p: 0.9 for p in ac}, layout=first.structure(),
                             npass=2)
    assert kept.bins == first.bins and kept.decided_at == 1
    assert kept.probes[12]['dropped'] == first.probes[12]['dropped']


@pytest.mark.parametrize('change', ['satellite', 'no_quasiparticle', 'probes'])
def test_a_structure_that_no_longer_holds_is_decided_afresh(change):
    eps, ac, z = probes(0.0)
    near = fit_outside_curve(eps, 'virtual', 9, -0.008, (10, 11, 12), ac, z,
                             npass=1)
    members = (10, 11, 12)
    if change == 'satellite':
        z[11] = 0.2
    elif change == 'no_quasiparticle':
        z[11] = 1.3
    else:
        eps = np.append(eps, 3.5 * WIDTH)
        ac, z, members = {**ac, 13: -0.02}, {**z, 13: 0.9}, (10, 11, 12, 13)
    with warnings.catch_warnings(record=True) as caught, collecting([]) as flags:
        warnings.simplefilter('always')
        again = fit_outside_curve(eps, 'virtual', 9, -0.008, members, ac, z,
                                  layout=near.structure(), npass=3)
    assert [f['flag'] for f in flags] == ['outside_curve_layout_redecided']
    assert any('no longer holds at pass 3' in str(w.message) for w in caught)
    assert again.decided_at == 3
    fresh = fit_outside_curve(eps, 'virtual', 9, -0.008, members, ac, z,
                              npass=3)
    assert again.bins == fresh.bins and again.knots == fresh.knots


# ------------------------------------------------------------- water
@pytest.fixture(scope='module')
def curved():
    mol = molecule('water')
    mf = scf_factory(mol)
    chain = ExcitedStateChain(
        mol, scf_factory, mf=mf,
        numerics=g1_numerics(mol, Numerics(qp={'outside_scissor': 'curve'})))
    chain.excitation()
    return mol, chain


@pytest.mark.parametrize('npass', [None, 1, 2])
def test_a_rebuilt_chain_keeps_the_curve_structure_from_pass_2(curved, npass):
    mol, chain = curved
    before = chain.resolved.outside_curve
    assert all(c.bins for c in before.values())
    assert all(c.decided_at is None for c in before.values())
    if npass is None:
        fresh = chain.refreeze(at_coords(mol, DISPLACED))
    else:
        with curve_layout_carried(npass):
            fresh = chain.refreeze(at_coords(mol, DISPLACED))
    fresh.excitation()
    layout = fresh.conventions.outside_curve_layout
    curves = fresh.resolved.outside_curve
    if npass is None:
        assert layout is None
        assert 'outside_curve_layout' not in fresh.conventions.to_record()
        assert all(c.decided_at is None for c in curves.values())
    elif npass == 1:
        assert layout == {'pass': 1, 'sides': {}}
        assert all(c.decided_at == 1 for c in curves.values())
    else:
        assert layout['pass'] == 2
        assert layout['sides'] == {s: c.structure() for s, c in before.items()}
        for side, curve in curves.items():
            assert curve.bins == before[side].bins
            assert curve.decided_at is None   # the walk's own surface's
            assert {p for p, r in curve.probes.items() if 'dropped' in r} == \
                set(before[side].structure()['dropped'])
        assert 'outside_curve_layout' in fresh.conventions.to_record()


def test_a_probe_matched_below_the_bar_redecides_the_structure(curved):
    """The identity of the curve's probes over the walk (`outside_identity`,
    kept at each commit) is held to the explicit set's bar: a probe slot
    that kept less than CONVENTION_SPAN_MIN of its orbital cannot carry."""
    from src.Base.numerics.constants import CONVENTION_SPAN_MIN
    mol, chain = curved
    side, curve = sorted(chain.resolved.outside_curve.items())[0]
    probe = sorted(curve.probes)[0]
    saved = chain.conventions.outside_identity
    chain.conventions.outside_identity = {probe: CONVENTION_SPAN_MIN - 0.05}
    try:
        with collecting([]) as flags, warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with curve_layout_carried(2):
                fresh = chain.refreeze(at_coords(mol, DISPLACED))
            fresh.excitation()
    finally:
        chain.conventions.outside_identity = saved
    assert 'outside_curve_layout_redecided' in [f['flag'] for f in flags]
    assert side not in fresh.conventions.outside_curve_layout['sides']
    assert fresh.resolved.outside_curve[side].decided_at == 2
