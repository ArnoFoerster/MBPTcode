"""A window edge on a root the pole fit does not carry leaves the window.

The outside curve is anchored on the window edge's own solved root. Where the
pole model fitted at the reference has no root of pole strength
`qp.sop_refit_z_min`, the orbital is frozen on the log-spaced start poles
instead (`sop_qp_root_refit`), and the root it takes there can weigh above
QP_WINDOW_Z_MIN while being the start-pole model's, not a quasiparticle's:
HPO/def2-TZVPP, BHLYP, orbital 14, analytic continuation +1.34 eV at Z 0.955,
start-pole root +6.40 eV at Z 0.70 with every other knot at +1.3 eV, so the
virtual members fell below the edge (`CurveCrossesGap`).

Where the outside curve is placed, such an edge whose root lies more than
QP_FALLBACK_AC_AGREE_EV from the analytic continuation's shift leaves the
set and the orbital inward is the edge (`QuasiparticleSet.demote_edges`); an
edge whose start-pole root agrees with the continuation is a quasiparticle
and stays as solved. A window orbital in that state that is not an edge is
refused (`refuse_fallback_roots`). A root of pole strength outside (0, 1]
stays as solved, the edge too (`test_qp_root_demotion`).

The case is `test_qp_low_weight_outside`'s ethylene/cc-pVDZ admitted set with
the outside curve, orbital 17 the highest explicit virtual, whose first fit
is planted to carry Z = 0.03 (no quasiparticle). Its root on the start poles
is then either the real one (a quasiparticle's weight, agreeing with the
continuation) or the real one moved up by 5 eV at Z = 0.70, the hpo case.
"""
import copy
import functools
import os
import sys

import numpy as np
import pytest
from pyscf import gto

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.Base.declaration import Excitation, GroundState, QPStates
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import (HARTREE_TO_EV,
                                         QP_FALLBACK_AC_AGREE_EV)
from src.Base.numerics.numerics import numerics_of
from src.SingleReference.GW import contour_deformation, sum_over_poles
from src.SingleReference.GW.qp_states import FallbackRootNotQuasiparticle
from src.gradients.gwbse.diagnostics import qp_bookkeeping
from src.properties.excitations import SurfaceSpec, driven_chain, surface_of
from tests.test_qp_root_demotion import (ETHYLENE, FLAGGED, N_POLES, NFREQ_CD,
                                         factory)

#: The planted pole strength of the first fit: below the refit bar.
LOST_Z = 0.03
#: The comb's root: this far above the real one, with this pole strength.
COMB_SHIFT_EV, COMB_Z = 5.0, 0.70


def plant_lost_fit(real, shift_ev):
    """`qp_energy_sop` returning orbital FLAGGED's first root with Z = LOST_Z
    (the fitted model has no quasiparticle); its later calls, on the start
    poles, are the real root moved up by shift_ev at Z = COMB_Z, or the real
    one where shift_ev is zero."""
    calls = []

    @functools.wraps(real)
    def planted(p, *args, **kwargs):
        w, z = real(p, *args, **kwargs)
        if p != FLAGGED:
            return w, z
        if not calls:
            calls.append(p)
            return w, LOST_Z
        return (w, z) if not shift_ev else (w + shift_ev / HARTREE_TO_EV,
                                            COMB_Z)
    return planted


def curve_case(shift_ev):
    """(mol, surface, chain, flags) of the admitted-set SOP S1 with the
    outside curve and orbital FLAGGED's lost fit, evaluated once."""
    with pytest.MonkeyPatch.context() as patch:
        planted = plant_lost_fit(sum_over_poles.qp_energy_sop, shift_ev)
        patch.setattr(sum_over_poles, 'qp_energy_sop', planted)
        patch.setattr(contour_deformation, 'qp_energy_sop', planted)
        mol = gto.M(atom=ETHYLENE, unit='Bohr', basis='cc-pvdz', verbose=0,
                    max_memory=4000)
        spec = SurfaceSpec(
            GroundState('rpa', 'hf'), chi0='space-time', residues='sop',
            factorization='isdf', qp_states=QPStates(),
            numerics=numerics_of({'grid_accuracy': 'G3', 'n_poles': N_POLES,
                                  'nfreq_cd': NFREQ_CD,
                                  'qp_hamiltonian': False, 'qp_switch': None,
                                  'outside_scissor': 'curve'}))
        surface = surface_of(spec, Excitation('singlet', root=1), mol, factory)
        chain = driven_chain(surface)
        flags = []
        with collecting(flags):
            chain.excitation(mol, chain.mf0)
    return mol, surface, chain, flags


@pytest.fixture(scope='module')
def disagreeing():
    return curve_case(COMB_SHIFT_EV)


@pytest.fixture(scope='module')
def agreeing():
    return curve_case(0.0)


def test_an_edge_on_a_comb_root_leaves_and_the_orbital_inward_is_the_edge(
        disagreeing):
    mol, surface, chain, flags = disagreeing
    assert FLAGGED not in {int(p) for p in chain.resolved.qp_set}
    low = chain.resolved.qp_low_weight
    assert set(low) == {FLAGGED}
    # the comb's root weighs above the bar: the weight alone keeps it
    assert low[FLAGGED]['z'] == pytest.approx(COMB_Z)
    assert low[FLAGGED]['shift_eV'] - low[FLAGGED]['continuation_eV'] \
        > QP_FALLBACK_AC_AGREE_EV
    assert 'qp_edge_root_demoted' in {f['flag'] for f in flags}
    assert FLAGGED in qp_bookkeeping(surface, mol)['outside']
    curve = chain.resolved.outside_curve['virtual']
    assert curve.anchor == FLAGGED - 1 and FLAGGED in curve.members


def test_an_edge_on_a_root_beside_the_continuation_stays(agreeing):
    _, _, chain, flags = agreeing
    assert FLAGGED in {int(p) for p in chain.resolved.qp_set}
    assert not chain.resolved.qp_low_weight
    assert 'qp_edge_root_demoted' not in {f['flag'] for f in flags}
    assert chain.resolved.outside_curve['virtual'].anchor == FLAGGED


def fallback_case(chain, gap_ev):
    """The refusal on a window orbital (FLAGGED - 1) whose fit lost its
    quasiparticle, with its start-pole root gap_ev from the continuation's."""
    eps = np.asarray(chain.mf0.mo_energy, float)
    p = FLAGGED - 1
    qp = eps.copy()
    qp[p] += 0.02
    free = {p: 0.02 + gap_ev / HARTREE_TO_EV}
    held = chain.qp_refit_orbitals
    chain.qp_refit_orbitals = {chain.resolved.slot(p)}
    try:
        chain.quasiparticles.refuse_fallback_roots(eps, qp, free, None)
    finally:
        chain.qp_refit_orbitals = held


def test_a_window_orbital_with_a_comb_root_is_refused(agreeing):
    _, _, chain, _ = agreeing
    with pytest.raises(FallbackRootNotQuasiparticle, match='no quasiparticle'):
        fallback_case(chain, 2.0 * QP_FALLBACK_AC_AGREE_EV)


def test_a_start_pole_root_beside_the_continuation_is_kept(agreeing):
    _, _, chain, _ = agreeing
    fallback_case(chain, 0.2 * QP_FALLBACK_AC_AGREE_EV)


def test_the_refit_set_is_the_chains_own(agreeing):
    """Recorded by the reference solve, copied (not shared) by a chain copy,
    empty on a chain built afresh."""
    mol, _, chain, _ = agreeing
    assert chain.resolved.slot(FLAGGED) in chain.qp_refit_orbitals
    twin = copy.copy(chain)
    assert twin.qp_refit_orbitals == chain.qp_refit_orbitals
    assert twin.qp_refit_orbitals is not chain.qp_refit_orbitals
    fresh = type(chain)(mol, factory, bse_tda=True, numerics=chain.settings)
    assert fresh.qp_refit_orbitals == set()
