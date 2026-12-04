"""A derivative coupling between excited states over a degenerate orbital pair.

A pair of orbitals whose energies lie within COUPLING_DEGENERACY_TOL has no
canonical rotation, so both terms of the coupling hold its rotation at zero
and the pair moves with the symmetric-gauge part A^sym:

- the interstate element's multiplier solve holds the pair's Lambda at zero
  for its own fold alone (`interstate_gradient_of`'s `held`): the chain's
  `_multiplier_free` is the complement of `held` inside the fold and None
  before and after it, also when the fold raises;
- the multiplier solve leaves Lambda at zero on a held pair and solves the
  others (`solve_lambda`'s `free`, water/cc-pVDZ DF-RHF);
- a held pair's Fock element is not held at zero, so the fold's Fock partial
  takes a group's Lambda on it (the adjoint on the group's e0 = F +
  Sigma_x - v_xc), and on no canonical pair or diagonal element.

`test_coupling_degenerate_pairs_fd.py` checks the coupling against a finite
difference on s-triazine; `test_coupling_refusals.py` the configuration term.
"""
import numpy as np
import pytest
from pyscf import gto

from src.Base.numerics.constants import COUPLING_DEGENERACY_TOL
from src.Base.numerics.numerics import Numerics
from src.gradients.gwbse.reverse_fold import ReversePass, ReverseState
from src.gradients.mean_field_response import solve_lambda
from src.gradients.orbital_coupling import coupling_degenerate_pairs
from tests.molecules import WATER
from tests.reference_scf import rhf_df_jkfit


class Phase:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Seeds:
    def casida_seeds(self, shared, solution, n, m):
        return (None, None, None, None)

    def one_body_seed(self, shared, solution, n, m):
        return None


class StubChain:
    _multiplier_free = None

    def __init__(self):
        self.follower = self.quasiparticles = Seeds()

    def phase(self, name):
        return Phase()


class Solution:
    omega = np.array([0.1, 0.2])


def _state(eps_bar, lam):
    return ReverseState(xc=None, block=None, x_bar=None, d_bar=None,
                        d_sigma=None, d_bar_bare=None, eps_bar=eps_bar,
                        mask=None, lam=lam, qp_h=None, seed_set=None, pairs=())


def test_coupling_pairs_are_those_inside_the_tolerance():
    eps = np.array([-1.0, -1.0 + 0.5 * COUPLING_DEGENERACY_TOL,
                    -1.0 + 2.0 * COUPLING_DEGENERACY_TOL, 0.3])
    held = coupling_degenerate_pairs(eps)
    assert held[0, 1] and held[1, 0]
    assert not held[1, 2] and not held[0, 2] and not held[0, 3]
    assert not held.diagonal().any()


@pytest.mark.parametrize('raises', [False, True])
def test_the_interstate_fold_holds_its_pairs_alone(monkeypatch, raises):
    chain = StubChain()
    rp = ReversePass(chain)
    held = np.zeros((4, 4), bool)
    held[1, 2] = held[2, 1] = True
    seen = []

    def fold(shared, *seeds, release_tape=True, h_bar=None):
        seen.append(chain._multiplier_free)
        if raises:
            raise RuntimeError('fold')
        return np.zeros((2, 3)), {}

    monkeypatch.setattr(rp, 'fold_to_nuclei', fold)
    if raises:
        with pytest.raises(RuntimeError):
            rp.interstate_gradient_of(None, Solution(), 0, 1, held=held)
    else:
        rp.interstate_gradient_of(None, Solution(), 0, 1, held=held)
    assert np.array_equal(seen[0], ~held)
    assert chain._multiplier_free is None
    if not raises:
        rp.interstate_gradient_of(None, Solution(), 0, 1)
        assert seen[1] is None


def test_a_held_pair_takes_the_groups_fock_partial():
    chain = StubChain()
    rp = ReversePass(chain)
    rng = np.random.default_rng(3)
    eps_bar = rng.standard_normal(4)
    lam = rng.standard_normal((4, 4))
    st = _state(eps_bar, lam)
    assert rp._fock_partial(st) is eps_bar          # nothing held
    held = np.zeros((4, 4), bool)
    held[1, 2] = held[2, 1] = True
    chain._multiplier_free = ~held
    want = np.diag(eps_bar)
    want[1, 2], want[2, 1] = lam[1, 2], lam[2, 1]
    assert np.array_equal(rp._fock_partial(st), want)
    assert rp._fock_partial(_state(eps_bar, None)) is eps_bar   # no group


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0)
    return mol, rhf_df_jkfit(mol)


def test_the_multiplier_solve_holds_a_held_pair_at_zero(water):
    mol, mf = water
    nocc = mol.nelectron // 2
    norb = len(mf.mo_energy)
    rng = np.random.default_rng(9)
    a = rng.standard_normal((norb, norb))
    y_e = a - a.T
    held = np.zeros((norb, norb), bool)
    held[nocc, nocc + 1] = held[nocc + 1, nocc] = True
    held[1, 2] = held[2, 1] = True
    lam_all = solve_lambda(mf, y_e, nocc, Numerics())[0]
    lam = solve_lambda(mf, y_e, nocc, Numerics(), free=~held)[0]
    assert np.abs(lam_all[held]).min() > 1e-6
    assert not lam[held].any()
    off = ~held & ~np.eye(norb, dtype=bool)
    assert np.abs(lam[off]).max() > 1e-3


def test_a_member_of_a_degenerate_pair_of_roots_is_flagged():
    from src.Base.numerical_flags import collecting
    from src.Base.numerics.constants import COUPLING_GAP_MIN
    from src.gradients.gwbse.derivative_coupling import flag_degenerate_state
    held = np.zeros((3, 3), bool)
    held[0, 1] = held[1, 0] = True
    omega = np.array([0.10, 0.12, 0.12 + 0.5 * COUPLING_GAP_MIN, 0.15])
    raised = []
    with collecting(raised), pytest.warns(RuntimeWarning, match='degenerate'):
        assert flag_degenerate_state(omega, (1, 3), ('a', 'b'), held)
    assert [f['flag'] for f in raised] == ['coupling_degenerate_state']
    raised = []
    with collecting(raised):
        # two roots with no partner, or no held pair: nothing
        assert not flag_degenerate_state(omega, (0, 3), ('a', 'b'), held)
        assert not flag_degenerate_state(omega, (1, 3), ('a', 'b'),
                                         np.zeros((3, 3), bool))
    assert raised == []
