"""The analytic Hessians with their coordinates divided over ranks
(`Base.utils.parallel.shared_columns`), on simulated ranks: every rank returns
the same bits, and they are the serial Hessian within the re-association of a
distributed mean field.

Water / cc-pVDZ: the gas phase's Hartree-Fock, dRPA and BSE surfaces, and
states equilibrated in a continuum. More ranks than coordinates leave ranks
without a column.
"""
import threading

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.factorization.isdf_jk import FrozenFrames, isdf_grid
from src.Base.factorization.separable_ri import (ao_values,
                                                 second_factor_columns,
                                                 shell_pair_peaks)
from src.Base.geometry.geometry import displaced
from src.Base.numerics.constants import ISDF_FIT_DERIVATIVE_STEP
from src.Base.utils.parallel.shared_columns import (in_step,
                                                    ranks_share_columns,
                                                    shared)
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.gradients.solvated_hessian import solvated_hessian
from src.gradients import isdf_second_derivative
from src.gradients.isdf_mean_field import isdf_jk_with_force
from tests.isdf_test_grid import duchemin_blase, g1
from tests.test_isdf_hessian import (CASES, DIAGONAL, RI, ExcitedStateChain,
                                     MeanFieldSurface, Numerics, drpa,
                                     excited, kohn_sham, water)
from tests.test_solvated_hessian import (field_at, loop, make_scf, model,
                                         molecule, numerics)

BAR = 1e-7      # Ha/Bohr^2

GAS = {
    'pbe0': lambda: MeanFieldSurface(water(), kohn_sham('pbe0', fitted=True),
                                     numerics=Numerics()),
    'drpa': lambda: drpa(kohn_sham('pbe0', fitted=True)),
    'drpa-sliced': lambda: drpa(kohn_sham('pbe0', fitted=True), sliced=True),
    'bse': lambda: excited(ExcitedStateChain, kohn_sham('hf', fitted=True),
                           DIAGONAL, spin='triplet', bse_tda=True),
    # an interpolated exchange, on tabulated points and on pivoted ones
    **{name: CASES[name] for name in ('ks-isdfk', 'bse-isdfk-ao-products')},
}


def agree(serial, ranks):
    for got in ranks:
        assert np.array_equal(got, ranks[0])
    assert np.abs(ranks[0] - serial).max() < BAR


@pytest.mark.parametrize('name', list(GAS))
def test_the_gas_phase(name):
    agree(GAS[name]().hessian()[0],
          run_simulated(lambda comm: GAS[name]().hessian()[0], 2))


def test_every_displaced_fit_stands_on_the_pairs_of_the_scf(monkeypatch):
    """The exchange a Hessian differentiates keeps the pair list of its mean
    field's own fit over ranks as on one: re-screened at each displaced
    geometry, a pair that crosses the threshold inside the stencil is a step
    in the difference. A distributed SCF leaves the mean field's own handle
    unbuilt, without a list."""
    seen, own = {}, isdf_second_derivative.InterpolatedExchange.__init__

    def kept(self, *args, **kwargs):
        own(self, *args, **kwargs)
        seen.setdefault(threading.get_ident(), []).append(self.layout)
    monkeypatch.setattr(isdf_second_derivative.InterpolatedExchange,
                        '__init__', kept)
    CASES['ks-isdfk']().hessian()
    serial = seen.pop(threading.get_ident())[0]
    run_simulated(lambda comm: CASES['ks-isdfk']().hessian(), 2)
    assert serial is not None and len(seen) == 2
    for layouts in seen.values():
        for layout in layouts:
            assert layout is not None
            for got, want in zip(layout[:2], serial[:2]):
                assert np.array_equal(got, want)


HYDROGEN = (2, 1)       # the atom and axis whose displacement is looked at


def formaldehyde():
    return gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.94 -0.58; H 0 -0.94 -0.58',
                 basis='cc-pvdz', verbose=0)


def peak_ratios(mol, frames):
    """Every shell pair's peak over the reference of the pair screen
    (`separable_ri.shell_pair_mask`), its points on `frames`."""
    points = isdf_grid(mol, counts=g1(mol), auxbasis=RI, frames=frames)
    second, w = second_factor_columns(mol, 2)
    peaks, norms = shell_pair_peaks(mol, ao_values(mol, points), second, w)
    shell = np.repeat(np.arange(mol.nbas), np.diff(mol.ao_loc_nr()))
    owner, first = np.unique(shell[second], return_index=True)
    return peaks / (norms.max() * (w[first] * norms[owner]).max())


def screened_where_a_pair_crosses():
    """Settings whose pair screen drops a pair on one side of the fit's
    stencil about formaldehyde and keeps it on the other."""
    mol = formaldehyde()
    frames, v = FrozenFrames(mol), np.zeros((mol.natm, 3))
    v[HYDROGEN] = 0.5 * ISDF_FIT_DERIVATIVE_STEP
    plus, minus = (peak_ratios(displaced(mol, sign * v), frames)
                   for sign in (1, -1))
    near = (minus > 3e-5) & (minus < 3e-4) & (plus > 0)
    apart = np.zeros_like(minus)
    apart[near] = np.abs(np.log(plus[near] / minus[near]))
    pair = np.unravel_index(np.argmax(apart), apart.shape)
    tol = float(np.sqrt(plus[pair] * minus[pair]))
    assert np.any((plus > tol) != (minus > tol))
    return duchemin_blase(Numerics(isdf={'pair_tol': tol}))


def test_a_pair_at_the_threshold_of_the_screen():
    """The Hessian over ranks is the serial one where a pair crosses the
    screen's threshold inside the stencil; each displaced fit screening for
    itself, it is off by more than 100 Ha/Bohr^2 here."""
    settings = screened_where_a_pair_crosses()

    def hessian(comm=None):
        def unrun(mol):
            mf = isdf_jk_with_force(scf.RHF(mol), auxbasis=RI, counts=g1(mol),
                                    numerics=settings)
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
            return mf
        return MeanFieldSurface(formaldehyde(), unrun,
                                numerics=Numerics()).hessian()[0]
    serial = hessian()
    for got in run_simulated(hessian, 2):
        # the differenced fit's own noise, as for the serial Hessians
        assert np.abs(got - serial).max() < 1e-5


@pytest.mark.parametrize('spin, ground, lr', [
    (None, 'dft', False), ('triplet', 'dft', False), ('singlet', 'dft', True)])
def test_a_state_in_a_continuum(spin, ground, lr):
    def hessian(comm=None):
        mol = molecule()
        num = numerics(mol)
        field = field_at(mol, eps=2.0, eps_static=4.0)
        state = model(mol, spin, ground, 'hf', num,
                      field.transition_environment() if lr else None)
        hess, info = solvated_hessian(state, field, loop(state, field, num),
                                      num, response='fast')
        return np.concatenate([hess.ravel(),
                               info['dipole_derivative'].ravel()])
    agree(hessian(), run_simulated(hessian, 2))


def test_more_ranks_than_items():
    mf = make_scf(molecule()).run()

    def rank(comm):
        with ranks_share_columns(mf):
            out = shared(lambda part: (np.array(part) ** 2,), [1.0, 2.0])[0]
            nested = shared(lambda part: (
                shared(lambda p: (np.array(p),), part)[0],), [3.0, 4.0])[0]
            with in_step():
                size = comm.Get_size()
        return out, nested, size
    for out, nested, size in run_simulated(rank, 3):
        assert np.array_equal(out, [1.0, 4.0])
        assert np.array_equal(nested, [3.0, 4.0])
        assert size == 3
