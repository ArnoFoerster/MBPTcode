"""The Davidson's entry points read their choices off the one `Numerics`.

`solve_casida_davidson`, `solve_bse_isdf`, `solve_bse_df` and `solve_bse`
must not take the root count, the residual, the cycle cap, the guess count
and the preconditioner as keywords with defaults of their own -- a 1e-5
residual where the chain converges to BSE_DAVIDSON_CONV_TOL (1e-8), 100
cycles where it allows BSE_FORCE_MAX_CYCLE, 50 in `casida_rows`, 3 roots in
one entry point and 5 in the others -- since a stand-alone solve and the
chain's would be two answers to one question. They take `numerics` and read
`numerics.bse` (`davidson.bse_settings`), whose defaults are the chain's;
`casida_rows` is handed the values and reads its linear-dependence floor
from DAVIDSON_LINDEP, and the guess factor lives in constants.py.

A setting they do not read is refused: the self-energy of the GW-BSE surfaces
(`qp.continued_points`, `qp.exact_poles`), where the entry solves its own
quasiparticles and would return the ordinary ones. Energies handed in as an
array solve none and pass.

Water/STO-3G RHF with density fitting; small Casida and BSE solves.
"""
import inspect

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics import constants
from src.Base.numerics.numerics import Numerics
from src.Base.pyscf.pyscf_interface import (get_density_fitting_coefficients,
                                            get_orbital_energies)
from src.SingleReference.BSE import solve as bse
from src.SingleReference.BSE.unrestricted import unrestricted_bse
from src.SingleReference.GW.contour_deformation import solve_qp_energy_contour
from src.SingleReference.GW.evGW import evgw_eigenvalues
from src.SingleReference.GW.imaginary_axis import solve_qp_energy_imaginary_axis
from src.SingleReference.GW.qsGW import qsgw_eigenvalues
from src.SingleReference.GW.scgw import solve_qp_energy_scgw
from src.SingleReference.GW.scgw_vertex import ScGWVertex
from src.SingleReference.GW.space_time import solve_qp_diagonal_space_time
from src.SingleReference.GW.steom_unrestricted import steom_unrestricted
from src.SingleReference.LinearResponse import (block_actions, davidson,
                                                trial_space)
from src.SingleReference.LinearResponse.linear_response import (
    LinearResponseSolver)
from tests.molecules import WATER

CHOICES = ('nroots', 'conv_tol', 'max_cycle', 'guess_factor',
           'preconditioner')
H2O = WATER
SURFACE_SELF_ENERGIES = ({'continued_points': 16}, {'exact_poles': True})


def test_the_entry_points_take_the_object():
    for fn in (davidson.solve_casida_davidson, bse.solve_bse_isdf,
               bse.solve_bse_df, bse.solve_bse):
        params = inspect.signature(fn).parameters
        assert 'numerics' in params, fn.__name__
        assert not set(CHOICES) & set(params), fn.__name__


def test_one_default_per_choice():
    b = Numerics().bse
    assert davidson.bse_settings(None, *CHOICES) == (
        constants.BSE_DAVIDSON_NROOTS, constants.BSE_DAVIDSON_CONV_TOL,
        constants.BSE_FORCE_MAX_CYCLE, constants.DAVIDSON_GUESS_FACTOR,
        constants.DAVIDSON_PRECONDITIONER)
    assert davidson.bse_settings(None, *CHOICES) == tuple(
        getattr(b, name) for name in CHOICES)
    rows = inspect.signature(trial_space.casida_rows).parameters
    for name in ('tol_residual', 'max_cycle', 'nroots'):
        assert rows[name].default is inspect.Parameter.empty, name
    assert 'lindep' not in rows
    assert not hasattr(davidson, 'GUESS_FACTOR')


def test_a_stand_alone_solve_reaches_the_chains_residual():
    """In numbers: the default solve's roots stand at the chain's
    residual, where the 1e-5 default left them above it."""
    mol = gto.M(atom=H2O, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis='def2-svp-jkfit')
    mf.conv_tol = 1e-12
    mf.kernel()
    nocc = mol.nelectron // 2
    lr = LinearResponseSolver(
        get_orbital_energies(mf, representation='spatial'),
        coeff_df=get_density_fitting_coefficients(mol, mf,
                                                  representation='spatial'),
        spin_mode='restricted')
    om, X, Y = davidson.solve_casida_davidson(lr, nocc)
    assert len(om) == constants.BSE_DAVIDSON_NROOTS
    act, diag = block_actions.block_action(lr, nocc, 'RPA', None, None)
    shape = (-1,) + diag.shape
    Ax, Bx = act(X.T.reshape(shape))
    Ay, By = act(Y.T.reshape(shape))
    top = (Ax + By).reshape(len(om), -1) - om[:, None] * X.T
    bot = (Bx + Ay).reshape(len(om), -1) + om[:, None] * Y.T
    r = np.sqrt(np.sum(top**2, axis=1) + np.sum(bot**2, axis=1))
    assert r.max() <= constants.BSE_DAVIDSON_CONV_TOL, r


def water(method=scf.RHF):
    mol = gto.M(atom=H2O, basis='sto-3g', verbose=0)
    mf = method(mol).density_fit(auxbasis='def2-svp-jkfit')
    mf.kernel()
    return mf


@pytest.mark.parametrize('setting', SURFACE_SELF_ENERGIES,
                         ids=lambda s: next(iter(s)))
@pytest.mark.parametrize('entry, options', [
    ('solve_bse', dict(solver='dense', integrals='isdf')),
    ('solve_bse', dict(solver='dense', integrals='df')),
    ('solve_bse', dict(solver='davidson', integrals='isdf')),
    ('solve_bse_isdf', {}),
    ('solve_bse_isdf', dict(self_consistency='evGW')),
    ('solve_bse_df', {}),
])
def test_a_self_energy_of_the_surfaces_is_refused(entry, options, setting):
    """Before any factor or quasiparticle: the space-time route returned the
    ordinary continuation under this setting."""
    mf = water()
    name = next(iter(setting))
    with pytest.raises(ValueError, match=f'{entry}.* does not read.*{name}'):
        getattr(bse, entry)(mf, mf.mol, mf.mol.nelectron // 2,
                            numerics=Numerics(qp=setting), **options)


@pytest.mark.parametrize('setting', SURFACE_SELF_ENERGIES,
                         ids=lambda s: next(iter(s)))
@pytest.mark.parametrize('integrals', ['isdf', 'df'])
def test_the_unrestricted_entries_refuse_it(integrals, setting):
    mf = water(scf.UHF)
    for entry in (bse.solve_bse, unrestricted_bse):
        with pytest.raises(ValueError,
                           match='unrestricted_bse does not read'):
            entry(mf, mf.mol, integrals=integrals,
                  numerics=Numerics(qp=setting))


@pytest.mark.parametrize('setting', SURFACE_SELF_ENERGIES,
                         ids=lambda s: next(iter(s)))
def test_the_self_consistent_loops_refuse_it(setting):
    mf, numerics = water(), Numerics(qp=setting)
    for mode in ('casida', 'imagfrequency', 'space-time'):
        with pytest.raises(ValueError, match='evgw_eigenvalues does not read'):
            evgw_eigenvalues(mf, mode=mode, numerics=numerics)
    with pytest.raises(ValueError, match='qsgw_eigenvalues does not read'):
        qsgw_eigenvalues(mf, numerics=numerics)


@pytest.mark.parametrize('setting', SURFACE_SELF_ENERGIES,
                         ids=lambda s: next(iter(s)))
@pytest.mark.parametrize('driver, method, args, options', [
    (solve_qp_diagonal_space_time, scf.RHF, (5,), {}),
    (solve_qp_energy_contour, scf.RHF, (5, [4]), {}),
    (solve_qp_energy_imaginary_axis, scf.RHF, (5, 4), {}),
    (solve_qp_energy_scgw, scf.RHF, (5,), {'vertex': ScGWVertex()}),
    (steom_unrestricted, scf.UHF, (None,), {}),
], ids=lambda v: getattr(v, '__name__', None))
def test_the_one_shot_drivers_refuse_it(driver, method, args, options, setting):
    mf = water(method)
    with pytest.raises(ValueError, match=f'{driver.__name__} does not read'):
        driver(mf, mf.mol, *args, numerics=Numerics(qp=setting), **options)


def test_energies_handed_in_pass_with_the_setting():
    """The check of a run compares two kernels on the run's own energies and
    settings: nothing is solved on the self-energy, so nothing is refused."""
    mf = water()
    nocc = mf.mol.nelectron // 2
    roots = [bse.solve_bse_df(mf, mf.mol, nocc, qp=mf.mo_energy,
                              numerics=Numerics(qp=qp))[0]
             for qp in ({}, *SURFACE_SELF_ENERGIES)]
    for other in roots[1:]:
        assert np.array_equal(roots[0], other)
