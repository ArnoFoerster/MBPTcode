"""`calc_qp_energy(continuation=...)`: the contour and the pole model in production.

`mode` is the chi0 realization and `continuation` is how that chi0 reaches the
real axis. The reference is the `qp_routes` section of
`tests/baseline_forward_routes.json`, a reference calculation on
water, formaldehyde and thioformaldehyde (cc-pVDZ, density-fitted RHF on
cc-pvdz-ri, conv_tol 1e-12, conv_tol_grad 1e-11) through the gradient chain's
`qp_gradient_space_time(want_grad=False)`. Geometries, shell counts and the SCF
energy are read from the record, so the gate compares against the run that
produced it.

`ExcitedStateChain` fits M with `separable_ri.fit_M_streaming` on its frozen
pair layout, which at the reference geometry is the geometry's own screen, so
its X_mo and D are `space_time.separable_factors`' bit for bit (gated below).
The gates hand production the chain's factors through the `factors` hook so
the fit is formed once per molecule.

The record was written with a fit whose Gram matrix runs over the screened
pairs alone, a different estimator wherever the screen drops pairs. The routes
are therefore pinned bitwise to a recording through the one fit
(tests/one_fit_pins.json), and the record is held within `RECORD_MOVE_EV` /
`RECORD_MOVE_Z` of it: water keeps all 576 pairs, formaldehyde drops 6 of 1444,
thioformaldehyde 114 of 1764.

  cd    energy and Z bitwise on all nine rows.
  lap   energy and Z bitwise on all nine rows. Every record row carries
        `residue_route_taken` 'laplace', so all nine gate the cosh transform
        itself. Against `cd` the six frontier rows, which sweep no residue,
        agree to a few ulp (two solves); the three homo-1 rows that sweep one differ by at most
        6.9e-14 eV in the root and 3.2e-15 in Z, the quadrature's difference.
        The bare Laplace fit at the frequencies the converged roots ask for
        is at most 2.5e-11, against the 1e-08 of `LAPLACE_SCREENING_TOL`.
  sop   energy and Z bitwise against the pins. Against the record the root
        may be one ulp out: the audit chain starts the pole model's Newton at
        the contour root, production at eps_p pushed off its own pole; both
        reach the same fixed point, and the last accepted step (|step| <
        QP_ROOT_TOL) rounds differently from the two starts. Seeding
        production from the contour root would cost a full O(N^4) contour
        solve per state, the expense the pole model exists to avoid.
        `SOP_SEED_TOL_EV` covers the difference.
  pade  bitwise against the pinned `space-time` row, which is
        `calc_qp_energy(mode='space-time')` itself, and not against the
        `st-pade` row: that is the gradient chain's Pade on the contour grid
        (ntau 24, e_min half the gap), a different quadrature, and the test
        asserts the two differ.
"""
import json
import pathlib

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.numerics import QP_SCHEME_D, Numerics
from src.Base.numerics.constants import (CD_NFREQ, HARTREE_TO_EV,
                                         LAPLACE_SCREENING_TOL)
from src.SingleReference.GW.real_screening import ResidueRefused
from src.SingleReference.GW.contour_deformation import (cd_frequency_grid,
                                                        solve_qp_energy_contour)
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.SingleReference.GW.space_time import separable_factors
from src.gradients.gwbse.excited_state import ExcitedStateChain
from tests.isdf_test_grid import g1, g1_numerics
from tests.pins import (assert_pin, assert_same, blas_identity, matches,
                        pin_bar, recorded_blas)

BASELINE_RECORD = (pathlib.Path(__file__).resolve().parent
                   / 'baseline_forward_routes.json')
BASELINE = json.loads(BASELINE_RECORD.read_text())['qp_routes']
#: The record's rows re-recorded through the one fit.
#: thioformaldehyde re-recorded after sulfur's pivot parent gained core shells.
PINS = json.loads((pathlib.Path(__file__).resolve().parent
                   / 'one_fit_pins.json').read_text())['qp_routes']
#: The BLAS each file was recorded on: bitwise there, the bar of each
#: quantity class off it (tests/pins.py).
BASELINE_BLAS = recorded_blas(BASELINE_RECORD)
PINS_BLAS = recorded_blas(pathlib.Path(__file__).resolve().parent
                          / 'one_fit_pins.json')

MOLECULES = ('water', 'formaldehyde', 'thioformaldehyde')
#: Routes read off a Pade continuation, which amplifies the fit's last bits:
#: their pins take the 'continued' bar.
CONTINUED_ROUTES = ('st-pade', 'space-time')

#: How far each molecule's roots (eV) and pole strengths sit from the record,
#: with headroom: the ISDF grid the record predates moves them, 0.96 meV on
#: water, 2.1 meV on formaldehyde and 2.8 meV on thioformaldehyde. The dense
#: routes do not move.
RECORD_MOVE_EV = {'water': 1.1e-3, 'formaldehyde': 2.4e-3,
                  'thioformaldehyde': 3.1e-3}
RECORD_MOVE_Z = {'water': 5e-5, 'formaldehyde': 1e-5,
                 'thioformaldehyde': 1e-4}
#: Added to `RECORD_MOVE_EV` for the space-time row alone, in eV: the record
#: was written on a W frequency grid that does not span the range its
#: transform is fitted over, which moves that row by -4.967e-4 (water),
#: -2.574e-4 (formaldehyde) and +4.53e-6 (thioformaldehyde).
W_GRID_MOVE_EV = {'water': 5e-4, 'formaldehyde': 2.6e-4,
                  'thioformaldehyde': 5e-6}

#: Largest quasiparticle energy difference the sop gate accepts, in eV: the
#: route differs from the record only in the Newton seed, whose last-step
#: rounding is worth one ulp of the root.
SOP_SEED_TOL_EV = 1e-12
#: How far the record's sop rows sit from the pins beyond the one fit's move:
#: the frequency pass factorizes 1 - chi0(i.nu) by Cholesky where the record
#: took an LU, and the pole fit amplifies that rounding to 8.0e-10 eV (water
#: homo-1) and 2.1e-11 in Z.
SOP_FACTORIZATION_MOVE_EV = 2e-9
SOP_FACTORIZATION_MOVE_Z = 1e-10
#: How far merging coalesced poles (SOP_POLE_MERGE_TOL) puts the sop rows
#: from the record: at most 3.8e-5 eV and 2.8e-5 in Z (thioformaldehyde
#: HOMO-1, whose fit keeps 8 of 12 poles; 1.5e-6 eV on water's HOMO). Against
#: the contour route on the same grid the rows sit within 0.0012 meV, that
#: HOMO-1 at 0.038 meV.
SOP_POLE_MERGE_MOVE_EV = 5e-5
SOP_POLE_MERGE_MOVE_Z = 5e-5
#: How far the sop rows may sit from their pins under another BLAS than the
#: pins' (bitwise under theirs): the pole fit takes discrete steps -- how many
#: poles it keeps, which it merges -- and round-off in the screening it fits
#: flips a step, which moves the root by more than the cross-BLAS bar of a
#: continuation. Measured on water's HOMO-1 under OpenBLAS: 5.5e-7 to 1.3e-6
#: eV and 4.5e-7 to 4.8e-7 in Z (every other row within 1.3e-11 eV and
#: 3.4e-13). The fit stays as it is; the bars are the measured moves with
#: headroom, eight and four times.
SOP_CROSS_BLAS_MOVE_EV = 1e-5
SOP_CROSS_BLAS_MOVE_Z = 2e-6

#: What the two residue backends of one contour may differ by, in eV and in Z.
#: They solve the same equation; only the rows that sweep a residue differ.
LAPLACE_CD_TOL_EV = 1e-12
LAPLACE_CD_TOL_Z = 1e-13

#: The anchor step of the Z cross-check, in Hartree, and the agreement a
#: central difference of a Newton root reaches against the closed-form slope.
Z_ANCHOR_STEP = 1e-4
Z_ANCHOR_TOL = 1e-6

_CASES = {}


def case(name):
    """(mol, mf, chain factors, chain, records) for one baseline molecule.

    Built once per molecule and shared, since every gate here reads the same
    mean field: two SCF solutions of one molecule differ by more than the
    continuations being compared.
    """
    if name in _CASES:
        return _CASES[name]
    records = BASELINE[name]['records']
    rec = records[0]
    mol = gto.M(atom=rec['atom'], basis=rec['basis'], verbose=0,
                max_memory=8000)

    def scf_factory(m):
        mf = scf.RHF(m).density_fit(auxbasis=rec['auxbasis'])
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-11
        mf.max_cycle = 200
        mf.kernel()
        assert mf.converged
        return mf

    mf = scf_factory(mol)
    assert matches(mf.e_tot, rec['e_scf'], BASELINE_BLAS,
                   quantity='energy'), (
        f'{name}: this mean field is {mf.e_tot!r} and the record was written '
        f'on {rec["e_scf"]!r}; every number below inherits the orbitals, so '
        f'nothing bitwise can hold across that.')
    assert rec['cd_grid']['nfreq_cd'] == CD_NFREQ, (
        'the recorded contour grid grew past its starting size; the gate below '
        'builds it at CD_NFREQ')
    chain = ExcitedStateChain(
        mol, scf_factory, mf=mf,
        numerics=g1_numerics(mol, Numerics(isdf={'basis': rec['basis'], 'auxbasis': rec['auxbasis'], 'counts': rec['isdf']['counts'], 'n_start': rec['isdf']['n_start']},
                                           qp={'residue_route': 'explicit', **QP_SCHEME_D},
                                           quadrature={'ntau_gw': rec['cd_grid']['ntau_gw'], 'nfreq_cd': CD_NFREQ})))
    _CASES[name] = (mol, mf, chain.factors_at(mol, mf)[:2], chain, records)
    return _CASES[name]


def cd_numerics(records):
    """The baseline's tau count, for whichever route the continuation takes:
    the contour's `ntau_gw` and the space-time Pade's `ntau_st`."""
    ntau = records[0]['cd_grid']['ntau_gw']
    return Numerics(quadrature={'ntau_gw': ntau, 'ntau_st': ntau})


def contour_run(name, continuation):
    """The whole baseline orbital set of one molecule, one call, with Z."""
    mol, mf, factors, chain, records = case(name)
    states = [rec['orbital'] for rec in records]
    energies, z = calc_qp_energy(mf, state=states, mode='space-time',
                                 continuation=continuation, return_z=True,
                                 factors=factors,
                                 numerics=cd_numerics(records))
    return records, energies, z


def assert_pinned(name, rec, route, energy, pole_strength=None, slack=0.0,
                  z_slack=0.0):
    """`energy` (and Z) bitwise the one-fit pin of `route` for `rec`, and
    the record within the one fit's move of it (plus `slack` eV and
    `z_slack` in Z)."""
    where = (name, rec['orbital_label'], route)
    pin = PINS[name][rec['orbital_label']][route]
    row = rec['routes'][route]
    assert row['status'] == 'ok'
    quantity = 'continued' if route in CONTINUED_ROUTES else 'energy'
    # the pole fit's steps under another BLAS (SOP_CROSS_BLAS_MOVE_EV)
    stepped = route == 'sop' and PINS_BLAS != blas_identity()
    if stepped:
        gap = abs(energy - pin['energy_eV'])
        assert gap <= SOP_CROSS_BLAS_MOVE_EV, (where, f'{gap:.3e} eV')
    else:
        assert_pin(energy, pin['energy_eV'], PINS_BLAS, 'eV', quantity=quantity,
                   label=where)
    moved = abs(energy - row['energy_eV'])
    assert moved <= RECORD_MOVE_EV[name] + slack, (where, moved)
    if pole_strength is not None:
        if stepped:
            gap = abs(pole_strength - pin['z'])
            assert gap <= SOP_CROSS_BLAS_MOVE_Z, (where, f'Z {gap:.3e}')
        else:
            assert_pin(pole_strength, pin['z'], PINS_BLAS, '1',
                       quantity=quantity, label=where)
        moved = abs(pole_strength - row['z'])
        assert moved <= RECORD_MOVE_Z[name] + z_slack, (where, moved)


@pytest.mark.parametrize('name', MOLECULES)
def test_the_chain_factors_are_productions(name):
    """X_mo and D of the chain are `separable_factors`' at the same grid, to
    a few ulp: both fit with `fit_M_streaming` on the same points and pairs,
    two fits."""
    mol, mf, factors, chain, records = case(name)
    rec = records[0]
    x_mo, d, _, _ = separable_factors(mf, mol, auxbasis=rec['auxbasis'],
                                      counts=rec['isdf']['counts'],
                                      n_start=rec['isdf']['n_start'])
    assert_same(factors[0], x_mo, unit='1', quantity='root', label='X_mo')
    assert_same(factors[1], d, unit='1', quantity='root', label='D')


@pytest.mark.parametrize('name', MOLECULES)
def test_contour_grid_reproduces_the_chain(name):
    """`cd_frequency_grid` is the chain's `_build_cd_grid`, to a few ulp (the
    test builds it again).

    Production may not depend on `src.gradients`, so the helper is a copy,
    pinned to the chain's on every molecule: the quadrature, its weights, the
    imaginary-time axis and the cosine transform between them.
    """
    mol, mf, factors, chain, records = case(name)
    eps = np.asarray(mf.mo_energy, float)
    nu, weights, grid, w0 = cd_frequency_grid(
        eps, mol.nelectron // 2, ntau=records[0]['cd_grid']['ntau_gw'],
        nfreq_cd=CD_NFREQ)
    assert_same(nu, chain.conventions.nu, quantity='root', label='nu')
    assert_same(weights, chain.conventions.wt, quantity='root', label='wt')
    assert_same(w0, chain.conventions.w0_cd, quantity='root', label='w0')
    assert_same(grid.tau_points, chain.conventions.gw_grid.tau_points,
                unit='1', quantity='root', label='tau points')
    assert_same(grid.tau_weights, chain.conventions.gw_grid.tau_weights,
                unit='1', quantity='root', label='tau weights')
    assert_same(grid.cosft_wt, chain.conventions.gw_grid.cosft_wt, unit='1',
                quantity='root', label='cosine weights')
    assert_pin(w0, records[0]['cd_grid']['e_min_gw'], BASELINE_BLAS,
               quantity='energy')


@pytest.mark.parametrize('name', MOLECULES)
def test_cd_reproduces_the_baseline_bitwise(name):
    """The contour route, energy and pole strength, `==` against the pins,
    the record within the one fit's move."""
    records, energies, z = contour_run(name, 'cd')
    for rec, energy, pole_strength in zip(records, energies, z):
        assert_pinned(name, rec, 'cd', energy, pole_strength)


@pytest.mark.parametrize('name', MOLECULES)
def test_cd_residue_count_matches_the_record(name):
    """The residue set, which decides which branch was solved.

    Two routes can agree on an energy and have solved different equations; the
    residue count says the contour swept the same poles. (The record's guard
    band was the retired Newton's path, and has no counterpart.)
    """
    mol, mf, factors, chain, records = case(name)
    _, _, diagnostics = solve_qp_energy_contour(
        mf, mol, mol.nelectron // 2, [rec['orbital'] for rec in records],
        continuation='cd', factors=factors,
        numerics=cd_numerics(records))
    assert diagnostics['nfreq_cd'] == records[0]['cd_grid']['nfreq_cd']
    for rec, got in zip(records, diagnostics['states']):
        row = rec['routes']['cd']['params']
        assert got['residues'] == row['residues'], rec['orbital_label']
        assert got['sop_admits'] == row['sop_pole_condition_admits']


@pytest.mark.parametrize('name', MOLECULES)
def test_laplace_reproduces_the_baseline_bitwise(name):
    """The cubic residue backend, energy and pole strength, `==` the pins,
    the record within the one fit's move.

    Every record row carries `residue_route_taken` 'laplace', so all nine are
    gated as solved by the cosh transform and none as a fallback.
    """
    records, energies, z = contour_run(name, 'laplace')
    for rec, energy, pole_strength in zip(records, energies, z):
        assert rec['routes']['laplace']['params']['residue_route_taken'] == \
            'laplace'
        assert_pinned(name, rec, 'laplace', energy, pole_strength)


@pytest.mark.parametrize('name', MOLECULES)
def test_laplace_and_cd_agree_below_the_gap(name):
    """Two backends for one equation: the same root and Z below the gap.

    The contour is identical up to where each residue reads W, the explicit
    O(N^4) chi0(w') or the O(N^3) cosh transform of proj(tau), so the two
    differ only by quadrature, within `LAPLACE_CD_TOL_EV` / `LAPLACE_CD_TOL_Z`;
    rows that sweep no residue agree to a few ulp (two solves of one root: a
    reduction in another order moves the last bit, so not bitwise).
    """
    records, laplace, z_laplace = contour_run(name, 'laplace')
    _, cd, z_cd = contour_run(name, 'cd')
    for rec, e_l, e_c, zl, zc in zip(records, laplace, cd, z_laplace, z_cd):
        where = (name, rec['orbital_label'])
        assert abs(e_l - e_c) <= LAPLACE_CD_TOL_EV, (where, e_l - e_c)
        assert abs(zl - zc) <= LAPLACE_CD_TOL_Z, (where, zl - zc)
        if rec['routes']['laplace']['params']['residues'] == 0:
            assert_same(e_l, e_c, unit='eV', quantity='energy', label=where)
            assert_same(zl, zc, unit='1', quantity='energy', label=where)


@pytest.mark.parametrize('name', MOLECULES)
def test_laplace_diagnostics_name_the_route_and_its_representation_error(name):
    """The diagnostics name the backend that ran and how well it was fit.

    The residue count says the contour swept the same poles,
    `residue_route_taken` says which backend answered them, and
    `representation_error` is the bare Laplace quadrature's residual at the
    frequencies the converged root asked for (below `LAPLACE_SCREENING_TOL`),
    None where no residue was swept.
    """
    mol, mf, factors, chain, records = case(name)
    _, _, diagnostics = solve_qp_energy_contour(
        mf, mol, mol.nelectron // 2, [rec['orbital'] for rec in records],
        continuation='laplace', factors=factors,
        numerics=cd_numerics(records))
    assert diagnostics['residue_route_taken'] == 'laplace'
    for rec, got in zip(records, diagnostics['states']):
        row = rec['routes']['laplace']['params']
        assert got['residues'] == row['residues'], rec['orbital_label']
        error = got['representation_error']
        if row['residues'] == 0:
            assert error is None, rec['orbital_label']
        else:
            assert 0.0 < error < LAPLACE_SCREENING_TOL, (rec['orbital_label'],
                                                         error)


def test_laplace_refuses_a_residue_the_tau_grid_cannot_carry():
    """Above the gap the cosh transform does not exist, and the refusal says so.

    chi0(w') = int 2 cosh(w' tau) proj(tau) dtau holds only while the grid's
    bare 1/y quadrature carries every pair energy d -/+ w', so a state whose
    contour sweeps a residue past that is refused rather than silently served
    from the explicit backend. Water's oxygen 1s sweeps residues up to 19 Ha
    out and its 2a1 0.64 Ha out, past the grid's e_min; the root search finds
    no quasiparticle where the backend can serve the contour and raises its
    refusal, naming the first frequency it could not carry
    (`ResidueRefused`); continuation='cd' answers both.
    """
    mol, mf, factors, chain, records = case('water')
    isdf = dict(factors=factors, numerics=cd_numerics(records))
    for state in (0, 1):
        with pytest.raises(ResidueRefused) as refusal:
            calc_qp_energy(mf, state=state, mode='space-time',
                           continuation='laplace', **isdf, counts=g1(mf))
        message = str(refusal.value)
        assert f'orbital {state}' in message
        assert 'real frequency' in message
        assert 'not carried by the tau grid' in message
        # ... and the explicit backend serves the same state on the same grid
        energy, pole_strength = calc_qp_energy(
            mf, state=state, mode='space-time', continuation='cd',
            return_z=True, **isdf, counts=g1(mf))
        assert np.isfinite(energy) and 0.0 < pole_strength <= 1.0


@pytest.mark.parametrize('name', MOLECULES)
def test_sop_reproduces_the_baseline(name):
    """The pole model, energy and Z bitwise against the pins; the record
    within the one fit's move, one ulp of the root beyond it (the Newton
    seed, see the module docstring), the factorization's move and the pole
    merge's.
    """
    records, energies, z = contour_run(name, 'sop')
    for rec, energy, pole_strength in zip(records, energies, z):
        assert_pinned(name, rec, 'sop', energy, pole_strength,
                      slack=(SOP_SEED_TOL_EV + SOP_FACTORIZATION_MOVE_EV
                             + SOP_POLE_MERGE_MOVE_EV),
                      z_slack=SOP_FACTORIZATION_MOVE_Z + SOP_POLE_MERGE_MOVE_Z)


def test_sop_refuses_a_state_the_pole_condition_excludes():
    """The pole condition excludes the oxygen 1s of water, and the refusal
    names it.

    A core state sweeps poles many particle-hole gaps away, where the
    individual poles of W matter rather than their envelope and no number of
    them converges. The contour serves the same state.
    """
    mol, mf, factors, chain, records = case('water')
    with pytest.raises(ValueError) as refusal:
        calc_qp_energy(mf, state=0, mode='space-time', continuation='sop',
                       factors=factors, numerics=cd_numerics(records))
    message = str(refusal.value)
    assert 'orbital 0' in message
    assert 'gaps away' in message and 'pole condition' in message
    reach = float(message.split('sweeps a pole')[1].split()[0])
    assert reach > 1.0
    # and the state the pole model refuses is one the contour answers
    energy, pole_strength = calc_qp_energy(
        mf, state=0, mode='space-time', continuation='cd', return_z=True,
        factors=factors, numerics=cd_numerics(records))
    assert energy < -500.0 and 0.0 < pole_strength <= 1.0


@pytest.mark.parametrize('name', MOLECULES)
def test_pade_is_todays_space_time_route(name):
    """The default continuation and 'pade' named are the space-time route.

    To a few ulp of `calc_qp_energy(mode='space-time')` with no
    continuation named and of the pinned `space-time` row, the
    record's within the one fit's move plus `W_GRID_MOVE_EV`. The record's
    `st-pade` row is a different quadrature (the gradient chain's Pade on the
    contour grid) and is asserted to differ. At 18 points the W fit and the Sigma fits are both
    near 1e-3, and the Pade continuation turns 1e-6 Ha changes in them into
    sub-meV moves of the root.
    """
    mol, mf, factors, chain, records = case(name)
    rec = records[0]
    row = rec['routes']['space-time']
    shared = dict(state=rec['orbital'], mode='space-time', factors=factors,
                  auxbasis=rec['auxbasis'],
                  numerics=Numerics(quadrature={
                      'ntau_st': row['params']['ntau'], 'nfreq_st': 'auto',
                      'npade': row['params']['npade']}))
    default = calc_qp_energy(mf, **shared)
    named = calc_qp_energy(mf, continuation='pade', **shared)
    # two solves of one root: to a few ulp, not bitwise
    assert_same(default, named, unit='eV', quantity='continued', label=name)
    assert_pinned(name, rec, 'space-time', default,
                  slack=W_GRID_MOVE_EV[name])
    assert default != rec['routes']['st-pade']['energy_eV']


def test_eps_anchor_carries_the_quasiparticle_slope():
    """dw/d(eps_p) by the anchor is the Z the contour Newton returns.

    `eps_anchor` shifts the eps_p the equation is anchored on and leaves G, W
    and the pole guard on the mean field, so by the implicit function theorem
    the derivative of the root with respect to it is Z. A central difference of
    the whole route is checked against the closed-form slope it reports.
    """
    mol, mf, factors, chain, records = case('water')
    rec = records[0]
    eps = np.asarray(mf.mo_energy, float)
    p, kw = rec['orbital'], dict(state=rec['orbital'], mode='space-time',
                                 continuation='cd', factors=factors,
                                 numerics=cd_numerics(records))
    _, z = calc_qp_energy(mf, return_z=True, **kw)
    moved = []
    for step in (Z_ANCHOR_STEP, -Z_ANCHOR_STEP):
        anchor = eps.copy()
        anchor[p] += step
        moved.append(calc_qp_energy(mf, eps_anchor=anchor, **kw))
    z_anchor = ((moved[0] - moved[1]) / HARTREE_TO_EV) / (2.0 * Z_ANCHOR_STEP)
    assert abs(z_anchor - z) < Z_ANCHOR_TOL, (z_anchor, z)


def test_validity_table_refuses_and_admits_each_pair():
    """Every (mode, continuation) refusal, each paired with the case it allows.

    A refusal not contrasted with the call it lets through would also pass for
    a mode that refuses everything.
    """
    mol, mf, factors, chain, records = case('water')
    rec = records[0]
    isdf = dict(factors=factors, numerics=cd_numerics(records))

    # casida runs 'spectral' and nothing else, and has none of the keywords the
    # imaginary-axis realizations read.
    assert np.isfinite(calc_qp_energy(mf, state=rec['orbital'],
                                      continuation='spectral'))
    for bad, expect in ((dict(continuation='cd'), 'accepts'),
                        (dict(continuation='sop'), 'accepts')):
        with pytest.raises(ValueError, match=expect):
            calc_qp_energy(mf, state=rec['orbital'], **bad)
    for keyword in ('w0_cd', 'counts'):
        with pytest.raises(TypeError, match=f"'spectral'.*{keyword}"):
            calc_qp_energy(mf, state=rec['orbital'], **{keyword: 1})
    # a grid size is a Numerics setting on every route, refused by name
    with pytest.raises(TypeError, match='Numerics settings'):
        calc_qp_energy(mf, state=rec['orbital'], ntau=1)

    # the imaginary-frequency realization continues by Pade and refuses the
    # two continuations that read proj(tau), which it never builds
    assert np.isfinite(calc_qp_energy(mf, state=rec['orbital'], mode='imagfrequency',
                                      grid='minimax', greedy=True,
                                      numerics=Numerics(imagfreq={'nfreq': 20})))
    with pytest.raises(NotImplementedError, match='solve_rpa_screening_df'):
        calc_qp_energy(mf, state=rec['orbital'], mode='imagfrequency',
                       continuation='cd')
    for name in ('laplace', 'sop'):
        with pytest.raises(ValueError, match='proj'):
            calc_qp_energy(mf, state=rec['orbital'], mode='imagfrequency',
                           continuation=name)

    # the space-time realization runs all four, the frontier state below the
    # gap being the one every residue backend can serve
    assert np.isfinite(calc_qp_energy(mf, state=rec['orbital'],
                                      mode='space-time',
                                      continuation='laplace', **isdf, counts=g1(mf)))
    with pytest.raises(ValueError, match='choose one of'):
        calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                       continuation='thiele', **isdf, counts=g1(mf))

    # ... and each continuation reads its own keywords and no other's
    assert np.isfinite(calc_qp_energy(mf, state=rec['orbital'],
                                      mode='space-time', continuation='cd',
                                      w0_cd=None, **isdf, counts=g1(mf)))
    ntau = rec['cd_grid']['ntau_gw']
    poles = Numerics(quadrature={'ntau_gw': ntau, 'ntau_st': ntau},
                     qp={'n_poles': 12, 'sop_stride': 8})
    assert np.isfinite(calc_qp_energy(mf, state=rec['orbital'],
                                      mode='space-time', continuation='sop',
                                      **dict(isdf, numerics=poles),
                                      counts=g1(mf)))
    for keyword, continuation in (('w0', 'cd'), ('grid', 'laplace'),
                                  ('greedy', 'sop')):
        with pytest.raises(TypeError, match=f"'{continuation}'.*{keyword}"):
            calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                           continuation=continuation, **dict(isdf,
                                                             **{keyword: 1}), counts=g1(mf))
    for keyword in ('w0_cd',):
        with pytest.raises(TypeError, match=f"'pade'.*{keyword}"):
            calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                           continuation='pade', **dict(isdf, **{keyword: 1}), counts=g1(mf))

    # one root rule for every route: there is no qp_solver to choose
    with pytest.raises(TypeError, match='qp_solver'):
        calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                       continuation='cd', qp_solver='graphical', **isdf, counts=g1(mf))


def test_return_z_follows_the_continuation():
    """Z comes back from the two routes whose Newton computes one, and only those.

    A Z differenced from a Thiele continuation is noise -- forward mode through
    the recursion divides by inverse differences approaching zero -- and the
    Casida route's root finder returns the root alone.
    """
    mol, mf, factors, chain, records = case('water')
    rec = records[0]
    isdf = dict(factors=factors, numerics=cd_numerics(records))
    for continuation in ('cd', 'laplace', 'sop'):
        energy, z = calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                                   continuation=continuation, return_z=True,
                                   **isdf, counts=g1(mf))
        pin = PINS['water'][rec['orbital_label']][continuation]['energy_eV']
        bar = (SOP_CROSS_BLAS_MOVE_EV if continuation == 'sop' and PINS_BLAS != blas_identity()
               else pin_bar(PINS_BLAS, 'eV', quantity='energy'))
        assert abs(energy - pin) <= SOP_SEED_TOL_EV + bar, (continuation, energy - pin)
        assert 0.0 < z <= 1.0
    with pytest.raises(ValueError, match='not differentiable'):
        calc_qp_energy(mf, state=rec['orbital'], mode='space-time',
                       return_z=True, **isdf, counts=g1(mf))
    with pytest.raises(ValueError, match='not differentiable'):
        calc_qp_energy(mf, state=rec['orbital'], return_z=True)
    # a list of states brings back a list of each
    energies, zs = calc_qp_energy(mf, state=[rec['orbital']], mode='space-time',
                                  continuation='cd', return_z=True, **isdf, counts=g1(mf))
    assert len(energies) == len(zs) == 1
