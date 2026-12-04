"""The +T / CC3 vertical layer (`photophysics.vertical_layer`): CC2 minima with a higher method's energies.

The corrected table must be the table of three minima built by hand from the shifted energies, to the last bit.
A record of another geometry, point, setting or method, one that lacks a state, and a minimum that is not plain
CC2 are refused; the label and the provenance name the correction. Hand-made CC2 minima and records on water
(STO-3G modes), no coupled-cluster run.
"""
import os
import warnings
from dataclasses import replace

import numpy as np
import pytest
from pyscf import gto, scf

from src.Base.numerics.constants import HARTREE_TO_EV
from src.photophysics.minimum import GroundModes, StateMinimum
from src.photophysics.rate_models import RateRefused, tadf_rate_table
from src.photophysics.vertical_layer import (RECORD_SCHEMA, VerticalLayerRefused, corrected_minima,
                                             corrected_minimum, geometry_sha256, label_of, write_points)
from src.properties.vibronic import normal_modes

R0_AT = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
S1_AT = 'O 0 0 0.1273; H 0 0.7872 -0.4892; H 0 -0.7872 -0.4892'
T1_AT = 'O 0 0 0.1223; H 0 0.7772 -0.4792; H 0 -0.7772 -0.4792'
STATES = ('S1', 'S2', 'T1', 'T2', 'T3')


def cc2_point(where, atom, e0, shift):
    """A hand-made CC2 `StateMinimum` at `atom` (spin-orbit table only)."""
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    omega = {n: 0.20 + 0.01 * k + shift for k, n in enumerate(STATES)}
    omega.update(T1=0.17 + shift, T2=0.215 + shift, T3=0.24 + shift)
    rng = np.random.default_rng(len(where))
    return StateMinimum(method='cc2', where=where, coords_bohr=mol.atom_coords(), e0=e0,
                        energy={n: e0 + w for n, w in omega.items()}, omega=omega, emitter='S1', reservoir='T1',
                        socme=1e-6 * np.abs(rng.standard_normal((3, 3))), soc_dv_cart=None, soc_dv_paths=None,
                        dipole=None, f_osc=None, d_ground=None, solvation='gas',
                        provenance={'e0': 'E_CC2'})


def record(minimum, atoms, method='t_cc2', d_omega=None, d_e0=0.0, **changes):
    """A runner record at the minimum's geometry: its CC2 energies and the method's, CC2 + d_omega."""
    d_omega = d_omega or {n: -0.004 - 0.001 * k for k, n in enumerate(minimum.omega)}
    rec = dict(schema=RECORD_SCHEMA, method=method, point=minimum.where, atoms=list(atoms),
               coords_bohr=np.asarray(minimum.coords_bohr).tolist(),
               geometry_sha256=geometry_sha256(atoms, minimum.coords_bohr), basis='aug-cc-pvdz',
               auxbasis='aug-cc-pvdz-ri', ncore=1, fno=None, relax=0, commit='abc1234',
               e0={'cc2': minimum.e0, 'method': minimum.e0 + d_e0},
               omega={'cc2': dict(minimum.omega), 'method': {n: w + d_omega[n] for n, w in minimum.omega.items()}},
               numerical_flags=[])
    rec.update(changes)
    return rec


@pytest.fixture(scope='module')
def points():
    mol0 = gto.M(atom=R0_AT, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol0).run(conv_tol=1e-11)
    omega, modes, masses, _ = normal_modes(None, mol0, hess=mf.Hessian().kernel())
    vert = cc2_point('R0', R0_AT, -76.20, 0.08)
    s1 = cc2_point('S1', S1_AT, -76.19, 0.0)
    t1 = cc2_point('T1', T1_AT, -76.192, 0.005)
    return mol0, GroundModes(omega, modes, masses, 'analytic'), vert, s1, t1, mol0.atom_charges()


def same(a, b, path='table'):
    """a == b to the bit, through dicts, lists, arrays and NaN."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            same(a[k], b[k], f'{path}[{k!r}]')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for k, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{k}]')
    elif isinstance(a, (np.ndarray, float, np.floating)):
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True), path
    else:
        assert a == b, path


def by_hand(m, rec, label, ground):
    """The minimum the layer must give: every energy shifted by the record's increments, computed here."""
    e0 = m.e0 + (rec['e0']['method'] - rec['e0']['cc2'] if ground else 0.0)
    omega = {n: m.omega[n] + rec['omega']['method'][n] - rec['omega']['cc2'][n] for n in m.omega}
    return replace(m, method=label, e0=e0, omega=omega, energy={n: e0 + w for n, w in omega.items()})


def test_the_corrected_table_is_the_table_of_the_shifted_energies(points):
    mol0, modes, vert, s1, t1, atoms = points
    for method, d_e0, ground in (('t_cc2', 0.0, False), ('cc3', -0.0123, True)):
        recs = [record(m, atoms, method, d_e0=d_e0 * (1 + k)) for k, m in enumerate((vert, s1, t1))]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            got = corrected_minima(vert, s1, t1, recs[::-1], atoms)
            want = [by_hand(m, r, label_of(method), ground) for m, r in zip((vert, s1, t1), recs)]
            table = tadf_rate_table(modes, *got, mol0, 300.0, 0.05, 'stacked')
            hand = tadf_rate_table(modes, *want, mol0, 300.0, 0.05, 'stacked')
        for g, w in zip(got, want):
            same((g.e0, g.energy, g.omega), (w.e0, w.energy, w.omega), g.where)
            assert g.socme is w.socme
        same(table, hand)
        assert table['method'] == label_of(method)
        assert table['S1_adiabatic_eV'] == (want[1].energy['S1'] - want[0].e0) * HARTREE_TO_EV
        plain = tadf_rate_table(modes, vert, s1, t1, mol0, 300.0, 0.05, 'stacked') if method == 't_cc2' else None
        if plain is not None:
            # the correction moves the gap by the increments, nothing else
            assert table['dE_ST_adiabatic_eV'] - plain['dE_ST_adiabatic_eV'] == pytest.approx(
                (-0.004 + 0.006) * HARTREE_TO_EV, abs=1e-12)


def test_label_and_provenance(points):
    _, _, vert, s1, t1, atoms = points
    rec = record(s1, atoms, 'ccsdr3', d_e0=-0.01)
    m = corrected_minimum(s1, rec, atoms)
    assert m.method == 'ccsdr(3)//cc2' and label_of('t_cc2') == 'cc2+t(cc2)//cc2'
    prov = m.provenance['vertical_layer']
    assert prov['ground_state'] == 'E_CCSD(T)' and prov['commit'] == 'abc1234' and prov['fno'] is None
    assert prov['geometry_sha256'] == geometry_sha256(atoms, s1.coords_bohr) == rec['geometry_sha256']
    assert prov['increment_e0'] == pytest.approx(-0.01, abs=1e-12)
    assert prov['increment_omega']['T3'] == pytest.approx(-0.008, abs=1e-12)
    assert m.provenance['e0'] == 'E_CC2', 'the CC2 provenance stays'
    assert corrected_minimum(s1, record(s1, atoms, 't_cc2', d_e0=5.0), atoms).e0 == s1.e0, \
        't_cc2 pairs with the CC2 ground state: no ground increment'


def test_the_geometry_hash_is_pinned():
    """The digest the ee-cc3 runner writes (tools/ee_cc3/run_cc2_triples.geometry_sha256 pins the same value)."""
    assert geometry_sha256([8, 1, 1], [[0, 0, 0.2], [0, 1.4, -0.9], [0, -1.4, -0.9]]) == (
        'fec8f97e5ff2a5a791b1ab1149278c66b7e71dc3185dc3f5f8be6478b6976452')


def test_another_geometry_or_point_is_refused(points):
    _, _, vert, s1, t1, atoms = points
    moved = s1.coords_bohr.copy()
    moved[1, 2] += 1e-6
    rec = record(replace(s1, coords_bohr=moved), atoms)
    with pytest.raises(VerticalLayerRefused, match='another geometry'):
        corrected_minimum(s1, rec, atoms)
    with pytest.raises(VerticalLayerRefused, match='atoms'):
        corrected_minimum(s1, record(s1, atoms[::-1]), atoms)
    with pytest.raises(VerticalLayerRefused, match='a record of T1 applied to the S1 point'):
        corrected_minimum(s1, record(s1, atoms, point='T1'), atoms)
    forged = record(s1, atoms)
    forged['coords_bohr'] = moved.tolist()
    with pytest.raises(VerticalLayerRefused, match='geometry_sha256'):
        corrected_minimum(s1, forged, atoms)
    # within the bar (a 1e-12 Angstrom xyz round trip) it is the same geometry
    near = s1.coords_bohr + 1e-11
    corrected_minimum(s1, record(replace(s1, coords_bohr=near), atoms), atoms)


def test_a_missing_state_or_another_setting_is_refused(points):
    _, _, vert, s1, t1, atoms = points
    rec = record(s1, atoms)
    del rec['omega']['method']['T3']
    with pytest.raises(VerticalLayerRefused, match=r"\['T3'\]"):
        corrected_minimum(s1, rec, atoms)
    rec = record(s1, atoms, method='cc3')
    del rec['e0']['method']
    with pytest.raises(VerticalLayerRefused, match='E_CC3'):
        corrected_minimum(s1, rec, atoms)
    rec = record(s1, atoms)
    rec['omega']['cc2']['S2'] += 1e-5
    with pytest.raises(VerticalLayerRefused, match='CC2 S2 differs'):
        corrected_minimum(s1, rec, atoms)
    rec = record(s1, atoms)
    rec['e0']['cc2'] += 1e-5
    with pytest.raises(VerticalLayerRefused, match='CC2 E_0 differs'):
        corrected_minimum(s1, rec, atoms)


def test_only_a_plain_cc2_minimum_is_corrected(points):
    _, _, vert, s1, t1, atoms = points
    with pytest.raises(VerticalLayerRefused, match="not to 'adc2'"):
        corrected_minimum(replace(s1, method='adc2'), record(s1, atoms), atoms)
    once = corrected_minimum(s1, record(s1, atoms), atoms)
    with pytest.raises(VerticalLayerRefused, match="not to 'cc2\\+t"):
        corrected_minimum(once, record(s1, atoms), atoms)


def test_mixed_methods_are_refused(points):
    mol0, modes, vert, s1, t1, atoms = points
    recs = [record(vert, atoms), record(s1, atoms, 'ccsdr3', d_e0=-0.01), record(t1, atoms)]
    with pytest.raises(VerticalLayerRefused, match=r"differ in \['method'\]"):
        corrected_minima(vert, s1, t1, recs, atoms)
    recs = [record(vert, atoms), record(s1, atoms, fno={'fno_threshold': 1e-4}), record(t1, atoms)]
    with pytest.raises(VerticalLayerRefused, match=r"differ in \['fno'\]"):
        corrected_minima(vert, s1, t1, recs, atoms)
    with pytest.raises(VerticalLayerRefused, match='one record per point'):
        corrected_minima(vert, s1, t1, [record(vert, atoms), record(s1, atoms)], atoms)
    # minima corrected one by one with two methods, or one left plain, meet the table's own refusal
    a = corrected_minimum(vert, record(vert, atoms), atoms)
    b = corrected_minimum(s1, record(s1, atoms, 'cc3', d_e0=-0.01), atoms)
    for trio in ((a, b, t1), (a, s1, t1)):
        with pytest.raises(RateRefused, match='one method'):
            tadf_rate_table(modes, *trio, mol0, 300.0, 0.05, 'stacked')


def test_flags_reorder_and_record(points):
    _, _, vert, s1, t1, atoms = points
    d = {n: 0.0 for n in s1.omega}
    d['S1'] = 0.02          # S1 + T above S2 + T
    rec = record(s1, atoms, d_omega=d, numerical_flags=[{'flag': 'cc3_root_unconverged', 'message': 'x'}])
    with pytest.warns(RuntimeWarning) as caught:
        m = corrected_minimum(s1, rec, atoms)
    text = ' '.join(str(w.message) for w in caught)
    assert "['S2', 'S1']" in text and 'cc3_root_unconverged' in text
    assert m.emitter == 'S1' and m.omega['S1'] > m.omega['S2'], 'labels stay the CC2 roots'
    assert m.provenance['vertical_layer']['numerical_flags'][0]['flag'] == 'cc3_root_unconverged'


def test_gas_increment_on_a_solvated_minimum(points):
    mol0, modes, vert, s1, t1, atoms = points
    setting = {'basis': 'aug-cc-pvdz', 'auxbasis': 'aug-cc-pvdz-ri', 'ncore': 1}
    solv = [replace(m, solvation='equilibrium') for m in (vert, s1, t1)]
    gas = [record(m, atoms) for m in (vert, s1, t1)]
    # the solvated CC2 energies differ from the gas record's: refused unless the increment is declared
    shifted = [replace(m, e0=m.e0 - 0.003, omega={n: w - 0.001 for n, w in m.omega.items()},
                       energy={n: m.e0 - 0.004 + w for n, w in m.omega.items()}) for m in solv]
    with pytest.raises(VerticalLayerRefused, match='differs'):
        corrected_minima(*shifted, gas, atoms)
    with pytest.warns(RuntimeWarning, match='gas-phase t_cc2 increment'):
        got = corrected_minima(*shifted, gas, atoms, mode='gas_increment', setting=setting)
    assert {g.method for g in got} == {'cc2+t(cc2)//cc2 gas-increment'}
    assert got[1].omega['S1'] == shifted[1].omega['S1'] + (gas[1]['omega']['method']['S1']
                                                         - gas[1]['omega']['cc2']['S1'])
    assert got[1].provenance['vertical_layer']['mode'] == 'gas_increment'
    with pytest.raises(VerticalLayerRefused, match='solvated'):
        corrected_minimum(s1, gas[1], atoms, mode='gas_increment', setting=setting)
    with pytest.raises(VerticalLayerRefused, match='basis'):
        corrected_minimum(shifted[1], gas[1], atoms, mode='gas_increment', setting=dict(setting, basis='cc-pvdz'))
    with pytest.raises(VerticalLayerRefused, match='setting'):
        corrected_minimum(shifted[1], gas[1], atoms, mode='gas_increment')
    rec = record(s1, atoms)
    del rec['omega']['cc2']['T2']
    with pytest.raises(VerticalLayerRefused, match=r"\['T2'\]"):
        corrected_minimum(shifted[1], rec, atoms, mode='gas_increment', setting=setting)
    # a gas-increment point and a same-setting point never share a table
    plain = corrected_minimum(vert, record(vert, atoms), atoms)
    with pytest.raises(RateRefused, match='one method'):
        tadf_rate_table(modes, plain, got[1], got[2], mol0, 300.0, 0.05, 'stacked')


def test_written_points_read_back_at_the_same_geometry(points, tmp_path):
    _, _, vert, s1, t1, atoms = points
    paths = write_points((vert, s1, t1), atoms, os.fspath(tmp_path))
    for m in (vert, s1, t1):
        mol = gto.M(atom=paths[m.where], basis='sto-3g', verbose=0)
        assert list(mol.atom_charges()) == list(atoms)
        assert np.max(np.abs(mol.atom_coords() - m.coords_bohr)) < 1e-10
        corrected_minimum(m, record(replace(m, coords_bohr=mol.atom_coords()), atoms), atoms)
