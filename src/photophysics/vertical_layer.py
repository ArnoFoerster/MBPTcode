"""The +T / CC3 vertical layer: CC2 minima with the energies of a higher coupled-cluster method.

Analytic gradients exist for CC2 only. For a CC2 + T, CCSDR(3) or CC3 rate table, the three CC2 points (R0, the S1
minimum, the T1 minimum) keep every CC2 ingredient (geometry, spin-orbit table, dipoles, couplings, derivatives) and
take the higher method's energies at those same geometries. At each point and for every state X the minimum holds:

    omega_X' = omega_X^CC2 + [omega_X^M - omega_X^CC2,rec]
    e0'      = e0^CC2      + [E_0^M     - E_0^CC2,rec]
    energy_X' = e0' + omega_X'

where M is the method and "rec" the CC2 numbers of the same correction run (a record of the coupled-cluster
runner, one per point). The method's ground state is the one its excitation energies pair with: none beyond CC2
for the triples corrections on the CC2 state (t_cc2, t_ccsd: the increment is zero), CCSD for EOM-CCSD, CCSD(T) for
CCSDR(3) (its excitation energies are the excited-state partner of CCSD(T)), CC3 for CC3 (`METHODS`).

The corrected minimum carries the label of `METHODS` ('cc2+t(cc2)//cc2': energy // geometry), so a rate table
(`rate_models.tadf_rate_table`) refuses to difference a corrected point against an uncorrected one, or two
corrections, by its own one-method rule; the label is the table's `method`. The record, the increments and the
geometry hash are in the minimum's provenance under 'vertical_layer'.

A record is refused (`VerticalLayerRefused`) when it is of another geometry (atoms, or a coordinate beyond
VERTICAL_LAYER_GEOMETRY_TOL_BOHR, same frame), another point, lacks a state the minimum holds, or its own CC2
energies differ from the minimum's beyond VERTICAL_LAYER_CC2_MATCH_TOL (another basis, frozen core, auxiliary basis,
root order, or a stale record); and when the minimum is not a plain CC2 one. The three records of one table must
agree in method and setting (`corrected_minima`).

mode='gas_increment' (declared, never a default) applies a gas-phase record to a solvated CC2 minimum of the same
basis, auxiliary basis and frozen core, which the caller declares (`setting`): the CC2 cross-check cannot hold
there (the minimum's energies are solvated) and is replaced by the check that the record holds the gas CC2 energies
of every state. The label says so (' gas-increment'), and the flag 'vertical_layer_gas_increment' is raised.

Record schema (RECORD_SCHEMA; energies in Hartree, lists for arrays):
    schema, method (a key of METHODS), point ('R0', 'S1', 'T1'), atoms [Z], coords_bohr [[x, y, z]],
    geometry_sha256 (`geometry_sha256`), basis, auxbasis, ncore, fno (None, or the FNO setting), relax, commit,
    e0 {'cc2': E_HF + E_c^CC2, 'method': E_HF + E_c^M (absent where the method has no ground increment)},
    omega {'cc2': {label: w}, 'method': {label: w}} (labels 'S1', 'S2', ..., 'T1', ..., lowest first),
    numerical_flags [{'flag', 'message'}].
"""
import hashlib
import os
from dataclasses import replace

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (BOHR_TO_ANGSTROM, VERTICAL_LAYER_CC2_MATCH_TOL,
                                         VERTICAL_LAYER_GEOMETRY_TOL_BOHR, VERTICAL_LAYER_HASH_DECIMALS)
from src.photophysics.rate_models import RateRefused
from src.photophysics.records import key_of

RECORD_SCHEMA = 'mbptcode.vertical_energy_record/1'

#: The base method a correction applies to.
CC2 = 'cc2'

#: method -> (label of the corrected minimum, the ground state its excitation energies pair with; None: no ground
#: increment beyond CC2).
METHODS = {
    't_cc2': ('cc2+t(cc2)//cc2', None),
    't_ccsd': ('cc2+t(ccsd)//cc2', None),
    'eom_ccsd': ('eom-ccsd//cc2', 'E_CCSD'),
    'ccsdr3': ('ccsdr(3)//cc2', 'E_CCSD(T)'),
    'cc3': ('cc3//cc2', 'E_CC3'),
}

#: The modes of `corrected_minimum`.
MODES = ('same_setting', 'gas_increment')

#: What the label gains in mode 'gas_increment'.
GAS_INCREMENT_SUFFIX = ' gas-increment'

#: Fields of a record that must agree between the three points of one table.
SETTING_KEYS = ('method', 'basis', 'auxbasis', 'ncore', 'fno', 'relax', 'commit')

#: The setting a caller declares in mode 'gas_increment'.
DECLARED_SETTING = ('basis', 'auxbasis', 'ncore')


class VerticalLayerRefused(RateRefused):
    """A correction record that does not belong to the CC2 point it is applied to."""


def geometry_sha256(atoms, coords_bohr):
    """sha256 (hex) of the atomic numbers and the coordinates (Bohr) rounded to VERTICAL_LAYER_HASH_DECIMALS: the
    name of a geometry in a record (the refusal compares the coordinates themselves)."""
    z = np.asarray(atoms, dtype=np.int64)
    x = np.round(np.asarray(coords_bohr, dtype=np.float64), VERTICAL_LAYER_HASH_DECIMALS) + 0.0
    return hashlib.sha256(z.tobytes() + x.tobytes()).hexdigest()


def label_of(method, mode='same_setting'):
    """The method label of a minimum corrected by `method` in `mode`."""
    if method not in METHODS:
        raise VerticalLayerRefused(f'no vertical correction {method!r}: one of {tuple(METHODS)}')
    if mode not in MODES:
        raise VerticalLayerRefused(f'mode={mode!r}: one of {MODES}')
    return METHODS[method][0] + (GAS_INCREMENT_SUFFIX if mode == 'gas_increment' else '')


def _require_record(record):
    """The record's fields the layer reads, refused by name when one is missing or of another schema."""
    if not isinstance(record, dict) or record.get('schema') != RECORD_SCHEMA:
        raise VerticalLayerRefused(f'not a {RECORD_SCHEMA} record')
    missing = [k for k in ('method', 'point', 'atoms', 'coords_bohr', 'geometry_sha256', 'e0', 'omega',
                           'numerical_flags') + SETTING_KEYS[1:] if k not in record]
    if missing:
        raise VerticalLayerRefused(f'the record lacks {missing}')
    label_of(record['method'])
    for level in ('cc2', 'method'):
        if not isinstance(record['omega'].get(level), dict):
            raise VerticalLayerRefused(f"the record holds no {level} excitation energies (omega['{level}'])")
    if 'cc2' not in record['e0']:
        raise VerticalLayerRefused("the record holds no CC2 ground-state energy (e0['cc2'])")
    if METHODS[record['method']][1] is not None and 'method' not in record['e0']:
        raise VerticalLayerRefused(f"{record['method']} pairs its excitation energies with "
                                   f"{METHODS[record['method']][1]}: the record holds no e0['method']")
    if geometry_sha256(record['atoms'], record['coords_bohr']) != record['geometry_sha256']:
        raise VerticalLayerRefused('the record\'s geometry_sha256 is not that of its own coordinates')


def _require_geometry(minimum, record, atoms):
    """Refused unless the record was run at the minimum's geometry: the same atoms in the same order and every
    coordinate within VERTICAL_LAYER_GEOMETRY_TOL_BOHR, in the same frame."""
    if record['point'] != minimum.where:
        raise VerticalLayerRefused(f"a record of {record['point']} applied to the {minimum.where} point")
    if [int(z) for z in record['atoms']] != [int(z) for z in atoms]:
        raise VerticalLayerRefused(f"the record's atoms {list(record['atoms'])} are not the {minimum.where} "
                                   f'point\'s {list(atoms)}')
    x, y = np.asarray(record['coords_bohr'], float), np.asarray(minimum.coords_bohr, float)
    off = float(np.max(np.abs(x - y))) if x.shape == y.shape else np.inf
    if not off <= VERTICAL_LAYER_GEOMETRY_TOL_BOHR:
        raise VerticalLayerRefused(f'the record is of another geometry: max |dR| {off:.2e} Bohr from the '
                                   f'{minimum.where} point (bar {VERTICAL_LAYER_GEOMETRY_TOL_BOHR:.0e}, same frame)')


def _reordered(omega_before, omega_after):
    """{spin letter: (order before, order after)} where the corrected energies order one spin's roots
    differently."""
    out = {}
    for spin in sorted({key_of(name)[0] for name in omega_before}):
        names = [n for n in omega_before if key_of(n)[0] == spin]
        before = sorted(names, key=lambda n: omega_before[n])
        after = sorted(names, key=lambda n: omega_after[n])
        if before != after:
            out[spin] = (before, after)
    return out


def corrected_minimum(minimum, record, atoms, *, mode='same_setting', setting=None):
    """The CC2 `StateMinimum` `minimum` with the energies of the record's method (module docstring). `atoms`: the
    point's atomic numbers in the order of its coordinates. mode='gas_increment' (solvated minima only) needs
    `setting` = {basis, auxbasis, ncore} of the CC2 minimum, which must equal the record's."""
    _require_record(record)
    label = label_of(record['method'], mode)
    if minimum.method != CC2:
        raise VerticalLayerRefused(f'a vertical correction applies to a CC2 minimum, not to {minimum.method!r}')
    _require_geometry(minimum, record, atoms)
    rec_cc2, rec_m = record['omega']['cc2'], record['omega']['method']
    missing = sorted(n for n in minimum.energy if n not in rec_cc2 or n not in rec_m)
    if missing:
        raise VerticalLayerRefused(f'the record holds no energies of {missing} at {minimum.where}: '
                                   f'every state of the minimum is corrected or none')
    if mode == 'same_setting':
        off = {n: abs(float(rec_cc2[n]) - float(minimum.omega[n])) for n in minimum.energy}
        off['E_0'] = abs(float(record['e0']['cc2']) - float(minimum.e0))
        worst = max(off, key=off.get)
        if not off[worst] <= VERTICAL_LAYER_CC2_MATCH_TOL:
            raise VerticalLayerRefused(
                f"the record's CC2 {worst} differs from the {minimum.where} point's by {off[worst]:.2e} Ha (bar "
                f'{VERTICAL_LAYER_CC2_MATCH_TOL:.0e}): another basis, frozen core, auxiliary basis or root order, '
                f'or a stale record')
    else:
        if minimum.solvation == 'gas':
            raise VerticalLayerRefused("mode 'gas_increment' is for a solvated CC2 minimum; a gas one takes "
                                       "mode 'same_setting'")
        if not isinstance(setting, dict) or set(setting) != set(DECLARED_SETTING):
            raise VerticalLayerRefused(f"mode 'gas_increment' needs the CC2 minimum's setting {DECLARED_SETTING}")
        differ = [k for k in DECLARED_SETTING if setting[k] != record[k]]
        if differ:
            raise VerticalLayerRefused(f'a gas increment of another {differ} than the CC2 minimum\'s: no basis or '
                                       f'frozen-core increments')
    d_omega = {n: float(rec_m[n]) - float(rec_cc2[n]) for n in minimum.energy}
    d_e0 = 0.0 if METHODS[record['method']][1] is None else float(record['e0']['method']) - float(record['e0']['cc2'])
    e0 = float(minimum.e0) + d_e0
    omega = {n: float(minimum.omega[n]) + d_omega[n] for n in minimum.energy}
    energy = {n: e0 + omega[n] for n in minimum.energy}
    flags = list(record['numerical_flags'])
    if flags:
        flag('vertical_layer_record_flagged', f"the {record['method']} record of the {minimum.where} point carries "
             f"the flags {sorted({f['flag'] for f in flags})}: its energies are the solver's last iterates",
             RuntimeWarning)
    for spin, (before, after) in _reordered(minimum.omega, omega).items():
        flag('vertical_layer_reorders_states', f'{label} at {minimum.where}: the corrected energies order the '
             f'{spin} roots {after}, CC2 {before}; the labels stay the CC2 roots\'', RuntimeWarning)
    if mode == 'gas_increment':
        flag('vertical_layer_gas_increment', f'{label} at {minimum.where}: a gas-phase {record["method"]} '
             f'increment on a {minimum.solvation} CC2 minimum', RuntimeWarning)
    provenance = dict(minimum.provenance, vertical_layer={
        'method': record['method'], 'label': label, 'ground_state': METHODS[record['method']][1] or 'E_CC2',
        'mode': mode, 'point': record['point'],
        'geometry_sha256': geometry_sha256(atoms, minimum.coords_bohr),
        'record_geometry_sha256': record['geometry_sha256'],
        **{k: record[k] for k in SETTING_KEYS[1:]},
        'increment_omega': d_omega, 'increment_e0': d_e0, 'numerical_flags': flags,
        'increment': ('gas-phase record at the same geometry on a solvated CC2 minimum' if mode == 'gas_increment'
                      else 'record of the same setting, CC2 energies equal to the point\'s')})
    return replace(minimum, method=label, e0=e0, energy=energy, omega=omega, provenance=provenance)


def corrected_minima(vert, s1, t1, records, atoms, *, mode='same_setting', setting=None):
    """(R0, S1, T1) `corrected_minimum` of the three CC2 points by `records` (one per point, any order), refused
    unless the three records are of one method and one setting (SETTING_KEYS)."""
    by_point = {}
    for r in records:
        _require_record(r)
        if r['point'] in by_point:
            raise VerticalLayerRefused(f"two records of the {r['point']} point")
        by_point[r['point']] = r
    if set(by_point) != {'R0', 'S1', 'T1'}:
        raise VerticalLayerRefused(f'one record per point R0, S1, T1, not {sorted(by_point)}')
    differ = [k for k in SETTING_KEYS if len({repr(r[k]) for r in by_point.values()}) != 1]
    if differ:
        raise VerticalLayerRefused(f'one table differences the energies of R0, S1 and T1: the records differ in '
                                   f'{differ}')
    return tuple(corrected_minimum(m, by_point[m.where], atoms, mode=mode, setting=setting) for m in (vert, s1, t1))


def write_points(minima, atoms, directory):
    """One xyz file per point (`<where>.xyz`, Angstrom at 1e-12, the code's BOHR_TO_ANGSTROM = pyscf's), the input
    of the record runs; returns {where: path}."""
    from pyscf.data.elements import ELEMENTS
    os.makedirs(directory, exist_ok=True)
    out = {}
    for m in minima:
        path = os.path.join(directory, f'{m.where}.xyz')
        x = np.asarray(m.coords_bohr, float) * BOHR_TO_ANGSTROM
        with open(path, 'w') as fh:
            fh.write(f'{len(atoms)}\n{m.method} {m.where} sha256 {geometry_sha256(atoms, m.coords_bohr)}\n')
            for z, r in zip(atoms, x):
                fh.write(f'{ELEMENTS[int(z)]} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}\n')
        out[m.where] = path
    return out
