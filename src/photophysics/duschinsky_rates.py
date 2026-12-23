"""Intersystem crossing, its reverse and internal conversion on Duschinsky
baths built from declared excited-state Hessians, beside the rate table.

The rate table (`rate_models.tadf_rate_table`) expands every state in the S0
modes at R0, each displaced to its own minimum. This block reads three Hessians
of another program instead (ORCA .hess files of S0, S1 and T1, each at that
program's own minimum, `ExcitedHessians`), and from them only the frequencies
and the mode mixing:

    ISC, RISC   `rate_chain.rate_chain` on the full model
                (`rate_chain.RateModel.full`): the S1 and T1 mode sets, the
                curvilinear Duschinsky rotation, the soft modes as one
                classical block, the zero-point difference, Condon plus the
                Herzberg-Teller derivative and the thermal manifold, the
                classical reorganization the declared lambda_env
    k_IC        S1 -> S0 on the S0 and S1 mode sets the same way
                (`internal_conversion`), the derivative coupling at the S1
                minimum on the S1 modes

The displacements are those between the run's own minima (R0, the S1 and the
T1 minimum), measured in valence internal coordinates, and the couplings,
energies and spin-orbit tables are the run's. A Duschinsky model that does
not describe a direction (`duschinsky.duschinsky_guard`) is refused there and
recorded as such; nothing else is.

The record names every file read with its sha256. Each Hessian is that of a
minimum: a single imaginary mode below HESSIAN_SOFT_IMAGINARY_MAX_CM (a free
rotor or a soft torsion) is taken at its modulus, warned about and flagged
('hessian_soft_imaginary_abs'); more than one, or a larger one, refuses the
file. The T1 frequencies of a time-dependent DFT Hessian are flagged
('tddft_t1_zero_point'): its zero-point energy, which shifts every crossing
out of or into T1, is a stated uncertainty of these rates. Hessians declared
on different integration grids are flagged ('duschinsky_mixed_grids').
"""
import hashlib
import pathlib
from dataclasses import dataclass, replace

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (DUSCHINSKY_CLASSICAL_BELOW_CM,
                                         HARTREE_TO_CM, HARTREE_TO_EV,
                                         HESSIAN_SOFT_IMAGINARY_MAX_CM,
                                         TDDFT_T1_ZPE_UNCERTAINTY_MEV)
from src.Base.geometry.geometry import molecule_at
from src.photophysics import rate_chain, rates
from src.photophysics.rate_models import (RateRefused, manifold_gaps,
                                          undefined_derivative)
from src.properties.duschinsky import (CartesianHessian, DuschinskyModel,
                                       displacement_from_minima,
                                       duschinsky_guard, guard_message,
                                       minima_in_frame, mode_sets,
                                       read_orca_hessian, split_soft_modes)
from src.properties.vibronic import normal_modes, project_coupling

#: The states whose Hessians the block reads.
STATES = ('S0', 'S1', 'T1')
#: The label of the block in the rate table.
LABEL = 'duschinsky (declared excited-state Hessians: frequencies and mode ' \
        'mixing; displacements, couplings and energies of the run)'


#: What each rate of the block is built from, written into it.
CHANNEL_MODELS = {
    'k_isc, k_risc': 'the thermal manifold on the S1 <-> T1 Duschinsky bath: '
                     'S1 <-> T1 and S1 <-> T2 Condon + Herzberg-Teller (the '
                     'run\'s derivatives on the initial state\'s modes), every '
                     'other pair Condon',
    'k_ic': 'the S0-S1 derivative coupling at the S1 minimum on the S1 '
            'modes, the S0 <-> S1 Duschinsky bath'}


class SoftImaginaryMode(RuntimeWarning):
    """A Hessian with one soft imaginary mode, taken at its modulus."""


class TddftZeroPoint(RuntimeWarning):
    """T1 frequencies of a time-dependent DFT Hessian: their zero-point
    energy is a stated uncertainty of every crossing through T1."""


class MixedGrids(RuntimeWarning):
    """Declared Hessians computed on different integration grids: the
    Duschinsky overlap of two of them mixes the grids."""


@dataclass(frozen=True)
class ExcitedHessians:
    """The declared Hessian files: {state: path} for S0, S1 and T1, each
    file's sha256 when declared (`of`), the integration grid each was
    computed on, as declared ({state: label}; a .hess file does not say),
    and what made them (`source`)."""
    paths: dict
    sha256: dict
    grids: dict
    source: str
    #: whether the T1 Hessian is a time-dependent DFT one (its zero point is
    #: flagged, 'tddft_t1_zero_point'); ORCA files are taken as TD-DFT
    tddft = True

    @classmethod
    def of(cls, s0, s1, t1, grids, source='ORCA TD-DFT'):
        """The three files, hashed now; `grids` the three grid labels, S0,
        S1, T1."""
        paths = {'S0': str(s0), 'S1': str(s1), 'T1': str(t1)}
        if len(grids) != len(STATES):
            raise ValueError(f'one grid label per Hessian ({STATES}), got '
                             f'{grids!r}')
        return cls(paths, {k: sha256_of(v) for k, v in paths.items()},
                   dict(zip(STATES, (str(g) for g in grids))), source)

    def read(self, template, flags):
        """{state: `CartesianHessian`} on `template`'s atoms, each file
        refused where it is no longer the declared one; a soft imaginary
        mode at its modulus (`soft_imaginary_as_real`)."""
        out = {}
        for state in STATES:
            path = self.paths[state]
            digest = sha256_of(path)
            if digest != self.sha256[state]:
                raise RateRefused(f'{path} is not the {state} Hessian '
                                  f'declared (sha256 {digest[:12]}, '
                                  f'declared {self.sha256[state][:12]})')
            hess = read_orca_hessian(path, template,
                                     source=f'{self.source} {state}')
            out[state] = soft_imaginary_as_real(hess, flags)
        return out

    def record(self):
        return {'paths': dict(self.paths), 'sha256': dict(self.sha256),
                'grids': dict(self.grids), 'source': self.source}


@dataclass(frozen=True)
class ComputedHessians:
    """S0, S1 and T1 Hessians a run computed itself (the stages hess, hess_s1
    and hess_t1: central differences of a method's own forces, or the analytic
    Hessians of the BSE@GW surfaces), the `ExcitedHessians` protocol without files: hessians
    {state: (3N, 3N) or (N, N, 3, 3), Ha/Bohr^2}, coords {state: (N, 3)
    Bohr} the geometry each was taken at, source what made them, ids
    {state: an identity of its record} (the record's names them in place of
    a file's sha256). The method's own T1 Hessian carries no TD-DFT
    zero-point caveat."""
    hessians: dict
    coords: dict
    source: str
    ids: dict
    tddft = False

    @property
    def grids(self):
        return {state: self.source for state in STATES}

    def read(self, template, flags):
        """{state: `CartesianHessian`} on `template`'s atoms at each
        Hessian's geometry; a soft imaginary mode at its modulus."""
        return {state: soft_imaginary_as_real(CartesianHessian(
                    molecule_at(template, np.asarray(self.coords[state], float)),
                    np.asarray(self.hessians[state], float), f'{self.source} {state}'),
                    flags)
                for state in STATES}

    def record(self):
        return {'computed': True, 'ids': dict(self.ids), 'source': self.source}


def sha256_of(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def soft_imaginary_as_real(hess, flags):
    """`hess` with its one imaginary mode, if any, at its modulus: the
    mass-weighted Hessian gains 2 omega^2 along that mode, so the mode keeps
    its direction and every other mode is unchanged. Refused where more than
    one mode is imaginary or one lies beyond HESSIAN_SOFT_IMAGINARY_MAX_CM;
    warned about and named in `flags` otherwise."""
    omega, modes, masses, _ = normal_modes(None, mol=hess.mol,
                                           hess=hess.hessian)
    imaginary = np.flatnonzero(omega < 0.0)
    if imaginary.size == 0:
        return hess
    cm = np.abs(omega[imaginary]) * HARTREE_TO_CM
    if imaginary.size > 1 or cm.max() > HESSIAN_SOFT_IMAGINARY_MAX_CM:
        raise RateRefused(f'{hess.source}: imaginary modes {cm.round(1)} '
                          f'cm^-1, more than one soft mode below '
                          f'{HESSIAN_SOFT_IMAGINARY_MAX_CM:g} cm^-1: not a '
                          f'minimum the block reads')
    k = int(imaginary[0])
    root_m = np.repeat(np.asarray(masses, float), 3) ** 0.5
    h = np.asarray(hess.hessian, float).reshape(3 * hess.mol.natm, -1)
    lift = 2.0 * omega[k] ** 2 * np.outer(modes[:, k], modes[:, k])
    fixed = h + root_m[:, None] * lift * root_m[None, :]
    flag('hessian_soft_imaginary_abs',
         f'{hess.source}: one imaginary mode, {cm[0]:.1f} cm^-1, taken at its '
         f'modulus (a soft rotor or torsion)', SoftImaginaryMode,
         stacklevel=2)
    flags.append('hessian_soft_imaginary_abs')
    return CartesianHessian(hess.mol, fixed, hess.source + ' (|nu| of one '
                            'soft imaginary mode)')


def coupling_minimum(minimum):
    """`minimum` with an undefined spin-orbit derivative
    (`rate_models.undefined_derivative`) set to zero and its paths dropped:
    that crossing is Condon only, as in the rate table."""
    if undefined_derivative(minimum) is None:
        return minimum, None
    zero = np.zeros_like(np.asarray(minimum.soc_dv_cart, float))
    return (replace(minimum, soc_dv_cart=zero, soc_dv_paths={},
                    soc_dv_parts=None),
            undefined_derivative(minimum))


def internal_conversion(hessians, vert, s1, template, model, temperature,
                        lambda_env, flags):
    """S1 -> S0 internal conversion on the S0 <-> S1 Duschinsky bath
    (module docstring): the S0 Hessian the ground mode set, the S1 Hessian
    the excited one, the displacement between R0 and the S1 minimum, the
    soft modes a classical block, the derivative coupling at the S1 minimum
    on the S1 modes, guarded against E_S0 at the S1 minimum above R0. A
    record; k_ic None where the guard refuses."""
    sg, se, j, dev = mode_sets(hessians['S0'], hessians['S1'],
                               model.duschinsky_coordinates)
    mol_0 = molecule_at(template, vert.coords_bohr)
    mol_s = molecule_at(template, s1.coords_bohr)
    k = displacement_from_minima(sg, se, mol_0, mol_s,
                                 model.duschinsky_coordinates)
    full = DuschinskyModel(sg.omega, se.omega, j, k, orthogonality=dev,
                           source=f'{sg.source} / {se.source}',
                           coordinates=model.duschinsky_coordinates)
    bath_model, soft = split_soft_modes(full, model.classical_below_cm
                                        / HARTREE_TO_CM)
    lam_energy = float(s1.e0) - float(vert.e0)
    lam_soft = 0.0 if soft is None else soft.lam('emission')
    guard = duschinsky_guard(bath_model, temperature, 'emission', lam_energy,
                             lam_soft)
    out = {'zero_point_shift_eV': full.zero_point_shift() * HARTREE_TO_EV,
           'duschinsky_orthogonality': dev, 'duschinsky_guard': guard,
           'soft_modes': None if soft is None else soft.record(),
           'hessian_sources': [sg.source, se.source],
           'lambda_classical_eV': lambda_env * HARTREE_TO_EV,
           'k_ic': None, 'k_ic_modes': None}
    if guard['status'] == 'refused':
        out['refused'] = ('the Duschinsky model does not describe S1 -> S0: '
                          + guard_message(guard))
        return out
    de = float(vert.e0) - float(s1.energy[s1.emitter])
    reach = abs(de)
    bath = rate_chain.duschinsky_bath(model, bath_model, 'emission',
                                      lambda_env + lam_soft, temperature,
                                      reach, flags, soft=soft)
    _, rot_e = minima_in_frame(sg, mol_0, mol_s)[2:]
    d = project_coupling(np.asarray(s1.d_ground, float) @ rot_e, se.modes,
                         se.masses)
    r = (None if s1.d_ground_reverse is None else
         project_coupling(np.asarray(s1.d_ground_reverse, float) @ rot_e, se.modes,
                          se.masses))
    w = np.asarray(se.omega, float)
    bath.prefetch(np.concatenate([[de], de + w, de - w]))
    k_ic, per_mode = rates.internal_conversion_rate(de, d, w, bath,
                                                    temperature, d_reverse=r)
    out.update(k_ic=k_ic, dE_eV=de * HARTREE_TO_EV,
               k_ic_modes=rates.promoting_modes(per_mode, w, k_ic))
    return out


def duschinsky_alongside(hessians, vert, s1, t1, template, temperature,
                         lambda_env_ev, gap_rule):
    """The block beside the rate table (module docstring): ISC and RISC of
    `rate_chain` and k_IC (`internal_conversion`) on the declared
    `ExcitedHessians`, the run's `StateMinimum` records `vert`, `s1`, `t1`
    and its molecule `template`; temperature K, lambda_env_ev eV, gap_rule
    the table's. A record, labelled; a direction the guards refuse is
    recorded refused."""
    flags = []
    held = hessians.read(template, flags)
    model = replace(rate_chain.RateModel.full('curvilinear', 0.0),
                    classical_lambda=float(lambda_env_ev),
                    classical_below_cm=DUSCHINSKY_CLASSICAL_BELOW_CM)
    lambda_env = lambda_env_ev / HARTREE_TO_EV
    s1_c, why_s1 = coupling_minimum(s1)
    t1_c, why_t1 = coupling_minimum(t1)
    withheld = {name: why for name, why in (('ISC S1->T1', why_s1),
                                            ('RISC T1->S1', why_t1)) if why}
    out = {'label': LABEL, 'hessians': hessians.record(),
           'channel_models': CHANNEL_MODELS,
           'herzberg_teller_model': rates.herzberg_teller_model(s1.soc_dv_model,
                                                                t1.soc_dv_model),
           'model': {'curvilinear': True,
                     'classical_below_cm': DUSCHINSKY_CLASSICAL_BELOW_CM,
                     'lambda_classical_eV': lambda_env_ev},
           'ht_withheld': withheld}
    inputs = rate_chain.RateInputs(s1=s1_c, t1=t1_c,
                                   hessians={'S1': held['S1'],
                                             'T1': held['T1']},
                                   gradients={}, solvent={})
    try:
        chain = rate_chain.rate_chain(inputs, model, temperature,
                                      manifold_gaps(gap_rule))
    except RateRefused as why:
        chain = {'refused': str(why)}
    out['isc_risc'] = chain
    out['k_isc'] = (chain.get('ISC') or {}).get('k_eff')
    out['k_risc'] = (chain.get('RISC') or {}).get('k_eff')
    out['internal_conversion'] = internal_conversion(
        held, vert, s1, template, model, temperature, lambda_env, flags)
    out['k_ic'] = out['internal_conversion']['k_ic']
    zpe = (chain.get('zero_point_shift_eV') if 'refused' not in chain
           else None)
    text = ('the T1 frequencies are those of a time-dependent DFT Hessian at '
            'its own minimum: their zero-point energy (ZPE(S1) - ZPE(T1) '
            + ('not computed' if zpe is None else f'{zpe * 1e3:.1f} meV')
            + ' here) is a stated uncertainty of every crossing through T1; '
            'on DMABN its T1 low modes disagree with GW-BSE\'s and its '
            f'ZPE(S1) - ZPE(T1) differs from GW-BSE\'s by about '
            f'{TDDFT_T1_ZPE_UNCERTAINTY_MEV:g} meV')
    if hessians.tddft:
        flag('tddft_t1_zero_point', text, TddftZeroPoint, stacklevel=2)
        flags.append('tddft_t1_zero_point')
    text_grids = None
    if len(set(hessians.grids.values())) > 1:
        text_grids = ('the declared Hessians are on different grids ('
                      + ', '.join(f'{k} {v}' for k, v in
                                  hessians.grids.items())
                      + '): every Duschinsky overlap between two of them '
                        'mixes the grids')
        flag('duschinsky_mixed_grids', text_grids, MixedGrids, stacklevel=2)
        flags.append('duschinsky_mixed_grids')
    out['numerical_flags'] = {name: 'raised in this block (warned)'
                              for name in dict.fromkeys(
                                  flags + list(chain.get('numerical_flags')
                                               or []))}
    if hessians.tddft:
        out['numerical_flags']['tddft_t1_zero_point'] = text
    if text_grids is not None:
        out['numerical_flags']['duschinsky_mixed_grids'] = text_grids
    if withheld:
        out['numerical_flags']['coupling_gap_undefined'] = list(
            withheld.values())
    return out


__all__ = ['ExcitedHessians', 'duschinsky_alongside', 'internal_conversion',
           'soft_imaginary_as_real', 'LABEL', 'STATES']
