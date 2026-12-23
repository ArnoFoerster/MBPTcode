"""What the rate layer reads of a geometry, whatever method computed it.

`StateMinimum` is one geometry's record: a relaxed excited minimum, or the
vertical point R0. GW-BSE (`from_gw_bse_record`, the stages' own records) and
ADC(2) (`from_adc2`, `from_adc2_spectrum`) fill the same fields, so `rate_models` takes either and
a table says which method each geometry came from. A field a method does not
provide is None, and the rate model refuses the channel that needs it by name
rather than reading a zero.

`GroundModes` is the S0 Hessian's normal modes at R0, the bath every
Huang-Rhys factor and coupling is expanded in.
"""
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np

from src.photophysics.records import key_of
from src.gradients.adc.ground_coupling import adc2_ground_coupling
from src.properties.adc2_spin_vibronic import (adc2_spin_vibronic,
                                             shared_operator_derivatives)
from src.properties.transition_moments import spectrum_properties

#: The method label of a GW-BSE minimum (a record without one is GW-BSE).
GW_BSE = 'gw-bse'
#: The method labels of an ADC(2) and an SCS-ADC(2) minimum.
ADC2_METHODS = ('adc2', 'scs-adc2')
#: Why an SCS-ADC(2) minimum carries no spin-orbit coupling.
SCS_SOC_REFUSAL = ('SCS is not well-defined for spin-orbit coupling: spin-component scaling breaks '
                   'spin-rotation symmetry and splits the sublevels of a triplet (Ms = +-1 against Ms = 0, '
                   'SingleReference.ADC.eeADC.ee_ri_flip), so SCS-ADC(2) gives energies and '
                   'geometries only; take the spin-orbit couplings from ADC(2)')


@dataclass(frozen=True)
class GroundModes:
    """The S0 normal modes at R0: frequencies (Hartree; imaginary ones
    negative), mass-weighted modes, masses, and the Hessian's route."""
    omega: np.ndarray
    modes: np.ndarray
    masses: np.ndarray
    route: str

    @classmethod
    def from_record(cls, record):
        """The modes of a hess stage record."""
        return cls(np.asarray(record['omega'], float),
                   np.asarray(record['modes'], float),
                   np.asarray(record['masses'], float), str(record['route']))


#: The derivative fields of a `StateMinimum`, which the vertical stage
#: withholds at R0 unless the run declares vert_derivatives.
DERIVATIVE_FIELDS = ('soc_dv_cart', 'soc_dv_paths', 'soc_dv_up_cart',
                     'soc_dv_up_paths', 'soc_dv_parts', 'soc_dv_up_parts',
                     'd_ground', 'd_ground_reverse')
#: Where a vert record and its minimum's provenance say R0's derivatives
#: were withheld, and what they say.
WITHHELD_KEY = 'derivatives_withheld'
R0_DERIVATIVES_WITHHELD = ('withheld at R0: no rate reads them; the '
                           'vertical stage computes them under '
                           'vert_derivatives')


class DerivativesWithheld(LookupError):
    """A derivative of R0 asked of a vertical stage that withheld it."""


#: The provenance of a vertical record's spin-orbit table the policy withheld
#: (`stages.vertical`, `from_adc2_spectrum` without derivatives).
R0_SOC_WITHHELD = ('withheld at R0: no rate reads the spin-orbit table there; '
                   'the vertical stage computes it under vert_derivatives')


def withheld_at_r0(withheld):
    """{WITHHELD_KEY: R0_DERIVATIVES_WITHHELD} for a vertical record whose
    derivatives the policy withheld, {} otherwise (none were possible, or
    they were computed)."""
    return {WITHHELD_KEY: R0_DERIVATIVES_WITHHELD} if withheld else {}


@dataclass(frozen=True)
class StateMinimum:
    """One geometry's ingredients of the rate table, method-neutral.

    method: who computed it ('gw-bse', 'adc2', ...); where: 'R0', 'S1' or
        'T1' (the vertical point, or the minimum of that state).
    coords_bohr: (natm, 3) the geometry.
    e0: E_0 at this geometry, Hartree (the R0 one is the table's zero).
    energy: label -> total energy E_0 + Omega in Hartree here, at least the
        emitter and the reservoir, and T(n+1) above the reservoir for the T2
        channel. omega: label -> Omega (Hartree), the same labels.
    emitter, reservoir: the singlet and triplet labels this geometry's own
        evaluation reported ('S1', 'T2').
    socme: (n_s + 1, n_t) |<S_I|H_SO|T_J>| here, rows S0, S1, ..., or None.
    soc_dv_cart: (natm, 3) the Cartesian derivative of the crossing's
        element <emitter|H_SO|reservoir> here, or None (Condon only);
        soc_dv_paths: name -> such a derivative per contribution (the
        second-order paths, which the mixing model reads).
    dipole: (n, 3) the singlets' transition dipoles here, f_osc their
        oscillator strengths (row 0 = S1), or None.
    d_ground: (natm, 3) the derivative coupling <S0|d/dR|emitter> here, or
        None (no internal conversion).
    d_ground_reverse: (natm, 3) the reverse ordering <emitter|d/dR|S0> of a
        non-Hermitian method (CC2's biorthonormal F_n0; the rate takes
        |d_k|^2 = -F_0n,k F_n0,k, `rates.internal_conversion_rate`), or None:
        a Hermitian method's, F_n0 = -F_0n, which is also how a record
        written without the field reads.
    solvation: 'gas', 'equilibrium' or 'nonequilibrium'.
    provenance: anything the method wants recorded with it (its route,
        its SOC approximation).
    soc_dv_up_cart: (natm, 3, 3) the Cartesian derivative of
        <emitter|H_SO|T+1>, the triplet above the reservoir (the T2
        channel's element), or None (that channel Condon only);
        soc_dv_up_paths: name -> its part through each path state.
    soc_dv_model: 'complete' where both derivatives are the elements' own
        (`spin_vibronic.complete_derivatives`, ADC(2)'s
        `adc2_spin_vibronic` with direct='complete'), None for the sums over the
        two path states (the paths kept either way: the mixing model reads
        them).
    soc_dv_parts, soc_dv_up_parts: name -> the complete derivative's parts
        (`spin_vibronic.COMPLETE_PARTS`,
        `adc2_spin_vibronic.ADC2_COMPLETE_PARTS`), which the rate table records
        beside it; None for the path sums.
    """
    method: str
    where: str
    coords_bohr: np.ndarray
    e0: float
    energy: dict
    omega: dict
    emitter: str
    reservoir: str
    socme: Optional[np.ndarray]
    soc_dv_cart: Optional[np.ndarray]
    soc_dv_paths: Optional[dict]
    dipole: Optional[np.ndarray]
    f_osc: Optional[np.ndarray]
    d_ground: Optional[np.ndarray]
    solvation: str
    provenance: dict = field(default_factory=dict)
    soc_dv_up_cart: Optional[np.ndarray] = None
    soc_dv_up_paths: Optional[dict] = None
    soc_dv_model: Optional[str] = None
    soc_dv_parts: Optional[dict] = None
    soc_dv_up_parts: Optional[dict] = None
    d_ground_reverse: Optional[np.ndarray] = None

    def __post_init__(self):
        for name in ('method', 'where', 'emitter', 'reservoir', 'solvation'):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f'StateMinimum.{name} is a label')
        if self.where not in ('R0', 'S1', 'T1'):
            raise ValueError(f'where={self.where!r}: R0, S1 or T1')
        for name in (self.emitter, self.reservoir):
            if name not in self.energy:
                raise ValueError(f'{self.method} at {self.where}: no energy '
                                 f'of {name}, which it names')

    def to_record(self):
        """The minimum as a record: {field: value}."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def derivative(self, name):
        """The derivative field `name` (DERIVATIVE_FIELDS), None where the
        method has none; refused (`DerivativesWithheld`, naming the policy)
        where the vertical stage withheld it at R0."""
        if name not in DERIVATIVE_FIELDS:
            raise ValueError(f'{name!r} is not a derivative field: one of '
                             f'{DERIVATIVE_FIELDS}')
        value = getattr(self, name)
        if value is None and (self.provenance or {}).get(WITHHELD_KEY):
            raise DerivativesWithheld(
                f'{self.method} at {self.where}: {name} was not computed '
                f'({(self.provenance or {})[WITHHELD_KEY]}); declare '
                f'policies.vert_derivatives (vert_derivatives=True) to '
                f'compute it there')
        return value


def from_gw_bse_record(record, where):
    """The `StateMinimum` of a stage record (vert, s1 or t1) of
    `stages`. A derivative the record does not hold (a vert record whose
    derivatives were withheld) is None, and the record's
    `WITHHELD_KEY` goes to the provenance."""
    props = record['props']

    def array(name):
        return None if props.get(name) is None else np.asarray(props[name])
    d_ground = array('d_ground')
    provenance = {'kernel': record.get('kernel')}
    if record.get(WITHHELD_KEY):
        provenance[WITHHELD_KEY] = record[WITHHELD_KEY]
    if record.get('spin_orbit_withheld'):
        provenance['socme'] = record['spin_orbit_withheld']
    return StateMinimum(
        method=record.get('method', GW_BSE), where=where,
        coords_bohr=np.asarray(props['coords_bohr'], float),
        e0=float(props['e0']), energy=dict(props['energy']),
        omega=dict(props['omega']), emitter=props['emitter'],
        reservoir=props['reservoir'], socme=array('socme'),
        soc_dv_cart=array('soc_dv_cart'),
        soc_dv_paths=(None if props.get('soc_dv_paths') is None
                      else dict(props['soc_dv_paths'])),
        dipole=np.asarray(props['dipole']),
        f_osc=np.asarray(props['f_osc']),
        d_ground=d_ground,
        # GW-BSE is Hermitian: F_n0 = -F_0n (a record holds none of its own)
        d_ground_reverse=None if d_ground is None else -d_ground,
        solvation=record.get('solvation') or 'gas',
        provenance=provenance,
        # a record written before the T2 channel had a derivative holds none
        soc_dv_up_cart=array('soc_dv_up_cart'),
        soc_dv_up_paths=(None if props.get('soc_dv_up_paths') is None
                         else dict(props['soc_dv_up_paths'])),
        soc_dv_model=('complete' if props.get('soc_dv_model') == 'complete'
                      else None),
        soc_dv_parts=(None if props.get('soc_dv_parts') is None
                      else dict(props['soc_dv_parts'])),
        soc_dv_up_parts=(None if props.get('soc_dv_up_parts') is None
                         else dict(props['soc_dv_up_parts'])))


def from_adc2(where, coords_bohr, e0, omega_singlet, omega_triplet,
              socme=None, dipole=None, f_osc=None, d_ground=None,
              soc_dv_cart=None, solvation='gas', emitter='S1',
              reservoir='T1', provenance=None, method='adc2', soc_dv_paths=None,
              soc_dv_up_cart=None, soc_dv_up_paths=None, d_ground_reverse=None,
              soc_dv_model=None, soc_dv_parts=None, soc_dv_up_parts=None):
    """The `StateMinimum` of an ADC(2) evaluation at one geometry: E_0 (the
    MP2 ground state there, or its solvated G), and the excitation energies
    of the singlets and triplets (Hartree, lowest first), which make every
    total energy E_0 + Omega. The spin-orbit table, the transition dipoles,
    the oscillator strengths and the derivative couplings are what the
    method's own evaluation provides; each left None removes the channels
    that need it (`rate_models.refused_channels`). `provenance` names the
    route of each (an SOC table of the ADC(2) singles block, a dipole of the
    unrelaxed transition density); `method` is 'adc2' or 'scs-adc2', and an
    SCS-ADC(2) minimum takes no spin-orbit table or derivative
    (`SCS_SOC_REFUSAL`). soc_dv_cart, soc_dv_paths: the derivative of the
    crossing's element and its second-order paths, as GW-BSE records them;
    soc_dv_up_cart, soc_dv_up_paths: those of <emitter|H_SO|T+1>, the T2
    channel's; soc_dv_model, soc_dv_parts, soc_dv_up_parts: the complete
    derivative's label and parts (`StateMinimum`). d_ground_reverse: ADC(2) is Hermitian, so None fills
    -d_ground (`StateMinimum.d_ground_reverse`)."""
    if method not in ADC2_METHODS:
        raise ValueError(f'method={method!r}: one of {ADC2_METHODS}')
    if method == 'scs-adc2' and (socme is not None or soc_dv_cart is not None
                                 or soc_dv_up_cart is not None):
        raise ValueError(f'an scs-adc2 minimum with spin-orbit couplings: {SCS_SOC_REFUSAL}')
    energy, omega = {}, {}
    for spin, values in (('S', omega_singlet), ('T', omega_triplet)):
        for i, w in enumerate(np.asarray(values, float)):
            omega[f'{spin}{i + 1}'] = float(w)
            energy[f'{spin}{i + 1}'] = float(e0) + float(w)
    return StateMinimum(
        method=method, where=where,
        coords_bohr=np.asarray(coords_bohr, float), e0=float(e0),
        energy=energy, omega=omega, emitter=emitter, reservoir=reservoir,
        socme=None if socme is None else np.asarray(socme, float),
        soc_dv_cart=None if soc_dv_cart is None else np.asarray(soc_dv_cart),
        soc_dv_paths=None if soc_dv_paths is None else dict(soc_dv_paths),
        dipole=None if dipole is None else np.asarray(
            dipole, float),
        f_osc=None if f_osc is None else np.asarray(f_osc, float),
        d_ground=None if d_ground is None else np.asarray(d_ground, float),
        solvation=solvation, provenance=dict(provenance or {}),
        soc_dv_up_cart=None if soc_dv_up_cart is None else np.asarray(soc_dv_up_cart),
        soc_dv_up_paths=None if soc_dv_up_paths is None else dict(soc_dv_up_paths),
        soc_dv_model=soc_dv_model,
        soc_dv_parts=None if soc_dv_parts is None else dict(soc_dv_parts),
        soc_dv_up_parts=None if soc_dv_up_parts is None else dict(soc_dv_up_parts),
        d_ground_reverse=(None if d_ground is None else
                          -np.asarray(d_ground, float) if d_ground_reverse is None
                          else np.asarray(d_ground_reverse, float)))


#: Where an ADC(2) minimum's provenance records how D's operator part was
#: differenced (the Richardson record of `shared_operator_derivatives`). A
#: minimum with spin-orbit derivatives but without it took one 1e-3 Bohr step
#: of the whole operator, inside the X2C noise: the rate stage refuses it and
#: `method_stages` redoes it under redo_soc_derivatives.
SOC_OPERATOR_KEY = 'soc_operator_derivative'
#: The fields `adc2_soc_derivatives` computes.
SOC_DERIVATIVE_FIELDS = ('soc_dv_cart', 'soc_dv_paths', 'soc_dv_up_cart', 'soc_dv_up_paths',
                         'soc_dv_model', 'soc_dv_parts', 'soc_dv_up_parts')


def adc2_soc_derivatives(spectrum, n_states, emitter='S1', reservoir='T1', *, numerics):
    """({field: value} of SOC_DERIVATIVE_FIELDS, provenance): the derivative
    of <emitter|H_SO|reservoir> of an ADC(2) spectrum as GW-BSE records it
    (complete, its parts and the paths through the root above each state
    beside it) and that of <emitter|H_SO|T+1>, the T2 channel's, as
    `from_adc2_spectrum` records them; D's operator part once for both pairs, by the Richardson
    derivative (SOC_OPERATOR_KEY)."""
    s_key, t_key = key_of(emitter), key_of(reservoir)
    s_up, t_up = (s_key[0], s_key[1] + 1), (t_key[0], t_key[1] + 1)
    if max(s_up[1], t_up[1]) >= n_states:
        raise ValueError(f'the second-order paths run through {s_up!r} and {t_up!r}: '
                         f'n_states={n_states} does not hold them')
    # the operator's own derivative of both elements off one set of
    # displaced builds
    ops, op_record = shared_operator_derivatives(
        spectrum, ((s_key, t_key), (s_key, t_up)), numerics=numerics)
    # one property of the minimum's record: a pair below COUPLING_GAP_MIN
    # is NaN and flagged, and a rate on it refuses there
    sv = adc2_spin_vibronic(spectrum, s_key, t_key, (s_up,), (t_up,), numerics=numerics,
                            direct='complete', below_gap='undefined', operator=ops[s_key, t_key])
    # the T2 channel, <emitter|H_SO|T+1>, through S+1 and the reservoir,
    # as the GW-BSE stages take it (stages.geometry_properties)
    up = adc2_spin_vibronic(spectrum, s_key, t_up, (s_up,), (t_key,), numerics=numerics,
                            direct='complete', below_gap='undefined', operator=ops[s_key, t_up])
    fields = {'soc_dv_cart': sv['dv_cart'], 'soc_dv_paths': sv['paths'],
              'soc_dv_up_cart': up['dv_cart'], 'soc_dv_up_paths': up['paths'],
              'soc_dv_model': 'complete', 'soc_dv_parts': sv['parts'],
              'soc_dv_up_parts': up['parts']}
    provenance = {'soc_dv': 'complete ADC(2) derivative: the response of both '
                            'eigenvectors over the whole space, plus D',
                  'soc_dv_response': sv['response'],
                  'soc_dv_up_response': up['response'],
                  'soc_dv_flags': sv['flags'],
                  'soc_dv_up': 'the same for <emitter|H_SO|T+1>, paths recorded '
                               'through S+1 and the reservoir',
                  'soc_dv_up_flags': up['flags'],
                  SOC_OPERATOR_KEY: op_record}
    return fields, provenance


def from_adc2_spectrum(spectrum, where, n_states, solvation='gas', emitter='S1',
                       reservoir='T1', derivatives=True, *, numerics):
    """The `StateMinimum` of an ADC(2) spectrum at one geometry
    (`gradients.adc.ee_spectrum.ADC2Spectrum`): E_0, the n_states lowest
    roots of each spin, and the method's own spin-orbit table, transition
    dipoles and oscillator strengths from its ISR transition densities
    (`properties.transition_moments.spectrum_properties`, the spin-orbit
    operator `numerics` declares, named in the provenance's soc_term). The triplet sublevels follow from the Ms = 0
    element by the Wigner-Eckart theorem, exact for ADC(2). With derivatives
    (the default) the derivative of <emitter|H_SO|reservoir> as GW-BSE
    records it: soc_dv_cart the complete derivative (soc_dv_model 'complete',
    its parts in soc_dv_parts), soc_dv_paths the two paths through the root
    above each of the two states, which the mixing model reads
    (`properties.adc2_spin_vibronic`, the analytic ADC(2) couplings; n_states
    of at least two), the same for <emitter|H_SO|T+1> (soc_dv_up_cart and
    soc_dv_up_paths, the T2 channel's, through S+1 and the reservoir), and
    the S0-emitter coupling d_ground of a singlet emitter
    (`gradients.adc.ground_coupling`, the internal-conversion coupling);
    derivatives=False leaves them all None (Condon only, no internal
    conversion) and builds no spin-orbit table (socme None, R0_SOC_WITHHELD
    in the provenance): the vertical stage asks for none, and no rate reads
    R0's table. An SCS-ADC(2)
    spectrum is refused (`SCS_SOC_REFUSAL`); its minimum comes from
    `from_adc2` without a table."""
    if spectrum.method != 'adc2':
        raise ValueError(f'spectrum method {spectrum.method!r}: {SCS_SOC_REFUSAL}')
    props = spectrum_properties(spectrum, n_states, numerics=numerics,
                                soc_table=derivatives)
    provenance = {'socme': ('ISR transition densities' if derivatives
                            else R0_SOC_WITHHELD),
                  'soc_term': props['soc_term'],
                  'soc_sublevels': 'Ms = 0 element, Wigner-Eckart (exact)',
                  'dipole': 'ISR ground-state transition density',
                  'flags': props['flags'],
                  'd_ground': 'not provided (derivatives=False)'}
    d_ground, soc = None, {}
    if derivatives:
        s_key = key_of(emitter)
        soc, soc_provenance = adc2_soc_derivatives(spectrum, n_states, emitter, reservoir,
                                                   numerics=numerics)
        provenance.update(soc_provenance)
        if s_key[0] == 'singlet':
            d_ground, gi = adc2_ground_coupling(spectrum, s_key)
            provenance.update(d_ground='analytic ADC(2) <S0|d/dR|emitter>: ISR ground row '
                                       'through second order, symmetric gauge, one Z-vector',
                              d_ground_flags=gi['flags'])
        else:
            provenance['d_ground'] = f'not provided (emitter {emitter!r} is not a singlet)'
    return from_adc2(where, spectrum.mol.atom_coords(), spectrum.e0,
                     spectrum.omega['singlet'][:n_states],
                     spectrum.omega['triplet'][:n_states], socme=props['socme'],
                     dipole=props['dipole'], f_osc=props['f_osc'],
                     solvation=solvation, emitter=emitter, reservoir=reservoir,
                     d_ground=d_ground, provenance=provenance, **soc)
