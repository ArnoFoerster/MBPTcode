"""The UISC protocol of Samanta et al. as a second rate model on the shared
stages.

Samanta, Kim, Coropceanu and Bredas, J. Am. Chem. Soc. 139, 4042 (2017),
compute intersystem crossing between a singlet and a triplet manifold with
Fermi's golden rule. Their spin-orbit element is evaluated at one geometry
(the Condon term), their reorganization energy is scanned rather than
computed, and the Huang-Rhys factor of the crossing is set to zero (classical
Marcus rate). This module keeps that protocol as one rate model beside the
TADF one and lets each approximation be switched on in turn:

    A0  Samanta: Marcus, S = 0, lambda scanned, |V| at one geometry
    A1  lambda computed from the two minima
    A2  the Huang-Rhys factor computed (Marcus-Levich-Jortner)
    A3  every mode explicit (Franck-Condon, Condon)
    A4  A3 plus the spin-vibronic term dV/dq (Herzberg-Teller)

A1 to A4 and the decay channels are `rates.rate_table`, the table the TADF
model reads too; only two things are added here.

THE VIB STAGE (`vib`). An El-Sayed-forbidden pair has a Condon element near
zero, and the derivative of the spin-orbit element along a mode that lends
the pair the symmetry it lacks carries the process. The derivative is taken
by finite differences at each crossing's initial minimum (intersystem
crossing at the S1 minimum, reverse crossing at the T1 minimum), along the
ground-state modes of largest Huang-Rhys weight for the S1 <-> T1
displacement. The promoting modes are unknown until they are computed and a
full scan costs two displaced GW-BSE solves per mode and minimum, so the modes
are picked by Huang-Rhys weight, which is not the same as picking them by
|dV/dq|.

|V| is a norm and passes through zero for a forbidden pair, so the slope is
differenced through V^2 (`spin_orbit.slope_from_squares`, exact for V linear
in q, Condon term included). Here V^2 is the Frobenius
sum |<S_i|H_SO|T_j>|^2 over the lowest `s_block` singlets and `t_block`
triplets: the root that carries the coupling can change its index under a
displacement, so the pair is not assumed. Each displaced root is matched to
the centre's by the one rule for the same state at another geometry
(`follow`, `state_identity.transported_overlap`), a sign being arbitrary, an
index meaningless across geometries, and an orbital free to come back from
the displaced SCF with the other sign.

The dominant mode's slope is taken again at dq/2 at each minimum: a Richardson
estimate above VIB_DQ_RICHARDSON_MAX, or a Condon |V| within
VIB_SOC_NOISE_FACTOR of the operator's element noise, is warned about and
flagged 'vib_derivative_noise' and the derivative kept (`vib_noise_check`).
The loop over modes and the check are method-free (`crossing_derivative`); the
ADC(2) driver's vib stage runs the same one on its own evaluation.

The displaced manifolds are solved on the chain of the run (the declared
mean field, the quasiparticle set, the continuum and the frozen conventions),
rebuilt once at each crossing's centre so that every displaced point shares
the centre's conventions.

THE RATE ROWS (`uisc_rate_table`). The same table as the TADF model, with each
crossing's spin-orbit derivative taken from the vib record in place of the
analytic one, and per channel the A0 rows: Marcus rates with S = 0 at each
reorganization energy Samanta et al. scan.
"""
import time
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HARTREE_TO_CM, HARTREE_TO_EV, VIB_DQ_RICHARDSON_MAX,
                                         VIB_SOC_ELEMENT_NOISE, VIB_SOC_NOISE_FACTOR)
from src.Base.orbital_spaces import occupied_count
from src.photophysics import rate_models
from src.photophysics.declaration import UiscModel
from src.photophysics.minimum import GroundModes
from src.photophysics.rate_models import RateRefused, aligned_minima
from src.photophysics.records import StageRefused, log
from src.photophysics import rates
from src.properties import franck_condon
from src.properties.spin_orbit import (declared_operator, slope_from_squares,
                                       soc_vectors, soc_operator_mo)
from src.gradients.state_identity import align_roots, transported_overlap
from src.gradients.surface import lockstep_geometry
from src.properties.curvilinear import huang_rhys_curvilinear
from src.properties.vibronic import displace_along_mode



@dataclass(frozen=True)
class SamantaRow:
    """One row of Samanta et al., Table 1: the calculated and measured
    singlet-triplet gap (eV), and the upper bounds they report for the
    spin-orbit element (cm^-1) and the rate (s^-1)."""
    row: str
    de_calc_ev: float
    de_expt_ev: float
    socme_below_cm: float
    k_below: float


class Crossing(NamedTuple):
    """A crossing: its record key, the minimum it starts from, that
    minimum's stage, and its channel of `rates.rate_table`."""
    name: str
    state: str
    stage: str
    channel: str


#: The rows of Samanta et al., Table 1 checked against the paper, by system
#: name; a system absent here gets no comparison line.
SAMANTA_REFERENCE = {
    'cbp': SamantaRow(row='CBP', de_calc_ev=0.88, de_expt_ev=0.71,
                      socme_below_cm=0.01, k_below=0.01),
}

#: The crossings: intersystem crossing from the S1 minimum, reverse crossing
#: from the T1 minimum.
CROSSINGS = (Crossing('isc', 'S1', 's1', 'ISC S1->T1'),
             Crossing('risc', 'T1', 't1', 'RISC T1->S1'))

#: The derivative keys of the vib record (it also holds `huang_rhys` and
#: `seconds`).
VIB_KEYS = ('modes', 'omega', 'dv_dq_isc', 'dv_dq_risc', 'v0_isc', 'v0_risc',
            'overlap_isc', 'overlap_risc')


# ---------------------------------------------------------- the electronics
def follow(reference_at, reference, displaced_at, displaced):
    """(order, phase, cosine) matching the roots of `displaced` to those of
    `reference`, both (omega, X, Y) triples solved on the orbitals of
    `reference_at` and `displaced_at`, each (mol, mo_coeff, nocc)
    (`solve_at`).

    A Casida eigenvector's sign is arbitrary and its index means nothing
    across geometries, so the pair being differenced is identified by the
    transported overlap of the full (X, Y) vectors
    (`state_identity.transported_overlap`, the chain's own rule) rather than
    assumed: root i of the reference is root order[i] of the displaced set,
    up to the sign phase[i], with cosine[i] the size of the overlap (1 is the
    same root). Each displaced root is assigned once
    (`state_identity.align_roots`, the largest overlap first), so two
    reference roots never take the same one. A plain dot product of the two
    vectors has no orbital transport: an orbital the displaced SCF returns
    with the other sign reorders it (CH2O/cc-pVDZ, 0.01 Bohr: singlet roots 2
    and 4 swapped at a cosine of 0.73).
    """
    s = transported_overlap(reference_at[:2], displaced_at[:2],
                            reference_at[2], reference[1], reference[2],
                            displaced[1], displaced[2])
    order, phase, _ = align_roots(s, s.shape[0] - 1)
    return order, phase, np.abs(s[1:, 1:])[np.arange(len(order)), order]


def chain_at(run, centre, record):
    """The run's relaxed chain with its conventions rebuilt at `centre` (the
    minimum of the stage `record`), grow-only from that minimum's explicit
    quasiparticle set: the chain every displaced evaluation about `centre`
    shares."""
    floor = (record.get('qp_partition') or {}).get('explicit')
    return run.rebuilt_for_t1(centre, floor)


def solve_at(run, chain_, mol):
    """(singlet, triplet, T, at) at the geometry `mol` on `chain_`: both
    manifolds as (omega, X, Y) triples from ONE quasiparticle set and one W,
    the spin-orbit vectors of every pair (`spin_orbit.soc_vectors`,
    (n_s, n_t, 3)), and the (mol, mo_coeff, nocc) they were solved on,
    which `follow` matches them by. The spin-orbit operator is the one the
    run's numerics declare (`declared_operator`)."""
    manifold = run.manifold(run.s_key, run.t_key, chain=chain_)
    ev = manifold.evaluate(mol)
    singlet, triplet = ev.spectrum['singlet'], ev.spectrum['triplet']
    h_mo = soc_operator_mo(ev.mf, ev.mol,
                           **declared_operator(run.declaration.numerics))
    nocc = occupied_count(ev.mf)
    return (singlet, triplet, soc_vectors(h_mo, nocc, singlet[1:], triplet[1:]),
            (ev.mol, np.asarray(ev.mf.mo_coeff, float), nocc))


# ------------------------------------------------------------ the derivative
def promoting_modes(s_k, omega, model):
    """The indices of the `model.n_modes` modes of largest Huang-Rhys
    weight `s_k`, largest first. An imaginary mode is not a displacement
    direction at a minimum and is refused
    (`franck_condon.require_vibrational_modes`)."""
    franck_condon.require_vibrational_modes(omega, 'promoting_modes')
    order = [int(k) for k in np.argsort(-np.asarray(s_k), kind='stable')]
    return order[:model.n_modes]


def block_norm(t_vec, model):
    """sqrt(sum |T|^2) over the lowest `s_block` singlets and `t_block`
    triplets of the (n_s, n_t, 3) table `t_vec`, and the block's shape."""
    ns = min(model.s_block, t_vec.shape[0])
    nt = min(model.t_block, t_vec.shape[1])
    return float(np.sqrt((t_vec[:ns, :nt] ** 2).sum())), ns, nt


def vib_noise_check(v0, dv_dq, dv_half, one_electron):
    """(info, message or None) of one crossing's vib derivative: its Condon
    |V| against the declared operator's element noise floor
    (VIB_SOC_ELEMENT_NOISE, VIB_SOC_NOISE_FACTOR times it), and the
    Richardson error estimate |dv(dq) - dv(dq/2)| / 3 of the dominant mode's
    slope against VIB_DQ_RICHARDSON_MAX. A message names what failed; the
    caller warns and flags it ('vib_derivative_noise'), the derivative kept
    (the policy: refuse inputs, warn numerics)."""
    floor = VIB_SOC_ELEMENT_NOISE.get(one_electron)
    spread = abs(float(dv_dq) - float(dv_half)) / 3.0
    rel = spread / abs(float(dv_half)) if dv_half else (np.inf if spread else 0.0)
    info = {'v0': float(v0), 'noise_floor': floor, 'dominant_dv_dq': float(dv_dq),
            'dominant_dv_dq_half': float(dv_half), 'richardson_rel': float(rel)}
    why = []
    if floor is not None and v0 < VIB_SOC_NOISE_FACTOR * floor:
        why.append(f'|V| {v0:.1e} Ha within {VIB_SOC_NOISE_FACTOR:g} times the '
                   f'{one_electron} element noise ({floor:.0e} Ha)')
    if rel > VIB_DQ_RICHARDSON_MAX:
        why.append(f'the dominant slope moves by a Richardson estimate of {rel:.1%} '
                   f'from dq to dq/2 (bar {VIB_DQ_RICHARDSON_MAX:.0%})')
    return info, ('; '.join(why) or None)


def crossing_derivative(solve, match, centre, modes, picked, model, label,
                        one_electron):
    """(v0, dv_dq, overlap, noise) of one crossing at its minimum `centre`,
    for any method: the Condon |V| of the block, |dV/dq_k| for each picked
    mode k by the difference of V^2 (module docstring), the smallest overlap
    of any followed root with its centre root per mode, and the
    `vib_noise_check` of the dominant mode re-evaluated at dq/2 ('vib_
    derivative_noise' warned and flagged where it fails, the derivative kept).

    solve(mol) -> (t, point): the spin-orbit table t of the lowest singlets
    by the lowest triplets (n_s, n_t[, 3]) at `mol` and whatever `match`
    needs of that geometry. match(point0, point) -> ((order, cosine) of the
    singlets, the same of the triplets): displaced root order[i] is centre
    root i, `state_identity`'s rule. `one_electron` names the declared
    operator's one-electron term (the noise floor's key)."""
    t0, point0 = solve(centre)
    v0, ns, nt = block_norm(t0, model)

    def v2_along(k, dq):
        v2, worst = {}, 1.0
        for sign in (+1, -1):
            t_start = time.time()
            m = lockstep_geometry(displace_along_mode(
                centre, modes.modes, modes.masses, modes.omega, k, sign * dq))
            t_vec, point = solve(m)
            (o_s, c_s), (o_t, c_t) = match(point0, point)
            worst = min(worst, float(c_s[:ns].min()), float(c_t[:nt].min()))
            v2[sign] = float((t_vec[np.ix_(o_s, o_t)][:ns, :nt] ** 2).sum())
            log(f'vib {label} minimum, mode {k} '
                f'({float(modes.omega[k]) * HARTREE_TO_CM:7.1f} cm^-1) '
                f'{"+" if sign > 0 else "-"}dq  overlap {worst:.3f}', t_start)
        return v2, worst

    dv, overlap = [], []
    for k in picked:
        v2, worst = v2_along(k, model.dq)
        dv.append(slope_from_squares(v2[+1], v2[-1], v0 ** 2, model.dq))
        overlap.append(worst)
    dv = np.array(dv)
    noise = None
    if len(picked):
        j = int(np.argmax(np.abs(dv)))
        v2h, _ = v2_along(picked[j], 0.5 * model.dq)
        half = slope_from_squares(v2h[+1], v2h[-1], v0 ** 2, 0.5 * model.dq)
        info, why = vib_noise_check(v0, dv[j], half, one_electron)
        noise = dict(info, mode=int(picked[j]), flagged=why)
        if why is not None:
            flag('vib_derivative_noise', f'vib at the {label} minimum: {why}; the '
                 f'derivative is kept', RuntimeWarning)
    return v0, dv, np.array(overlap), noise


def vib_crossings(centres, modes, picked, model, electronics, one_electron):
    """The vib record's derivative part for both `CROSSINGS`: ({'dv_dq_<c>',
    'v0_<c>', 'overlap_<c>', 'noise_<c>'}, {'vib_derivative_noise': [texts]}
    or {}). electronics(crossing) -> (solve, match) of `crossing_derivative`
    for that crossing's minimum."""
    out, flags = {}, {}
    for crossing in CROSSINGS:
        solve, match = electronics(crossing)
        v0, dv, overlap, noise = crossing_derivative(
            solve, match, centres[crossing.state], modes, picked, model,
            crossing.state, one_electron)
        out.update({f'dv_dq_{crossing.name}': dv, f'v0_{crossing.name}': v0,
                    f'overlap_{crossing.name}': overlap,
                    f'noise_{crossing.name}': noise})
        if noise is not None and noise['flagged']:
            flags.setdefault('vib_derivative_noise', []).append(
                f'{crossing.state} minimum: {noise["flagged"]}')
        log(f'vib {crossing.state} minimum: Condon |V| {v0 * HARTREE_TO_CM:.5f} '
            f'cm^-1, rms |dV/dq| {np.sqrt((dv ** 2).mean()) * HARTREE_TO_CM:.5f}')
    return out, flags


def vib(run):
    """vib: dV/dq along the promoting modes at the S1 and T1 minima.

    Returns the record (`VIB_KEYS`, `huang_rhys`, `seconds`): the picked
    modes' indices and frequencies (Hartree), |dV/dq| of each in Hartree per
    dimensionless coordinate at the S1 minimum (`dv_dq_isc`) and at the T1
    minimum (`dv_dq_risc`), each minimum's Condon |V| of the block and the
    smallest root-following overlap met per mode. Taken from the store where it is
    there under this declaration's stamp.
    """
    d = run.declaration
    model = d.rate_model
    if not isinstance(model, UiscModel):
        raise StageRefused('vib is a stage of the UISC rate model; this run '
                           'declares another')
    if run.reusable('vib'):
        log('vib stored')
        return run.read('vib')
    missing = [n for n in ('hess', 'vert', 's1', 't1') if not run.reusable(n)]
    if missing:
        raise StageRefused(f'vib: needs {", ".join(missing)}')
    t_all = time.time()
    modes = GroundModes.from_record(run.read('hess'))
    records = {n: run.read(n) for n in ('vert', 's1', 't1')}
    if run.mol0 is None:
        run.mol0 = run.molecule_at(records['vert']['props']['coords_bohr'])
    # each minimum in R0's frame, where the S0 modes are expressed
    mol_r0, (s1_geom, _), (t1_geom, _) = aligned_minima(
        run.mol_in, *(records[n]['props']['coords_bohr']
                      for n in ('vert', 's1', 't1')))
    centres = {'S1': run.molecule_at(s1_geom.atom_coords()),
               'T1': run.molecule_at(t1_geom.atom_coords())}
    s_k, _ = huang_rhys_curvilinear(
        mol_r0, centres['S1'], centres['T1'], modes.omega, modes.modes,
        modes.masses)
    picked = promoting_modes(s_k, modes.omega, model)
    log(f'vib: {len(picked)} promoting modes, chosen by Huang-Rhys weight; '
        f'{4 * len(picked) + 4} displaced GW-BSE + SOC solves follow, at the S1 '
        f'and the T1 minimum, the dominant mode again at dq/2')
    for k in picked:
        log(f'    mode {k:4d}  {modes.omega[k] * HARTREE_TO_CM:8.1f} cm^-1  '
            f'S_k {s_k[k]:8.4f}')
    out = {'modes': np.array(picked, int), 'omega': modes.omega[picked],
           'huang_rhys': s_k[picked]}

    def electronics(crossing):
        centre = centres[crossing.state]
        chain_ = chain_at(run, centre, records[crossing.stage])

        def solve(mol):
            singlet, triplet, t_vec, at = solve_at(run, chain_, mol)
            return t_vec, (singlet, triplet, at)

        def match(point0, point):
            (s0, t0, at0), (s, t, at) = point0, point
            (o_s, _, c_s), (o_t, _, c_t) = (follow(at0, s0, at, s),
                                            follow(at0, t0, at, t))
            return (o_s, c_s), (o_t, c_t)
        return solve, match

    derivative, flags = vib_crossings(
        centres, modes, picked, model, electronics,
        declared_operator(d.numerics)['one_electron'])
    out.update(derivative, numerical_flags=flags)
    out['seconds'] = time.time() - t_all
    run.write('vib', out)
    return run.read('vib')


# ------------------------------------------------------------------- rates
def derivative_of(vib_record, crossing, modes):
    """({'dv_dq', 'omega_promoting'}) of `crossing` from the vib record, or
    why a crossing without one is Condon only. Refused where the record's
    modes are not the ground-state modes it is read against."""
    if vib_record is None:
        return 'Condon only (no vib record)'
    picked = np.asarray(vib_record['modes'], int)
    omega = np.asarray(vib_record['omega'], float)
    if picked.size and (picked.max() >= len(modes.omega)
                        or not np.array_equal(modes.omega[picked], omega)):
        raise RateRefused('the vib record was taken on other ground-state '
                          'modes than these: its frequencies are not theirs')
    return {'dv_dq': np.asarray(vib_record[f'dv_dq_{crossing}'], float),
            'omega_promoting': omega}


def samanta_rows(table, model, temperature):
    """The A0 rows of `table`, per channel: the Marcus rate with S = 0 at
    each of `model.lambda_samanta` (eV), the spin-orbit element at the
    crossing's own minimum and the gap's sign of the table (energy of the
    final state less the initial one)."""
    gap = table['dE_ST_adiabatic_eV'] / HARTREE_TO_EV
    out = {}
    for crossing in CROSSINGS:
        ch = table['channels'][crossing.channel]
        # final less initial: down from S1, up from T1
        de = -gap if crossing.state == 'S1' else gap
        v = ch['v_condon_cm'] / HARTREE_TO_CM
        out[crossing.channel] = {
            'v_condon_cm': ch['v_condon_cm'],
            'delta_E_eV': de * HARTREE_TO_EV,
            'lambda_eV': [float(x) for x in model.lambda_samanta],
            'k': [float(rates.marcus_rate(v, de, lam / HARTREE_TO_EV,
                                          temperature))
                  for lam in model.lambda_samanta]}
    return out


def uisc_rate_table(modes, vert, s1, t1, vib_record, template, temperature,
                    lambda_env_ev, model, gap_rule):
    """The UISC rate table: `rates.rate_table` of the S0 `modes` and the
    `StateMinimum` records `vert` (R0), `s1` and `t1`, the spin-orbit
    derivative of each crossing from the vib record (`dv_dq_isc` at the S1
    minimum, `dv_dq_risc` at the T1 minimum) in place of the analytic one,
    and the A0 rows of Samanta et al. under 'samanta'.

    `vib_record` None leaves both crossings Condon only. `template` is the
    run's molecule (atoms and basis); temperature K, lambda_env_ev eV, `model`
    the `UiscModel`, `gap_rule` the declared gaps of the state manifold. Every geometry is superposed on R0 first, as in the TADF
    table (`rate_models.tadf_rate_table`), and the three records must come
    from one method.
    """
    if not isinstance(model, UiscModel):
        raise TypeError('model is the UiscModel of the declaration')
    # the analytic derivative is not this model's: the vib record's is
    own = [replace(m, soc_dv_cart=None, soc_dv_paths=None) for m in (s1, t1)]
    out = rate_models.tadf_rate_table(
        modes, vert, own[0], own[1], template, temperature, lambda_env_ev,
        gap_rule, derivatives={c.state: derivative_of(vib_record, c.name, modes)
                     for c in CROSSINGS})
    out.update(rate_model='uisc',
               samanta=samanta_rows(out, model, temperature))
    return out


def print_uisc_table(system, environment, table):
    """The block of the UISC table a log reader wants: what is Samanta's and
    what is computed here, the A0 rows against the reference values they
    report where known (the system's name selects the row), then the table
    itself (`rate_models.print_rate_table`)."""
    where = f'{system}, {environment}'
    ref = SAMANTA_REFERENCE.get(system.lower())
    log(f'=============== {where}: Samanta rows (A0), '
        f'{table["temperature_K"]:.0f} K ===============')
    lams = next(iter(table['samanta'].values()))['lambda_eV']
    log(f'  Delta_E_ST adiabatic {table["dE_ST_adiabatic_eV"]:8.4f} eV'
        + (f'   [Samanta {ref.de_calc_ev} calc / {ref.de_expt_ev} exptl]'
           if ref else '   [no Samanta reference for this system]'))
    log(f'  lambda_T (ISC)       {table["lambda_T_eV"]:8.4f} eV   '
        f'[Samanta ASSUMED {" / ".join(f"{x:.2f}" for x in lams)}]')
    log(f'  lambda_S (RISC)      {table["lambda_S_eV"]:8.4f} eV')
    log(f'  sum S_k              {table["huang_rhys_S1T1_sum"]:8.4f}'
        f'          [Samanta set S = 0]')
    for name, row in table['samanta'].items():
        log(f'  {name}, |V| Condon {row["v_condon_cm"]:8.4f} cm^-1'
            + (f'   [Samanta <{ref.socme_below_cm}]' if ref else ''))
        for lam, k in zip(row['lambda_eV'], row['k']):
            log(f'    A0  Samanta (lam={lam:.2f})        {k:12.4e} s^-1')
    rate_models.print_rate_table(where, table)


__all__ = ['SamantaRow', 'Crossing', 'SAMANTA_REFERENCE', 'CROSSINGS',
           'VIB_KEYS', 'follow', 'vib', 'vib_crossings', 'vib_noise_check', 'uisc_rate_table',
           'print_uisc_table']
