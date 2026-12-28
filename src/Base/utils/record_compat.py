"""How a record written by an earlier form of the code is read: every rule in
one place.

Records and stamps on disk outlive the code that wrote them, and a run resumes
on them. Each rule below names a field an older record lacks, or holds at a
value it always held, and what that means; the readers (`Numerics`, the
photophysics store and stages, the frozen factorization, the solvated driver's
record, the code stamp) take the rule from here and write no rule of their own.
No rule changes what a record means: an older record reads as the current code
would have written the same run.

    Numerics (`Numerics.from_record`, `identity`)
      NUMERICS_LATER_SECTIONS   sections a record may lack: read at their
                                defaults (or NUMERICS_UNRECORDED_SECTIONS),
                                and an identity at the defaults leaves them
                                out
      NUMERICS_ABSENT           fields a record may lack, and their value
      NUMERICS_RETIRED          fields that are no declaration of their own,
                                at the one value every object held
                                (`without_retired`; another value refuses)
      IDENTITY_AT_DEFAULT_OMITTED, IDENTITY_OMITTED_AT, IDENTITY_DROPPED_AT
                                fields an identity leaves out at their
                                default, or at one named value
    photophysics stamps (`store.stamp_as_read`, `stages.Stamps`)
      retired_dropped           every scf section of a stamp read through
                                `without_retired`
      stamp_unless              a field stamped only away from the value its
                                absence means (STAGE_STAMP_ABSENT)
      S0_MINIMUM, s0_minimum_absent
                                the S0 minimum a stage was computed from; a
                                held stamp without it read as the store's own
      span_by_pyscf             a run's span counted at pyscf's own cut
                                ({'by': 'pyscf'}) read as MBPTcode's
                                ({'by': 'mbpt'}): the same cut, the same count
    the frozen factorization (`factor_chain.FrozenFactorization.from_record`)
      FACTORIZATION_ABSENT
    the solvated driver's record (`solvated._start_record`)
      SOLVATED_ABSENT, SOLVATED_GWBSE, solvated_absent
    the code stamp
      same_code                 a full commit of the old form
"""
from src.Base.numerics.constants import (ISDF_DUCHEMIN_BLASE, QP_MODE_A_RESUMED,
                                         QP_OFFDIAGONAL_ETA,
                                         XC_GRID_LEVEL_UNRECORDED)

# ------------------------------------------------------------------ Numerics
#: Sections added after records and identities were first written: a record
#: without one reads its defaults, and one at its defaults leaves the identity
#: what it was before the section existed.
NUMERICS_LATER_SECTIONS = ('evgw', 'qsgw', 'imagfreq', 'gwdensity', 'adc', 'properties',
                           'downfolding', 'ucc', 'cc3', 'ccsdt', 'scgw_vertex',
                           'pbc_scgw', 'pbc_dlin')

#: Later sections whose default is not what a record written without them was
#: computed with: such a record reads these values, the rest at the defaults.
#: The spin-orbit pass was the exact SOMF before the section existed.
NUMERICS_UNRECORDED_SECTIONS = {'properties': {'soc_two_electron': 'somf'}}

#: (section, field) -> the value of a record that names none: the scf
#: section's xc_grid is pyscf's default, which every mean field was built on
#: until the field existed; its prelude_tol is None, the gas SCF before a
#: continuum's converged to the mean field's own thresholds; the qp section's
#: off-diagonal window is off, at the default broadening; its curve_core is
#: None, every probe a knot of the outside curve; and its quasiparticle
#: scheme is the diagonal one D on the explicit residues, the defaults before
#: A_sw was: a record without the switched pairs, the quasiparticle
#: Hamiltonian or a residue route was written with none of them; and its
#: off-diagonal elements sit at the roots (mode A, QP_MODE_A_RESUMED), the
#: only place before the field existed: a resumed run stays on its surface;
#: and a mode B record from before the Kohn-Sham pair rule resumes without it.
NUMERICS_ABSENT = {('scf', 'xc_grid'): XC_GRID_LEVEL_UNRECORDED,
                   ('scf', 'prelude_tol'): None,
                   ('qp', 'offdiagonal'): None,
                   ('qp', 'offdiagonal_eta'): QP_OFFDIAGONAL_ETA,
                   ('qp', 'beyond_reach'): 'explicit',
                   ('qp', 'curve_core'): None,
                   ('qp', 'switch'): None,
                   ('qp', 'hamiltonian'): False,
                   ('qp', 'residue_route'): 'explicit',
                   ('qp', 'offdiagonal_at'): QP_MODE_A_RESUMED,
                   ('qp', 'ks_block'): None}

#: A Numerics section decoded from a record whole (`record_io`), by its class
#: name: the fields its record lacks read as `NUMERICS_ABSENT` says, the qp
#: section's quasiparticle scheme among them, not at today's defaults.
DATACLASS_ABSENT = {'QPNumerics': {name: value for (section, name), value
                                   in NUMERICS_ABSENT.items() if section == 'qp'}}

#: Fields that are no declaration of their own, with the one value every
#: object holds and the identity is hashed at; a record naming one at that
#: value is read without it, at any other value refused (the orbital-response
#: solve's tolerances are the scf section's multiplier_* fields).
NUMERICS_RETIRED = (('scf', 'cphf_tol', 1e-9), ('scf', 'cphf_max_cycle', 100),
                    ('scf', 'cphf_refinements', 10))

#: Fields left out of the identity at their default: an identity without one
#: is the identity at that default.
IDENTITY_AT_DEFAULT_OMITTED = (('isdf', 'test_set'), ('isdf', 'pivot_points'),
                               ('isdf', 'subspace'),
                               ('solvent', 'loop_force_fraction'),
                               ('solvent', 'loop_multi_start'),
                               ('solvent', 'loop_start_spread'),
                               ('solvent', 'loop_density'),
                               ('solvent', 'loop_qp_branch'),
                               ('scf', 'test_set'), ('scf', 'pivot_points'),
                               ('qp', 'offdiagonal'), ('qp', 'offdiagonal_eta'),
                               ('qp', 'beyond_reach'),
                               ('qp', 'sop_refit_z_min'),
                               ('qp', 'continued_points'), ('qp', 'exact_poles'),
                               ('qp', 'f_ov'), ('qp', 'static_update'),
                               ('qp', 'matrix_levels'), ('qp', 'matrix_valence'),
                               ('cc3', 'cc2_root_residual'), ('cc3', 'cc2_multiplier_tol'),
                               ('ccsdt', 'device'), ('ccsdt', 'ea_sliced'))
#: The CC solver settings that were module constants or keyword defaults until the one-Numerics change, and the
#: fields added since (cc3.mlcc3_counts), by section: an identity written then is the identity at their defaults,
#: and a record or a checkpoint's settings written then hold none of them (`CC.drivers.ee` leaves them out of its checkpoint at their defaults).
NUMERICS_ADDED_AT_DEFAULT = {
    'cc3': ('fold_orders', 'max_space', 'max_cycle', 'omega_tol', 'omega_max_iter', 'subspace_omega_tol',
            'cc2_residual_tol', 'root_buffer', 'degeneracy', 'ground_start_tol', 'folded_res_tol', 'folded_nodes',
            'folded_range_low', 'folded_pole_margin', 'inner_max_space', 'inner_max_cycle', 'ground_inner',
            'excited_inner', 'inner_floor', 'cc2_ground_tol', 'cc2_root_max_steps', 'cc2_inner_fraction',
            'cc2_gmres_restart', 'cc2_multiplier_max_cycle', 'cc2_omega_match', 'mlcc3_counts', 'solver_host_gb'),
    'ccsdt': ('ref_tol', 'ref_max_cycle', 'ref_diis_space', 'ref_restricted_diis_space', 'ref_diis_start',
              'lambda_tol', 'lambda_max_cycle', 'lambda_diis_space', 'density_ref_tol', 'density_lambda_tol',
              'density_max_cycle', 'eom_tol', 'eom_max_cycle', 'eom_max_space', 'eom_extra_roots',
              'sector_residual_tol', 'sector_eig_tol', 'sector_max_cycle', 'sector_max_space'),
    'ucc': ('fold_check_every', 'fold_check_nu', 'fold_deflation_tol', 'satellite_certify_tol',
            'satellite_space_per_root')}
IDENTITY_AT_DEFAULT_OMITTED += tuple((section, name) for section, names in NUMERICS_ADDED_AT_DEFAULT.items()
                                     for name in names)

#: (section, field, value): left out of the identity at that value, as the
#: field's absence was before it existed (the Duchemin-Blase fit of a named
#: grid).
IDENTITY_OMITTED_AT = (('isdf', 'test_set', ISDF_DUCHEMIN_BLASE),)

#: (section, field, value): dropped from the identity at that value, the
#: value every run had before the field existed, so its identity is the one
#: written then (a gas SCF before a continuum's converged in full).
#: The qp section's switched pairs off (None) are dropped as they were while
#: that was the default, so an identity written then is the same now that the
#: default is QP_SWITCH, and one with the pairs on keeps naming them. The
#: off-diagonal elements at the roots (mode A) likewise: an identity written
#: before mode B is the identity of its resumed record, and one written
#: before the Kohn-Sham pair rule (`ks_block` None) is too. (A scheme without
#: off-diagonal elements drops the field at any value, `Numerics.identity`.)
IDENTITY_DROPPED_AT = (('scf', 'prelude_tol', None), ('qp', 'switch', None),
                       ('qp', 'curve_core', None),
                       ('qp', 'offdiagonal_at', QP_MODE_A_RESUMED),
                       ('qp', 'ks_block', None))


def without_retired(values):
    """`values` ({section: {name: value}}, choices as a record wrote them)
    without the `NUMERICS_RETIRED` fields: one at the value it always held
    is dropped, one at any other value refused. Sections it changes are
    copied; `values` itself is left as it is."""
    out = dict(values)
    for section, name, held in NUMERICS_RETIRED:
        if name not in out.get(section, {}):
            continue
        out[section] = dict(out[section])
        if out[section].pop(name) != held:
            raise ValueError(f'the record sets {section}.{name}, a retired '
                             f'field, to another value than {held!r}: '
                             'the orbital response reads the multiplier_* '
                             'fields; write those')
    return out


def numerics_sections_as_read(record, sections):
    """{section: {field: value}} of a Numerics record for the section names
    `sections`: a later section it lacks reads its
    `NUMERICS_UNRECORDED_SECTIONS` values (else its defaults), a field of
    `NUMERICS_ABSENT` it lacks takes its value, and the retired fields are
    dropped (`without_retired`)."""
    out = {name: dict(record.get(name, NUMERICS_UNRECORDED_SECTIONS.get(name, {})))
           if name in NUMERICS_LATER_SECTIONS
           else dict(record[name]) for name in sections}
    for (section, name), value in NUMERICS_ABSENT.items():
        out[section].setdefault(name, value)
    return without_retired(out)


# ------------------------------------------------------ photophysics stamps
#: A stage stamp's field -> the value its absence means: it is written only
#: away from that value. r0: R0 walked; properties: every property;
#: solvent_scheme: not scheme B (the environment tells gas and scheme A
#: apart); an scf section's own fit (test_set, pivot_points): undeclared;
#: vert_derivatives: the vertical stage withholds R0's derivatives (a vert
#: record from before the policy holds them, which no rate reads);
#: loop_density: the scheme-B loop's relaxed density (SolventNumerics);
#: loop_qp_branch: a rebuilt loop chain's roots by weight (SolventNumerics);
#: s0_saddle_check: a ground-state minimum no saddle check looked at;
#: solvent_response: a Hessian in a continuum whose slow charges followed.
STAGE_STAMP_ABSENT = {'r0': 'walk', 'properties': 'all', 'solvent_scheme': None,
                      'test_set': None, 'pivot_points': None,
                      'pivot_points_per_atom': None,
                      'ground_state': None, 't1_start': 's1',
                      'realization': 'isdf', 'hold_point_group': False,
                      't1_far_start': None, 'vert_derivatives': False,
                      'loop_density': 'relaxed', 'loop_qp_branch': 'refit',
                      'singlet_transition': None,
                      'restart_from': None, 's0_saddle_check': False,
                      'solvent_response': 'equilibrium'}


def stamp_unless(stamp, name, value):
    """`stamp` with `name` set to `value`, or without it where `value` is
    what its absence means (`STAGE_STAMP_ABSENT`)."""
    if value == STAGE_STAMP_ABSENT[name]:
        stamp.pop(name, None)
    else:
        stamp[name] = value
    return stamp


#: The value a stage's stamp holds under `s0_minimum` where the stage is a
#: function of the S0 minimum (the Hessian, the vertical, every walk from it,
#: and every stage that reads those): the store resolves it to the identity of
#: its own s0 record's geometry when it writes and reads
#: (`store.Store.s0_minimum`), so a record computed from another minimum than
#: the store holds is refused.
S0_MINIMUM = 'the S0 minimum this store holds'


def s0_minimum_absent(held, wanted):
    """`held` (a stamp tree as it was written) with `s0_minimum` set to the
    value `wanted` holds wherever `wanted` has it and `held` lacks it: a stamp
    written before the field existed is read as the S0 minimum the store
    holds, so no store refuses a record it read before; only a record that
    names another minimum is refused."""
    if not isinstance(held, dict) or not isinstance(wanted, dict):
        return held
    out = dict(held)
    for key, value in wanted.items():
        if key == 's0_minimum' and key not in out:
            out[key] = value
        elif key in out:
            out[key] = s0_minimum_absent(out[key], value)
    return out


def saddle_check_dropped(held, wanted):
    """`held` (a stage stamp as it was written) without `saddle_check` where
    `wanted` has none: the S1 walk's own records were stamped with the
    stage's saddle check before they were stamped without it
    (`photophysics.stages.S1_WALK_RECORDS`), and the walk never read it."""
    if (isinstance(held, dict) and isinstance(wanted, dict)
            and 'saddle_check' in held and 'saddle_check' not in wanted):
        return {k: v for k, v in held.items() if k != 'saddle_check'}
    return held


def span_by_pyscf(tree):
    """`tree` (a stamp) with every span counted at pyscf's own overlap cut
    ({'by': 'pyscf'}, written while pyscf >= 2.13 took that cut inside every
    SCF) read as MBPTcode's ({'by': 'mbpt'}): the same cut at the same count,
    which MBPTcode now takes itself (`isdf_jk.mbpt_overlap_cut`)."""
    out = {}
    for key, value in tree.items():
        if key == 'span' and isinstance(value, dict) \
                and value.get('by') == 'pyscf':
            value = dict(value, by='mbpt')
        elif isinstance(value, dict):
            value = span_by_pyscf(value)
        out[key] = value
    return out


def retired_dropped(tree):
    """`tree` (a stamp) with every scf section in it (a stage's, and the
    Hessian stage's inside a later stage's stamp) read through
    `without_retired`."""
    out = {}
    for key, value in tree.items():
        if key == 'scf' and isinstance(value, dict):
            value = without_retired({'scf': value})['scf']
        elif isinstance(value, dict):
            value = retired_dropped(value)
        out[key] = value
    return out


# --------------------------------------------------- the frozen factorization
#: What a factorization record written before a field existed reads it as:
#: the Duchemin-Blase fit on the grid's own points, on a count that did not
#: grow.
FACTORIZATION_ABSENT = {'test_set': ISDF_DUCHEMIN_BLASE, 'pivot_points': None,
                        'pivot_points_per_atom': None, 'pivot_threshold': None,
                        'pivots_grown': None, 'runtime_radii': False}


# ------------------------------------------------ the solvated driver's record
#: The settings a solvated record may lack, and the value a record that lacks
#: one was made with: the cavity every run used before it was a setting is
#: Bondi radii scaled by 1.2; one without walk_start walked S1 and T1 from
#: the S0 minimum; one without ground stood on the reference's own energy.
SOLVATED_ABSENT = dict(outside_scissor=None, residues=None, xc_grid=None,
                       isdf_test_set=None, pivot_points=None,
                       pivot_threshold=None, cavity='bondi-1.2',
                       spin_scaling=None, solvent_arm=None, loop_tolerance='fixed',
                       loop_starts='single', walk_start=None, ground=None)
#: The settings of a GW-BSE run, which this driver took beside ADC(2): every
#: ADC(2) record, and the stamp of its walks' progress, holds them as None
#: and is compared by them.
SOLVATED_GWBSE = dict(xc=None, isdf_grid=None, bse_kernel=None, bse_solver=None,
                      refreeze=None)


def solvated_absent(rec, key):
    """The value of a setting `key` that the solvated record `rec`, lacking
    it, was made with (`SOLVATED_ABSENT`): an ADC(2) record in a solvent ran
    the singlet with its LR term; a key no rule names is '<absent>', which no
    run's setting equals."""
    if key == 'solvent_arm' and rec.get('state_method') == 'adc2' and rec.get('solvent'):
        return 'ss+lr'
    return SOLVATED_ABSENT.get(key, '<absent>')


# ----------------------------------------------------------- the code stamp
def same_code(recorded, current):
    """Whether a record's `code` names the code of this run: equal, or a full
    40-digit commit (the form before edited trees were stamped) that a clean
    `current` short commit abbreviates. A record of that form made on an
    edited tree cannot be told from a clean one; it is accepted with its
    commit."""
    if recorded == current:
        return True
    return (isinstance(recorded, str) and len(recorded) == 40
            and '+' not in current and current != 'unknown'
            and recorded.startswith(current))
