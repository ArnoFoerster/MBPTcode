"""The one numerics object: immutable, hashed, derived only with a reason.

What is pinned here: its record round-trips, any choice changes its
identity, provenance does not, `derive` writes down its parent, the change
and the reason, and its defaults are the chain's own -- a second default is
exactly the inconsistency the object exists to remove. Memory and layout, and the
properties pass's evaluation, are recorded and not hashed, and a bar is no choice.
"""
import json
from dataclasses import FrozenInstanceError, fields

import pytest

from src.Base.declaration import QPStates
from src.Base.numerics.numerics import (FLAT_FIELDS, IDENTITY_EXCLUDED, IDENTITY_FIELDS,
                                        QP_SCHEME_D, SECTIONS,
                                        BSENumerics, IsdfNumerics, LayoutNumerics,
                                        Numerics, numerics_of)
from src.Base.utils.record_io import record_hash
from src.Base.factorization import separable_ri

#: A value other than the default, per field, for the identity test.
OTHER = {bool: lambda v: not v, int: lambda v: v + 1,
         float: lambda v: v * 2.0, str: lambda v: v + '-other',
         type(None): lambda v: 3}


def every_field():
    for name, cls in SECTIONS.items():
        for f in fields(cls):
            yield name, f.name


def test_the_object_is_immutable():
    n = Numerics()
    with pytest.raises(FrozenInstanceError):
        n.isdf = IsdfNumerics()
    with pytest.raises(FrozenInstanceError):
        n.isdf.level = 'G3'


def test_a_record_round_trips():
    n = Numerics().derive('a finer Hessian grid', isdf={'level': 'GH'})
    back = Numerics.from_record(n.to_record())
    assert back == n and back.identity() == n.identity()
    assert record_hash(back.to_record()) == record_hash(n.to_record())


@pytest.mark.parametrize('section,name', list(every_field()))
def test_every_choice_moves_the_identity(section, name):
    base = Numerics()
    value = getattr(getattr(base, section), name)
    other = OTHER.get(type(value), lambda v: 'other')(value)
    if (section, name) == ('bse', 'solver'):
        other = 'dense'
    if (section, name) == ('cc3', 'diis_dir'):
        other = 'diis-history'
    if (section, name) == ('bse', 'adjoint'):
        other = 'grid'
    if (section, name) == ('bse', 'track'):
        other = 'overlap'
    if (section, name) == ('qp', 'outside_scissor'):
        other = 'curve'
    if (section, name) == ('qp', 'beyond_reach'):
        other = 'outside'
    if (section, name) == ('qp', 'residue_route'):
        other = 'explicit'
    if (section, name) == ('qp', 'window'):
        other = 'all'
    if (section, name) == ('qp', 'offdiagonal_at'):
        other = 'roots_resumed'          # the one other legal value
    if (section, name) == ('isdf', 'fit'):
        other = 'rows'
    if (section, name) == ('isdf', 'subspace'):
        other = {'ratio': 25.0}
    if (section, name) in (('isdf', 'test_set'), ('scf', 'test_set')):
        other = 'ao_products'
    if (section, name) == ('layout', 'z_mode'):
        other = 'dense'
    if (section, name) == ('bse', 'preconditioner'):
        other = 'bare'
    if (section, name) == ('qp', 'scissor'):
        other = 'calibrate'
    if (section, name) == ('evgw', 'damping'):
        other = 0.5
    if (section, name) == ('qp', 'select'):
        other = QPStates('adaptive')
    if (section, name) == ('solvent', 'loop_force_fraction'):
        other = 1.0 / 3.0
    if (section, name) == ('solvent', 'loop_density'):
        other = 'unrelaxed'
    if (section, name) == ('solvent', 'loop_qp_branch'):
        other = 'carried'
    if (section, name) == ('properties', 'soc_two_electron'):
        other = 'amfi'
    if (section, name) == ('properties', 'soc_auxbasis'):
        other = 'cc-pvtz-jkfit'
    if (section, name) == ('scf', 'prelude_tol'):
        other = (1e-5, 1e-3)
    if (section, name) == ('properties', 'soc_one_electron'):
        other = 'breit-pauli'
    if (section, name) == ('qp', 'offdiagonal'):
        other = 2.0
    if (section, name) == ('qp', 'switch'):
        other = None
    if (section, name) == ('qp', 'ks_block'):
        other = None
    if (section, name) == ('qp', 'curve_core'):
        other = -2.0
    if (section, name) == ('qp', 'f_ov'):
        other = 'rotated'
    if (section, name) == ('qp', 'static_update'):
        other = 'dlin'
    if (section, name) == ('cc3', 'device'):
        other = 'gpu'
    if (section, name) == ('cc3', 'folded_pole_margin'):
        other = 0.7
    if (section, name) == ('ucc', 'fold_check_nu'):
        other = (0.02, 50.0, 12)
    if (section, name) == ('ccsdt', 't3_dtype'):
        other = 'float32'
    if (section, name) == ('ccsdt', 'device'):
        other = 'gpu'
    if (section, name) == ('ccsdt', 'ea_sliced'):
        # the sliced EA sector is the device route's
        base = base.derive('the device route', ccsdt={'device': 'gpu'})
    if (section, name) == ('cc3', 'device_doubles'):
        other = 'host'
    if (section, name) == ('cc3', 'cc2_route'):
        other = 'folded'
    if (section, name) == ('cc3', 'mlcc3_counts'):
        other = (6, 4)
    if section == 'cc3' and name in ('fno_threshold', 'fno_fraction', 'vir_block', 'occ_block'):
        other = {'fno_threshold': 1e-4, 'fno_fraction': 0.5, 'vir_block': 3, 'occ_block': 2}[name]
    if (section, name) == ('scgw_vertex', 'solver'):
        other = 'dense'
    if (section, name) == ('scgw_vertex', 'pair_tol'):
        other = 1e-3
    if (section, name) == ('pbc_scgw', 'omega_max'):
        other = 10.0
    if (section, name) == ('pbc_scgw', 'vertex_solver'):
        other = 'tau'
    if section == 'pbc_dlin' and name in ('per_orbital', 'points_per_orbital', 'time_points'):
        other = {'per_orbital': 8.0, 'points_per_orbital': 12.0, 'time_points': (0.0, 1.0)}[name]
        if name == 'points_per_orbital':
            base = base.derive('a subspace', pbc_dlin={'per_orbital': 8.0})
    if section == 'gwdensity':
        other = {'nfreq': 24, 'grid': 'gauss_legendre', 'w0_gl': 0.3}[name]
        if name == 'w0_gl':
            # w0_gl is the Gauss-Legendre scale alone; a minimax grid refuses it
            base = base.derive('a Gauss-Legendre outer grid',
                               gwdensity={'grid': 'gauss_legendre'})
    if (section, name) == ('isdf', 'pivot_threshold'):
        # a threshold is the AO-product fit's too: a grid is named beside it
        other = 1e-3
        base = base.derive('a named grid', isdf={'level': 'GH'})
    if (section, name) == ('isdf', 'pivot_points_per_atom'):
        # a per-atom pivot count is the AO-product fit's: a grid is named
        # beside it, or no default count resolves
        base = base.derive('a named grid', isdf={'level': 'GH'})
    changed = base.derive('test', **{section: {name: other}})
    assert record_hash(changed.values()) != record_hash(base.values())
    if section in ('layout', 'properties') or (section, name) in IDENTITY_EXCLUDED:
        # the layout, how a property is evaluated on a surface, and a
        # declaration that permits a calculation without changing any
        # (`IsdfNumerics.runtime_radii`)
        assert (section not in IDENTITY_FIELDS
                or (section, name) in IDENTITY_EXCLUDED)
        assert changed.identity() == base.identity(), (section, name)
    else:
        assert changed.identity() != base.identity(), (section, name)


def test_provenance_is_not_a_choice():
    """Two objects with the same choices are one calculation, however each
    came to be."""
    base = Numerics()
    there = base.derive('there', bse={'nroots': 9})
    back = there.derive('and back', bse={'nroots': base.bse.nroots})
    assert back.identity() == base.identity()
    assert back.parent == there.identity() and back.reason == 'and back'


def test_derive_writes_down_parent_change_and_reason():
    base = Numerics()
    child = base.derive('FD Hessian on the Hessian grid',
                        layout={'tile_gb': 2.0},
                        isdf={'level': 'GH'}, walk={'fd_step': 5e-4})
    assert child.parent == base.identity()
    assert child.reason == 'FD Hessian on the Hessian grid'
    assert set(child.change) == {('isdf.level', None, 'GH'),
                                 ('layout.tile_gb', None, 2.0),
                                 ('walk.fd_step', base.walk.fd_step, 5e-4)}


@pytest.mark.parametrize('kw', [dict(reason=''), dict(reason='  ')])
def test_derive_without_a_reason_is_refused(kw):
    with pytest.raises(ValueError, match='reason'):
        Numerics().derive(isdf={'level': 'GH'}, **kw)


def test_derive_of_nothing_or_of_no_field_is_refused():
    with pytest.raises(ValueError, match='changes nothing'):
        Numerics().derive('same', bse={'nroots': Numerics().bse.nroots})
    with pytest.raises(ValueError, match='no field'):
        Numerics().derive('typo', bse={'n_roots': 3})
    with pytest.raises(ValueError, match='no section'):
        Numerics().derive('typo', grids={'ntau': 3})


def test_the_records_validation_holds():
    with pytest.raises(ValueError, match='auto'):
        Numerics().derive('auto', qp={'residue_route': 'auto'})
    with pytest.raises(ValueError, match='solver'):
        Numerics().derive('bad', bse={'solver': 'lanczos'})


def test_the_fit_defaults_are_the_fits():
    """The fit reads the object (section 5 step 4): the values it runs on
    where nothing is derived are the object's defaults."""
    isdf = IsdfNumerics()
    assert separable_ri.fit_settings(
        None, 'l_max_second', 'pair_tol', 'regularization') == (
        isdf.l_max_second, isdf.pair_tol, isdf.regularization)


def test_a_section_may_be_given_as_its_fields():
    n = Numerics(bse={'nroots': 7}, layout={'sliced': True})
    assert n.bse.nroots == 7 and n.layout.sliced
    assert n == Numerics(bse=BSENumerics(nroots=7),
                         layout=LayoutNumerics(sliced=True))
    with pytest.raises(TypeError):
        Numerics(bse={'nroot': 7})


def test_numerics_of_maps_the_flat_names():
    n = numerics_of({'solver': 'dense', 'bse_conv_tol': 1e-7,
                     'qp_window': 'all', 'sliced': True, 'ntau_w': 12})
    assert n.bse.solver == 'dense' and n.bse.conv_tol == 1e-7
    assert n.qp.window == 'all' and n.layout.sliced
    assert n.quadrature.ntau_w == 12
    for name, field in FLAT_FIELDS.items():
        section, key = field.split('.')
        assert hasattr(getattr(Numerics(), section), key), name
    with pytest.raises(ValueError, match='orbital_tol'):
        numerics_of({'orbital_tol': None})


def test_a_bar_is_no_choice():
    """O5: the orbital residual bound is a constant, not a choice."""
    assert not hasattr(IsdfNumerics(), 'orbital_tol')


#: identities written before the orbital-response fields cphf_tol, cphf_max_cycle and cphf_refinements retired, at
#: the scf prelude_tol default; and the same Numerics before prelude_tol existed (prelude_tol None), which a record
#: without the field keeps
#: (rewritten when the qp window default moved from the half-width 2, the retired frontier set, to 'admitted': a
#: record holding window 2 is refused on read)
RETIRED_FIELD_IDENTITIES = {
    'default': ({}, '3ca130fbfb2c0753f8aae6d72ac4006ad505735ced90e56b27b7cfe6d56e5d6b',
                '890cf6fccaa8a016520b4e4a0f89d27cb928ef2d3675972086e676e562bb8790'),
    'adc': (dict(adc={'conv_tol': 1e-12}, solvent={'loop_tol_q': 1e-9}),
            'cf7477e05fdd9bc8d8657fb74b1fe9a5670e37a9f186323238508b956ca3a036',
            '3c11ffb8996261fd5be7e9068602d0c3789c54d66c951da9e7ff6e000d1d692b'),
    'scf': (dict(scf={'conv_tol': 1e-10, 'multiplier_tol': 3e-9}),
            'f88e56b7c225108b376248e18ca40afe26b082d96363c54425e62e9f5398079c',
            'dea41845d7687cc53bb4ab0d6d74cb85898eab3fd47076e2cd0fa3713ec486a8'),
}


@pytest.mark.parametrize('case', sorted(RETIRED_FIELD_IDENTITIES))
def test_a_retired_field_keeps_every_identity(case):
    """A record written while the scf section held the cphf_* fields reads back to the same identity; one that
    set a retired field to another value than it always held is refused. A record written before the scf
    prelude_tol existed reads it as None and keeps the identity it was written with."""
    given, written, before_prelude = RETIRED_FIELD_IDENTITIES[case]
    # the records of the time: D on the explicit residues, the default then
    n = Numerics(**given).derive('the quasiparticle scheme of the time',
                                 qp={'residue_route': 'explicit', **QP_SCHEME_D})
    assert n.identity() == written
    old = n.to_record()
    old['scf'].update(cphf_tol=1e-9, cphf_max_cycle=100, cphf_refinements=10)
    assert Numerics.from_record(old).identity() == written
    del old['scf']['prelude_tol']
    assert Numerics.from_record(old).scf.prelude_tol is None
    assert Numerics.from_record(old).identity() == before_prelude
    old['scf']['cphf_tol'] = 1e-12
    with pytest.raises(ValueError, match='retired'):
        Numerics.from_record(old)


def test_a_section_of_fields_is_derived_field_by_field():
    """isdf.subspace: a derive names only the fields that change, the rest are
    kept; the change is recorded as plain values, so the record goes through
    JSON; deriving the values it already holds is refused."""
    base = Numerics(isdf={'level': 'G2', 'subspace': {'precision': 'single'}})
    child = base.derive('more vectors', isdf={'subspace': {'ratio': 25.0}})
    assert child.isdf.subspace.ratio == 25.0
    assert child.isdf.subspace.precision == 'single'
    assert child.isdf.subspace.taus == base.isdf.subspace.taus
    back = Numerics.from_record(json.loads(json.dumps(child.to_record())))
    assert back.values() == child.values() and back.identity() == child.identity()
    assert json.dumps(back.to_record()) == json.dumps(child.to_record())
    with pytest.raises(ValueError, match='changes nothing'):
        base.derive('nothing', isdf={'subspace': {'precision': 'single'}})
