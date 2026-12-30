"""pyscf adapters: MO-basis integrals (four-index and density-fitted, with an
attached environment's dressing), spin-orbital embeddings, the orbital
response kernel and checks on the reference."""
import weakref

import numpy as np
from pyscf import scf, ao2mo, lib
from pyscf import df as pyscf_df
from pyscf.scf import stability as scf_stability

from src.Base.numerical_flags import collecting, flag
from src.Base.numerics.constants import DF_MO_BLOCK, UHF_SPIN_CONTAMINATION_WARN
from src.Base.factorization.distributed_df import distributed_fock
from src.Base.environment_seam import NoEnvironment, environment_of
from src.Base.utils.grids.matsubara import beta_from_mf
from src.Base.pyscf.cphf import ResponseKernel

#: C^T F C per mean field, keyed weakly so an entry dies with its mean field.
_FOCK_MO_CACHE = weakref.WeakKeyDictionary()


def response_kernel(mf, environment=True, comm=None):
    """G(x) = dV_eff/dD . x for this mean field, cached on it.

    pyscf's `gen_response` is this operator: `vj - 0.5 vk` on Hartree-Fock,
    with f_xc and the hybrid scaling on a Kohn-Sham reference. On a
    density-fitted Hartree-Fock reference with no continuum that responds,
    it is `cphf.ResponseKernel`, the fit's J - K/2 in fixed auxiliary blocks
    over comm's ranks (default none: serial), which also builds the
    exchange of an occupied-virtual density from its occupied
    half-transforms (`factored`): the one kernel of every orbital response
    on such a reference, a correlation force's Z-vector included.

    A continuum must respond here, and pyscf gates that on
    `equilibrium_solvation`, default False: right for a vertical excitation,
    where the solvent nuclei are too slow to follow the first-order density,
    wrong for an orbital response to moving atoms, which the whole continuum
    follows. The flag is read inside pyscf's closure at call time, so it is
    set on the mean field rather than around the call.

    environment=False gives the same operator with no reaction field, for a
    quantity that has none: `Sigma_x - v_xc` reads v_xc as `get_veff - get_j`,
    and pyscf tags the reaction field onto get_veff rather than adding it, so
    that operator is continuum-free. The identity
    J - K/2 - G = d(Sigma_x - v_xc)/dD holds only for the gas-phase G.

    Cached because a Z-vector solve calls this inside its matvec; a mean field
    is immutable for one gradient and a displaced geometry gets a new object,
    so the cache cannot go stale (the fitted kernel, which holds the occupied
    orbitals, is kept only while the mean field holds the same orbital array). pyscf's closure holds the mean field, so the
    cache is a reference cycle: an abandoned mean field (its integrals, grids,
    xc kernel and the fit cached weakly on its Mole) is freed only by the
    cyclic collector, which `FactorChain.mean_field` runs before each new
    geometry's SCF.

    Under ranks, on a mean field a distributed SCF left its handles on, the
    operator is built and applied inside `distributed_fock`: J and K from
    the SCF's tiles, f_xc on each rank's block of the grid, one reduction.
    """
    key = '_cached_response_kernel' + ('' if environment else '_gas')
    if _fitted_hartree_fock(mf, environment, comm):
        # it holds the occupied orbitals: kept while the mean field holds the
        # same orbital array and the ranks are the same
        held = getattr(mf, key + '_fit', None)
        if held is None or held[0] is not comm or held[1] is not mf.mo_coeff:
            held = (comm, mf.mo_coeff, ResponseKernel(mf, comm))
            setattr(mf, key + '_fit', held)
        return held[2]
    with distributed_fock(mf, build=False) as handles:
        # pyscf's closure holds the numint it was made with and that
        # numint's f_xc on its grid: one made serially is not the ranks' own
        ni, fn = getattr(mf, key, (None, None))
        if fn is None or ni is not getattr(mf, '_numint', None):
            if not hasattr(mf, 'with_solvent'):
                fn = mf.gen_response(hermi=1)
            elif environment:
                mf.with_solvent.equilibrium_solvation = True
                fn = mf.gen_response(hermi=1)
            else:
                fn = mf.undo_solvent().gen_response(hermi=1)
            setattr(mf, key, (getattr(mf, '_numint', None), fn))
    if handles is None:
        return fn

    def distributed_response(x):
        """G(x) with J, K and f_xc from the distributed SCF's handles."""
        with distributed_fock(mf, build=False):
            return fn(x)
    return distributed_response


def _fitted_hartree_fock(mf, environment, comm):
    """Whether `response_kernel` takes `cphf.ResponseKernel` for mf: a
    Hartree-Fock reference whose J and K are pyscf's density fit, with no
    continuum responding in this kernel; serially (comm None) only where no
    distributed SCF left its handles, whose slices then build G instead."""
    if hasattr(mf, 'xc') or type(getattr(mf, 'with_df', None)) is not pyscf_df.DF:
        return False
    if environment and hasattr(mf, 'with_solvent'):
        return False
    return comm is not None or getattr(mf, '_distributed', None) is None


def fock_mo(mf):
    """C^T F C of a converged mean field.

    An orbital-response matvec reads this on every Krylov iteration, but it
    depends on the mean field alone and not on the density the matvec
    carries, so it is cached rather than rebuilt on every iteration. Under
    ranks it is built from the distributed SCF's handles (`distributed_fock`).
    """
    with distributed_fock(mf, build=False) as handles:
        # keyed by the distribution: the ranks' Fock is another summation
        cache = _FOCK_MO_CACHE.setdefault(mf, {})
        hit = cache.get(handles is not None)
        if hit is None:
            C = mf.mo_coeff
            hit = C.T @ mf.get_fock() @ C
            cache[handles is not None] = hit
    return hit


def get_effective_one_electron_integrals(mol, mf, representation='spatial'):
    fock_ao = mf.get_fock()
    is_uhf = isinstance(mf, scf.uhf.UHF)
    
    if is_uhf:
        mo_a, mo_b = mf.mo_coeff[0], mf.mo_coeff[1]
        f_mo_a = mo_a.T @ fock_ao[0] @ mo_a
        f_mo_b = mo_b.T @ fock_ao[1] @ mo_b
        if representation == 'spin':
            norb = f_mo_a.shape[0]
            f_spin = np.zeros((2*norb, 2*norb))
            f_spin[0::2, 0::2] = f_mo_a
            f_spin[1::2, 1::2] = f_mo_b
            return f_spin
        else:
            return f_mo_a, f_mo_b
    else:
        mo = mf.mo_coeff
        f_mo = mo.T @ fock_ao @ mo
        if representation == 'spin':
            norb = f_mo.shape[0]
            f_spin = np.zeros((2*norb, 2*norb))
            f_spin[0::2, 0::2] = f_mo
            f_spin[1::2, 1::2] = f_mo
            return f_spin
        else:
            return f_mo

def get_dipole_integrals(mol, mf, representation='spatial'):
    """(3, norb, norb) electric-dipole (position) integrals in the MO basis."""
    dip_ao = mol.intor('int1e_r')
    is_uhf = isinstance(mf, scf.uhf.UHF)

    def _to_mo(mo):
        return np.einsum('xuv,up,vq->xpq', dip_ao, mo, mo, optimize=True)

    if is_uhf:
        dip_mo_a = _to_mo(mf.mo_coeff[0])
        dip_mo_b = _to_mo(mf.mo_coeff[1])
        if representation == 'spin':
            norb = dip_mo_a.shape[1]
            dip_spin = np.zeros((3, 2*norb, 2*norb))
            dip_spin[:, 0::2, 0::2] = dip_mo_a
            dip_spin[:, 1::2, 1::2] = dip_mo_b
            return dip_spin
        else:
            return dip_mo_a, dip_mo_b
    else:
        dip_mo = _to_mo(mf.mo_coeff)
        if representation == 'spin':
            norb = dip_mo.shape[1]
            dip_spin = np.zeros((3, 2*norb, 2*norb))
            dip_spin[:, 0::2, 0::2] = dip_mo
            dip_spin[:, 1::2, 1::2] = dip_mo
            return dip_spin
        else:
            return dip_mo

def unrestricted_reference_diagnostics(mf, who,
                                       what='quasiparticle energies'):
    """{'s2', 's2_exact', 'stable', 'spin_contaminated'} of an unrestricted
    reference, warned, cached on the mean field as `reference_diagnostics`.

    A calculation on a UHF/UKS determinant is only as meaningful as the
    determinant: spin contamination mixes spin states into every orbital
    energy, and an internally unstable solution is not the ground state the
    calculation claims to start from. Both are reported rather than silently
    carried, as the named flags 'uhf_spin_contaminated' and
    'uhf_reference_unstable'. `what` names, in the plural, what `who` builds
    on the reference, for the two messages. None for a restricted reference.

    Computed once per converged mean field, and warned then (a
    self-consistent GW loop calls back in every cycle). A later call on the
    same mean field does not warn again but hands the flags, in its own
    words, to the `collecting` block it runs in, so every record built on
    the reference carries them. A reference without any occupied-virtual
    pair has no orbital rotation and is stable; pyscf's analysis is not
    asked there (it divides by zero).
    """
    if not isinstance(mf, scf.uhf.UHF):
        return None
    key = np.asarray(mf.mo_energy, float).tobytes()
    cached = getattr(mf, '_reference_diagnostics', None)
    known = cached is not None and cached[0] == key
    if known:
        out = cached[1]
    else:
        s2, _ = mf.spin_square()
        s = 0.5 * mf.mol.spin
        exact = s * (s + 1.0)
        occupied = [np.asarray(occ) > 0 for occ in mf.mo_occ]
        stable = True
        if any(occ.any() and not occ.all() for occ in occupied):
            _, stable = scf_stability.uhf_internal(mf, return_status=True,
                                                   verbose=0)
        # the named flags a record copies (refuse inputs, warn numerics):
        # 'stable' False, 'spin_contaminated' True
        out = {'s2': float(s2), 's2_exact': float(exact),
               'stable': bool(stable),
               'spin_contaminated': bool(s2 - exact
                                         > UHF_SPIN_CONTAMINATION_WARN)}
        mf._reference_diagnostics = (key, out)
        mf.reference_diagnostics = out
    raised = []
    if out['spin_contaminated']:
        raised.append((
            'uhf_spin_contaminated',
            f'{who}: the unrestricted reference is spin-contaminated, <S^2> = '
            f'{out["s2"]:.4f} against S(S+1) = {out["s2_exact"]:.4f}; its '
            f'{what} describe a mixture of spin states.'))
    if not out['stable']:
        raised.append((
            'uhf_reference_unstable',
            f'{who}: the unrestricted reference is internally UNSTABLE -- a '
            f'lower UHF solution exists (pyscf.scf.stability.uhf_internal); '
            f'the {what} start from a saddle point.'))
    for name, text in raised:
        if known:
            # warned when it was computed: only the record of this caller
            with collecting([]) as again:
                again.append({'flag': name, 'message': text})
        else:
            flag(name, text, RuntimeWarning, stacklevel=3)
    return out


def spin_index(spin_channel):
    """0 for 'alpha', 1 for 'beta': the row of an unrestricted (2, ...) array."""
    if spin_channel not in ('alpha', 'beta'):
        raise ValueError(f"spin_channel must be 'alpha' or 'beta', got "
                         f"{spin_channel!r}")
    return 0 if spin_channel == 'alpha' else 1


def get_spin_factor(spin_mode):
    """The number of spin channels one computed channel stands for: 2 for
    'restricted' (one spatial channel carries both spins: the spatial density
    sums two identical channels, and the restricted screening amplitudes
    restore their sqrt(2) in every term quadratic in them), 1 for
    'unrestricted' (each channel is its own)."""
    if spin_mode not in ('restricted', 'unrestricted'):
        raise ValueError(f"spin_mode must be 'restricted' or 'unrestricted', "
                         f"got {spin_mode!r}")
    return 2.0 if spin_mode == 'restricted' else 1.0


def require_restricted(mf, who):
    """Refuse an unrestricted (UHF/UKS) reference on a restricted-only route."""
    if isinstance(mf, scf.uhf.UHF):
        raise NotImplementedError(f'{who} is restricted-spin only.')


def require_gas_phase(mf, who):
    """Refuse a mean field that carries an environment."""
    environment = environment_of(mf)
    if not isinstance(environment, NoEnvironment):
        raise NotImplementedError(f'{who} is gas phase only; mf carries an '
                                  f'environment ({type(environment).__name__}).')


def require_zero_temperature(mf, who):
    """Refuse a thermally smeared mean field."""
    if beta_from_mf(mf) is not None:
        raise NotImplementedError(f'{who} is T = 0 only; mf is thermally smeared.')


def noccs_of(mf):
    """(nalpha, nbeta) of an unrestricted mean field, from its occupations."""
    occ = np.asarray(mf.mo_occ)
    return int(np.count_nonzero(occ[0] > 0.5)), int(np.count_nonzero(occ[1] > 0.5))


def require_closed_shell_or_unrestricted(mf, who, mol=None):
    """Refuse a reference that a restricted code path would misread.

    Every restricted route splits the orbitals at `nelectron // 2`. An ROHF or
    ROKS object is not an unrestricted one, so a UHF test lets it through, and
    the split then counts the singly occupied orbital as virtual -- a number
    comes back, for a different system. The same goes for fractional (smeared)
    occupations. An unrestricted reference carries per-spin occupations and
    passes; a restricted one must be closed shell and aufbau: the lowest
    `nelectron // 2` orbitals doubly occupied and the rest empty.
    """
    if isinstance(mf, scf.uhf.UHF):
        return
    mol = mf.mol if mol is None else mol
    nocc = mol.nelectron // 2
    mo_occ = getattr(mf, 'mo_occ', None)
    off = 0
    if mo_occ is not None:
        mo_occ = np.asarray(mo_occ, float)
        expected = np.where(np.arange(mo_occ.size) < nocc, 2.0, 0.0)
        off = int(np.count_nonzero(np.abs(mo_occ - expected) > 1e-8))
    if mol.spin != 0 or off:
        raise NotImplementedError(
            f'{who} needs a closed-shell aufbau reference -- the lowest {nocc} '
            f'orbitals doubly occupied and the rest empty -- or an unrestricted '
            f'one; this one has spin {mol.spin} and {off} occupations off that '
            f'pattern. Run an open shell as UHF/UKS.')


def require_closed_shell(mf, who, mol=None):
    """Refuse every reference but a closed-shell, aufbau, restricted one: the
    routes that read one set of orbitals split at `nelectron // 2` (the forces,
    the relaxed densities and the couplings). A mean field that has not run yet
    is judged by its spin alone."""
    require_restricted(mf, who)
    require_closed_shell_or_unrestricted(mf, who, mol=mol)


def require_gas_phase_ground_state(mf, who, mol=None, unrestricted=False):
    """Refuse every reference a gas-phase, T = 0 ground-state route would
    misread: an open shell run restricted or non-aufbau occupations
    (`require_closed_shell_or_unrestricted`), an unrestricted one unless the
    route takes it (`unrestricted`), an attached environment
    (`require_gas_phase`) and a thermal smearing (`require_zero_temperature`).
    A route that gains unrestricted spin passes unrestricted=True."""
    require_closed_shell_or_unrestricted(mf, who, mol=mol)
    if not unrestricted:
        require_restricted(mf, who)
    require_gas_phase(mf, who)
    require_zero_temperature(mf, who)

def get_orbital_energies(mf, representation='spatial'):
    mo_energy = mf.mo_energy
    is_uhf = isinstance(mf, scf.uhf.UHF)
    
    if is_uhf:
        eps_a, eps_b = mo_energy[0], mo_energy[1]
        if representation == 'spin':
            norb = len(eps_a)
            eps_spin = np.zeros(2*norb)
            eps_spin[0::2] = eps_a
            eps_spin[1::2] = eps_b
            return eps_spin
        else:
            return eps_a, eps_b
    else:
        if representation == 'spin':
            norb = len(mo_energy)
            eps_spin = np.zeros(2*norb)
            eps_spin[0::2] = mo_energy
            eps_spin[1::2] = mo_energy
            return eps_spin
        else:
            return mo_energy

def auxmol_of(mf, mol=None):
    """The auxiliary Mole behind `mf.with_df`: the one the fit holds, or built
    from its auxiliary basis on `mol` (default the mean field's) where pyscf
    has not made it yet. A mean field without `with_df` is refused."""
    with_df = getattr(mf, 'with_df', None)
    if with_df is None:
        raise ValueError('the mean field carries no with_df: there is no '
                         'auxiliary basis')
    if getattr(with_df, 'auxmol', None) is not None:
        return with_df.auxmol
    return pyscf_df.addons.make_auxmol(mf.mol if mol is None else mol,
                                       auxbasis=with_df.auxbasis)


def spin_orbital_one_body(h_a, h_b=None):
    """(2n, 2n) one-body operator over interleaved alpha/beta spin orbitals
    from the spatial (n, n) blocks; h_b None (a restricted reference) is h_a."""
    n = h_a.shape[0]
    out = np.zeros((2 * n, 2 * n), dtype=np.result_type(h_a, h_a if h_b is None else h_b))
    out[0::2, 0::2] = h_a
    out[1::2, 1::2] = h_a if h_b is None else h_b
    return out


def spin_orbital_chemist(eri_aa, eri_ab=None, eri_bb=None):
    """Chemist (PQ|RS) over interleaved alpha/beta spin orbitals from the
    spatial (aa|aa), (aa|bb) and (bb|bb) blocks, the spin-forbidden ones zero;
    one tensor alone (a restricted reference) stands for all three."""
    norb = eri_aa.shape[0]
    out = np.zeros((2 * norb,) * 4)
    out[0::2, 0::2, 0::2, 0::2] = eri_aa
    out[0::2, 0::2, 1::2, 1::2] = eri_aa if eri_ab is None else eri_ab
    out[1::2, 1::2, 0::2, 0::2] = (eri_aa if eri_ab is None
                                   else eri_ab.transpose(2, 3, 0, 1))
    out[1::2, 1::2, 1::2, 1::2] = eri_aa if eri_bb is None else eri_bb
    return out


def mo_factor_block(ao_3c, left, right):
    """(nb, nl, nr) block B_Q,pq of a DF chunk (nb, nao, nao) in the orbitals
    `left` (nao, nl) and `right` (nao, nr): two GEMMs, left first."""
    nb, nao = ao_3c.shape[0], ao_3c.shape[1]
    t = (ao_3c.reshape(-1, nao) @ left).reshape(nb, nao, left.shape[1])
    t = t.transpose(0, 2, 1).reshape(-1, nao)
    return (t @ right).reshape(nb, left.shape[1], right.shape[1])


def get_two_electron_integrals_chemist(mol, mf, representation='spatial'):
    """(pq|rs) in chemist order.

    One of the two places the whole code gets its two-electron interaction
    from (get_density_fitting_coefficients is the other), so it is also where
    an attached environment substitutes v -> v + vtilde -- see
    src/environments/environment.py, and src/environments/solvent_screening.py for the
    continuum that does.
    """
    is_uhf = isinstance(mf, scf.uhf.UHF)
    environment = environment_of(mf)
    if is_uhf:
        mo_a, mo_b = mf.mo_coeff[0], mf.mo_coeff[1]
        norb = mo_a.shape[1]
        # aa|aa
        eri_aa = ao2mo.general(mol, (mo_a, mo_a, mo_a, mo_a), compact=False).reshape(norb, norb, norb, norb)
        # aa|bb
        eri_ab = ao2mo.general(mol, (mo_a, mo_a, mo_b, mo_b), compact=False).reshape(norb, norb, norb, norb)
        # bb|bb
        eri_bb = ao2mo.general(mol, (mo_b, mo_b, mo_b, mo_b), compact=False).reshape(norb, norb, norb, norb)

        kernel_aa = environment.kernel_mo(mol, mo_a, mo_a)
        if kernel_aa is not None:
            eri_aa = eri_aa + kernel_aa
            eri_ab = eri_ab + environment.kernel_mo(mol, mo_a, mo_b)
            eri_bb = eri_bb + environment.kernel_mo(mol, mo_b, mo_b)

        if representation == 'spin':
            return spin_orbital_chemist(eri_aa, eri_ab, eri_bb)
        else:
            return eri_aa, eri_ab, eri_bb
    else:
        mo = mf.mo_coeff
        norb = mo.shape[1]
        eri_chemist = ao2mo.kernel(mol, mo, compact=False).reshape(norb, norb, norb, norb)
        kernel = environment.kernel_mo(mol, mo, mo)
        if kernel is not None:
            eri_chemist = eri_chemist + kernel
        if representation == 'spin':
            return spin_orbital_chemist(eri_chemist)
        else:
            return eri_chemist

def get_two_electron_integrals_physicist(mol, mf, representation='spatial'):
    eri_chem = get_two_electron_integrals_chemist(mol, mf, representation=representation)
    is_uhf = isinstance(mf, scf.uhf.UHF)
    
    if representation == 'spin':
        return convert_chemist_to_physicist(eri_chem)
    else:
        if is_uhf:
            eri_aa, eri_ab, eri_bb = eri_chem
            return (
                convert_chemist_to_physicist(eri_aa),
                eri_ab.transpose(0, 2, 1, 3), # physicist <ac|bd> = chemist (ab|cd)
                convert_chemist_to_physicist(eri_bb)
            )
        else:
            return convert_chemist_to_physicist(eri_chem)

def convert_chemist_to_physicist(eri_chemist):
    # <pq|rs> = (pr|qs)
    return eri_chemist.transpose(0, 2, 1, 3)

def get_antisymmetrized_integrals(eri_physicist):
    # <pq||rs> = <pq|rs> - <pq|sr>
    return eri_physicist - eri_physicist.transpose(0, 1, 3, 2)

def get_coulomb_exchange_diagonals(eri_physicist):
    """(J_pq, K_pq) = (<pq|pq>, <pq|qp>) = ((pp|qq), (pq|pq)) for one physicist block."""
    direct   = np.einsum('pqpq->pq', eri_physicist, optimize=True)
    exchange = np.einsum('pqqp->pq', eri_physicist, optimize=True)
    return direct, exchange

def get_coulomb_exchange_diagonals_df(B_block):
    """get_coulomb_exchange_diagonals from a DF factor block B_block[Q,p,q], in
    O(naux*n^2) -- never forms the (n,n,n,n) tensor."""
    diag     = np.einsum('Qpp->Qp', B_block, optimize=True)
    direct   = diag.T @ diag
    exchange = np.einsum('Qpq,Qpq->pq', B_block, B_block, optimize=True)
    return direct, exchange

def get_df_coefficients_ov(mol, mf, occ, virt, rows=None, blksize=DF_MO_BLOCK,
                           mo_coeff=None):
    """The occupied-virtual block of B_Q,pq, and optionally whole rows B_Q,p:.

    `get_density_fitting_coefficients` returns the full (naux, norb, norb)
    tensor, and the imaginary-frequency GW route never uses more than two
    slices of it (B[:, occ, virt] for chi0 and B[:, p, :] for the
    self-energy), so only those are built.

    Returns (C_ov, C_rows): C_ov is (naux, nocc*nvirt), already flattened the
    way the RPA kernel wants it and index-compatible with
    `coeff[:, occ[:, None], virt].reshape(naux, -1)`; C_rows is
    (naux, len(rows), norb), or None when rows is None.

    DF only: without `with_df` there is no three-index object to slice, and
    the caller should fall back to the full builder. `mo_coeff` names the
    orbitals, by default the mean field's: one spin's coefficients of an
    unrestricted reference, whose occupied and virtual indices are that spin's.
    """
    mo = mf.mo_coeff if mo_coeff is None else mo_coeff
    mo_o = np.ascontiguousarray(mo[:, occ])
    mo_v = np.ascontiguousarray(mo[:, virt])
    mo_r = np.ascontiguousarray(mo[:, np.atleast_1d(rows)]) if rows is not None else None

    ov_parts, row_parts = [], []
    for chunk in mf.with_df.loop(blksize=blksize):
        ao_3c = lib.unpack_tril(chunk)
        nb = ao_3c.shape[0]
        ov_parts.append(mo_factor_block(ao_3c, mo_o, mo_v).reshape(nb, -1))
        if mo_r is not None:
            row_parts.append(mo_factor_block(ao_3c, mo_r, mo))
        del ao_3c
    C_ov = np.concatenate(ov_parts, axis=0)
    del ov_parts
    C_rows = np.concatenate(row_parts, axis=0) if mo_r is not None else None
    del row_parts

    # An environment that dresses the interaction is a naux x naux congruence
    # on the auxiliary index, so it applies to a slice exactly as it applies to
    # the full tensor.
    transform = environment_of(mf).whitened_transform(mol, mf)
    if transform is not None:
        C_ov = transform @ C_ov
        if C_rows is not None:
            C_rows = np.tensordot(transform, C_rows, axes=(1, 0))
    return C_ov, C_rows


def get_density_fitting_coefficients(mol, mf, representation='spatial'):
    """RI/DF three-index factor B_Q,pq with sum_Q B_Q,pr B_Q,qs = (pr|qs).

    The DF twin of get_two_electron_integrals_chemist, and likewise the place
    an attached environment substitutes v -> v + vtilde. In the whitened
    auxiliary basis that substitution is a single naux x naux congruence,
    B -> T B, so the screened factor is still a plain three-index object and
    every DF consumer downstream is unaffected (see
    SolventScreening.whitened_transform). The exact (no with_df) fallbacks
    instead decompose an already-screened four-index tensor.
    """
    is_uhf = isinstance(mf, scf.uhf.UHF)
    environment = environment_of(mf)

    # Check if df is used and initialized in PySCF
    has_df = hasattr(mf, 'with_df') and mf.with_df is not None
    
    if is_uhf:
        mo_a, mo_b = mf.mo_coeff[0], mf.mo_coeff[1]
        norb = mo_a.shape[1]
        if has_df:
            coeff_a_list = []
            coeff_b_list = []
            for chunk in mf.with_df.loop(blksize=DF_MO_BLOCK):
                ao_3c = lib.unpack_tril(chunk)
                coeff_a_list.append(mo_factor_block(ao_3c, mo_a, mo_a))
                coeff_b_list.append(mo_factor_block(ao_3c, mo_b, mo_b))
            coeff_a = np.concatenate(coeff_a_list, axis=0)
            coeff_b = np.concatenate(coeff_b_list, axis=0)
        if not has_df:
            # Fallback: decompose the AO-basis (spin-independent) ERI once,
            # then transform by mo_a and mo_b, as the has_df branch does.
            # Decomposing eri_aa and eri_bb independently would give alpha
            # and beta unrelated auxiliary bases, and the abab cross block
            # (alpha against beta through a shared Q) could not be
            # reproduced.
            eri_ao = mol.intor('int2e')
            kernel = environment.kernel_ao(mol)
            if kernel is not None:
                eri_ao = eri_ao + kernel
            nao = eri_ao.shape[0]
            w, vv = np.linalg.eigh(eri_ao.reshape(nao*nao, nao*nao))
            keep = w > 1e-12
            coeff_ao = (vv[:, keep] * np.sqrt(w[keep])).T.reshape(-1, nao, nao)
            # optimize=: without it this is naux nao^2 nmo^2 rather than two
            # sequential transforms, i.e. a factor ~nmo.
            coeff_a = np.einsum('Qmn,mp,nr->Qpr', coeff_ao, mo_a, mo_a,
                                optimize=True)
            coeff_b = np.einsum('Qmn,mp,nr->Qpr', coeff_ao, mo_b, mo_b,
                                optimize=True)

        transform = environment.whitened_transform(mol, mf) if has_df else None
        if transform is not None:
            coeff_a = np.tensordot(transform, coeff_a, axes=(1, 0))
            coeff_b = np.tensordot(transform, coeff_b, axes=(1, 0))

        if representation == 'spin':
            # One shared naux for both spin blocks (see the fallback comment
            # above).
            return get_df_spin_orbital_factor(coeff_a, coeff_b)
        else:
            return coeff_a, coeff_b
    else:
        mo = mf.mo_coeff
        norb = mo.shape[1]
        if has_df:
            # filled in place: a list of blocks and its concatenation
            # would hold the naux nmo^2 factor twice
            coeff = np.empty((mf.with_df.get_naoaux(), norb, norb))
            p0 = 0
            for chunk in mf.with_df.loop(blksize=DF_MO_BLOCK):
                ao_3c = lib.unpack_tril(chunk)
                naux_block = ao_3c.shape[0]
                coeff[p0:p0 + naux_block] = mo_factor_block(ao_3c, mo, mo)
                p0 += naux_block
                del ao_3c
        if not has_df:
            eri_chemist = get_two_electron_integrals_chemist(mol, mf, representation='spatial')
            w, v = np.linalg.eigh(eri_chemist.reshape(norb*norb, norb*norb))
            keep = w > 1e-12
            coeff = (v[:, keep] * np.sqrt(w[keep])).T.reshape(-1, norb, norb)

        transform = environment.whitened_transform(mol, mf) if has_df else None
        if transform is not None:
            coeff = np.tensordot(transform, coeff, axes=(1, 0))

        if representation == 'spin':
            return get_df_spin_orbital_factor(coeff)
        else:
            return coeff

class DFIntegrals:
    """Container for the RI/DF 3-index MO factor B_Q,pq, parallel to
    get_antisymmetrized_spin_block_eri's dense (g_aaaa, g_bbbb, g_abab)
    triple -- one B block per spin channel (B_aa, B_bb; RHF aliases
    B_bb = B_aa, same convention get_antisymmetrized_spin_block_eri uses for
    g_bbbb = g_aaaa), each shaped (naux, norb, norb).

    Reconstructs the same antisymmetrized-within-spin physicist blocks
    get_antisymmetrized_spin_block_eri returns:
        g_aaaa[p,q,r,s] = sum_Q B_aa[Q,p,r]*B_aa[Q,q,s] - sum_Q B_aa[Q,p,s]*B_aa[Q,q,r]
        g_bbbb[p,q,r,s] = sum_Q B_bb[Q,p,r]*B_bb[Q,q,s] - sum_Q B_bb[Q,p,s]*B_bb[Q,q,r]
        g_abab[p,q,r,s] = sum_Q B_aa[Q,p,r]*B_bb[Q,q,s]                      (no exchange)
    reconstruct_g() is a plumbing self-check only (materializes the norb^4
    tensor it exists to avoid in production) -- see df_codegen.py for the
    codegen pass that consumes B_aa/B_bb without ever forming g_pqrs.
    """
    def __init__(self, B_aa, B_bb):
        self.B_aa = B_aa
        self.B_bb = B_bb
        self.naux_aa = B_aa.shape[0]
        self.naux_bb = B_bb.shape[0]

    @classmethod
    def from_scf(cls, mol, mf, exact=False):
        """exact=True forces the eigh/Cholesky fallback (naux = norb^2) even
        when mf carries real DF (mf.with_df). Isolates "are the density-fitted
        contractions exact when the factorization is" from "how good is the RI
        approximation".
        """
        is_uhf = isinstance(mf, scf.uhf.UHF)
        if exact:
            mf_for_coeffs = mf
            has_df_attr = hasattr(mf, 'with_df')
            saved = mf.with_df if has_df_attr else None
            try:
                mf.with_df = None
                coeff = get_density_fitting_coefficients(mol, mf, representation='spatial')
            finally:
                if has_df_attr:
                    mf.with_df = saved
        else:
            coeff = get_density_fitting_coefficients(mol, mf, representation='spatial')
        if is_uhf:
            B_aa, B_bb = coeff
        else:
            B_aa = B_bb = coeff
        return cls(B_aa, B_bb)

    def reconstruct_g(self):
        """Dense (g_aaaa, g_bbbb, g_abab) triple, for validation only."""
        g_aaaa = (np.einsum('Qpr,Qqs->pqrs', self.B_aa, self.B_aa)
                  - np.einsum('Qps,Qqr->pqrs', self.B_aa, self.B_aa))
        g_bbbb = (np.einsum('Qpr,Qqs->pqrs', self.B_bb, self.B_bb)
                  - np.einsum('Qps,Qqr->pqrs', self.B_bb, self.B_bb))
        g_abab = np.einsum('Qpr,Qqs->pqrs', self.B_aa, self.B_bb)
        return g_aaaa, g_bbbb, g_abab


def get_antisymmetrized_spin_block_eri(mol, mf, eri_chemist=None):
    """Spin-block antisymmetrized-within-spin physicist ERIs (g_aaaa, g_bbbb, g_abab), spatial-MO.

    g_aaaa/g_bbbb = <pq|rs> - <pq|sr> within one spin channel (same formula
    get_antisymmetrized_integrals applies in the restricted spin-orbital
    case); g_abab = <p_a q_b|r_a s_b> with no exchange term, since the
    exchange integral <p_a q_b|s_a r_b> vanishes by spin orthogonality
    whenever p,q have different spins (the same reason
    get_antisymmetrized_spin_eri's off-diagonal spin blocks come out zero
    before its final subtraction). Works for both RHF (all three blocks
    built from the one restricted physicist tensor) and UHF mf.

    eri_chemist: RHF only; mf's own spatial chemist ERI where the caller
    already holds it, to skip the O(N^5) AO->MO transform and a second
    norb^4 array. Ignored for UHF, whose per-spin blocks are not derivable
    from a single spatial tensor.
    """
    is_uhf = isinstance(mf, scf.uhf.UHF)
    if not is_uhf and eri_chemist is not None:
        eri_phys = convert_chemist_to_physicist(eri_chemist)
    else:
        eri_phys = get_two_electron_integrals_physicist(mol, mf, representation='spatial')
    if is_uhf:
        phys_aa, phys_ab, phys_bb = eri_phys
    else:
        phys_aa = phys_bb = phys_ab = eri_phys

    g_aaaa = get_antisymmetrized_integrals(phys_aa)
    # For RHF, alias g_bbbb = g_aaaa (same object) rather than copy: `g_aaaa
    # is g_bbbb` enables MP3DensityMatrixSolverUnrestricted._is_restricted()'s
    # symmetry-reduced fast path, which reproduces the full UHF branch to
    # ~1e-18 (tests/test_mp3_density_matrix.py).
    g_bbbb = g_aaaa if not is_uhf else get_antisymmetrized_integrals(phys_bb)
    g_abab = phys_ab
    return g_aaaa, g_bbbb, g_abab

def uhf_blockstacked_order(nocc_a, nocc_b, norb_a, norb_b):
    """Index permutation mapping [alpha-block, beta-block] (mo-index order within
    each spin) to block-stacked [occ_alpha, occ_beta, virt_alpha, virt_beta] order.

    Shared by get_uhf_spin_orbital_arrays_blockstacked (for eps/g) and any caller
    that needs to place its own per-spin arrays (e.g. a density-matrix correction)
    into that same ordering.
    """
    return np.concatenate([np.arange(0, nocc_a), np.arange(norb_a, norb_a + nocc_b),
                            np.arange(nocc_a, norb_a), np.arange(norb_a + nocc_b, norb_a + norb_b)])

def get_uhf_spin_orbital_arrays_blockstacked(mol, mf):
    """UHF spin-orbital (eps_spin, g_anti_spin, nocc_spin) in block-stacked order
    [occ_alpha, occ_beta, virt_alpha, virt_beta].

    Unlike get_orbital_energies(..., representation='spin')'s even/odd alpha/beta
    interleaving (which only yields a contiguous occ/virt split when
    nocc_a == nocc_b), this ordering gives a valid contiguous occ = arange(0,
    nocc_spin) / virt = arange(nocc_spin, norb) split for any UHF occupation,
    including genuine open-shell (nocc_a != nocc_b), as required by any spin-orbital
    consumer (e.g. ADCSolver) that slices strictly by position, not by spin label.
    Built from get_antisymmetrized_spin_block_eri's (g_aaaa, g_bbbb, g_abab):
    the alpha-beta exchange blocks <p_a q_b||r_b s_a> vanish via the direct term
    (mismatched spins) and are nonzero only via the exchange term, which reduces to
    a sign-flipped transpose of g_abab (see get_antisymmetrized_spin_block_eri's
    docstring for the same identity applied to the "direct-order" abab block).
    """
    nocc_a, nocc_b = mf.nelec
    eps_a, eps_b = get_orbital_energies(mf, representation='spatial')
    g_aaaa, g_bbbb, g_abab = get_antisymmetrized_spin_block_eri(mol, mf)
    norb_a, norb_b = len(eps_a), len(eps_b)

    order = uhf_blockstacked_order(nocc_a, nocc_b, norb_a, norb_b)
    eps_spin = np.concatenate([eps_a, eps_b])[order]

    nso = norb_a + norb_b
    g_so = np.zeros((nso, nso, nso, nso))
    g_so[0:norb_a, 0:norb_a, 0:norb_a, 0:norb_a] = g_aaaa
    g_so[norb_a:, norb_a:, norb_a:, norb_a:] = g_bbbb
    g_so[0:norb_a, norb_a:, 0:norb_a, norb_a:] = g_abab
    g_so[norb_a:, 0:norb_a, norb_a:, 0:norb_a] = g_abab.transpose(1, 0, 3, 2)
    g_so[0:norb_a, norb_a:, norb_a:, 0:norb_a] = -g_abab.transpose(0, 1, 3, 2)
    g_so[norb_a:, 0:norb_a, 0:norb_a, norb_a:] = -g_abab.transpose(1, 0, 2, 3)
    g_anti_spin = g_so[np.ix_(order, order, order, order)]

    return eps_spin, g_anti_spin, nocc_a + nocc_b

def get_uhf_spin_orbital_df_factor_blockstacked(mol, mf, exact=False):
    """UHF spin-orbital DF factor B_so (naux, nso, nso) in the same
    block-stacked order as get_uhf_spin_orbital_arrays_blockstacked
    ([occ_alpha, occ_beta, virt_alpha, virt_beta]), built block-diagonal in
    spin from DFIntegrals.from_scf's separate B_aa/B_bb (naux, norb_a,norb_a)/
    (naux, norb_b,norb_b) -- B_so[Q,p,r] nonzero only when spin(p)==spin(r),
    the same convention get_df_spin_orbital_factor uses for the RHF/
    interleaved case (that function assumes B_bb==B_aa; this one does not).

    Reproduces get_uhf_spin_orbital_arrays_blockstacked's g_anti_spin exactly
    via the same antisymmetrized formula g_elem_df already implements:
        <pq||rs> = sum_Q B_so[Q,p,r]*B_so[Q,q,s] - sum_Q B_so[Q,p,s]*B_so[Q,q,r]
    The cross-spin exchange term vanishes automatically from the
    block-diagonal structure (spin(p)!=spin(s) or spin(q)!=spin(r) forces one
    factor to zero), so unlike get_antisymmetrized_spin_block_eri this needs
    no separate abab-transpose bookkeeping: one formula covers aaaa/bbbb/
    abab/abba and the exchange blocks.

    O(naux*nso^2) to store, vs O(nso^4) for the dense g_anti_spin.
    """
    nocc_a, nocc_b = mf.nelec
    df = DFIntegrals.from_scf(mol, mf, exact=exact)
    B_aa, B_bb = df.B_aa, df.B_bb
    if B_aa.shape[0] != B_bb.shape[0]:
        raise ValueError(f"alpha/beta auxiliary dimensions differ "
                         f"({B_aa.shape[0]} vs {B_bb.shape[0]}) -- the "
                         f"block-diagonal embedding below assumes a shared "
                         f"naux axis")
    naux = B_aa.shape[0]
    norb_a, norb_b = B_aa.shape[1], B_bb.shape[1]
    nso = norb_a + norb_b

    order = uhf_blockstacked_order(nocc_a, nocc_b, norb_a, norb_b)
    B_so_pre = np.zeros((naux, nso, nso))
    B_so_pre[:, 0:norb_a, 0:norb_a] = B_aa
    B_so_pre[:, norb_a:, norb_a:] = B_bb
    return B_so_pre[np.ix_(np.arange(naux), order, order)]

def embed_spatial_eri_in_spin_orbitals(eri_physicist):
    """Spin-orbital (interleaved alpha/beta) <PQ|RS> from a spatial physicist <pq|rs>,
    not antisymmetrized. Only the four spin-allowed blocks are nonzero; the exchange
    integral <p_a q_b|s_a r_b> vanishes by spin orthogonality, so antisymmetrizing the
    result (get_antisymmetrized_integrals) gives the correct spin selection rules."""
    # <PQ|RS> = (PR|QS): the chemist interleave of the transposed tensor
    chemist = spin_orbital_chemist(eri_physicist.transpose(0, 2, 1, 3))
    return np.ascontiguousarray(chemist.transpose(0, 2, 1, 3))

def get_spin_orbital_eri_physicist(eri_chemist):
    """<PQ|RS> restricted-reference spin-orbital ERI (interleaved alpha/beta), not
    antisymmetrized, from a spatial chemist (pq|rs) tensor. Works for the bare ERI or
    for any tensor in the same layout (e.g. a screened W)."""
    return embed_spatial_eri_in_spin_orbitals(convert_chemist_to_physicist(eri_chemist))

def get_antisymmetrized_spin_eri(eri_chemist):
    """<pq||rs> restricted-reference spin-orbital antisymmetrized ERI (interleaved alpha/beta) from spatial chemist ERI."""
    return get_antisymmetrized_integrals(get_spin_orbital_eri_physicist(eri_chemist))

def get_df_spin_orbital_factor(B_aa, B_bb=None):
    """Spin-orbital (interleaved alpha/beta) DF factor B_spin (naux, 2*norb,
    2*norb) from the spatial factors B_aa and B_bb (naux, norb, norb) on one
    auxiliary basis; B_bb None (a restricted reference) is B_aa. The
    spin-orbital analog of get_antisymmetrized_spin_eri.
    Block-diagonal in spin (B_spin[Q,p,r]
    nonzero only when spin(p)==spin(r)), so
        sum_Q B_spin[Q,p,r]*B_spin[Q,q,s] - sum_Q B_spin[Q,p,s]*B_spin[Q,q,r]
    reconstructs get_antisymmetrized_spin_eri's g_anti_spin[p,q,r,s] exactly
    (the direct term's spin selection rule -- spin(p)=spin(r) and
    spin(q)=spin(s) -- falls out automatically from this block structure,
    same as the phys_spin[0::2,0::2,0::2,0::2]-etc. assignment there)."""
    naux, norb, _ = B_aa.shape
    n_spin = 2 * norb
    B_spin = np.zeros((naux, n_spin, n_spin))
    B_spin[:, 0::2, 0::2] = B_aa
    B_spin[:, 1::2, 1::2] = B_aa if B_bb is None else B_bb
    return B_spin

def g_elem_df(B_spin, p, q, r, s):
    """Elementwise/broadcast <pq||rs> from a spin-orbital DF factor B_spin
    (naux, nso, nso) -- a drop-in replacement for a dense slice g[p, q, r, s] that
    never materializes the gathered block:

        <pq||rs> = sum_Q B[Q,p,r] B[Q,q,s] - sum_Q B[Q,p,s] B[Q,q,r]

    p,q,r,s must all be int/array (np.ix_ block gathers and per-config fancy indexing
    both qualify); they broadcast together as numpy advanced indexing on 4
    contiguous axes does. Not valid for patterns mixing a bare `:` slice with arrays,
    e.g. g[a, :, i, j]."""
    p, q, r, s = np.broadcast_arrays(np.asarray(p), np.asarray(q), np.asarray(r), np.asarray(s))
    direct = np.einsum('q...,q...->...', B_spin[:, p, r], B_spin[:, q, s], optimize=True)
    exchange = np.einsum('q...,q...->...', B_spin[:, p, s], B_spin[:, q, r], optimize=True)
    return direct - exchange

class GProxy:
    """[p, q, r, s] indexing that dispatches to g_elem_df(B_spin, ...) when B_spin is
    given, else to plain dense-tensor indexing. Lets a consumer swap `g` for
    `GProxy(B_spin, g)` and keep every existing g[p, q, r, s] call site unchanged (see
    g_elem_df for which indexing patterns are valid)."""
    __slots__ = ('_B_spin', '_g_dense')

    def __init__(self, B_spin, g_dense):
        self._B_spin = B_spin
        self._g_dense = g_dense

    def __getitem__(self, key):
        if self._B_spin is not None:
            p, q, r, s = key
            return g_elem_df(self._B_spin, p, q, r, s)
        return self._g_dense[key]

def get_antisymmetrized_spin_integrals(h1_mo, eri_chemist):
    """(h1_spin, <pq||rs>) in interleaved spin orbitals from spatial h1 and (pq|rs)."""
    norb = h1_mo.shape[0]
    n_spin = 2 * norb
    h1_spin = np.zeros((n_spin, n_spin))
    h1_spin[0::2, 0::2] = h1_mo
    h1_spin[1::2, 1::2] = h1_mo
    g_anti_spin = get_antisymmetrized_spin_eri(eri_chemist)
    return h1_spin, g_anti_spin


def _active_window_mean_field(mol, mf, n_occ_spatial, n_act_spatial,
                              active_space, who):
    """(mf_window, h1_mo, eri_chemist, n_occ_spatial, n_act_spatial) of a bare,
    closed-shell restricted reference, its MOs permuted when an ActiveSpace is
    given. h1 is the reference's own hcore (ECPs and overrides included), read
    before any permutation; an attached environment is refused, since the
    downfolding assumes the bare interaction."""
    if isinstance(mf, scf.uhf.UHF):
        raise NotImplementedError(f'{who} needs a restricted closed-shell reference')
    require_closed_shell_or_unrestricted(mf, who, mol=mol)
    if getattr(mf, 'with_screening', None) is not None or getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError(f'{who} downfolds the bare interaction; this mean '
                                  f'field carries an environment')
    hcore_ao = mf.get_hcore()
    if active_space is not None:
        mf = active_space.permuted_mf(mf)
        n_occ_spatial, n_act_spatial = active_space.contiguous_counts()
    h1_mo = mf.mo_coeff.T @ hcore_ao @ mf.mo_coeff
    eri_chemist = get_two_electron_integrals_chemist(mol, mf)
    return mf, h1_mo, eri_chemist, n_occ_spatial, n_act_spatial


def get_system_data(mol=None, mf=None, n_occ_spatial=0, n_act_spatial=2,
                    active_space=None):
    """Antisymmetrized spin-orbital ERI, h1, eps and the (core | active | external) spin-orbital index arrays.

    The window is the contiguous one [0, n_occ_spatial) | next n_act_spatial |
    rest. An ActiveSpace supplies it instead when given: its MOs are permuted so
    a character-selected window is contiguous again (src/EffectiveHamiltonian/active_space.py).
    """
    mf, h1_mo, eri_chemist, n_occ_spatial, n_act_spatial = _active_window_mean_field(
        mol, mf, n_occ_spatial, n_act_spatial, active_space, 'get_system_data')
    norb = len(mf.mo_energy)
    n_occ_spin = 2 * n_occ_spatial
    n_act_spin = 2 * n_act_spatial
    occ_idx  = np.arange(0, n_occ_spin, dtype=int)
    act_idx  = np.arange(n_occ_spin, n_occ_spin + n_act_spin, dtype=int)
    virt_idx = np.arange(n_occ_spin + n_act_spin, 2 * norb, dtype=int)
    h1_spin, g_anti_spin = get_antisymmetrized_spin_integrals(h1_mo, eri_chemist)
    eps_spin = get_orbital_energies(mf, representation='spin')
    return g_anti_spin, h1_spin, eps_spin, occ_idx, act_idx, virt_idx

def get_system_data_spatial(mol=None, mf=None, n_occ_spatial=0, n_act_spatial=2,
                            active_space=None):
    """Spatial twin of get_system_data: physicist-ordered ERI <pq|rs>, h1, eps and the spatial index arrays."""
    mf, h1_mo, eri_chemist, n_occ_spatial, n_act_spatial = _active_window_mean_field(
        mol, mf, n_occ_spatial, n_act_spatial, active_space, 'get_system_data_spatial')
    eps    = mf.mo_energy
    norb   = len(eps)
    occ_idx  = np.arange(0, n_occ_spatial, dtype=int)
    act_idx  = np.arange(n_occ_spatial, n_occ_spatial + n_act_spatial, dtype=int)
    virt_idx = np.arange(n_occ_spatial + n_act_spatial, norb, dtype=int)
    eri_spatial_phys = eri_chemist.transpose(0, 2, 1, 3)
    return eri_spatial_phys, h1_mo, eps, occ_idx, act_idx, virt_idx


def xc_hybrid_coeff(mf):
    """(is_ks, a_x): the exact-exchange fraction the reference's Fock carries.

    ONE scalar, so this describes a GLOBAL hybrid and nothing else. On a
    range-separated hybrid it returns alpha, the long-range fraction, and says
    nothing about the erf-screened term that carries beta -- see `rsh_split`,
    and `require_no_range_separation` for the refusal that keeps that silence
    from reaching a gradient.
    """
    if not hasattr(mf, 'xc'):
        return False, 1.0
    return True, float(mf._numint.hybrid_coeff(mf.xc, spin=mf.mol.spin))


def rsh_split(mf):
    """(omega, alpha, beta) of the reference's exchange; omega = 0 if global.

    pyscf's convention is K = alpha K_full + beta K_lr(omega), so the
    short-range fraction is alpha + beta: CAM-B3LYP is
    (0.33, 0.65, -0.46) and wB97X (0.30, 1.00, -0.842).
    """
    if not hasattr(mf, 'xc'):
        return 0.0, 1.0, 0.0
    omega, alpha, beta = mf._numint.rsh_coeff(mf.xc)
    return float(omega), float(alpha), float(beta)


def exchange_channels(mf):
    """[(omega, weight)] with the reference's exact exchange = sum w K(omega).

    pyscf builds K_eff = hyb K_full + (alpha - hyb) K_lr(omega) and its
    `rsh_coeff` reports (omega, alpha, beta) with hyb = alpha + beta, so the
    channels are (0, alpha + beta) and (omega, -beta). Checked against
    `get_veff`'s own operator to machine precision on B3LYP, PBE0, CAM-B3LYP,
    wB97X and LRC-wPBEh.

    `xc_hybrid_coeff` IS NOT THIS and must not be used for a skeleton on a
    range-separated hybrid: it returns alpha, which for a global hybrid happens
    to be the full-range weight and for an RSH is the LONG-range one. On
    LRC-wPBEh it gives 1.0 where the full-range weight is 0.2, so a skeleton
    built on it is wrong in the term it keeps as well as in the one it drops.
    """
    omega, alpha, beta = rsh_split(mf)
    if omega == 0.0 or beta == 0.0:
        return [(0.0, alpha)]
    return [(0.0, alpha + beta), (float(omega), -beta)]


def freeze_core(mf, ncore=None):
    """Frozen-core view of a converged closed-shell mean field.

    The lowest `ncore` orbitals (default pyscf's `chemcore`) are frozen with
    occupation 2 and removed from the orbital space. The core is kept in a
    fixed one-body term and a constant energy:

        h_eff  = h + 2J[core] - K[core]                (AO basis)
        E_core = Tr[D_core (h + (1/2)(2J - K)[core])]

    so that, over the active orbitals, h_eff + 2J[gamma] - K[gamma] is the
    full Fock matrix whenever gamma is the active density. As the core is
    frozen at the full-HF core orbitals, the full-HF active orbitals are the
    frozen-core HF solution; no new SCF is needed.

    Returns (mf_fc, mol_fc). mf_fc is a shallow copy of mf with mo_coeff,
    mo_energy and mo_occ cut to the active orbitals, get_hcore returning
    h_eff and `frozen_core = ncore`. mol_fc is a copy of mf.mol whose
    energy_nuc() returns E_nuc + E_core, so a total energy built from
    (mf_fc, mol_fc) is the all-electron one. mf_fc.e_tot is the full HF
    energy. The number of active doubly occupied orbitals is
    mf.mol.nelectron // 2 - ncore.
    """
    import copy
    from pyscf.data.elements import chemcore

    if isinstance(mf, scf.uhf.UHF):
        raise NotImplementedError('freeze_core is closed-shell only')
    mol = mf.mol
    if ncore is None:
        ncore = chemcore(mol)
    if not 0 <= ncore <= mol.nelectron // 2:
        raise ValueError(f'ncore={ncore} outside [0, nocc={mol.nelectron // 2}]')

    C_core = mf.mo_coeff[:, :ncore]
    dm_core = 2.0 * C_core @ C_core.T
    hcore = mf.get_hcore(mol)
    vj, vk = mf.get_jk(mol, dm_core)
    v_core = vj - 0.5 * vk
    h_eff = hcore + v_core
    e_core = float(np.einsum('ij,ji->', dm_core, hcore + 0.5 * v_core).real)
    e_nuc_fc = mol.energy_nuc() + e_core

    mol_fc = mol.copy()
    mol_fc.energy_nuc = lambda *args, **kwargs: e_nuc_fc

    # copy.copy goes through pyscf's __getstate__/__setstate__, which set
    # _opt and _eri to None; reset() restores _opt for the direct-SCF get_jk
    # (taken once nao**4 integrals exceed max_memory), and the in-core _eri,
    # if any, is the same AO tensor and is shared.
    mf_fc = copy.copy(mf)
    mf_fc.reset(mol_fc)
    mf_fc._eri = getattr(mf, '_eri', None)
    mf_fc.mo_coeff = mf.mo_coeff[:, ncore:]
    mf_fc.mo_energy = mf.mo_energy[ncore:]
    mf_fc.mo_occ = mf.mo_occ[ncore:]
    mf_fc.get_hcore = lambda *args, **kwargs: h_eff
    mf_fc.frozen_core = ncore
    mf_fc.e_core = e_core
    return mf_fc, mol_fc
