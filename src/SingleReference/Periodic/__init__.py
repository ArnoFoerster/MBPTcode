"""Periodic (k-point) infrastructure: RPA, GW and the vertex self-energies.

The k/q-point generalization of the molecular SingleReference/{LinearResponse,
GW} pipeline; everything here mirrors a molecular counterpart.

TWO FACTORIZATIONS, with different ceilings:

  * GDF / RI-V -- `pbc_integrals`, `pbc_rpa`, `pbc_self_energy`. Exact-ish and
    well validated, but materializes L for every k-pair, so memory grows as
    nkpts^2 and that is what caps the reachable mesh.
  * ISDF / THC -- `pbc_isdf`, `pbc_isdf_rpa`, `pbc_isdf_gw`. Separable in the
    k-index, so the same object is O(nkpts). This is the production route.

The THC entry points are `pbc_isdf_rpa.rpa_ecorr_thc`, `pbc_isdf_gw.qp_energy_thc`
and, for the levels of a metal relative to its Fermi level,
`pbc_quasiparticle_mu.quasiparticle_levels`, and for the matrix between the bands of either
`pbc_qp_hamiltonian.quasiparticle_hamiltonian`: call them rather than reassembling their steps,
since the conventions between the steps (which range fits which transform,
which frequencies Pi must be built on) are not guessable.
"""
