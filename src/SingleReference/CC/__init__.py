"""Coupled cluster, one folder per method. drivers: the entry points (ee: excitation energies of the density-fitted
closed-shell family); dfbase: the DF space, Hamiltonian, device placement, packing and checkpoints the DF models
share; fno: frozen natural virtuals for every truncated run; cc2, ccsd, cc3, mlcc: the density-fitted closed-shell
models (RI-CC2, CCSD, CC3, multilevel CC3) for large molecules; ccsdt: spin-orbital and restricted CCSDT, Lambda and
EOM-CCSDT with densities; ucc: unitary CC Green's functions. parallel_accum is shared by ccsdt and ucc."""
