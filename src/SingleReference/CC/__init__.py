"""Coupled cluster, one folder per method. drivers: the entry points (ee: excitation energies of the density-fitted
closed-shell family); dfbase: the DF space, Hamiltonian, device placement, packing, checkpoints and FNO the DF models
share; cc2, ccsd, cc3, mlcc: the density-fitted closed-shell models (RI-CC2, CCSD, CC3, multilevel CC3) for large
molecules; ccsdt: spin-orbital and restricted CCSDT, Lambda and EOM-CCSDT with densities; ucc: unitary CC Green's
functions. parallel_accum is shared by ccsdt and ucc."""
