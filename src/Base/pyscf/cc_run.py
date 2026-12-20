"""One way to run a pyscf coupled-cluster object: options set, kernel run, convergence recorded and, on request,
flagged (the callers differ only in the flag they raise)."""
from src.Base.numerical_flags import flag


def run_pyscf_cc(mycc, who, cc_opts=None, out=None, unconverged=None, stacklevel=2):
    """mycc (a pyscf CC object, not yet run) after its kernel, with cc_opts set on it as attributes.

    out: a dict that receives 'converged'. unconverged: (flag name, exception class) of the numerical flag raised
    when the run stopped unconverged (its last amplitudes are kept, mycc.converged False); None raises nothing, for a
    caller that judges convergence itself. who names the caller in the message; stacklevel counts from the function
    that calls this one, as for flag (2: that function's caller)."""
    for key, val in (cc_opts or {}).items():
        setattr(mycc, key, val)
    mycc.kernel()
    if out is not None:
        out['converged'] = bool(mycc.converged)
    if unconverged is not None and not mycc.converged:
        name, exception = unconverged
        flag(name, f'{who}: pyscf {type(mycc).__name__} did not converge; its last amplitudes are used '
                   f'(converged=False)', exception, stacklevel=stacklevel + 1)
    return mycc
