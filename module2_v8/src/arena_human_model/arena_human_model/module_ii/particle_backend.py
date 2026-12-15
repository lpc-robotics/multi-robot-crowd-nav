"""Opt-in AVX-512F particle lanes for candidate batches, portable CPU fallback elsewhere."""
import ctypes as C
from pathlib import Path
import platform
from .online_sde import BatchSDE, DATA

LIBRARY=DATA/'lib/sde_particles_avx512.so'


def available():
    if platform.machine().lower() not in ('x86_64','amd64'):return False
    try:
        cpu=Path('/proc/cpuinfo').read_text().splitlines()
    except OSError:
        return False
    flags=[line.split() for line in cpu if line.startswith('flags')]
    return bool(flags) and all('avx512f' in row for row in flags)


class ParticleBatchSDE(BatchSDE):
    """Only the numerical backend is changed. The original ROS entry does not import this."""
    def __init__(self,*args,library=LIBRARY,require=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.scalar=self.run
        self.vector=None
        self.reason='AVX-512F unavailable'
        if available():
            try:
                dll=C.CDLL(str(library))
                if dll.m2_particle_abi()!=1:raise ValueError('unsupported particle ABI')
                self.vector=dll.m2_particles
                self.vector.argtypes=self.scalar.argtypes
                self.vector.restype=self.scalar.restype
                self.reason=None
            except (OSError,AttributeError,ValueError) as error:
                self.vector=None
                self.reason=str(error)
        if require and self.vector is None:raise RuntimeError(self.reason)
        if self.vector is not None:self.run=self.dispatch

    def dispatch(self,k,b,n,m,h,r,l,deterministic,*args):
        use=(not deterministic and m>=8 and m%8==0 and h==20 and b==5*n and n==l)
        kernel=self.vector if use else self.scalar
        return kernel(k,b,n,m,h,r,l,deterministic,*args)
