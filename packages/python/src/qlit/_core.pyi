from collections.abc import Iterable
from dataclasses import dataclass

class Gate:
    @dataclass
    class X(Gate):
        qubit: int
    @dataclass
    class Y(Gate):
        qubit: int
    @dataclass
    class Z(Gate):
        qubit: int
    @dataclass
    class S(Gate):
        qubit: int
    @dataclass
    class Sdg(Gate):
        qubit: int
    @dataclass
    class H(Gate):
        qubit: int
    @dataclass
    class T(Gate):
        qubit: int
    @dataclass
    class Tdg(Gate):
        qubit: int
    @dataclass
    class Rx(Gate):
        theta: float
        qubit: int
    @dataclass
    class Ry(Gate):
        theta: float
        qubit: int
    @dataclass
    class Rz(Gate):
        theta: float
        qubit: int
    @dataclass
    class U(Gate):
        theta: float
        phi: float
        lamb: float
        qubit: int
    @dataclass
    class Cnot(Gate):
        control: int
        target: int
    @dataclass
    class Cz(Gate):
        control: int
        target: int

class Circuit:
    def __init__(self, qubits: int, gates: Iterable[Gate]) -> None: ...
    @staticmethod
    def random(qubits: int, gates: int, non_clifford: int, seed: int) -> Circuit: ...

    @property
    def qubits(self) -> int: ...
    @property
    def gates(self) -> list[Gate]: ...

class Config:
    """
    Options controlling how a simulation is run.

    The config is copied when a simulation starts, so modifying it does not affect simulations already running.
    """

    max_threads: int | None
    """The maximum number of CPU threads to run the simulation on, or `None` to determine it automatically."""
    cpu_memory_budget: int
    """
    An approximate upper bound to indicate how much memory the CPU simulator is allowed to allocate, in bytes.
    This is shared between all CPU threads, and has no effect when simulating exclusively on the GPU.
    Defaults to 1 GiB.
    """
    gpu_memory_budget: int
    """
    An approximate upper bound to indicate how much GPU memory the GPU simulator is allowed to allocate, in bytes.
    With a dedicated GPU, this is an upper bound on both the GPU memory and the CPU memory used by the GPU simulator, each counted separately.
    Defaults to 1 GiB.
    """
    require_hardware_gpu: bool
    """
    Whether to panic (raising a `pyo3_runtime.PanicException`) if the only GPU adapter available
    is a software implementation running on the CPU, rather than silently falling back to it.

    This functions on a best-effort basis, rejecting only drivers known to be software implementations.
    """
    debug_info: bool
    """Whether to write debug info to stderr, such as the number of threads and the GPU adapter in use."""

    def __init__(
        self,
        *,
        max_threads: int | None = None,
        cpu_memory_budget: int = ...,
        gpu_memory_budget: int = ...,
        require_hardware_gpu: bool = False,
        debug_info: bool = False,
    ) -> None: ...


def simulate_circuit(w: str, circuit: Circuit, config: Config | None = None) -> complex: ...
def simulate_circuit_gpu(w: str, circuit: Circuit, config: Config | None = None) -> complex: ...
def simulate_circuit_hybrid(w: str, circuit: Circuit, config: Config | None = None) -> complex: ...
