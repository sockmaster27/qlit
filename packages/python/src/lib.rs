use std::num::NonZeroUsize;

use num_complex::Complex;
use pyo3::{PyAny, PyErr, exceptions::PyValueError, prelude::*, types::PyString, wrap_pyfunction};
use qlit::{
    BitString, Circuit, Config, Gate, MaxThreads, initialize_global, simulate_circuit,
    simulate_circuit_gpu, simulate_circuit_hybrid,
};
use rand::{SeedableRng, rngs::Xoshiro128PlusPlus};

#[pyclass(from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[pyo3(name = "Gate")]
// For now, we unfortunately have to duplicate this
// See https://github.com/PyO3/pyo3/discussions/3368
enum PyGate {
    X(u32),
    Y(u32),
    Z(u32),
    S(u32),
    Sdg(u32),
    H(u32),
    Cnot(u32, u32),
    Cz(u32, u32),
    T(u32),
    Tdg(u32),
    Rx(f64, u32),
    Ry(f64, u32),
    Rz(f64, u32),
    U(f64, f64, f64, u32),
}
#[pymethods]
impl PyGate {
    fn __repr__(&self) -> String {
        use PyGate::*;
        let pre = "Gate.";
        match self {
            X(a) => format!("{pre}X({a})"),
            Y(a) => format!("{pre}Y({a})"),
            Z(a) => format!("{pre}Z({a})"),
            H(a) => format!("{pre}H({a})"),
            S(a) => format!("{pre}S({a})"),
            Sdg(a) => format!("{pre}Sdg({a})"),
            Cnot(a, b) => format!("{pre}Cnot({a}, {b})"),
            Cz(a, b) => format!("{pre}Cz({a}, {b})"),
            T(a) => format!("{pre}T({a})"),
            Tdg(a) => format!("{pre}Tdg({a})"),
            Rx(t, a) => format!("{pre}Rx({t}, {a})"),
            Ry(t, a) => format!("{pre}Ry({t}, {a})"),
            Rz(t, a) => format!("{pre}Rz({t}, {a})"),
            U(t, p, l, a) => format!("{pre}U({t}, {p}, {l}, {a})"),
        }
    }
}
impl From<PyGate> for Gate {
    fn from(gate: PyGate) -> Self {
        match gate {
            PyGate::X(a) => Gate::X(a),
            PyGate::Y(a) => Gate::Y(a),
            PyGate::Z(a) => Gate::Z(a),
            PyGate::S(a) => Gate::S(a),
            PyGate::Sdg(a) => Gate::Sdg(a),
            PyGate::H(a) => Gate::H(a),
            PyGate::Cnot(a, b) => Gate::Cnot(a, b),
            PyGate::Cz(a, b) => Gate::Cz(a, b),
            PyGate::T(a) => Gate::T(a),
            PyGate::Tdg(a) => Gate::Tdg(a),
            PyGate::Rx(t, a) => Gate::Rx(t, a),
            PyGate::Ry(t, a) => Gate::Ry(t, a),
            PyGate::Rz(t, a) => Gate::Rz(t, a),
            PyGate::U(t, p, l, a) => Gate::U(t, p, l, a),
        }
    }
}
impl From<Gate> for PyGate {
    fn from(gate: Gate) -> Self {
        match gate {
            Gate::X(a) => PyGate::X(a),
            Gate::Y(a) => PyGate::Y(a),
            Gate::Z(a) => PyGate::Z(a),
            Gate::S(a) => PyGate::S(a),
            Gate::Sdg(a) => PyGate::Sdg(a),
            Gate::H(a) => PyGate::H(a),
            Gate::Cnot(a, b) => PyGate::Cnot(a, b),
            Gate::Cz(a, b) => PyGate::Cz(a, b),
            Gate::T(a) => PyGate::T(a),
            Gate::Tdg(a) => PyGate::Tdg(a),
            Gate::Rx(t, a) => PyGate::Rx(t, a),
            Gate::Ry(t, a) => PyGate::Ry(t, a),
            Gate::Rz(t, a) => PyGate::Rz(t, a),
            Gate::U(t, p, l, a) => PyGate::U(t, p, l, a),
        }
    }
}

#[pyclass]
#[derive(Debug, Clone, PartialEq)]
#[pyo3(name = "Circuit")]
struct PyCircuit(Circuit);
#[pymethods]
impl PyCircuit {
    #[new]
    fn new(qubits: u32, gates: Bound<'_, PyAny>) -> PyResult<Self> {
        let gates: PyResult<Vec<Gate>> = gates
            .try_iter()?
            .flat_map(|r| r.map(|obj| obj.extract::<PyGate>().map(Into::into).map_err(Into::into)))
            .collect();
        let res = Circuit::new(qubits, gates?);
        match res {
            Ok(circuit) => Ok(PyCircuit(circuit)),
            Err(e) => Err(PyErr::new::<PyValueError, _>(e.to_string())),
        }
    }

    /// Create a random circuit from the full supported gate set, with the given number of `qubits` and `gates` of which `non_clifford` are non-Clifford gates.
    #[staticmethod]
    fn random(qubits: u32, gates: usize, non_clifford: usize, seed: u64) -> Self {
        // Xoshiro128++ (unlike SmallRng) is portable across platforms, so a given
        // seed always produces the same circuit regardless of pointer width.
        // Useful for CI testing and benchmarking.
        let rng = &mut Xoshiro128PlusPlus::seed_from_u64(seed);
        PyCircuit(Circuit::random(qubits, gates, non_clifford, rng))
    }

    /// The number of qubits in the circuit.
    #[getter]
    fn qubits(&self) -> u32 {
        self.0.qubits()
    }

    /// The gates in the circuit, in the order that they are applied.
    #[getter]
    fn gates(&self) -> Vec<PyGate> {
        self.0.iter().map(PyGate::from).collect()
    }
}

/// Options controlling how a simulation is run.
#[pyclass(get_all, set_all, eq, from_py_object)]
#[derive(Debug, Clone, PartialEq)]
#[pyo3(name = "Config")]
struct PyConfig {
    /// The maximum number of CPU threads to run the simulation on, or `None` to determine it automatically.
    max_threads: Option<NonZeroUsize>,
    /// An approximate upper bound to indicate how much memory the CPU simulator is allowed to allocate, in bytes.
    /// This is shared between all CPU threads, and has no effect when simulating exclusively on the GPU.
    /// Defaults to 1 GiB.
    cpu_memory_budget: u64,
    /// An approximate upper bound to indicate how much GPU memory the GPU simulator is allowed to allocate, in bytes.
    /// With a dedicated GPU, this is an upper bound on both the GPU memory and the CPU memory used by the GPU simulator, each counted separately.
    /// Defaults to 1 GiB.
    gpu_memory_budget: u64,
    /// Whether to panic if the only GPU adapter available is a software implementation
    /// running on the CPU, rather than silently falling back to it.
    ///
    /// This functions on a best-effort basis, rejecting only drivers known to be software implementations.
    require_hardware_gpu: bool,
    /// Whether to write debug info to stderr.
    debug_info: bool,
}
#[pymethods]
impl PyConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_threads=None,
        cpu_memory_budget=Config::default().cpu_memory_budget,
        gpu_memory_budget=Config::default().gpu_memory_budget,
        require_hardware_gpu=false,
        debug_info=false,
    ))]
    fn new(
        max_threads: Option<NonZeroUsize>,
        cpu_memory_budget: u64,
        gpu_memory_budget: u64,
        require_hardware_gpu: bool,
        debug_info: bool,
    ) -> Self {
        PyConfig {
            max_threads,
            cpu_memory_budget,
            gpu_memory_budget,
            require_hardware_gpu,
            debug_info,
        }
    }
}
impl From<PyConfig> for Config {
    fn from(config: PyConfig) -> Self {
        Config {
            max_threads: config
                .max_threads
                .map(MaxThreads::Count)
                .unwrap_or(MaxThreads::Auto),
            cpu_memory_budget: config.cpu_memory_budget,
            gpu_memory_budget: config.gpu_memory_budget,
            require_hardware_gpu: config.require_hardware_gpu,
            debug_info: config.debug_info,
        }
    }
}

fn parse_basis_state(w: &Bound<PyString>, n: u32) -> PyResult<BitString> {
    let w_str = w.to_cow()?;
    let w_len = w_str.len();
    if w_len.try_into() != Ok(n) {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "Basis state with length {w_len} does not match circuit with {n} qubits"
        )));
    }
    let res: Result<BitString, PyErr> = w_str
        .chars()
        .map(|c| match c {
            '0' => Ok(false),
            '1' => Ok(true),
            _ => Err(PyErr::new::<PyValueError, _>(format!(
                "Basis state must only contain '0' and '1', found '{c}'"
            ))),
        })
        .collect();
    Ok(res?)
}

#[pyfunction]
#[pyo3(name = "simulate_circuit", signature = (w, circuit, config=None))]
fn py_simulate_circuit(
    w: &Bound<PyString>,
    circuit: &PyCircuit,
    config: Option<PyConfig>,
) -> PyResult<Complex<f64>> {
    Ok(simulate_circuit(
        &parse_basis_state(w, circuit.qubits())?,
        &circuit.0,
        &config.map(Config::from).unwrap_or_default(),
    ))
}

#[pyfunction]
#[pyo3(name = "simulate_circuit_gpu", signature = (w, circuit, config=None))]
fn py_simulate_circuit_gpu(
    w: &Bound<PyString>,
    circuit: &PyCircuit,
    config: Option<PyConfig>,
) -> PyResult<Complex<f64>> {
    Ok(simulate_circuit_gpu(
        &parse_basis_state(w, circuit.qubits())?,
        &circuit.0,
        &config.map(Config::from).unwrap_or_default(),
    ))
}

#[pyfunction]
#[pyo3(name = "simulate_circuit_hybrid", signature = (w, circuit, config=None))]
fn py_simulate_circuit_hybrid(
    w: &Bound<PyString>,
    circuit: &PyCircuit,
    config: Option<PyConfig>,
) -> PyResult<Complex<f64>> {
    Ok(simulate_circuit_hybrid(
        &parse_basis_state(w, circuit.qubits())?,
        &circuit.0,
        &config.map(Config::from).unwrap_or_default(),
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = rayon::ThreadPoolBuilder::new().build_global();
    initialize_global();

    m.add_class::<PyGate>()?;
    m.add_class::<PyCircuit>()?;
    m.add_class::<PyConfig>()?;
    m.add_function(wrap_pyfunction!(py_simulate_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(py_simulate_circuit_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(py_simulate_circuit_hybrid, m)?)?;
    Ok(())
}
