use std::{
    cmp::{max, min},
    f64::consts::SQRT_2,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    vec,
};

use num_complex::Complex;

#[cfg(feature = "gpu")]
use crate::simulate_gpu::{GpuSimulator, get_gpu};

use crate::{
    Circuit,
    bitstring::{BitString, BitStringArray},
    config::{Config, MaxThreads},
    decompose::decompose,
    plan::{CircuitPlanned, GatePlanned, plan},
    tableau::ExtendedTableau,
    utils::{INDEX_TOO_LARGE, N_TOO_LARGE, log_debug_info},
};

/// Compute the coefficient of the given basis state, `w`,
/// after `circuit` has been applied to the zero state.
///
/// This implementation runs exclusively on the CPU making no use of GPU acceleration.
///
/// # Panics
/// If `w` has a length different from `circuit.qubits()`.
pub fn simulate_circuit(w: &BitString, circuit: &Circuit, config: &Config) -> Complex<f64> {
    let circuit_decomposed = decompose(circuit);
    let w_len = w.len();
    let n = circuit_decomposed.qubits();
    let t = circuit_decomposed.p_gates();
    assert_eq!(
        n.try_into(),
        Ok(w_len),
        "Basis state with length {w_len} does not match circuit with {n} qubits"
    );

    let threads = min(
        pool_threads(config.max_threads, 0),
        2usize.saturating_pow(t.try_into().unwrap_or(u32::MAX)),
    );
    let threads_log2 = threads
        .next_power_of_two()
        .ilog2()
        .try_into()
        .unwrap_or(usize::MAX);
    let max_batch_size_log2 =
        max_batch_size_log2_cpu(threads * run_cpu_bytes_per_state(w_len), config);
    // Hint that there should be at least one batch per thread.
    let circuit_planned = plan(&circuit_decomposed, threads_log2, max_batch_size_log2);
    if config.debug_info {
        log_debug_info(format_args!(
            "CPU: {threads} threads, 2^{} batches of up to 2^{} states",
            circuit_planned.sequential_gates(),
            circuit_planned.fork_gates(),
        ));
    }
    let path_len = circuit_planned.sequential_gates();

    let next_path = Mutex::new(vec![false; path_len]);
    let w_coeff = Mutex::new(Complex::ZERO);
    let done = AtomicBool::new(false);

    rayon::in_place_scope(|s| {
        for _ in 0..threads {
            s.spawn(|_| {
                let mut w_coeff_local = Complex::ZERO;
                loop {
                    let mut next_path_locked = next_path.lock().unwrap();
                    if done.load(Ordering::SeqCst) {
                        break;
                    }
                    let path = next_path_locked.clone();
                    done.store(increment_path(&mut *next_path_locked), Ordering::SeqCst);
                    drop(next_path_locked);

                    w_coeff_local += run_cpu(w, &circuit_planned, &path);
                }

                *w_coeff.lock().unwrap() += w_coeff_local;
            });
        }
    });

    w_coeff.into_inner().unwrap()
}

/// Compute the coefficient of the given basis state, `w`,
/// after `circuit` has been applied to the zero state.
///
/// This implementation runs primarily on the GPU.
///
/// # Panics
/// - If `w` has a length different from `circuit.qubits()`.
/// - If no GPU adapter is available.
/// - If `config.require_hardware_gpu` is set, and only a software GPU adapter is available.
#[cfg(feature = "gpu")]
pub fn simulate_circuit_gpu(w: &BitString, circuit: &Circuit, config: &Config) -> Complex<f64> {
    let circuit_decomposed = decompose(circuit);
    let w_len = w.len();
    let n = circuit_decomposed.qubits();
    assert_eq!(
        n.try_into(),
        Ok(w_len),
        "Basis state with length {w_len} does not match circuit with {n} qubits"
    );

    let gpu = get_gpu(config);
    let max_batch_size_log2 = gpu.max_batch_size_log2(n, config.gpu_memory_budget);
    let circuit_planned = plan(&circuit_decomposed, 0, max_batch_size_log2);
    if config.debug_info {
        log_debug_info(format_args!(
            "GPU: 2^{} batches of up to 2^{} states",
            circuit_planned.sequential_gates(),
            circuit_planned.fork_gates(),
        ));
    }
    let path_len = circuit_planned.sequential_gates();

    let mut path = vec![false; path_len];
    let mut w_coeff = Complex::ZERO;
    let mut g = GpuSimulator::new(gpu, &circuit_planned, w);
    let mut done = false;
    while !done {
        w_coeff += g.run(&path);
        done = increment_path(&mut path);
    }
    w_coeff
}

/// Compute the coefficient of the given basis state, `w`,
/// after `circuit` has been applied to the zero state.
///
/// This implementation utilizes both the CPU and GPU in parallel.
///
/// # Panics
/// - If `w` has a length different from `circuit.qubits()`.
/// - If no GPU adapter is available.
/// - If `config.require_hardware_gpu` is set, and only a software GPU adapter is available.
#[cfg(feature = "gpu")]
pub fn simulate_circuit_hybrid(w: &BitString, circuit: &Circuit, config: &Config) -> Complex<f64> {
    let circuit_decomposed = decompose(circuit);
    let w_len = w.len();
    let n = circuit_decomposed.qubits();
    let t = circuit_decomposed.p_gates();
    assert_eq!(
        n.try_into(),
        Ok(w_len),
        "Basis state with length {w_len} does not match circuit with {n} qubits"
    );

    let gpu = get_gpu(config);

    // The calling thread drives the GPU, and so counts towards the maximum too.
    let threads = min(
        pool_threads(config.max_threads, 1),
        2usize.saturating_pow(t.try_into().unwrap_or(u32::MAX)),
    );
    let threads_log2 = threads
        .next_power_of_two()
        .ilog2()
        .try_into()
        .unwrap_or(usize::MAX);

    let max_batch_size_log2 = min(
        max_batch_size_log2_cpu(threads * run_cpu_bytes_per_state(w_len), config),
        gpu.max_batch_size_log2(n, config.gpu_memory_budget),
    );
    // Hint that there should be at least one batch per thread.
    let circuit_planned = plan(&circuit_decomposed, threads_log2, max_batch_size_log2);
    if config.debug_info {
        log_debug_info(format_args!(
            "Hybrid: GPU + {threads} CPU threads, 2^{} batches of up to 2^{} states",
            circuit_planned.sequential_gates(),
            circuit_planned.fork_gates(),
        ));
    }
    let path_len = circuit_planned.sequential_gates();

    let mut gpu_sim = GpuSimulator::new(gpu, &circuit_planned, w);

    let mut w_coeff_local = Complex::<f64>::ZERO;
    let next_path = Mutex::new(vec![false; path_len]);
    let w_coeff = Mutex::new(Complex::<f64>::ZERO);
    let done = AtomicBool::new(false);

    rayon::in_place_scope(|s| {
        for _ in 0..threads {
            s.spawn(|_| {
                let mut w_coeff_local = Complex::ZERO;
                loop {
                    let mut next_path_locked = next_path.lock().unwrap();
                    if done.load(Ordering::SeqCst) {
                        break;
                    }
                    let path = next_path_locked.clone();
                    done.store(increment_path(&mut *next_path_locked), Ordering::SeqCst);
                    drop(next_path_locked);

                    w_coeff_local += run_cpu(w, &circuit_planned, &path);
                }

                *w_coeff.lock().unwrap() += w_coeff_local;
            });
        }

        loop {
            let mut next_path_locked = next_path.lock().unwrap();
            if done.load(Ordering::SeqCst) {
                break;
            }
            let path = next_path_locked.clone();
            done.store(increment_path(&mut *next_path_locked), Ordering::SeqCst);
            drop(next_path_locked);

            w_coeff_local += gpu_sim.run(&path);
        }
    });

    w_coeff_local + w_coeff.into_inner().unwrap()
}

/// The number of threads to use from the current thread pool,
/// when `reserved` threads outside of the pool also take part in the simulation.
fn pool_threads(max_threads: MaxThreads, reserved: usize) -> usize {
    let available = rayon::current_num_threads();
    match max_threads {
        MaxThreads::Auto => available,
        MaxThreads::Count(count) => min(count.get().saturating_sub(reserved), available),
    }
}

/// The log2 (rounded down) of the largest batch size that fits within the CPU memory budget,
/// where `bytes_per_state` is the combined usage of all CPU threads.
/// Returns 0 if there is none, and `usize::MAX` if `bytes_per_state` is 0, i.e. if there are no CPU threads.
///
/// Only allocations proportional to the batch size are considered, as the rest are negligible.
fn max_batch_size_log2_cpu(bytes_per_state: usize, config: &Config) -> usize {
    // Allocations can't exceed isize::MAX, which matters on 32-bit platforms.
    let budget = min(
        config.cpu_memory_budget.try_into().unwrap_or(usize::MAX),
        isize::MAX.unsigned_abs(),
    );
    match budget.checked_div(bytes_per_state) {
        Some(max_states) => max(max_states, 1)
            .ilog2()
            .try_into()
            .expect("max_batch_size_log2 does not fit into usize"),
        None => usize::MAX,
    }
}

/// The number of bytes allocated for each state in the batch by [`run_cpu`].
fn run_cpu_bytes_per_state(n: usize) -> usize {
    let xs = BitStringArray::bytes_per_string(n);
    let x_coeffs = size_of::<Complex<f64>>();
    xs + x_coeffs + ExtendedTableau::bytes_per_state()
}

fn run_cpu(w: &BitString, circuit: &CircuitPlanned, path: &[bool]) -> Complex<f64> {
    use GatePlanned::*;

    let n: usize = circuit.qubits().try_into().expect(N_TOO_LARGE);
    let batch_size_log2 = circuit.fork_gates();
    let mut xs = BitStringArray::new(n, 1 << batch_size_log2);
    let mut x_coeffs = vec![Complex::ONE];
    let mut g = ExtendedTableau::zero(n, batch_size_log2);
    let mut path_index = 0;
    for &gate in circuit.gates() {
        match gate {
            X(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    xs.flip(i, a);
                }
                g.apply_x_gate(a);
            }
            Y(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) {
                        x_coeffs[i] *= -Complex::I;
                    } else {
                        x_coeffs[i] *= Complex::I;
                    }
                    xs.flip(i, a);
                }
                g.apply_y_gate(a);
            }
            Z(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) {
                        x_coeffs[i] *= -Complex::ONE;
                    }
                }
                g.apply_z_gate(a);
            }
            S(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) {
                        x_coeffs[i] *= Complex::I;
                    }
                }
                g.apply_s_gate(a);
            }
            Sdg(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) {
                        x_coeffs[i] *= -Complex::I;
                    }
                }
                g.apply_sdg_gate(a);
            }
            Cnot(a, b) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                let b: usize = b.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) {
                        xs.flip(i, b);
                    }
                }
                g.apply_cnot_gate(a, b);
            }
            Cz(a, b) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                let b: usize = b.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    if xs.get(i, a) && xs.get(i, b) {
                        x_coeffs[i] *= -Complex::ONE;
                    }
                }
                g.apply_cz_gate(a, b);
            }
            H(a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                let contained_states = g.contained_states();
                let (r, signs) = g.coeff_ratios_flipped_bit(&xs, a);
                for i in 0..contained_states {
                    let r = if r != Complex::ZERO && signs[i] {
                        -r
                    } else {
                        r
                    };
                    if r != -Complex::ONE {
                        x_coeffs[i] *= (r + 1.0) / SQRT_2;
                        xs.unset(i, a);
                    } else {
                        if xs.get(i, a) {
                            x_coeffs[i] *= -2.0 / SQRT_2;
                        } else {
                            x_coeffs[i] *= 2.0 / SQRT_2;
                        }
                        xs.set(i, a);
                    }
                }
                g.apply_h_gate(a);
            }

            PizSequential(ci, cz, a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                if path[path_index] {
                    for i in 0..g.contained_states() {
                        if xs.get(i, a) {
                            x_coeffs[i] *= -Complex::ONE;
                        }
                        x_coeffs[i] *= cz;
                    }
                    g.apply_z_gate(a);
                } else {
                    for i in 0..g.contained_states() {
                        x_coeffs[i] *= ci;
                    }
                }
                path_index += 1;
            }
            PizFork(ci, cz, a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                let contained_states = g.contained_states();
                g.fork_apply_z_gate(a);
                for i in 0..contained_states {
                    let index_i = i;
                    let index_z = i + contained_states;
                    xs.copy_within(index_i, index_z);
                    x_coeffs.push(x_coeffs[index_i]);

                    x_coeffs[index_i] *= ci;

                    if xs.get(index_z, a) {
                        x_coeffs[index_z] *= -Complex::ONE;
                    }
                    x_coeffs[index_z] *= cz;
                }
            }
            PizDeduplicate(0, ci, cz, a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for i in 0..g.contained_states() {
                    let mut z_coeff = x_coeffs[i];
                    if xs.get(i, a) {
                        z_coeff *= -Complex::ONE;
                    }
                    x_coeffs[i] = ci * x_coeffs[i] + cz * z_coeff;
                }
            }
            PizDeduplicate(c, ci, cz, a) => {
                let a: usize = a.try_into().expect(INDEX_TOO_LARGE);
                for (i1, i2) in xor_pairs(g.contained_states(), c) {
                    let mut z_coeff1 = x_coeffs[i2];
                    let mut z_coeff2 = x_coeffs[i1];
                    if xs.get(i2, a) {
                        z_coeff1 *= -Complex::ONE;
                    }
                    if xs.get(i1, a) {
                        z_coeff2 *= -Complex::ONE;
                    }
                    if !xs.equal_within(i1, i2) {
                        z_coeff1 *= g.coeff_ratio(&xs.slice_string(i2), &xs.slice_string(i1), i1);
                        z_coeff2 *= g.coeff_ratio(&xs.slice_string(i1), &xs.slice_string(i2), i2);
                    }
                    x_coeffs[i1] = ci * x_coeffs[i1] + cz * z_coeff1;
                    x_coeffs[i2] = ci * x_coeffs[i2] + cz * z_coeff2;
                }
            }
        }
    }

    let mut w_coeff = Complex::ZERO;
    let contained_states = g.contained_states();
    let rs = g.coeff_ratios(&xs, &w.slice());
    for i in 0..contained_states {
        w_coeff += x_coeffs[i] * rs[i];
    }
    w_coeff
}

/// Mutate the given path to the next one.
/// Returns true if this results in the all-false path.
fn increment_path(path: &mut Vec<bool>) -> bool {
    for e in path {
        *e = !*e;
        if *e {
            return false;
        }
    }
    true
}

/// Iterate over all pairs `(i, i ^ c)` of indices into an array of length `len` (a power of two),
/// such that every index occurs in exactly one pair.
///
/// # Panics
/// In debug mode if `c == 0`.
fn xor_pairs(len: usize, c: usize) -> impl Iterator<Item = (usize, usize)> {
    debug_assert_ne!(c, 0);
    let low_mask = c.isolate_lowest_one() - 1;
    (0..(len / 2)).map(move |m| {
        let high_bits = (m & !low_mask) << 1;
        let low_bits = m & low_mask;
        let i = high_bits | low_bits;
        (i, i ^ c)
    })
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_max_batch_size_log2_cpu() {
        // 2 bytes for the basis state, and 16 for each of the 2 coefficients.
        assert_eq!(run_cpu_bytes_per_state(10), 34);
        for (cpu_memory_budget, expected) in [(0, 0), (34 * 1024 - 1, 9), (34 * 1024, 10)] {
            let config = Config {
                cpu_memory_budget,
                ..Config::default()
            };
            assert_eq!(max_batch_size_log2_cpu(34, &config), expected);
            assert_eq!(max_batch_size_log2_cpu(0, &config), usize::MAX);
        }
    }

    #[test]
    fn test_pool_threads() {
        let count = |n: usize| MaxThreads::Count(n.try_into().unwrap());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(pool_threads(MaxThreads::Auto, 0), 4);
            assert_eq!(pool_threads(MaxThreads::Auto, 1), 4);
            assert_eq!(pool_threads(count(3), 0), 3);
            assert_eq!(pool_threads(count(3), 1), 2);
            assert_eq!(pool_threads(count(1), 1), 0);
            assert_eq!(pool_threads(count(100), 0), 4);
            assert_eq!(pool_threads(count(100), 1), 4);
        });
    }

    #[test]
    fn test_xor_pairs2() {
        let len = 1 << 7;
        let mut seen = vec![false; len];
        let c = 0b0110100;
        for (i1, i2) in xor_pairs(len, c) {
            assert_eq!(i1, i2 ^ c);
            assert!(!seen[i1]);
            assert!(!seen[i2]);
            seen[i1] = true;
            seen[i2] = true;
        }
        assert_eq!(seen, vec![true; len]);
    }
    #[test]
    fn test_xor_pairs3() {
        let len = 1 << 4;
        let mut seen = vec![false; len];
        let c = 0b1011;
        for (i1, i2) in xor_pairs(len, c) {
            assert_eq!(i1, i2 ^ c);
            assert!(!seen[i1]);
            assert!(!seen[i2]);
            seen[i1] = true;
            seen[i2] = true;
        }
        assert_eq!(seen, vec![true; len]);
    }
}
