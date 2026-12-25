mod bitstring;
mod circuit;
mod config;
mod decompose;
mod plan;
mod simulate;
#[cfg(feature = "gpu")]
mod simulate_gpu;
mod tableau;
mod tableau_plan;
mod utils;

pub use bitstring::BitString;
pub use circuit::{Circuit, CircuitCreationError, Gate};
pub use config::{Config, MaxThreads};

pub use simulate::simulate_circuit;
#[cfg(feature = "gpu")]
pub use simulate::simulate_circuit_gpu;
#[cfg(feature = "gpu")]
pub use simulate::simulate_circuit_hybrid;

/// Initialize all global resources.
///
/// This will happen automatically the first time it's needed,
/// but this can be called to pre-empt that work at a more appropriate time.
pub fn initialize_global() {
    #[cfg(feature = "gpu")]
    simulate_gpu::initialize_gpu();
}
