use std::num::NonZeroUsize;

/// Options controlling how a simulation is run.
///
/// ```
/// use qlit::Config;
///
/// let config = Config {
///     debug_info: true,
///     ..Config::default()
/// };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// The maximum number of CPU threads to run the simulation on.
    pub max_threads: MaxThreads,

    /// An approximate upper bound to indicate how much memory the CPU simulator is allowed to allocate, in bytes.
    /// This is shared between all CPU threads, and has no effect when simulating exclusively on the GPU.
    /// Defaults to 1 GiB.
    pub cpu_memory_budget: u64,

    /// An approximate upper bound to indicate how much GPU memory the GPU simulator is allowed to allocate, in bytes.
    /// With a dedicated GPU, this is an upper bound on both the GPU memory and the CPU memory used by the GPU simulator, each counted separately.
    /// Defaults to 1 GiB.
    pub gpu_memory_budget: u64,

    /// Whether to panic if the only GPU adapter available is a software implementation
    /// running on the CPU (e.g. llvmpipe or WARP), rather than silently falling back to it.
    ///
    /// This functions on a best-effort basis, rejecting only drivers known to be software implementations.
    pub require_hardware_gpu: bool,

    /// Whether to write debug info to stderr,
    /// such as the number of threads and the GPU adapter in use.
    pub debug_info: bool,
}
impl Default for Config {
    fn default() -> Self {
        Config {
            max_threads: MaxThreads::default(),
            cpu_memory_budget: 1 << 30,
            gpu_memory_budget: 1 << 30,
            require_hardware_gpu: false,
            debug_info: false,
        }
    }
}

/// The maximum number of threads to run a simulation on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaxThreads {
    /// Automatically determine the appropriate number of threads.
    #[default]
    Auto,
    /// Use at most this many threads.
    Count(NonZeroUsize),
}
