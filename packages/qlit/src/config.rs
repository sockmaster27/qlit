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

    /// The maximum total size of the stabilizer tableaus, in bytes.
    /// Defaults to 256 MiB.
    ///
    /// Each thread taking part in the simulation has its own tableau, which all share this budget.
    /// Other allocations, such as the basis states and coefficients of each branch
    /// and any buffers on the GPU, are not included, so the total memory usage will be higher.
    ///
    /// This determines how many branches of the simulation are processed together in a batch,
    /// so a larger budget allows for reusing more work between them.
    ///
    /// If the budget is too small for even the smallest possible batch, that batch size is used regardless.
    pub memory_budget: u64,

    /// Whether to panic if the only GPU adapter available is a software implementation
    /// running on the CPU (e.g. llvmpipe or WARP), rather than silently falling back to it.
    pub require_hardware_gpu: bool,

    /// Whether to write debug info to stderr,
    /// such as the number of threads and the GPU adapter in use.
    pub debug_info: bool,
}
impl Default for Config {
    fn default() -> Self {
        Config {
            max_threads: MaxThreads::default(),
            memory_budget: 256 << 20,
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
