use std::{
    cmp::{max, min},
    mem,
    num::NonZero,
    ops::Range,
    sync::{OnceLock, mpsc},
};

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::{
    BitString,
    config::Config,
    plan::{CircuitPlanned, GatePlanned},
    tableau::ExtendedTableau,
    utils::{INDEX_TOO_LARGE, log_debug_info},
};

type BitBlock = u32;
const BLOCK_SIZE_BYTES: u64 = size_of::<BitBlock>() as u64;
const BLOCK_SIZE: u32 = (BLOCK_SIZE_BYTES * 8) as u32;

const WORKGROUP_SIZE: u32 = 64;
const U32_SIZE: u64 = size_of::<u32>() as u64;
const COMPLEX_SIZE: u64 = 2 * size_of::<f32>() as u64;
/// The number of storage buffers used by each pipeline.
const MAX_STORAGE_BUFFERS: u32 = 3;
/// The parameters of each step must start at a multiple of this many u32s.
/// 256 bytes is the strictest alignment that a device may require.
const PARAMS_ALIGNMENT: usize = 256 / size_of::<u32>();
/// Submit the pending steps once their parameters take up this many u32s.
const MAX_PENDING_PARAMS: usize = (1 << 16) / size_of::<u32>();

/// Initialize the global GPU context.
///
/// This will happen automatically the first time it's needed,
/// but this can be called to pre-empt that work at a more appropriate time.
pub fn initialize_gpu() {
    get_or_init_gpu();
}
fn get_or_init_gpu() -> &'static GpuContext {
    GPU_CONTEXT.get_or_init(|| pollster::block_on(GpuContext::new()))
}

/// Get the global GPU context, checked and logged according to `config`.
///
/// # Panics
/// If `config.require_hardware_gpu` is set, and only a software GPU adapter is available.
fn get_gpu(config: &Config) -> &'static GpuContext {
    let gpu = get_or_init_gpu();
    let info = &gpu.adapter_info;
    if config.debug_info {
        log_debug_info(format_args!("{info:?}"));
    }
    assert!(
        !config.require_hardware_gpu || info.device_type != wgpu::DeviceType::Cpu,
        "A hardware GPU is required, but only a software adapter is available: {}",
        info.name
    );
    gpu
}

/// Whether the adapter is capable of running the simulator's shaders.
///
/// This has to be checked explicitly, as [`wgpu::Instance::request_adapter`] may prefer
/// an old GPU without support for compute shaders over a working software adapter.
fn is_supported(adapter: &wgpu::Adapter) -> bool {
    adapter
        .get_downlevel_capabilities()
        .flags
        .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        && adapter.limits().max_storage_buffers_per_shader_stage >= MAX_STORAGE_BUFFERS
}

/// The order in which to prefer adapters, lowest first.
/// This is the same as that of [`wgpu::PowerPreference::HighPerformance`].
fn device_type_order(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::VirtualGpu => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

/// The global GPU context.
/// Includes the initialized device, compiled shaders, etc.
static GPU_CONTEXT: OnceLock<GpuContext> = OnceLock::new();
struct GpuContext {
    adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,

    /// The inputs of every pipeline: `ws`, `w_coeffs` and `params`.
    bind_group_layout: wgpu::BindGroupLayout,

    apply_gates_pipeline: wgpu::ComputePipeline,
    fork_apply_piz_gate_pipeline: wgpu::ComputePipeline,
    dedup_apply_piz_gate_c_zero_pipeline: wgpu::ComputePipeline,
    dedup_apply_piz_gate_pipeline: wgpu::ComputePipeline,
    update_before_h_pipeline: wgpu::ComputePipeline,
    compute_output_pipeline: wgpu::ComputePipeline,
}
impl GpuContext {
    async fn new() -> GpuContext {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .into_iter()
            .filter(is_supported)
            .min_by_key(|adapter| device_type_order(adapter.get_info().device_type))
            .expect("No supported GPU adapter found");
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: Default::default(),
                required_limits: adapter.limits(),
                default_queue: Default::default(),
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            })
            .await
            .unwrap();

        let shader_module = device.create_shader_module(wgpu::include_wgsl!("simulate_gpu.wgsl"));

        let storage_buffer = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                // ws
                storage_buffer(0, false),
                // w_coeffs
                storage_buffer(1, false),
                // params
                storage_buffer(2, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(entry_point),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            })
        };

        GpuContext {
            adapter_info: adapter.get_info(),

            apply_gates_pipeline: pipeline("apply_gates"),
            fork_apply_piz_gate_pipeline: pipeline("fork_apply_piz_gate"),
            dedup_apply_piz_gate_c_zero_pipeline: pipeline("dedup_apply_piz_gate_c_zero"),
            dedup_apply_piz_gate_pipeline: pipeline("dedup_apply_piz_gate"),
            update_before_h_pipeline: pipeline("update_before_h"),
            compute_output_pipeline: pipeline("compute_output"),

            bind_group_layout,
            device,
            queue,
        }
    }
}

/// Simulates a circuit by keeping a large batch of states in GPU memory, and updating all of them in parallel.
///
/// The work is divided like this:
/// - The GPU holds the states, i.e. a basis state and its coefficient for each (`ws` and `w_coeffs`).
/// - The CPU holds the tableau, which is shared by all the states.
///
/// The CPU goes through the circuit gate by gate, updating the tableau as it goes,
/// and writing down a list of steps for the GPU to perform on the states.
/// A [`Step`] is one of the entry points in `simulate_gpu.wgsl`, along with all the [`Params`] it needs.
/// Once in a while, the steps written down so far are submitted to the GPU, which performs them in order.
pub struct GpuSimulator<'a> {
    gpu: &'static GpuContext,
    circuit: &'a CircuitPlanned,
    /// The basis state to compute the coefficient of, with one element per qubit.
    w_target: Vec<u32>,

    tableau: ExtendedTableau,
    /// Gates that have been applied to the tableau, but not yet written down as a step.
    /// Consecutive gates are gathered here, so they can be applied to the states in a single step.
    gates: Vec<u32>,

    /// The steps that have not yet been submitted to the GPU.
    steps: Vec<Step>,
    /// The encoded parameters of all of `steps`.
    params: Vec<u32>,

    ws_buf: wgpu::Buffer,
    w_coeffs_buf: wgpu::Buffer,
    /// Used for reading `w_coeffs` back to the CPU.
    read_buf: wgpu::Buffer,
}
struct Step {
    pipeline: &'static wgpu::ComputePipeline,
    workgroups: u32,
    /// The range of [`GpuSimulator::params`] holding the parameters of this step.
    params: Range<usize>,
}
/// The parameters of a single step, see `Params` in the shader.
#[derive(Default)]
struct Params {
    qubit: u32,
    ci: Complex<f64>,
    cz: Complex<f64>,
    c: u32,
    ratio: Complex<f64>,
    c_mask: u32,
    gate_count: u32,
    data: Vec<u32>,
}
impl<'a> GpuSimulator<'a> {
    /// The log2 (rounded down) of the largest batch size supported by the GPU,
    /// which fits within `config.gpu_memory_budget`.
    pub fn max_batch_size_log2(n: u32, config: &Config) -> usize {
        let limits = get_or_init_gpu().device.limits();
        let max_buffer_size = min(
            limits.max_buffer_size,
            limits.max_storage_buffer_binding_size,
        );
        let max_states = min(
            max_buffer_size / max(w_size(n), COMPLEX_SIZE),
            u64::from(limits.max_compute_workgroups_per_dimension) * u64::from(WORKGROUP_SIZE),
        );
        let max_states = min(
            max_states,
            Self::max_states_in_gpu_memory(n, config.gpu_memory_budget),
        );
        // The number of states must fit in a u32.
        min(max(max_states, 1).ilog2(), 31)
            .try_into()
            .expect("max_batch_size_log2 does not fit into usize")
    }

    /// The largest number of states for which the buffers in GPU memory fit within `budget` bytes.
    ///
    /// The simulator's allocations in CPU memory roughly mirror a subset of these buffers,
    /// so `budget` serves as an approximate upper bound on those as well.
    ///
    /// This leaves out the parameters of the steps, which are short-lived.
    fn max_states_in_gpu_memory(n: u32, budget: u64) -> u64 {
        budget / (w_size(n) + COMPLEX_SIZE)
    }

    /// Create a new simulator running on the global GPU context, checked and logged according to `config`.
    ///
    /// # Panics
    /// If `config.require_hardware_gpu` is set, and only a software GPU adapter is available.
    pub fn new(circuit: &'a CircuitPlanned, w: &BitString, config: &Config) -> Self {
        let n = circuit.qubits();
        let max_states: u64 = 1 << circuit.fork_gates();

        let gpu = get_gpu(config);
        let buffer = |label, size, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as Usage;
        Self {
            gpu,
            circuit,
            w_target: w.iter().map(u32::from).collect(),

            tableau: ExtendedTableau::zero(index(n), circuit.fork_gates()),
            gates: Vec::new(),

            steps: Vec::new(),
            params: Vec::new(),

            ws_buf: buffer(
                "ws",
                w_size(n) * max_states,
                Usage::STORAGE | Usage::COPY_DST,
            ),
            w_coeffs_buf: buffer(
                "w_coeffs",
                COMPLEX_SIZE * max_states,
                Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            ),
            read_buf: buffer(
                "read",
                COMPLEX_SIZE * max_states,
                Usage::MAP_READ | Usage::COPY_DST,
            ),
        }
    }

    pub fn run(&mut self, path: &[bool]) -> Complex<f64> {
        use GatePlanned::*;

        self.zero();
        // The part of the coefficients that is the same for all states.
        let mut shared_coeff = Complex::<f64>::ONE;
        let mut path = path.iter();
        for &gate in self.circuit.gates() {
            match gate {
                Cnot(a, b) => {
                    self.tableau.apply_cnot_gate(index(a), index(b));
                    self.gates.extend([0, a, b]);
                }
                Cz(a, b) => {
                    self.tableau.apply_cz_gate(index(a), index(b));
                    self.gates.extend([1, a, b]);
                }
                X(a) => {
                    self.tableau.apply_x_gate(index(a));
                    self.gates.extend([2, a, 0]);
                }
                Y(a) => {
                    self.tableau.apply_y_gate(index(a));
                    self.gates.extend([3, a, 0]);
                }
                Z(a) => self.apply_z_gate(a),
                S(a) => {
                    self.tableau.apply_s_gate(index(a));
                    self.gates.extend([5, a, 0]);
                }
                Sdg(a) => {
                    self.tableau.apply_sdg_gate(index(a));
                    self.gates.extend([6, a, 0]);
                }
                PizSequential(ci, cz, a) => {
                    if *path.next().expect("path is too short") {
                        self.apply_z_gate(a);
                        shared_coeff *= cz;
                    } else {
                        shared_coeff *= ci;
                    }
                }
                H(a) => {
                    self.finish_gates();
                    self.update_before_h(a);
                    self.tableau.apply_h_gate(index(a));
                }
                PizFork(ci, cz, a) => {
                    self.finish_gates();
                    self.fork_apply_piz_gate(ci, cz, a);
                }
                PizDeduplicate(c, ci, cz, a) => {
                    self.finish_gates();
                    self.dedup_apply_piz_gate(c, ci, cz, a);
                }
            }
        }
        self.finish_gates();
        self.compute_output();
        self.submit();

        shared_coeff * self.sum_w_coeffs()
    }

    /// Reset to a single state, being the zero state.
    fn zero(&mut self) {
        self.tableau.reset_zero();
        let queue = &self.gpu.queue;
        queue.write_buffer(
            &self.ws_buf,
            0,
            &vec![0; w_size(self.circuit.qubits()) as usize],
        );
        queue.write_buffer(
            &self.w_coeffs_buf,
            0,
            &encode(&encode_complex(Complex::ONE)),
        );
    }

    fn apply_z_gate(&mut self, a: u32) {
        self.tableau.apply_z_gate(index(a));
        self.gates.extend([4, a, 0]);
    }

    /// Write down the gates gathered so far as a step.
    fn finish_gates(&mut self) {
        if self.gates.is_empty() {
            return;
        }
        let gates = mem::take(&mut self.gates);
        self.add_step(
            &self.gpu.apply_gates_pipeline,
            Params {
                gate_count: (gates.len() / 3) as u32,
                data: gates,
                ..Default::default()
            },
        );
    }

    /// Update the states in preparation for applying an H gate to the a'th qubit.
    fn update_before_h(&mut self, a: u32) {
        // If there is no such row, all the ratios are zero.
        let row = self.tableau.flipped_bit_row(index(a));
        let (ratio, c_mask, z) = row.map_or_else(Default::default, |r| (r.ratio, r.c_mask, r.z));
        self.add_step(
            &self.gpu.update_before_h_pipeline,
            Params {
                qubit: a,
                ratio,
                c_mask,
                data: z,
                ..Default::default()
            },
        );
    }

    fn fork_apply_piz_gate(&mut self, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        self.add_step(
            &self.gpu.fork_apply_piz_gate_pipeline,
            Params {
                qubit: a,
                ci,
                cz,
                ..Default::default()
            },
        );
        self.tableau.fork_apply_z_gate(index(a));
    }

    fn dedup_apply_piz_gate(&mut self, c: usize, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        let (pipeline, data) = if c == 0 {
            (&self.gpu.dedup_apply_piz_gate_c_zero_pipeline, Vec::new())
        } else {
            (
                &self.gpu.dedup_apply_piz_gate_pipeline,
                self.encode_tableau(),
            )
        };
        self.add_step(
            pipeline,
            Params {
                qubit: a,
                ci,
                cz,
                c: c as u32,
                data,
                ..Default::default()
            },
        );
    }

    /// Replace `w_coeffs` with the contribution of each state to the final result.
    fn compute_output(&mut self) {
        let mut data = self.encode_tableau();
        data.extend(&self.w_target);
        self.add_step(
            &self.gpu.compute_output_pipeline,
            Params {
                data,
                ..Default::default()
            },
        );
    }

    /// Bring the tableau into RREF, and get its pivots followed by the tableau itself.
    fn encode_tableau(&mut self) -> Vec<u32> {
        let (blocks, mut pivots) = self.tableau.serialize_rref();
        pivots.extend(blocks);
        pivots
    }

    /// Write down a step to be performed on all the current states.
    fn add_step(&mut self, pipeline: &'static wgpu::ComputePipeline, params: Params) {
        let start = self.params.len();
        self.params
            .extend([self.circuit.qubits(), self.tableau.c_cols() as u32]);
        params.encode(&mut self.params);
        let end = self.params.len().next_multiple_of(PARAMS_ALIGNMENT);
        self.params.resize(end, 0);

        let states = self.tableau.contained_states() as u32;
        self.steps.push(Step {
            pipeline,
            workgroups: states.div_ceil(WORKGROUP_SIZE),
            params: start..end,
        });

        // Get the GPU started on these steps, while the CPU continues writing down the next ones.
        if self.params.len() >= MAX_PENDING_PARAMS {
            self.submit();
        }
    }

    /// Send all the steps written down so far to the GPU.
    /// This doesn't wait for them to finish.
    fn submit(&mut self) {
        let device = &self.gpu.device;
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &encode(&self.params),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let mut encoder = device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for step in &self.steps {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gpu.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.ws_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.w_coeffs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_buf,
                            offset: step.params.start as u64 * U32_SIZE,
                            size: NonZero::new(step.params.len() as u64 * U32_SIZE),
                        }),
                    },
                ],
            });
            pass.set_pipeline(step.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(step.workgroups, 1, 1);
        }
        drop(pass);
        self.gpu.queue.submit([encoder.finish()]);

        self.steps.clear();
        self.params.clear();
    }

    /// Wait for the GPU to perform all submitted steps, and get the sum of `w_coeffs`.
    fn sum_w_coeffs(&self) -> Complex<f64> {
        let device = &self.gpu.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.w_coeffs_buf, 0, &self.read_buf, 0, None);
        self.gpu.queue.submit([encoder.finish()]);

        let (sender, receiver) = mpsc::channel();
        self.read_buf
            .map_async(wgpu::MapMode::Read, .., move |result| {
                // The receiver is only gone if the simulation has already panicked.
                let _ = sender.send(result);
            });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        receiver
            .recv()
            .unwrap()
            .expect("Failed to get output from GPU");

        let sum = {
            let w_coeffs = self
                .read_buf
                .get_mapped_range(..)
                .expect("failed to load output from GPU");
            bytes_to_complex(&w_coeffs).sum()
        };
        self.read_buf.unmap();
        sum
    }
}
impl Params {
    /// Append the parameters to `out`, in the order that they're declared in the shader.
    fn encode(self, out: &mut Vec<u32>) {
        out.push(self.qubit);
        out.extend(encode_complex(self.ci));
        out.extend(encode_complex(self.cz));
        out.push(self.c);
        out.extend(encode_complex(self.ratio));
        out.push(self.c_mask);
        out.push(self.gate_count);
        out.extend(self.data);
    }
}

/// Convert a qubit index to usize.
fn index(a: u32) -> usize {
    a.try_into().expect(INDEX_TOO_LARGE)
}

/// Get the size of a single basis state in GPU memory, in bytes.
fn w_size(n: u32) -> u64 {
    u64::from(n.div_ceil(BLOCK_SIZE)) * BLOCK_SIZE_BYTES
}

/// Encode a complex number as the WGSL struct `Complex`.
/// Note that the values are narrowed from f64 to f32 precision.
fn encode_complex(c: Complex<f64>) -> [u32; 2] {
    [c.re, c.im].map(|x| (x as f32).to_bits())
}
/// Get the bytes of the given values, using native endianness.
fn encode(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// Convert the contents of a slice of bytes into an iterator over Complex<f32> using native endianness.
/// Note that the returned values are additionally converted to Complex<f64> for convenience, but the underlying data is still f32 precision.
fn bytes_to_complex(bytes: &[u8]) -> impl Iterator<Item = Complex<f64>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    debug_assert_eq!(remainder.len(), 0);
    let (chunks, remainder) = chunks.as_chunks::<2>();
    debug_assert_eq!(remainder.len(), 0);
    chunks.iter().copied().map(|[re_b, im_b]| {
        Complex::new(
            f32::from_ne_bytes(re_b).into(),
            f32::from_ne_bytes(im_b).into(),
        )
    })
}
