use std::{
    cmp::{max, min},
    mem,
    num::NonZero,
    sync::{
        Arc, OnceLock,
        atomic::{self, AtomicBool},
    },
    thread,
};

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::{
    BitString,
    config::Config,
    plan::{CircuitPlanned, GatePlanned},
    tableau::ExtendedTableau,
    utils::{INDEX_TOO_LARGE, N_TOO_LARGE, log_debug_info},
};

type BitBlock = u32;
const BLOCK_SIZE_BYTES: u64 = size_of::<BitBlock>() as u64;
const BLOCK_SIZE: u32 = (BLOCK_SIZE_BYTES * 8) as u32;

const WORKGROUP_SIZE: u32 = 64;
const U32_SIZE: u64 = size_of::<u32>() as u64;
const COMPLEX_SIZE: u64 = 2 * size_of::<f32>() as u64;
/// The size of `PizParams` in the shader, in bytes.
const PIZ_PARAMS_SIZE: u64 = 48;
/// The largest number of storage buffers used by any one pipeline, which is that of `apply_gates`.
const MAX_STORAGE_BUFFERS: u32 = 7;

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

    global_bind_group_layout: wgpu::BindGroupLayout,
    update_before_h_bind_group_layout: wgpu::BindGroupLayout,
    fork_apply_piz_gate_bind_group_layout: wgpu::BindGroupLayout,
    dedup_apply_piz_gate_bind_group_layout: wgpu::BindGroupLayout,
    apply_gates_bind_group_layout: wgpu::BindGroupLayout,
    compute_output_bind_group_layout: wgpu::BindGroupLayout,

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

        let global_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Global"),
                entries: &[
                    // n
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // c_cols
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // ws
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // w_coeffs
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let update_before_h_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Update Before H"),
                entries: &[
                    // h_row
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let fork_apply_piz_gate_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Fork Apply Piz Gate"),
                entries: &[
                    // piz
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let dedup_apply_piz_gate_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Dedup Apply Piz Gate"),
                entries: &[
                    // piz
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // tableau
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // pivots
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let apply_gates_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Apply Gates"),
                entries: &[
                    // gates
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // qubit_params
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // initial_path_index
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // path
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // ci_params
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // cz_params
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let compute_output_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Compute Output"),
                entries: &[
                    // w_target
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // output
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // tableau
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // pivots
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: true,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let apply_gates_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Apply Gates"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&apply_gates_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let apply_gates_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Apply Gates"),
                layout: Some(&apply_gates_pipeline_layout),
                module: &shader_module,
                entry_point: Some("apply_gates"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let fork_apply_piz_gate_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Fork Apply Piz Gate"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&fork_apply_piz_gate_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let fork_apply_piz_gate_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Fork Apply Piz Gate"),
                layout: Some(&fork_apply_piz_gate_pipeline_layout),
                module: &shader_module,
                entry_point: Some("fork_apply_piz_gate"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let dedup_apply_piz_gate_c_zero_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Dedup Apply Piz Gate C Zero"),
                layout: Some(&fork_apply_piz_gate_pipeline_layout),
                module: &shader_module,
                entry_point: Some("dedup_apply_piz_gate_c_zero"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let dedup_apply_piz_gate_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Dedup Apply Piz Gate"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&dedup_apply_piz_gate_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let dedup_apply_piz_gate_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Dedup Apply Piz Gate"),
                layout: Some(&dedup_apply_piz_gate_pipeline_layout),
                module: &shader_module,
                entry_point: Some("dedup_apply_piz_gate"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let update_before_h_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Update Before H"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&update_before_h_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let update_before_h_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Update Before H"),
                layout: Some(&update_before_h_pipeline_layout),
                module: &shader_module,
                entry_point: Some("update_before_h"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        let compute_output_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Compute Output"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&compute_output_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let compute_output_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Compute Output"),
                layout: Some(&compute_output_pipeline_layout),
                module: &shader_module,
                entry_point: Some("compute_output"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        GpuContext {
            adapter_info: adapter.get_info(),
            device,
            queue,

            global_bind_group_layout,
            update_before_h_bind_group_layout,
            fork_apply_piz_gate_bind_group_layout,
            dedup_apply_piz_gate_bind_group_layout,
            apply_gates_bind_group_layout,
            compute_output_bind_group_layout,

            apply_gates_pipeline,
            fork_apply_piz_gate_pipeline,
            dedup_apply_piz_gate_c_zero_pipeline,
            dedup_apply_piz_gate_pipeline,
            update_before_h_pipeline,
            compute_output_pipeline,
        }
    }
}

pub struct GpuSimulator<'a> {
    circuit: &'a CircuitPlanned,

    gpu: &'static GpuContext,
    encoder: wgpu::CommandEncoder,

    max_c_cols: u32,

    /// The extended stabilizer tableau, which is only ever mutated here on the CPU.
    /// The parts of it needed by the GPU are uploaded (read-only) on demand.
    tableau: ExtendedTableau,

    /// The compute pass currently being recorded into `encoder`, if any.
    /// Must be ended before using `encoder` for anything else.
    pass: Option<wgpu::ComputePass<'static>>,

    params: ParamArena,
    /// The offset of the current number of c columns in `params`,
    /// or `None` if it hasn't been pushed since it last changed or `params` was last flushed.
    c_cols_offset: Option<u32>,

    ws_buf: wgpu::Buffer,
    w_coeffs_buf: wgpu::Buffer,
    global_bind_group: wgpu::BindGroup,

    path_buf: wgpu::Buffer,
    apply_gates_bind_group_index: usize,
    apply_gates_bind_groups: Vec<Option<wgpu::BindGroup>>,

    update_before_h_bind_group: wgpu::BindGroup,
    /// Shared between fork_apply_piz_gate and dedup_apply_piz_gate_c_zero.
    fork_apply_piz_gate_bind_group: wgpu::BindGroup,
    dedup_apply_piz_gate_bind_group: wgpu::BindGroup,

    output_buf: wgpu::Buffer,
    output_read_buf: wgpu::Buffer,
    compute_output_bind_group: wgpu::BindGroup,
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
    /// This leaves out the buffers describing the circuit, since those depend on how it's planned,
    /// as well as short-lived staging buffers.
    fn max_states_in_gpu_memory(n: u32, budget: u64) -> u64 {
        // The number of states must fit in a u32, which bounds the number of c columns.
        let params_buf = ParamArena::capacity(&get_or_init_gpu().device.limits(), n, u32::BITS);
        let w_target_buf = w_size(n);
        let fixed = params_buf + w_target_buf;

        let ws_buf = w_size(n);
        let w_coeffs_buf = COMPLEX_SIZE;
        let output_buf = COMPLEX_SIZE;
        let per_state = ws_buf + w_coeffs_buf + output_buf;

        budget.saturating_sub(fixed) / per_state
    }

    /// Create a new simulator running on the global GPU context, checked and logged according to `config`.
    ///
    /// # Panics
    /// If `config.require_hardware_gpu` is set, and only a software GPU adapter is available.
    pub fn new(circuit: &'a CircuitPlanned, w: &BitString, config: &Config) -> Self {
        let gpu = get_gpu(config);
        let n: u32 = circuit.qubits();
        let batch_size_log2 = circuit.fork_gates();
        let path_length: u32 = circuit
            .sequential_gates()
            .try_into()
            .expect("Number of non-clifford gates exceeds maximum supported by GPU simulator");
        debug_assert!(
            batch_size_log2 < 32,
            "batch_size_log2 must be strictly less than 32 to avoid overflow in max_batches"
        );
        let max_c_cols: u32 = batch_size_log2
            .try_into()
            .expect("batch_size_log2 exceeds maximum supported by GPU simulator");
        let max_batches: u32 = 1 << max_c_cols;
        let max_batches_u64: u64 = max_batches.into();

        let tableau = ExtendedTableau::zero(n.try_into().expect(N_TOO_LARGE), batch_size_log2);

        let encoder = gpu.device.create_command_encoder(&Default::default());

        let n_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("n"),
                contents: &n.to_ne_bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let params = ParamArena::new(gpu, n, max_c_cols);
        let ws_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ws"),
            size: w_size(n) * max_batches_u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let w_coeffs_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w_coeffs"),
            size: COMPLEX_SIZE * max_batches_u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let global_bind_group =
            Self::new_global_bind_group(gpu, &n_buf, &params, &ws_buf, &w_coeffs_buf);

        let path_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path"),
            // Buffers must not be zero-sized, so we allocate at least 1 block even if path_length is 0.
            size: U32_SIZE * max(1, path_length.into()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let apply_gates_bind_groups =
            Self::apply_gates_bind_groups(gpu, circuit, path_length, &path_buf);

        let update_before_h_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Update Before H Bind Group"),
            layout: &gpu.update_before_h_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params.binding(h_row_size(n)),
            }],
        });

        let fork_apply_piz_gate_bind_group =
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Fork Apply Piz Gate"),
                layout: &gpu.fork_apply_piz_gate_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.binding(PIZ_PARAMS_SIZE),
                }],
            });
        let dedup_apply_piz_gate_bind_group =
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Dedup Apply Piz Gate"),
                layout: &gpu.dedup_apply_piz_gate_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params.binding(PIZ_PARAMS_SIZE),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: params.binding(tableau_size(n, max_c_cols)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: params.binding(pivots_size(n)),
                    },
                ],
            });

        let w_target_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w_target"),
                contents: &encode_bitstring(w.iter()),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let output_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: COMPLEX_SIZE * max_batches_u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let output_read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output (Read)"),
            size: COMPLEX_SIZE * max_batches_u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let compute_output_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Compute Output"),
            layout: &gpu.compute_output_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: w_target_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params.binding(tableau_size(n, max_c_cols)),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params.binding(pivots_size(n)),
                },
            ],
        });

        Self {
            circuit,

            gpu,
            encoder,

            max_c_cols,

            tableau,

            pass: None,

            params,
            c_cols_offset: None,

            ws_buf,
            w_coeffs_buf,
            global_bind_group,

            path_buf,
            apply_gates_bind_group_index: 0,
            apply_gates_bind_groups,

            update_before_h_bind_group,
            fork_apply_piz_gate_bind_group,
            dedup_apply_piz_gate_bind_group,

            output_buf,
            output_read_buf,
            compute_output_bind_group,
        }
    }

    fn new_global_bind_group(
        gpu: &GpuContext,
        n_buf: &wgpu::Buffer,
        params: &ParamArena,
        ws_buf: &wgpu::Buffer,
        w_coeffs_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Global"),
            layout: &gpu.global_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: n_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.binding(U32_SIZE),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ws_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_coeffs_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn apply_gates_bind_groups(
        gpu: &GpuContext,
        circuit: &CircuitPlanned,
        path_length: u32,
        path_buf: &wgpu::Buffer,
    ) -> Vec<Option<wgpu::BindGroup>> {
        use GatePlanned::*;

        let mut bind_groups = Vec::new();

        let mut gates = Vec::new();
        let mut qubit_params = Vec::new();

        // The coefficients of every P gate on the path, indexed by path_index in the shader.
        let (mut ci_params, mut cz_params): (Vec<_>, Vec<_>) = circuit
            .gates()
            .iter()
            .filter_map(|&gate| match gate {
                PizSequential(ci, cz, _) => Some((ci, cz)),
                _ => None,
            })
            .take(path_length as usize)
            .unzip();
        // Buffers must not be zero-sized, so we allocate at least 1 element even if path_length is 0.
        if ci_params.is_empty() {
            ci_params.push(Complex::ZERO);
            cz_params.push(Complex::ZERO);
        }
        let ci_params_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ci_params"),
                contents: &encode_complex(ci_params),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let cz_params_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cz_params"),
                contents: &encode_complex(cz_params),
                usage: wgpu::BufferUsages::STORAGE,
            });

        fn commit_buffer(
            gpu: &GpuContext,
            gates: &mut Vec<u32>,
            qubit_params: &mut Vec<u32>,
            path_buf: &wgpu::Buffer,
            ci_params_buf: &wgpu::Buffer,
            cz_params_buf: &wgpu::Buffer,
            initial_path_index: u32,
            bind_groups: &mut Vec<Option<wgpu::BindGroup>>,
        ) {
            if gates.is_empty() {
                bind_groups.push(None);
                return;
            }

            let gates_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gates"),
                    contents: &encode_u32s(gates),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let qubit_params_buf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("qubit_params"),
                        contents: &encode_u32s(qubit_params),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
            let initial_path_index_buf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("initial_path_index"),
                        contents: &initial_path_index.to_ne_bytes(),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Apply Gates"),
                layout: &gpu.apply_gates_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: gates_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: qubit_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: initial_path_index_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: path_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: ci_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cz_params_buf.as_entire_binding(),
                    },
                ],
            });
            bind_groups.push(Some(bind_group));
            gates.clear();
            qubit_params.clear();
        }

        let mut initial_path_index = 0;
        let mut path_index: u32 = 0;
        for &gate in circuit.gates() {
            match gate {
                Cnot(a, b) => {
                    gates.push(0);
                    qubit_params.push(a);
                    qubit_params.push(b);
                }
                Cz(a, b) => {
                    gates.push(1);
                    qubit_params.push(a);
                    qubit_params.push(b);
                }
                X(a) => {
                    gates.push(2);
                    qubit_params.push(a);
                }
                Y(a) => {
                    gates.push(3);
                    qubit_params.push(a);
                }
                Z(a) => {
                    gates.push(4);
                    qubit_params.push(a);
                }
                S(a) => {
                    gates.push(5);
                    qubit_params.push(a);
                }
                Sdg(a) => {
                    gates.push(6);
                    qubit_params.push(a);
                }
                PizSequential(_, _, a) => {
                    gates.push(7);
                    qubit_params.push(a);
                    path_index += 1;
                }
                // These are dispatched separately, splitting the gates into segments.
                // The effect of H on ws and w_coeffs is handled by update_before_h.
                H(_) | PizFork(_, _, _) | PizDeduplicate(_, _, _, _) => {
                    commit_buffer(
                        gpu,
                        &mut gates,
                        &mut qubit_params,
                        path_buf,
                        &ci_params_buf,
                        &cz_params_buf,
                        initial_path_index,
                        &mut bind_groups,
                    );
                    initial_path_index = path_index;
                }
            }
        }
        commit_buffer(
            gpu,
            &mut gates,
            &mut qubit_params,
            path_buf,
            &ci_params_buf,
            &cz_params_buf,
            initial_path_index,
            &mut bind_groups,
        );
        bind_groups
    }

    pub fn run(&mut self, path: &[bool]) -> Complex<f64> {
        use GatePlanned::*;

        self.gpu
            .queue
            .write_buffer(&self.path_buf, 0, &encode_bitstring(path.iter().copied()));
        self.zero();
        let mut path_index = 0;
        for &gate in self.circuit.gates() {
            match gate {
                // The tableau is updated on the CPU right away,
                // while the effect on ws and w_coeffs is applied on the GPU in batches by dispatch_gates.
                X(a) => self.tableau.apply_x_gate(index(a)),
                Y(a) => self.tableau.apply_y_gate(index(a)),
                Z(a) => self.tableau.apply_z_gate(index(a)),
                S(a) => self.tableau.apply_s_gate(index(a)),
                Sdg(a) => self.tableau.apply_sdg_gate(index(a)),
                Cnot(a, b) => self.tableau.apply_cnot_gate(index(a), index(b)),
                Cz(a, b) => self.tableau.apply_cz_gate(index(a), index(b)),
                H(a) => {
                    self.dispatch_gates();
                    self.update_before_h(a);
                    self.tableau.apply_h_gate(index(a));
                    // Submit everything up to this point,
                    // to get the GPU started on it while the CPU continues working on the tableau.
                    self.submit_encoder();
                }
                PizSequential(_, _, a) => {
                    if path[path_index] {
                        self.tableau.apply_z_gate(index(a));
                    }
                    path_index += 1;
                }
                PizFork(ci, cz, a) => {
                    self.dispatch_gates();
                    self.fork_apply_piz_gate(ci, cz, a);
                }
                PizDeduplicate(0, ci, cz, a) => {
                    self.dispatch_gates();
                    self.dedup_apply_piz_gate_c_zero(ci, cz, a);
                }
                PizDeduplicate(c, ci, cz, a) => {
                    self.dispatch_gates();
                    self.dedup_apply_piz_gate(c, ci, cz, a);
                }
            }
        }
        self.dispatch_gates();
        self.compute_output();
        self.submit_encoder();

        let done1 = Arc::new(AtomicBool::new(false));
        let done2 = Arc::clone(&done1);
        let handle = thread::current();

        self.output_read_buf
            .map_async(wgpu::MapMode::Read, .., move |r| {
                r.expect("Failed to get output from GPU");

                done1.store(true, atomic::Ordering::Relaxed);
                handle.unpark();
            });
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        while !done2.load(atomic::Ordering::Acquire) {
            thread::park();
        }

        let res = {
            let output_data = &self
                .output_read_buf
                .get_mapped_range(..)
                .expect("failed to load output from GPU");
            bytes_to_complex(output_data).sum()
        };
        self.output_read_buf.unmap();

        res
    }

    fn zero(&mut self) {
        self.tableau.reset_zero();
        self.c_cols_offset = None;
        self.apply_gates_bind_group_index = 0;

        self.encoder.clear_buffer(&self.ws_buf, 0, None);
        self.gpu
            .queue
            .write_buffer(&self.w_coeffs_buf, 0, &encode_complex([Complex::ONE]));
    }

    fn dispatch_gates(&mut self) {
        // If there are no gates to apply, there is no bind group - dispatching an empty buffer will fail.
        if let Some(bind_group) =
            self.apply_gates_bind_groups[self.apply_gates_bind_group_index].clone()
        {
            self.reserve_params();
            self.dispatch(
                &self.gpu.apply_gates_pipeline,
                &bind_group,
                &[],
                self.contained_states(),
            );
        }
        self.apply_gates_bind_group_index += 1;
    }

    /// Record a dispatch of `pipeline` with at least `threads` threads.
    ///
    /// All dispatches between two submissions share a single compute pass, which still synchronizes them with each other.
    ///
    /// `offsets` are the offsets into `params` of the dynamic bindings of `bind_group`.
    /// To make sure that they're not invalidated, [`Self::reserve_params`] must be called before pushing them.
    fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        offsets: &[u32],
        threads: u32,
    ) {
        let c_cols = self.tableau.c_cols() as u32;
        let c_cols_offset = *self
            .c_cols_offset
            .get_or_insert_with(|| self.params.push(&c_cols.to_ne_bytes(), U32_SIZE));
        let pass = self.pass.get_or_insert_with(|| {
            self.encoder
                .begin_compute_pass(&Default::default())
                .forget_lifetime()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[c_cols_offset]);
        pass.set_bind_group(1, bind_group, offsets);
        pass.dispatch_workgroups(threads.div_ceil(WORKGROUP_SIZE), 1, 1);
    }

    /// Make sure that there's enough space in `params` for the parameters of any one dispatch,
    /// submitting the preceding dispatches if necessary.
    fn reserve_params(&mut self) {
        if !self.params.fits_dispatch() {
            self.submit_encoder();
        }
    }

    /// Submits everything in the current command encoder to the GPU and resets the encoder.
    fn submit_encoder(&mut self) {
        self.pass = None;
        self.params.flush(&self.gpu.queue);
        self.c_cols_offset = None;

        let new_encoder = self.gpu.device.create_command_encoder(&Default::default());
        let encoder = mem::replace(&mut self.encoder, new_encoder);
        self.gpu.queue.submit([encoder.finish()]);
    }

    /// Bring the CPU-side tableau into RREF and push it to `params` along with its pivots,
    /// returning their respective offsets.
    fn push_tableau(&mut self) -> (u32, u32) {
        let n = self.circuit.qubits();
        let (blocks, pivots) = self.tableau.serialize_rref();
        (
            self.params
                .push(&encode_u32s(&blocks), tableau_size(n, self.max_c_cols)),
            self.params.push(&encode_u32s(&pivots), pivots_size(n)),
        )
    }

    fn dedup_apply_piz_gate_c_zero(&mut self, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        self.reserve_params();
        let piz = self
            .params
            .push(&encode_piz_params(ci, cz, a, 0), PIZ_PARAMS_SIZE);
        self.dispatch(
            &self.gpu.dedup_apply_piz_gate_c_zero_pipeline,
            &self.fork_apply_piz_gate_bind_group.clone(),
            &[piz],
            self.contained_states(),
        );
    }

    fn dedup_apply_piz_gate(&mut self, c: usize, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        self.reserve_params();
        let piz = self
            .params
            .push(&encode_piz_params(ci, cz, a, c as u32), PIZ_PARAMS_SIZE);
        let (tableau, pivots) = self.push_tableau();
        self.dispatch(
            &self.gpu.dedup_apply_piz_gate_pipeline,
            &self.dedup_apply_piz_gate_bind_group.clone(),
            &[piz, tableau, pivots],
            // One thread per pair of states.
            self.contained_states() / 2,
        );
    }

    fn fork_apply_piz_gate(&mut self, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        debug_assert!(
            self.tableau.c_cols() < index(self.max_c_cols),
            "Cannot fork beyond max_c_cols"
        );

        self.reserve_params();
        let piz = self
            .params
            .push(&encode_piz_params(ci, cz, a, 0), PIZ_PARAMS_SIZE);
        self.dispatch(
            &self.gpu.fork_apply_piz_gate_pipeline,
            &self.fork_apply_piz_gate_bind_group.clone(),
            &[piz],
            self.contained_states(),
        );

        self.tableau.fork_apply_z_gate(index(a));
        self.c_cols_offset = None;
    }

    /// Update ws and w_coeffs in preparation for applying an H gate to the a'th qubit.
    ///
    /// Of the tableau, this only needs the single row with its pivot in the a'th column,
    /// so only what is needed from that row is uploaded to the GPU.
    fn update_before_h(&mut self, a: u32) {
        // See `HRow` in the shader.
        let mut h_row = a.to_ne_bytes().to_vec();
        match self.tableau.flipped_bit_row(index(a)) {
            Some(row) => {
                h_row.extend(encode_complex([row.ratio]));
                h_row.extend(row.c_mask.to_ne_bytes());
                h_row.extend(encode_u32s(&row.z));
            }
            // A zero ratio stays zero no matter the sign, so the remaining fields don't matter.
            None => h_row.extend(encode_complex([Complex::ZERO])),
        }

        self.reserve_params();
        let h_row = self.params.push(&h_row, h_row_size(self.circuit.qubits()));
        self.dispatch(
            &self.gpu.update_before_h_pipeline,
            &self.update_before_h_bind_group.clone(),
            &[h_row],
            self.contained_states(),
        );
    }

    fn compute_output(&mut self) {
        self.reserve_params();
        let (tableau, pivots) = self.push_tableau();
        self.dispatch(
            &self.gpu.compute_output_pipeline,
            &self.compute_output_bind_group.clone(),
            &[tableau, pivots],
            self.contained_states(),
        );

        // End the pass to be able to record the copy.
        self.pass = None;
        self.encoder
            .copy_buffer_to_buffer(&self.output_buf, 0, &self.output_read_buf, 0, None);
    }

    /// Get the number of states currently represented by the tableau.
    fn contained_states(&self) -> u32 {
        self.tableau.contained_states() as u32
    }
}

/// A GPU buffer holding the parameters that change between dispatches,
/// which are bound using dynamic offsets.
///
/// This allows all the parameters used by a submission to be uploaded at once,
/// without having to allocate any buffers or bind groups along the way.
struct ParamArena {
    buf: wgpu::Buffer,
    /// The contents to be uploaded by the next [`Self::flush`].
    data: Vec<u8>,
    alignment: u64,
    /// An upper bound on the space taken up by the parameters of a single dispatch.
    max_dispatch_size: u64,
}
impl ParamArena {
    /// The least capacity to allocate in bytes.
    /// Exceeding the capacity is not an error, but causes additional submissions.
    const MIN_CAPACITY: u64 = 1 << 18;

    fn new(gpu: &GpuContext, n: u32, max_c_cols: u32) -> Self {
        let limits = gpu.device.limits();
        Self {
            buf: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: Self::capacity(&limits, n, max_c_cols),
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            data: Vec::new(),
            alignment: Self::alignment(&limits),
            max_dispatch_size: Self::max_dispatch_size(&limits, n, max_c_cols),
        }
    }

    /// The size of the GPU buffer in bytes.
    fn capacity(limits: &wgpu::Limits, n: u32, max_c_cols: u32) -> u64 {
        max(
            Self::MIN_CAPACITY,
            Self::max_dispatch_size(limits, n, max_c_cols),
        )
    }

    fn max_dispatch_size(limits: &wgpu::Limits, n: u32, max_c_cols: u32) -> u64 {
        // No dispatch uses all of these at once.
        [
            U32_SIZE,
            PIZ_PARAMS_SIZE,
            h_row_size(n),
            tableau_size(n, max_c_cols),
            pivots_size(n),
        ]
        .into_iter()
        .map(|size| size.next_multiple_of(Self::alignment(limits)))
        .sum()
    }

    fn alignment(limits: &wgpu::Limits) -> u64 {
        max(
            limits.min_uniform_buffer_offset_alignment,
            limits.min_storage_buffer_offset_alignment,
        )
        .into()
    }

    /// Get a binding of `size` bytes, to be used with the offsets returned by [`Self::push`].
    fn binding(&self, size: u64) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buf,
            offset: 0,
            size: NonZero::new(size),
        })
    }

    /// Whether there's space left for the parameters of any one dispatch.
    fn fits_dispatch(&self) -> bool {
        self.data.len() as u64 + self.max_dispatch_size <= self.buf.size()
    }

    /// Add `data` for a binding of `size` bytes, returning its offset.
    /// The offset is only valid until the next [`Self::flush`].
    fn push(&mut self, data: &[u8], size: u64) -> u32 {
        debug_assert!(data.len() as u64 <= size);
        let offset = self.data.len();
        let end = (offset as u64 + size).next_multiple_of(self.alignment);
        debug_assert!(end <= self.buf.size());

        self.data.extend_from_slice(data);
        self.data.resize(end as usize, 0);
        offset as u32
    }

    /// Upload the pushed data, to be visible to the next submission, and make the space available for reuse.
    ///
    /// Writes and submissions happen in order, so this doesn't affect any preceding submissions.
    fn flush(&mut self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.buf, 0, &self.data);
        self.data.clear();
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

/// Get the size of `HRow` in the shader, in bytes.
fn h_row_size(n: u32) -> u64 {
    // qubit, ratio (2) and c_mask, followed by a z bit per qubit.
    U32_SIZE * 4 + w_size(n)
}

/// Get the block-length of the columns in the tableau.
fn column_block_length(n: u32) -> u32 {
    n.div_ceil(BLOCK_SIZE)
}
/// Get the size of the tableau in bytes, with room for `max_c_cols` c columns.
fn tableau_size(n: u32, max_c_cols: u32) -> u64 {
    u64::from(column_block_length(n) * (n + n + 1 + max_c_cols)) * BLOCK_SIZE_BYTES
}
/// Get the size of `pivots` in the shader, in bytes.
fn pivots_size(n: u32) -> u64 {
    U32_SIZE * u64::from(n)
}

/// Encode u32 values using native endianness.
fn encode_u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn encode_bitstring<T>(bits: T) -> Vec<u8>
where
    T: Iterator<Item = bool>,
{
    bits.map(|b| if b { 1u32 } else { 0u32 })
        .flat_map(|b| b.to_ne_bytes())
        .collect()
}

/// Encode complex values as a sequence of WGSL `Complex` structs (pairs of f32) using native endianness.
/// Note that the values are narrowed from f64 to f32 precision.
fn encode_complex<T>(values: T) -> Vec<u8>
where
    T: IntoIterator<Item = Complex<f64>>,
{
    values
        .into_iter()
        .flat_map(|c| [c.re as f32, c.im as f32])
        .flat_map(|x| x.to_ne_bytes())
        .collect()
}

/// Encode the parameters of a piz gate as the WGSL struct `PizParams`.
fn encode_piz_params(ci: Complex<f64>, cz: Complex<f64>, a: u32, c: u32) -> Vec<u8> {
    // The zeros are padding, as ci and cz are aligned to 16 bytes.
    let mut bytes = encode_u32s(&[a, c, 0, 0]);
    bytes.extend(encode_complex([ci, Complex::ZERO, cz, Complex::ZERO]));
    bytes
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
