use std::{
    cmp::max,
    mem,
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
    plan::{CircuitPlanned, GatePlanned},
    tableau::ExtendedTableau,
    utils::{INDEX_TOO_LARGE, N_TOO_LARGE},
};

type BitBlock = u32;
const BLOCK_SIZE_BYTES: u64 = size_of::<BitBlock>() as u64;
const BLOCK_SIZE: u32 = (BLOCK_SIZE_BYTES * 8) as u32;

const WORKGROUP_SIZE: u32 = 64;
/// See `REDUCE_FACTOR` in the shader.
const REDUCE_FACTOR: u32 = 2 * WORKGROUP_SIZE;
const U32_SIZE: u64 = size_of::<u32>() as u64;
const COMPLEX_SIZE: u64 = 2 * size_of::<f32>() as u64;

/// Initialize the global GPU context.
///
/// This will happen automatically the first time it's needed,
/// but this can be called to pre-empt that work at a more appropriate time.
pub fn initialize_gpu() {
    get_gpu();
}
fn get_gpu() -> &'static GpuContext {
    GPU_CONTEXT.get_or_init(|| pollster::block_on(GpuContext::new()))
}

/// The global GPU context.
/// Includes the initialized device, compiled shaders, etc.
static GPU_CONTEXT: OnceLock<GpuContext> = OnceLock::new();
struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,

    global_bind_group_layout: wgpu::BindGroupLayout,
    update_before_h_bind_group_layout: wgpu::BindGroupLayout,
    fork_apply_piz_gate_bind_group_layout: wgpu::BindGroupLayout,
    dedup_apply_piz_gate_bind_group_layout: wgpu::BindGroupLayout,
    apply_gates_bind_group_layout: wgpu::BindGroupLayout,
    compute_output_bind_group_layout: wgpu::BindGroupLayout,
    reduce_output_bind_group_layout: wgpu::BindGroupLayout,

    apply_gates_pipeline: wgpu::ComputePipeline,
    fork_apply_piz_gate_pipeline: wgpu::ComputePipeline,
    dedup_apply_piz_gate_c_zero_pipeline: wgpu::ComputePipeline,
    dedup_apply_piz_gate_pipeline: wgpu::ComputePipeline,
    update_before_h_pipeline: wgpu::ComputePipeline,
    compute_output_pipeline: wgpu::ComputePipeline,
    reduce_output_pipeline: wgpu::ComputePipeline,
}
impl GpuContext {
    async fn new() -> GpuContext {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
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
                            has_dynamic_offset: false,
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
                            has_dynamic_offset: false,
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
                    // qubit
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
                    // ci
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // cz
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
                ],
            });
        let dedup_apply_piz_gate_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Dedup Apply Piz Gate"),
                entries: &[
                    // qubit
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
                    // ci
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // cz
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
                    // c
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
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
                            has_dynamic_offset: false,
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
                            has_dynamic_offset: false,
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
                            has_dynamic_offset: false,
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
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let reduce_output_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Reduce Output"),
                entries: &[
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
                    // reduce_stride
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

        let reduce_output_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Reduce Output"),
                bind_group_layouts: &[
                    Some(&global_bind_group_layout),
                    Some(&reduce_output_bind_group_layout),
                ],
                immediate_size: 0,
            });
        let reduce_output_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Reduce Output"),
                layout: Some(&reduce_output_pipeline_layout),
                module: &shader_module,
                entry_point: Some("reduce_output"),
                cache: None,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        GpuContext {
            device,
            queue,

            global_bind_group_layout,
            update_before_h_bind_group_layout,
            fork_apply_piz_gate_bind_group_layout,
            dedup_apply_piz_gate_bind_group_layout,
            apply_gates_bind_group_layout,
            compute_output_bind_group_layout,
            reduce_output_bind_group_layout,

            apply_gates_pipeline,
            fork_apply_piz_gate_pipeline,
            dedup_apply_piz_gate_c_zero_pipeline,
            dedup_apply_piz_gate_pipeline,
            update_before_h_pipeline,
            compute_output_pipeline,
            reduce_output_pipeline,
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

    c_cols_buf: wgpu::Buffer,
    ws_buf: wgpu::Buffer,
    w_coeffs_buf: wgpu::Buffer,
    global_bind_group: wgpu::BindGroup,

    tableau_buf: wgpu::Buffer,
    pivots_buf: wgpu::Buffer,

    path_buf: wgpu::Buffer,
    apply_gates_bind_group_index: usize,
    apply_gates_bind_groups: Vec<Option<wgpu::BindGroup>>,

    h_row_buf: wgpu::Buffer,
    update_before_h_bind_group: wgpu::BindGroup,

    output_buf: wgpu::Buffer,
    output_read_buf: wgpu::Buffer,
    compute_output_bind_group: wgpu::BindGroup,
    /// One bind group for each pass of the output reduction, in order.
    /// Pass i uses a stride of REDUCE_FACTOR^i.
    reduce_output_bind_groups: Vec<wgpu::BindGroup>,
}
impl<'a> GpuSimulator<'a> {
    pub fn new(circuit: &'a CircuitPlanned, w: &BitString) -> Self {
        let gpu = get_gpu();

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
        let c_cols_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c_cols"),
            size: U32_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ws_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ws"),
            size: u64::from(n.div_ceil(BLOCK_SIZE)) * max_batches_u64 * BLOCK_SIZE_BYTES,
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
            Self::new_global_bind_group(gpu, &n_buf, &c_cols_buf, &ws_buf, &w_coeffs_buf);

        let tableau_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tableau"),
            size: u64::from(tableau_block_length(n, max_c_cols)) * BLOCK_SIZE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // See `pivots` in the shader.
        let pivots_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pivots"),
            size: U32_SIZE * u64::from(n),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let path_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("path"),
            // Buffers must not be zero-sized, so we allocate at least 1 block even if path_length is 0.
            size: U32_SIZE * max(1, path_length.into()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let apply_gates_bind_groups =
            Self::apply_gates_bind_groups(gpu, circuit, path_length, &path_buf);

        // See `HRow` in the shader.
        let h_row_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("h_row"),
            size: u64::from(h_row_length(n)) * U32_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let update_before_h_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Update Before H Bind Group"),
            layout: &gpu.update_before_h_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: h_row_buf.as_entire_binding(),
            }],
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
        // Only the final sum in output[0] is read back.
        let output_read_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output (Read)"),
            size: COMPLEX_SIZE,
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
                    resource: tableau_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pivots_buf.as_entire_binding(),
                },
            ],
        });

        let mut reduce_output_bind_groups = Vec::new();
        let mut stride: u64 = 1;
        while stride < max_batches_u64 {
            let stride_u32: u32 = stride.try_into().expect("reduce stride overflows u32");
            let stride_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("reduce_stride"),
                    contents: &stride_u32.to_ne_bytes(),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            reduce_output_bind_groups.push(gpu.device.create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("Reduce Output"),
                    layout: &gpu.reduce_output_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: output_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: stride_buf.as_entire_binding(),
                        },
                    ],
                },
            ));
            stride *= u64::from(REDUCE_FACTOR);
        }

        Self {
            circuit,

            gpu,
            encoder,

            max_c_cols,

            tableau,

            c_cols_buf,
            ws_buf,
            w_coeffs_buf,
            global_bind_group,

            tableau_buf,
            pivots_buf,

            path_buf,
            apply_gates_bind_group_index: 0,
            apply_gates_bind_groups,

            h_row_buf,
            update_before_h_bind_group,

            output_buf,
            output_read_buf,
            compute_output_bind_group,
            reduce_output_bind_groups,
        }
    }

    fn new_global_bind_group(
        gpu: &GpuContext,
        n_buf: &wgpu::Buffer,
        c_cols_buf: &wgpu::Buffer,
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
                    resource: c_cols_buf.as_entire_binding(),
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
                    self.upload_tableau();
                    self.dedup_apply_piz_gate(c, ci, cz, a);
                }
            }
        }
        self.dispatch_gates();
        self.upload_tableau();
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
            bytes_to_complex(output_data)
                .next()
                .expect("output read buffer should contain exactly one value")
        };
        self.output_read_buf.unmap();

        res
    }

    fn zero(&mut self) {
        self.tableau.reset_zero();
        self.apply_gates_bind_group_index = 0;

        self.encoder.clear_buffer(&self.ws_buf, 0, None);
        self.encoder.clear_buffer(&self.c_cols_buf, 0, None);
        upload(
            self.gpu,
            &mut self.encoder,
            &self.w_coeffs_buf,
            &encode_complex([Complex::ONE]),
        );
    }

    fn dispatch_gates(&mut self) {
        match &self.apply_gates_bind_groups[self.apply_gates_bind_group_index] {
            Some(bind_group) => {
                let workgroups = self.contained_states().div_ceil(WORKGROUP_SIZE);
                let mut pass = self.encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.gpu.apply_gates_pipeline);
                pass.set_bind_group(0, &self.global_bind_group, &[]);
                pass.set_bind_group(1, bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            None => {
                // No gates to apply - dispatching an empty buffer will fail.
            }
        }
        self.apply_gates_bind_group_index += 1;
    }

    /// Submits everything in the current command encoder to the GPU and resets the encoder.
    fn submit_encoder(&mut self) {
        let new_encoder = self.gpu.device.create_command_encoder(&Default::default());
        let encoder = mem::replace(&mut self.encoder, new_encoder);
        self.gpu.queue.submit([encoder.finish()]);
    }

    /// Bring the CPU-side tableau into RREF and upload it to the GPU along with its pivots.
    fn upload_tableau(&mut self) {
        let (blocks, pivots) = self.tableau.serialize_rref();
        upload(
            self.gpu,
            &mut self.encoder,
            &self.tableau_buf,
            &encode_u32s(&blocks),
        );
        upload(
            self.gpu,
            &mut self.encoder,
            &self.pivots_buf,
            &encode_u32s(&pivots),
        );
    }

    fn dedup_apply_piz_gate_c_zero(&mut self, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        let bind_group = self.piz_bind_group(
            &self.gpu.fork_apply_piz_gate_bind_group_layout,
            "Dedup Apply Piz Gate C Zero Bind Group",
            ci,
            cz,
            a,
            None,
        );

        let workgroups = self.contained_states().div_ceil(WORKGROUP_SIZE);
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.dedup_apply_piz_gate_c_zero_pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Assumes that the tableau has just been uploaded with [`Self::upload_tableau`].
    fn dedup_apply_piz_gate(&mut self, c: usize, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        let bind_group = self.piz_bind_group(
            &self.gpu.dedup_apply_piz_gate_bind_group_layout,
            "Dedup Apply Piz Gate Bind Group",
            ci,
            cz,
            a,
            Some(c as u32),
        );

        // One thread per pair of states.
        let workgroups = (self.contained_states() / 2).div_ceil(WORKGROUP_SIZE);
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.dedup_apply_piz_gate_pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Creates the group 1 bind group shared by the piz gate kernels.
    fn piz_bind_group(
        &self,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        ci: Complex<f64>,
        cz: Complex<f64>,
        a: u32,
        c: Option<u32>,
    ) -> wgpu::BindGroup {
        let uniform = |label: &str, contents: &[u8]| {
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let qubit_buf = uniform("qubit", &a.to_ne_bytes());
        let ci_buf = uniform("ci", &encode_complex([ci]));
        let cz_buf = uniform("cz", &encode_complex([cz]));
        let c_buf = c.map(|c| uniform("c", &c.to_ne_bytes()));

        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: qubit_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: ci_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: cz_buf.as_entire_binding(),
            },
        ];
        if let Some(c_buf) = &c_buf {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.tableau_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.pivots_buf.as_entire_binding(),
                },
            ]);
        }

        self.gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
    }

    fn fork_apply_piz_gate(&mut self, ci: Complex<f64>, cz: Complex<f64>, a: u32) {
        debug_assert!(
            self.tableau.c_cols() < index(self.max_c_cols),
            "Cannot fork beyond max_c_cols"
        );

        let bind_group = self.piz_bind_group(
            &self.gpu.fork_apply_piz_gate_bind_group_layout,
            "Fork Apply Piz Gate Bind Group",
            ci,
            cz,
            a,
            None,
        );

        let workgroups = self.contained_states().div_ceil(WORKGROUP_SIZE);
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.fork_apply_piz_gate_pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[]);
        pass.set_bind_group(1, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
        drop(pass);

        self.tableau.fork_apply_z_gate(index(a));
        upload(
            self.gpu,
            &mut self.encoder,
            &self.c_cols_buf,
            &(self.tableau.c_cols() as u32).to_ne_bytes(),
        );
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
        upload(self.gpu, &mut self.encoder, &self.h_row_buf, &h_row);

        let workgroups = self.contained_states().div_ceil(WORKGROUP_SIZE);
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.update_before_h_pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[]);
        pass.set_bind_group(1, &self.update_before_h_bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Assumes that the tableau has just been uploaded with [`Self::upload_tableau`].
    fn compute_output(&mut self) {
        let states = self.contained_states();
        let workgroups = states.div_ceil(WORKGROUP_SIZE);
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.gpu.compute_output_pipeline);
        pass.set_bind_group(0, &self.global_bind_group, &[]);
        pass.set_bind_group(1, &self.compute_output_bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);

        // Sum all the outputs into output[0].
        // Dispatches within a single pass are synchronized with each other,
        // so we can run all the reduction steps in the same pass.
        pass.set_pipeline(&self.gpu.reduce_output_pipeline);
        let mut stride: u32 = 1;
        for bind_group in &self.reduce_output_bind_groups {
            if stride >= states {
                break;
            }
            let count = states.div_ceil(stride);
            pass.set_bind_group(1, bind_group, &[]);
            pass.dispatch_workgroups(count.div_ceil(REDUCE_FACTOR), 1, 1);
            stride = stride.saturating_mul(REDUCE_FACTOR);
        }
        drop(pass);

        self.encoder.copy_buffer_to_buffer(
            &self.output_buf,
            0,
            &self.output_read_buf,
            0,
            Some(COMPLEX_SIZE),
        );
    }

    /// Get the number of states currently represented by the tableau.
    fn contained_states(&self) -> u32 {
        self.tableau.contained_states() as u32
    }
}

/// Record a copy of `data` into the start of `dst` in `encoder`.
///
/// Unlike [`wgpu::Queue::write_buffer`], which takes effect before all commands of the next submission,
/// this is ordered with respect to the other commands recorded in the encoder,
/// so the same buffer can be safely updated several times within one submission.
fn upload(gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    let staging = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Upload"),
            contents: data,
            usage: wgpu::BufferUsages::COPY_SRC,
        });
    encoder.copy_buffer_to_buffer(&staging, 0, dst, 0, data.len() as u64);
}

/// Convert a qubit index to usize.
fn index(a: u32) -> usize {
    a.try_into().expect(INDEX_TOO_LARGE)
}

/// Get the length of `HRow` in the shader, in u32s.
fn h_row_length(n: u32) -> u32 {
    // qubit, ratio (2) and c_mask, followed by a z bit per qubit.
    4 + n.div_ceil(BLOCK_SIZE)
}

/// Get the block-length of the columns in the tableau.
fn column_block_length(n: u32) -> u32 {
    n.div_ceil(BLOCK_SIZE)
}
/// Get the length of the tableau in blocks, with room for `max_c_cols` c columns.
fn tableau_block_length(n: u32, max_c_cols: u32) -> u32 {
    column_block_length(n) * (n + n + 1 + max_c_cols)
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
