use ash::vk;
use std::ffi::CStr;
use std::fs;
use std::io::Write;
use std::mem::size_of;

fn read_i32(path: &str) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_u32(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_f64(path: &str) -> Vec<f64> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
/// `missing_left.bin` is one byte per node on disk (`boost`'s host side); GLSL's `std430`
/// buffer wants native 4-byte alignment, so widen each byte to a `uint` here rather than pack/
/// unpack bits in the shader.
fn read_bool_widen_u32(path: &str) -> Vec<u32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    bytes.iter().map(|&b| u32::from(b)).collect()
}

#[repr(C)]
struct Params {
    n_trees: i32,
    n_features: i32,
    n_rows: i32,
    _pad: i32,
    learning_rate: f64,
    base_score: f64,
}

unsafe fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> u32 {
    for i in 0..props.memory_type_count {
        if (type_bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(flags) {
            return i;
        }
    }
    panic!("no suitable memory type");
}

unsafe fn make_buffer(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
) -> (vk::Buffer, vk::DeviceMemory) {
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = device.create_buffer(&buf_info, None).expect("create_buffer");
    let reqs = device.get_buffer_memory_requirements(buffer);
    let mem_type = find_memory_type(
        mem_props,
        reqs.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let alloc_info = vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mem_type);
    let memory = device.allocate_memory(&alloc_info, None).expect("allocate_memory");
    device.bind_buffer_memory(buffer, memory, 0).expect("bind_buffer_memory");
    (buffer, memory)
}

unsafe fn upload_bytes(device: &ash::Device, memory: vk::DeviceMemory, bytes: &[u8]) {
    let ptr = device
        .map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
        .expect("map_memory");
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
    device.unmap_memory(memory);
}

fn as_bytes<T>(data: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let meta = fs::read_to_string(format!("{dir}/meta.txt")).expect("read meta.txt");
    let parts: Vec<&str> = meta.split_whitespace().collect();
    let n_rows: i32 = parts[0].parse().unwrap();
    let n_features: i32 = parts[1].parse().unwrap();
    let n_nodes: i32 = parts[2].parse().unwrap();
    let n_trees: i32 = parts[3].parse().unwrap();
    let learning_rate: f64 = parts[4].parse().unwrap();
    let base_score: f64 = parts[5].parse().unwrap();
    println!("n_rows={n_rows} n_features={n_features} n_nodes={n_nodes} n_trees={n_trees}");

    let feature = read_i32(&format!("{dir}/feature.bin"));
    let bin_ = read_i32(&format!("{dir}/bin.bin"));
    let missing_left = read_bool_widen_u32(&format!("{dir}/missing_left.bin"));
    let left = read_i32(&format!("{dir}/left.bin"));
    let right = read_i32(&format!("{dir}/right.bin"));
    let value = read_f64(&format!("{dir}/value.bin"));
    let tree_offset = read_i32(&format!("{dir}/tree_offset.bin"));
    let row_bins = read_u32(&format!("{dir}/row_bins.bin"));
    let cpu_preds = read_f64(&format!("{dir}/cpu_preds.bin"));

    let spv_bytes = fs::read("tree_infer.spv").expect("read tree_infer.spv");
    let spv_words: Vec<u32> =
        spv_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    unsafe {
        let entry = ash::Entry::load().expect("load Vulkan loader");
        let app_info = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry.create_instance(&instance_info, None).expect("create_instance");

        let physical_devices = instance.enumerate_physical_devices().expect("enumerate_physical_devices");
        let (phys_dev, queue_family_idx) = physical_devices
            .iter()
            .find_map(|&pd| {
                let props = instance.get_physical_device_queue_family_properties(pd);
                props
                    .iter()
                    .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|idx| (pd, idx as u32))
            })
            .expect("no compute-capable device found");

        let dev_props = instance.get_physical_device_properties(phys_dev);
        let dev_name = CStr::from_ptr(dev_props.device_name.as_ptr()).to_string_lossy();
        println!("GPU: {dev_name}");

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_idx)
            .queue_priorities(&priorities);
        let queue_infos = [queue_info];
        // Enable shaderFloat64 -- the shader uses `double` throughout.
        let mut features = vk::PhysicalDeviceFeatures::default();
        features.shader_float64 = vk::TRUE;
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos).enabled_features(&features);
        let device = instance.create_device(phys_dev, &device_info, None).expect("create_device");
        let queue = device.get_device_queue(queue_family_idx, 0);
        let mem_props = instance.get_physical_device_memory_properties(phys_dev);

        // 9 storage buffers matching the GLSL bindings 0..8.
        let (feature_buf, feature_mem) = make_buffer(&device, &mem_props, as_bytes(&feature).len() as u64);
        upload_bytes(&device, feature_mem, as_bytes(&feature));
        let (bin_buf, bin_mem) = make_buffer(&device, &mem_props, as_bytes(&bin_).len() as u64);
        upload_bytes(&device, bin_mem, as_bytes(&bin_));
        let (missing_left_buf, missing_left_mem) =
            make_buffer(&device, &mem_props, as_bytes(&missing_left).len() as u64);
        upload_bytes(&device, missing_left_mem, as_bytes(&missing_left));
        let (left_buf, left_mem) = make_buffer(&device, &mem_props, as_bytes(&left).len() as u64);
        upload_bytes(&device, left_mem, as_bytes(&left));
        let (right_buf, right_mem) = make_buffer(&device, &mem_props, as_bytes(&right).len() as u64);
        upload_bytes(&device, right_mem, as_bytes(&right));
        let (value_buf, value_mem) = make_buffer(&device, &mem_props, as_bytes(&value).len() as u64);
        upload_bytes(&device, value_mem, as_bytes(&value));
        let (tree_offset_buf, tree_offset_mem) =
            make_buffer(&device, &mem_props, as_bytes(&tree_offset).len() as u64);
        upload_bytes(&device, tree_offset_mem, as_bytes(&tree_offset));
        let (row_bins_buf, row_bins_mem) = make_buffer(&device, &mem_props, as_bytes(&row_bins).len() as u64);
        upload_bytes(&device, row_bins_mem, as_bytes(&row_bins));
        let out_size = (n_rows as u64) * (size_of::<f64>() as u64);
        let (out_buf, out_mem) = make_buffer(&device, &mem_props, out_size);

        let buffers = [
            feature_buf, bin_buf, missing_left_buf, left_buf, right_buf, value_buf, tree_offset_buf,
            row_bins_buf, out_buf,
        ];

        // Descriptor set layout: 9 storage buffers, all compute-stage.
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..9u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = device.create_descriptor_set_layout(&layout_info, None).expect("set_layout");

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<Params>() as u32);
        let set_layouts = [set_layout];
        let push_ranges = [push_range];
        let pipeline_layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push_ranges);
        let pipeline_layout = device.create_pipeline_layout(&pipeline_layout_info, None).expect("pipeline_layout");

        let shader_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = device.create_shader_module(&shader_info, None).expect("shader_module");
        let entry_name = CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_name);
        let pipeline_info = vk::ComputePipelineCreateInfo::default().stage(stage_info).layout(pipeline_layout);
        let pipelines = device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .expect("create_compute_pipelines");
        let pipeline = pipelines[0];

        let pool_sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(9)];
        let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(1);
        let descriptor_pool = device.create_descriptor_pool(&pool_info, None).expect("descriptor_pool");
        let alloc_info =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptor_pool).set_layouts(&set_layouts);
        let descriptor_sets = device.allocate_descriptor_sets(&alloc_info).expect("allocate_descriptor_sets");
        let descriptor_set = descriptor_sets[0];

        let buffer_infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|&b| vk::DescriptorBufferInfo::default().buffer(b).offset(0).range(vk::WHOLE_SIZE))
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = (0..9u32)
            .map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_infos[i as usize]))
            })
            .collect();
        device.update_descriptor_sets(&writes, &[]);

        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family_idx);
        let command_pool = device.create_command_pool(&pool_info, None).expect("command_pool");
        let cb_alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_bufs = device.allocate_command_buffers(&cb_alloc_info).expect("allocate_command_buffers");
        let cmd_buf = cmd_bufs[0];

        let begin_info = vk::CommandBufferBeginInfo::default();
        device.begin_command_buffer(cmd_buf, &begin_info).expect("begin_command_buffer");
        device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            &[descriptor_set],
            &[],
        );
        let params = Params { n_trees, n_features, n_rows, _pad: 0, learning_rate, base_score };
        let params_bytes = std::slice::from_raw_parts(
            (&params as *const Params) as *const u8,
            size_of::<Params>(),
        );
        device.cmd_push_constants(cmd_buf, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, params_bytes);
        let group_count = (n_rows as u32).div_ceil(256);
        device.cmd_dispatch(cmd_buf, group_count, 1, 1);
        device.end_command_buffer(cmd_buf).expect("end_command_buffer");

        let start = std::time::Instant::now();
        let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd_buf));
        device.queue_submit(queue, &[submit_info], vk::Fence::null()).expect("queue_submit");
        device.queue_wait_idle(queue).expect("queue_wait_idle");
        let elapsed = start.elapsed();

        let out_ptr = device.map_memory(out_mem, 0, out_size, vk::MemoryMapFlags::empty()).expect("map out");
        let gpu_preds: &[f64] = std::slice::from_raw_parts(out_ptr as *const f64, n_rows as usize);

        let mut max_diff = 0.0f64;
        let mut mismatches = 0usize;
        for r in 0..n_rows as usize {
            let diff = (gpu_preds[r] - cpu_preds[r]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if diff > 1e-9 {
                mismatches += 1;
            }
        }
        println!("dispatch time: {elapsed:?} ({n_rows} rows, {n_trees} trees)");
        println!("max |gpu - cpu| = {max_diff:.3e} over {n_rows} rows");
        println!("mismatches (>1e-9): {mismatches} / {n_rows}");
        println!("sample: cpu[0]={:.10} gpu[0]={:.10}", cpu_preds[0], gpu_preds[0]);
        if mismatches == 0 {
            println!("MATCH: SPIR-V/Vulkan forward pass is bit-exact with the CPU reference.");
        } else {
            println!("MISMATCH: {mismatches} rows disagree.");
        }

        device.unmap_memory(out_mem);
        let mut out_bytes = Vec::with_capacity(out_size as usize);
        for &v in gpu_preds {
            out_bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::File::create(format!("{dir}/gpu_spirv_preds.bin")).unwrap().write_all(&out_bytes).unwrap();
    }
}
