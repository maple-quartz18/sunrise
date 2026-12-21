//! Replay an existing live-scene capture without creating another capture file.

use super::optical_flow::tests as gpu;

#[test]
#[ignore]
#[allow(unsafe_code)] // The test owns both queues and orders every texture access.
fn metalfx_replays_live_scene_inputs() {
    let _gpu = crate::gfx::test_gpu::lock();
    let directory = std::path::PathBuf::from(
        std::env::var_os("SUNRISE_METALFX_REPLAY_DIR").expect("set SUNRISE_METALFX_REPLAY_DIR"),
    );
    let metadata = std::fs::read_to_string(directory.join("frame-01.toml")).unwrap();
    let previous_metadata = std::fs::read_to_string(directory.join("frame-00.toml")).unwrap();
    let matrices = |text: &str| {
        let matrix = |name: &str| {
            let value = text.lines().find_map(|line| {
                line.split_once(" = ")
                    .filter(|(key, _)| *key == name)
                    .map(|(_, value)| value)
            })?;
            let values: Vec<f32> = value
                .trim_matches('"')
                .split(',')
                .map(|value| value.parse().expect("camera matrix element"))
                .collect();
            let values: [f32; 16] = values.try_into().expect("16 camera matrix elements");
            Some(std::array::from_fn(|column| {
                std::array::from_fn(|row| values[column * 4 + row])
            }))
        };
        match (
            matrix("world_to_view_column_major"),
            matrix("view_to_clip_column_major"),
        ) {
            (Some(world_to_view), Some(view_to_clip)) => {
                Some(sunrise_metalfx::interpolation::CameraMatrices {
                    world_to_view,
                    view_to_clip,
                })
            }
            (None, None) => None,
            _ => panic!("fixture must contain both camera matrices"),
        }
    };
    let previous_matrices = matrices(&previous_metadata);
    let current_matrices = matrices(&metadata);
    assert_eq!(previous_matrices.is_some(), current_matrices.is_some());
    let field = |name: &str| -> &str {
        metadata
            .lines()
            .find_map(|line| line.split_once(" = ").filter(|(key, _)| *key == name))
            .map(|(_, value)| value.trim_matches('"'))
            .unwrap_or_else(|| panic!("missing fixture field {name}"))
    };
    assert_eq!(field("color_format"), "Bgra8Unorm");
    assert_eq!(field("depth_format"), "R32Float");
    assert_eq!(field("motion_format"), "Rg16Float");
    let width: u32 = field("color_width").parse().unwrap();
    let height: u32 = field("color_height").parse().unwrap();
    assert_eq!(field("depth_width").parse::<u32>().unwrap(), width);
    assert_eq!(field("depth_height").parse::<u32>().unwrap(), height);
    assert_eq!(field("motion_width").parse::<u32>().unwrap(), width);
    assert_eq!(field("motion_height").parse::<u32>().unwrap(), height);
    let input_pitch: u32 = field("color_bytes_per_row").parse().unwrap();
    assert_eq!(
        field("depth_bytes_per_row").parse::<u32>().unwrap(),
        input_pitch
    );
    assert_eq!(
        field("motion_bytes_per_row").parse::<u32>().unwrap(),
        input_pitch
    );
    assert_eq!(
        input_pitch,
        width * 4,
        "fixture must contain tightly packed inputs"
    );
    let read = |name: &str| std::fs::read(directory.join(name)).unwrap();
    let before = read("frame-00-color.raw");
    let after = read(field("color"));
    let depth_data = read(field("depth"));
    let motion_data = read(field("motion"));
    for data in [&before, &after, &depth_data, &motion_data] {
        assert_eq!(data.len(), (input_pitch * height) as usize);
    }
    let (device, queue) = gpu::device().expect("Metal device required");
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("MetalFX live fixture replay"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let input_usage = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
    let previous = texture(wgpu::TextureFormat::Bgra8Unorm, input_usage);
    let current = texture(wgpu::TextureFormat::Bgra8Unorm, input_usage);
    let depth = texture(wgpu::TextureFormat::R32Float, input_usage);
    let motion = texture(wgpu::TextureFormat::Rg16Float, input_usage);
    let output = texture(
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let upload = |texture: &wgpu::Texture, data: &[u8]| {
        queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(input_pitch),
                rows_per_image: Some(height),
            },
            size,
        );
    };
    upload(&previous, &before);
    upload(&depth, &depth_data);
    let zero_motion = vec![0; motion_data.len()];
    let output_pitch = (width * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("MetalFX live fixture readback"),
        size: u64::from(output_pitch) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
    hal_queue.enable_strict_event_sync().unwrap();
    drop(hal_queue);
    let mut interpolator = sunrise_metalfx::interpolation::Interpolator::new_with_color_format(
        &device,
        [width, height],
        [width, height],
        wgpu::TextureFormat::Bgra8Unorm,
    )
    .unwrap();
    let submitter = crate::gfx::submit::Queue::new(queue.clone(), true);
    assert!(submitter.threaded());
    for index in 0..4 {
        upload(&current, if index == 3 { &after } else { &before });
        upload(
            &motion,
            if index == 3 {
                &motion_data
            } else {
                &zero_motion
            },
        );
        let mut producer = device.create_command_encoder(&Default::default());
        if index == 0 {
            let view = output.create_view(&Default::default());
            drop(producer.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            }));
        }
        let submitted = queue
            .submit([producer.finish()])
            .expect("GPU submission failed");
        // SAFETY: uploads and initialization precede this submission; the
        // gated readback completes before the next iteration modifies inputs.
        let (ready, completion) = unsafe {
            interpolator.interpolate_wgpu_async(
                &device,
                submitted,
                sunrise_metalfx::interpolation::WgpuFrame {
                    previous: &previous,
                    current: &current,
                    depth: &depth,
                    motion: &motion,
                    output: &output,
                    delta_seconds: field("delta_time").parse().unwrap(),
                    near: field("near_plane").parse().unwrap(),
                    far: field("far_plane").parse().unwrap(),
                    fov_degrees: field("field_of_view_degrees").parse().unwrap(),
                    aspect_ratio: width as f32 / height as f32,
                    camera_matrices: if index == 3 {
                        current_matrices
                    } else {
                        previous_matrices
                    },
                    reset: index == 0,
                },
            )
        }
        .unwrap();
        if index == 3 {
            assert!(ready, "interpolator did not warm up");
        }
        let mut consumer = device.create_command_encoder(&Default::default());
        consumer.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(output_pitch),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        let render_thread = std::thread::current().id();
        let (callback_tx, callback_rx) = std::sync::mpsc::channel();
        submitter
            .submit_later(crate::gfx::submit::Job {
                prior: Vec::new(),
                encoder: consumer,
                metalfx_wait: Some(completion),
                surface: None,
                after: Some(Box::new(move || {
                    callback_tx.send(std::thread::current().id()).unwrap()
                })),
                lost: None,
            })
            .unwrap_or_else(|_| panic!("MetalFX submit thread unavailable"));
        let submitted = submitter.landed().expect("consumer submission landed");
        assert_ne!(callback_rx.recv().unwrap(), render_thread);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submitted),
                timeout: None,
            })
            .unwrap();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    let mut changed = 0usize;
    let mut distinct = 0usize;
    for y in (0..height as usize).step_by(4) {
        for x in (0..width as usize).step_by(4) {
            let input = y * input_pitch as usize + x * 4;
            let output = y * output_pitch as usize + x * 8;
            let channels = [2, 1, 0];
            let a = channels.map(|c| f32::from(before[input + c]) / 255.0);
            let b = channels.map(|c| f32::from(after[input + c]) / 255.0);
            if (0..3).map(|c| (a[c] - b[c]).abs()).sum::<f32>() < 0.15 {
                continue;
            }
            let generated: [f32; 3] = std::array::from_fn(|c| {
                half::f16::from_le_bytes([data[output + c * 2], data[output + c * 2 + 1]]).to_f32()
            });
            assert!(generated.iter().all(|v| v.is_finite()));
            changed += 1;
            let distance = |reference: [f32; 3]| {
                (0..3)
                    .map(|c| (generated[c] - reference[c]).abs())
                    .sum::<f32>()
            };
            distinct += usize::from(distance(a) > 0.01 && distance(b) > 0.01);
        }
    }
    eprintln!("live scene: {changed} changed samples, {distinct} distinct from both endpoints");
    assert!(changed > 1000, "fixture contains too little visible motion");
    assert!(
        distinct > changed / 20,
        "too few changed samples differ from both endpoints"
    );
    drop(data);
    readback.unmap();
}
