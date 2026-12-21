//! Metal 4 spatial scaling on the renderer's native device.

use metal_rust::metal::ResidencyAllocation;

const SURPLUS_IDLE_SUBMISSIONS: u64 = 120;

/// Owns the scaler and Metal 4 resources used for a pair of wgpu textures.
pub struct Spatial4 {
    scaler: metal_rust::metal4_fx::SpatialScaler,
    device: metal_rust::Device,
    queue: metal_rust::metal4::CommandQueue,
    slots: std::cell::RefCell<Vec<SpatialSlot>>,
    _residency: metal_rust::metal::ResidencySet,
    _input: metal_rust::Texture,
    _output: metal_rust::Texture,
    poisoned: std::cell::Cell<bool>,
    sequence: std::cell::Cell<u64>,
}

struct SpatialSlot {
    pending: Option<metal_rust::metal4::SubmittedCommandBuffers>,
    allocator: metal_rust::metal4::CommandAllocator,
    last_used: u64,
}

impl SpatialSlot {
    fn new(device: &metal_rust::Device) -> Result<Self, String> {
        Ok(Self {
            pending: None,
            last_used: 0,
            allocator: device
                .new_mtl4_command_allocator()
                .map_err(|e| e.to_string())?,
        })
    }
}

impl Spatial4 {
    /// Create a Metal 4 scaler for initialized textures on the same wgpu device.
    pub fn new(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<Self, String> {
        if input.width() == 0
            || input.height() == 0
            || output.width() == 0
            || output.height() == 0
            || input.format() != output.format()
            || input == output
            || [input, output].iter().any(|texture| {
                texture.dimension() != wgpu::TextureDimension::D2
                    || texture.depth_or_array_layers() != 1
                    || texture.mip_level_count() != 1
                    || texture.sample_count() != 1
            })
        {
            return Err("incompatible spatial scaler textures".into());
        }
        let format = super::metal_format(input.format()).ok_or("unsupported spatial format")?;
        // SAFETY: HAL guards are used only to retain objects owned by this device.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal device unavailable")?;
        let native = hal.metal_rust_device();
        let input_view = input.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        let input = {
            let view = unsafe { input_view.as_hal::<wgpu::hal::api::Metal>() }
                .ok_or("Metal input unavailable")?;
            unsafe { hal.metal_rust_texture_view(&view) }.ok_or("foreign input device")?
        };
        let output = {
            let view = unsafe { output_view.as_hal::<wgpu::hal::api::Metal>() }
                .ok_or("Metal output unavailable")?;
            unsafe { hal.metal_rust_texture_view(&view) }.ok_or("foreign output device")?
        };
        let err = |e: metal_rust::Error| e.to_string();
        let descriptor = metal_rust::SpatialScalerDescriptor::new().map_err(err)?;
        if !descriptor.supports_metal4_fx(&native) {
            return Err("Metal 4 spatial scaling unavailable".into());
        }
        descriptor
            .configure(
                format,
                format,
                input_view.texture().width() as usize,
                input_view.texture().height() as usize,
                output_view.texture().width() as usize,
                output_view.texture().height() as usize,
            )
            .map_err(err)?;
        let compiler = native
            .new_mtl4_compiler(&metal_rust::metal4::CompilerDescriptor::new().map_err(err)?)
            .map_err(err)?;
        let scaler = descriptor
            .new_mtl4_scaler(&native, &compiler)
            .map_err(err)?;
        super::validate_native_texture(
            &input,
            scaler.color_texture_usage().map_err(err)?.as_raw(),
            "spatial input",
            false,
        )?;
        super::validate_native_texture(
            &output,
            scaler.output_texture_usage().map_err(err)?.as_raw(),
            "spatial output",
            true,
        )?;
        scaler
            .set_input_content_width(input_view.texture().width() as usize)
            .map_err(err)?;
        scaler
            .set_input_content_height(input_view.texture().height() as usize)
            .map_err(err)?;
        scaler.set_color_texture(Some(&input)).map_err(err)?;
        scaler.set_output_texture(Some(&output)).map_err(err)?;
        let queue = native.new_mtl4_command_queue().map_err(err)?;
        let slots = vec![SpatialSlot::new(&native)?, SpatialSlot::new(&native)?];
        let residency = native
            .new_residency_set(&metal_rust::metal::ResidencySetDescriptor::new().map_err(err)?)
            .map_err(err)?;
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&input),
                ResidencyAllocation::Texture(&output),
            ])
            .map_err(err)?;
        residency.commit().map_err(err)?;
        queue.add_residency_set(&residency).map_err(err)?;
        Ok(Self {
            scaler,
            device: native,
            queue,
            slots: std::cell::RefCell::new(slots),
            _residency: residency,
            _input: input,
            _output: output,
            poisoned: std::cell::Cell::new(false),
            sequence: std::cell::Cell::new(0),
        })
    }

    /// Submit scaling after a wgpu producer and return a GPU-side consumer wait.
    ///
    /// # Safety
    /// `device` must be the originating device. The submission must include all
    /// producers; consumers must wait on the returned event. Strict queue gates
    /// must be enabled before consumer command buffers are created. Callers must
    /// also order later writes against all consumers of the output.
    pub unsafe fn scale_async(
        &self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
    ) -> Result<crate::interpolation::ConsumerWait, String> {
        let err = |e: metal_rust::Error| e.to_string();
        if self.poisoned.replace(true) {
            return Err("Metal 4 spatial scaler requires recreation after an error".into());
        }
        let mut slots = self.slots.borrow_mut();
        let sequence = self.sequence.get().wrapping_add(1);
        self.sequence.set(sequence);
        while slots.len() > 2
            && sequence.wrapping_sub(slots.last().expect("slot exists").last_used)
                >= SURPLUS_IDLE_SUBMISSIONS
            && slots
                .last()
                .expect("slot exists")
                .pending
                .as_ref()
                .map_or(Ok(true), |work| work.is_complete().map_err(err))?
        {
            let mut slot = slots.pop().expect("slot exists");
            if let Some(previous) = slot.pending.take() {
                previous.wait().map_err(err)?;
            }
        }
        let mut available = None;
        for index in 0..slots.len() {
            if slots[index]
                .pending
                .as_ref()
                .map_or(Ok(true), |work| work.is_complete().map_err(err))?
            {
                available = Some(index);
                break;
            }
        }
        let index = match available {
            Some(index) => index,
            None => {
                slots.push(SpatialSlot::new(&self.device)?);
                slots.len() - 1
            }
        };
        let slot = &mut slots[index];
        slot.last_used = sequence;
        if let Some(previous) = slot.pending.take() {
            previous.wait().map_err(err)?;
        }
        let fence = unsafe { device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }
            .and_then(|fence| {
                fence
                    .metal_rust_shared_event()
                    .map(|event| event.as_event())
            })
            .ok_or("Metal submission event unavailable")?;
        let completion = self.device.new_shared_event().map_err(err)?;
        slot.allocator.reset_safe().map_err(err)?;
        let mut command = self
            .device
            .new_mtl4_command_buffer()
            .map_err(err)?
            .begin(&slot.allocator, None)
            .map_err(err)?;
        self.scaler
            .encode_to_command_buffer(&mut command)
            .map_err(err)?;
        let command = command.end().map_err(err)?;
        self.queue
            .wait_for_event(&fence, submission.hal_fence_value())
            .map_err(err)?;
        let submitted = self.queue.submit(vec![command], None).map_err(err)?;
        slot.pending = Some(submitted);
        self.queue
            .signal_event(&completion.as_event(), 1)
            .map_err(err)?;
        self.poisoned.set(false);
        Ok(crate::interpolation::ConsumerWait::new(completion))
    }
}

impl Drop for Spatial4 {
    fn drop(&mut self) {
        for slot in self.slots.get_mut() {
            if let Some(pending) = slot.pending.take() {
                let _ = pending.wait();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore]
    fn creates_and_runs_metal4_spatial_scaler() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let texture = |size, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        for (format, bytes_per_pixel) in [
            (wgpu::TextureFormat::Rgba16Float, 8_u32),
            (wgpu::TextureFormat::Rgba8UnormSrgb, 4),
            (wgpu::TextureFormat::Bgra8Unorm, 4),
        ] {
            let input = texture(64, format);
            let output = texture(128, format);
            let scaler = super::Spatial4::new(&device, &input, &output).unwrap();
            // SAFETY: this queue and scaler were created from the same device.
            let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            hal_queue.enable_strict_event_sync().unwrap();
            drop(hal_queue);
            let mut encoder = device.create_command_encoder(&Default::default());
            let input_color = if format == wgpu::TextureFormat::Rgba16Float {
                wgpu::Color {
                    r: 4.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                }
            } else {
                wgpu::Color::RED
            };
            for (texture, color) in [(&input, input_color), (&output, wgpu::Color::BLACK)] {
                let view = texture.create_view(&Default::default());
                drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(color),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                }));
            }
            let index = queue.submit([encoder.finish()]).unwrap();
            // Hold the Metal 4 queue so three submissions necessarily overlap.
            // A separate queue releases the gate after the slot pool has grown.
            let gate = scaler.device.new_shared_event().unwrap();
            scaler.queue.wait_for_event(&gate.as_event(), 1).unwrap();
            let mut completions = Vec::new();
            for _ in 0..3 {
                // SAFETY: the same Metal queue orders all three writes, and the
                // consumer below waits for the last one before accessing output.
                completions.push(unsafe { scaler.scale_async(&device, index.clone()) }.unwrap());
            }
            assert_eq!(scaler.slots.borrow().len(), 3);
            let completion = completions.pop().unwrap();
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(128 * 128 * bytes_per_pixel),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(128 * bytes_per_pixel),
                        rows_per_image: Some(128),
                    },
                },
                output.size(),
            );
            let consumer = encoder.finish();
            let submit_queue = queue.clone();
            // SAFETY: strict gates were enabled before the consumer was encoded,
            // and both queues refer to the scaler's originating device.
            let index = std::thread::spawn(move || unsafe {
                completion.submit(&submit_queue, vec![consumer])
            })
            .join()
            .unwrap()
            .unwrap();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            queue.on_submitted_work_done(move || {
                let _ = done_tx.send(());
            });
            // Submit unrelated wgpu work from another thread while the native
            // producer remains blocked. Neither submission may release the
            // consumer's private event gate before the Metal 4 signal.
            let unrelated_device = device.clone();
            let unrelated_queue = queue.clone();
            std::thread::spawn(move || {
                let scratch = unrelated_device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("concurrent submission"),
                    size: 4,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder = unrelated_device.create_command_encoder(&Default::default());
                encoder.clear_buffer(&scratch, 0, None);
                unrelated_queue.submit([encoder.finish()]);
            })
            .join()
            .unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_millis(20);
            while std::time::Instant::now() < until {
                device.poll(wgpu::PollType::Poll).unwrap();
                std::thread::yield_now();
            }
            let premature = done_rx.try_recv().is_ok();
            scaler
                .device
                .new_mtl4_command_queue()
                .unwrap()
                .signal_event(&gate.as_event(), 1)
                .unwrap();
            assert!(!premature, "consumer finished before its Metal 4 producer");
            let (tx, rx) = std::sync::mpsc::channel();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })
                .unwrap();
            rx.recv().unwrap().unwrap();
            let data = buffer.slice(..).get_mapped_range().unwrap();
            let center = (64 * 128 + 64) * bytes_per_pixel as usize;
            if format == wgpu::TextureFormat::Rgba16Float {
                let red = u16::from_le_bytes([data[center], data[center + 1]]);
                let green = u16::from_le_bytes([data[center + 2], data[center + 3]]);
                assert!(
                    (0x43f0..=0x4410).contains(&red),
                    "scaled red channel: {red:#x}"
                );
                assert!(green < 0x2000, "scaled green channel: {green:#x}");
            } else {
                let red = data[center
                    + if format == wgpu::TextureFormat::Bgra8Unorm {
                        2
                    } else {
                        0
                    }];
                let green = data[center + 1];
                assert!(
                    red >= 250 && green <= 5,
                    "scaled {format:?} red={red} green={green}"
                );
            }
            drop(data);
            buffer.unmap();
            let producer = queue.submit([]).unwrap();
            // SAFETY: the readback is complete and the returned event orders
            // the next empty consumer after this scaling submission.
            let completion = unsafe { scaler.scale_async(&device, producer) }.unwrap();
            assert_eq!(scaler.slots.borrow().len(), 3);
            // SAFETY: strict gating is enabled and no consumer commands are used.
            let submitted = unsafe { completion.submit(&queue, vec![]) }.unwrap();
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submitted),
                    timeout: None,
                })
                .unwrap();
            scaler
                .sequence
                .set(scaler.sequence.get() + super::SURPLUS_IDLE_SUBMISSIONS);
            let producer = queue.submit([]).unwrap();
            // SAFETY: readback has completed; the empty consumer below is
            // ordered after this scaling submission through its completion event.
            let completion = unsafe { scaler.scale_async(&device, producer) }.unwrap();
            assert_eq!(scaler.slots.borrow().len(), 2);
            // SAFETY: strict gating is enabled and no consumer commands are used.
            let submitted = unsafe { completion.submit(&queue, vec![]) }.unwrap();
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submitted),
                    timeout: None,
                })
                .unwrap();
        }
    }
}
