//! Experimental preparation of the live frame-generation inputs for MetalFX.

#[cfg(test)]
pub(super) fn requested() -> bool {
    std::env::var_os("SUNRISE_EXPERIMENTAL_METALFX_FRAMEGEN").is_some_and(|v| v == "1")
}

pub(super) struct Inputs {
    converter: sunrise_metalfx::motion_conversion::MotionConverter,
    size: [u32; 2],
    motion: wgpu::Texture,
    output_size: [u32; 2],
    color_format: wgpu::TextureFormat,
    previous: wgpu::Texture,
    output: wgpu::Texture,
    interpolator: Option<sunrise_metalfx::interpolation::Interpolator>,
    completion: Option<sunrise_metalfx::interpolation::ConsumerWait>,
    seeded: bool,
    output_initialized: bool,
    reported: bool,
    reported_matrices: bool,
    #[cfg(test)]
    pub(super) generated: u64,
}

impl Inputs {
    #[cfg(test)]
    pub(super) fn disable_for_test(&mut self) {
        self.interpolator = None;
    }
    pub fn new(
        device: &wgpu::Device,
        size: [u32; 2],
        output_size: [u32; 2],
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let interpolator = match sunrise_metalfx::interpolation::Interpolator::new_with_color_format(
            device,
            size,
            output_size,
            color_format,
        ) {
            Ok(interpolator) => Some(interpolator),
            Err(error) => {
                log::warn!("Sunrise MetalFX frame interpolation unavailable: {error}");
                None
            }
        };
        Self {
            converter: sunrise_metalfx::motion_conversion::MotionConverter::new(device),
            size,
            motion: Self::motion_texture(device, size),
            output_size,
            color_format,
            previous: Self::color_texture(
                device,
                output_size,
                color_format,
                "MetalFX previous frame",
                false,
            ),
            output: Self::color_texture(
                device,
                output_size,
                wgpu::TextureFormat::Rgba16Float,
                "MetalFX interpolated frame",
                true,
            ),
            interpolator,
            completion: None,
            seeded: false,
            output_initialized: false,
            reported: false,
            reported_matrices: false,
            #[cfg(test)]
            generated: 0,
        }
    }

    fn color_texture(
        device: &wgpu::Device,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        label: &'static str,
        storage: bool,
    ) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | if storage {
                    wgpu::TextureUsages::STORAGE_BINDING
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn motion_texture(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MetalFX motion vectors"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        motion: &wgpu::Texture,
        size: [u32; 2],
    ) {
        if self.interpolator.is_none() {
            return;
        }
        if self.size != size {
            self.motion = Self::motion_texture(device, size);
            self.size = size;
        }
        self.converter.encode(
            device,
            encoder,
            &motion.create_view(&Default::default()),
            &self.motion.create_view(&Default::default()),
        );
    }

    pub fn matches(&self, input: [u32; 2], output: [u32; 2], format: wgpu::TextureFormat) -> bool {
        self.size == input && self.output_size == output && self.color_format == format
    }

    pub fn fixture_outputs(&self) -> (&wgpu::Texture, &wgpu::Texture) {
        (&self.motion, &self.output)
    }

    pub fn take_completion(&mut self) -> Option<sunrise_metalfx::interpolation::ConsumerWait> {
        self.completion.take()
    }

    #[allow(unsafe_code)] // The exclusive renderer owns the textures across the synchronous handoff.
    pub fn generate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::Texture,
        depth: &wgpu::Texture,
        camera: &super::Camera,
        delta: f32,
        reset: bool,
    ) -> Result<Option<wgpu::TextureView>, String> {
        let Some(effect) = &mut self.interpolator else {
            return Ok(None);
        };
        // All subsequently encoded consumer command buffers receive a private
        // gate, released only by the submit carrying the completion event.
        let hal_queue =
            unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal queue unavailable")?;
        hal_queue
            .enable_strict_event_sync()
            .map_err(|e| format!("{e:?}"))?;
        drop(hal_queue);
        if !self.seeded || reset {
            encoder.copy_texture_to_texture(
                color.as_image_copy(),
                self.previous.as_image_copy(),
                color.size(),
            );
            self.seeded = true;
        }
        let previous_view = self.previous.create_view(&Default::default());
        let output_view = self.output.create_view(&Default::default());
        // Register both textures with wgpu on every frame. Its hazard tracking
        // then orders this producer after the preceding history copy and output
        // consumer, before the native Metal 4 queue reads/writes them again.
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Order MetalFX history and output"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &previous_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: if self.output_initialized {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                }),
            ],
            ..Default::default()
        }));
        self.output_initialized = true;
        let next = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Frame after MetalFX interpolation"),
        });
        let before = std::mem::replace(encoder, next);
        let submitted = queue
            .submit([before.finish()])
            .ok_or("wgpu interpolation producer submission failed")?;
        // SAFETY: the producer submission includes all input writes and the
        // texture ordering pass; the completion event gates later consumers.
        let result = unsafe {
            effect.interpolate_wgpu_async(
                device,
                submitted,
                sunrise_metalfx::interpolation::WgpuFrame {
                    previous: &self.previous,
                    current: color,
                    depth,
                    motion: &self.motion,
                    output: &self.output,
                    delta_seconds: delta,
                    near: camera.near,
                    far: camera.far,
                    fov_degrees: camera.fov_y.to_degrees(),
                    aspect_ratio: self.output_size[0] as f32 / self.output_size[1] as f32,
                    camera_matrices: camera.matrices.map(|matrices| {
                        sunrise_metalfx::interpolation::CameraMatrices {
                            world_to_view: matrices.world_to_view.to_cols_array_2d(),
                            view_to_clip: matrices.view_to_clip.to_cols_array_2d(),
                        }
                    }),
                    reset,
                },
            )
        };
        let ready = match result {
            Ok((ready, completion)) => {
                self.completion = Some(completion);
                if effect.camera_matrices_active() && !self.reported_matrices {
                    log::info!("Sunrise MetalFX frame interpolation: camera matrices active");
                    self.reported_matrices = true;
                }
                ready
            }
            Err(error) => {
                // A failed native submission poisons the queue. Do not recreate
                // it every frame; a mode change or resize creates fresh inputs.
                self.interpolator = None;
                return Err(error);
            }
        };
        encoder.copy_texture_to_texture(
            color.as_image_copy(),
            self.previous.as_image_copy(),
            color.size(),
        );
        #[cfg(test)]
        if ready {
            self.generated += 1;
        }
        if ready && !self.reported {
            log::info!(
                "Sunrise MetalFX frame interpolation: generated frame ready (input {:?}, output {:?}, color {:?})",
                self.size,
                self.output_size,
                self.color_format
            );
            self.reported = true;
        }
        Ok(ready.then_some(output_view))
    }
}
