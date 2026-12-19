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
    seeded: bool,
    output_initialized: bool,
    reported: bool,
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
            ),
            output: Self::color_texture(
                device,
                output_size,
                wgpu::TextureFormat::Rgba16Float,
                "MetalFX interpolated frame",
            ),
            interpolator,
            seeded: false,
            output_initialized: false,
            reported: false,
            #[cfg(test)]
            generated: 0,
        }
    }

    fn color_texture(
        device: &wgpu::Device,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        label: &'static str,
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
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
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
        if !self.seeded || reset {
            encoder.copy_texture_to_texture(
                color.as_image_copy(),
                self.previous.as_image_copy(),
                color.size(),
            );
            self.seeded = true;
        }
        let output_view = self.output.create_view(&Default::default());
        // Initialize through wgpu before native access, so wgpu's resource tracker
        // does not later clear an externally written texture.
        if !self.output_initialized {
            drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Initialize MetalFX frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            }));
            self.output_initialized = true;
        }
        let next = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Frame after MetalFX interpolation"),
        });
        let before = std::mem::replace(encoder, next);
        let submitted = queue.submit([before.finish()]);
        // SAFETY: the producer submission includes all input writes; execution waits
        // synchronously, and the render thread owns these textures through the call.
        let result = unsafe {
            effect.interpolate_wgpu_and_wait(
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
                    reset,
                },
            )
        };
        let ready = match result {
            Ok(ready) => ready,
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
