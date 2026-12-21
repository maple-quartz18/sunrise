#![cfg(target_os = "macos")]
#![deny(unsafe_op_in_unsafe_fn)]

//! Safe, ordered MetalFX integration for Sunrise's wgpu renderer.

use metal_rust_ffi::PixelFormat;
use std::cell::Cell;

pub mod interpolation;
pub mod metal4_culling;
pub mod metal4_terrain;
pub mod motion_conversion;
mod native_pending;
pub mod spatial4;

/// Check MetalFX's runtime texture requirements before assigning a native texture.
fn validate_native_texture(
    texture: &metal_rust::Texture,
    required: usize,
    label: &str,
    private: bool,
) -> Result<(), String> {
    let actual = texture.usage().as_raw();
    if actual & required != required {
        return Err(format!(
            "MetalFX {label} usage {actual:#x} lacks required bits {required:#x}"
        ));
    }
    if private && texture.storage_mode() != metal_rust::StorageMode::Private {
        return Err(format!("MetalFX {label} must use private storage"));
    }
    Ok(())
}

/// A MetalFX spatial scaler bound to one wgpu Metal device and a pair of textures.
pub struct SpatialScaler {
    scaler: spatial4::Spatial4,
    _input: wgpu::Texture,
    _output: wgpu::Texture,
    output_view: wgpu::TextureView,
    output_initialized: Cell<bool>,
}

impl SpatialScaler {
    /// Whether the active wgpu device is Metal and its native device supports MetalFX spatial scaling.
    pub fn supports(device: &wgpu::Device, format: wgpu::TextureFormat) -> bool {
        if metal_format(format).is_none() {
            return false;
        }
        // SAFETY: the guard only reads the live HAL device during this call.
        let Some(hal_device) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
            return false;
        };
        let metal_device = hal_device.metal_rust_device();
        metal_rust::SpatialScalerDescriptor::new()
            .is_ok_and(|descriptor| descriptor.supports_metal4_fx(&metal_device))
    }

    /// Creates an MTLFX spatial scaler from `input` and allocates its full-resolution output.
    pub fn new(
        device: &wgpu::Device,
        input: &wgpu::Texture,
        output_size: [u32; 2],
    ) -> Result<Self, String> {
        let input_size = [input.width(), input.height()];
        if input_size.contains(&0) || output_size.contains(&0) {
            return Err("MetalFX dimensions must be non-zero".to_owned());
        }
        // sRGB textures cannot be storage bindings, and BGRA8 storage is an
        // optional device feature. MetalFX's native usage check below decides
        // whether the flags available for this format satisfy the effect.
        let storage_supported = match input.format() {
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba16Float => true,
            wgpu::TextureFormat::Bgra8Unorm => device
                .features()
                .contains(wgpu::Features::BGRA8UNORM_STORAGE),
            _ => false,
        };
        let storage = if storage_supported {
            wgpu::TextureUsages::STORAGE_BINDING
        } else {
            wgpu::TextureUsages::empty()
        };
        let output = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Sunrise MetalFX spatial output"),
            size: wgpu::Extent3d {
                width: output_size[0],
                height: output_size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: input.format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | storage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });

        let scaler = spatial4::Spatial4::new(device, input, &output)?;
        let output_view = output.create_view(&Default::default());

        Ok(Self {
            scaler,
            _input: input.clone(),
            _output: output,
            output_view,
            output_initialized: Cell::new(false),
        })
    }

    /// Orders the previous wgpu consumer before MetalFX writes this destination again.
    pub fn prepare_output(&self, encoder: &mut wgpu::CommandEncoder) {
        let initialized = self.output_initialized.replace(true);
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &self.output_view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: if initialized {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                },
                store: wgpu::StoreOp::Store,
            },
        })];
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Initialize MetalFX spatial output"),
            color_attachments: &attachments,
            ..Default::default()
        }));
    }

    /// Schedule the scaler after the exact producer submission.
    ///
    /// # Safety
    /// The submission must include `prepare_output` and all input writes. The
    /// caller must gate every output consumer on the returned completion, and
    /// order subsequent input/output writes after those consumers.
    pub unsafe fn scale_async(
        &self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
    ) -> Result<interpolation::ConsumerWait, String> {
        // SAFETY: forwarded to the caller, which owns the frame's GPU ordering.
        unsafe { self.scaler.scale_async(device, submission) }
    }

    /// The MetalFX output texture at the requested display resolution.
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.output_view
    }
}

fn metal_format(format: wgpu::TextureFormat) -> Option<PixelFormat> {
    Some(match format {
        wgpu::TextureFormat::Rgba8Unorm => PixelFormat::RGBA8_UNORM,
        wgpu::TextureFormat::Bgra8Unorm => PixelFormat::BGRA8_UNORM,
        wgpu::TextureFormat::Rgba8UnormSrgb => PixelFormat::RGBA8_UNORM_SRGB,
        wgpu::TextureFormat::Bgra8UnormSrgb => PixelFormat::BGRA8_UNORM_SRGB,
        wgpu::TextureFormat::Rgba16Float => PixelFormat::RGBA16_FLOAT,
        _ => return None,
    })
}

#[cfg(test)]
mod spatial_interop_tests {
    use super::SpatialScaler;

    #[test]
    #[ignore]
    fn creates_scaler_without_recursive_texture_locks() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, _) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let input = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        assert!(SpatialScaler::supports(&device, input.format()));
        SpatialScaler::new(&device, &input, [128, 128]).expect("spatial scaler creation");
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
        ] {
            let input = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            SpatialScaler::new(&device, &input, [128, 128]).expect("8-bit spatial scaler creation");
        }
    }
}
