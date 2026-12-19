#![cfg(target_os = "macos")]
#![deny(unsafe_op_in_unsafe_fn)]

//! Safe, ordered MetalFX integration for Sunrise's wgpu renderer.

use metal_rust_ffi::{
    PixelFormat, SpatialScaler as FfiSpatialScaler, SpatialScalerDescriptor, Texture,
};
use std::cell::Cell;

pub mod interpolation;
pub mod metal4_culling;
pub mod metal4_terrain;
pub mod motion_conversion;

/// A MetalFX spatial scaler bound to one wgpu Metal device and a pair of textures.
pub struct SpatialScaler {
    scaler: FfiSpatialScaler,
    _input: Texture,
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
        SpatialScalerDescriptor::new()
            .is_ok_and(|descriptor| descriptor.supports_device(&metal_device))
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
        let format = metal_format(input.format()).ok_or_else(|| {
            format!(
                "MetalFX does not support Sunrise format {:?}",
                input.format()
            )
        })?;

        // SAFETY: the guard borrows wgpu's live Metal HAL device for this construction.
        let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or_else(|| "active wgpu device is not Metal".to_owned())?;
        let metal_device = hal_device.metal_rust_device();
        let descriptor = SpatialScalerDescriptor::new().map_err(|error| error.message)?;
        if !descriptor.supports_device(&metal_device) {
            return Err("active Metal device does not support MetalFX spatial scaling".to_owned());
        }
        descriptor
            .configure(
                format,
                format,
                input_size[0] as usize,
                input_size[1] as usize,
                output_size[0] as usize,
                output_size[1] as usize,
            )
            .map_err(|error| error.message)?;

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
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        // SAFETY: the HAL guards borrow the live wgpu textures; Metal-Rust retains those exact
        // MTLTexture objects. They remain owned by `input` and `output` for this scaler's life.
        let input_texture = {
            let input_hal = unsafe { input.as_hal::<wgpu::hal::api::Metal>() }
                .ok_or_else(|| "MetalFX input texture is not backed by Metal".to_owned())?;
            unsafe { Texture::from_mtl_texture(input_hal.raw_handle()) }
        };
        let output_texture = {
            let output_hal = unsafe { output.as_hal::<wgpu::hal::api::Metal>() }
                .ok_or_else(|| "MetalFX output texture is not backed by Metal".to_owned())?;
            unsafe { Texture::from_mtl_texture(output_hal.raw_handle()) }
        };
        let scaler = descriptor
            .new_scaler(&metal_device)
            .map_err(|error| error.message)?;
        scaler
            .set_input_content_size(input_size[0] as usize, input_size[1] as usize)
            .map_err(|error| error.message)?;
        scaler
            .set_textures(Some(&input_texture), Some(&output_texture))
            .map_err(|error| error.message)?;
        let output_view = output.create_view(&Default::default());

        Ok(Self {
            scaler,
            _input: input_texture,
            _output: output,
            output_view,
            output_initialized: Cell::new(false),
        })
    }

    /// Initializes the destination through wgpu before it is first written by MetalFX.
    pub fn prepare_output(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.output_initialized.replace(true) {
            return;
        }
        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &self.output_view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })];
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Initialize MetalFX spatial output"),
            color_attachments: &attachments,
            ..Default::default()
        }));
    }

    /// Encodes the scaler into an otherwise-unused wgpu Metal command buffer.
    /// Finish that encoder immediately afterward; wgpu forbids mixing its safe
    /// recording methods with `as_hal_mut` on one encoder.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) -> Result<(), &'static str> {
        // SAFETY: this callback exclusively borrows the active wgpu encoder. The HAL bridge
        // checks that its MTLCommandBuffer is recording and has no active native encoder.
        let encoded = unsafe {
            encoder.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|hal_encoder| {
                hal_encoder.is_some_and(|hal| hal.encode_metal_fx_spatial_scaler(&self.scaler))
            })
        };
        encoded
            .then_some(())
            .ok_or("wgpu encoder is not an idle Metal command buffer")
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
        });
        assert!(SpatialScaler::supports(&device, input.format()));
        SpatialScaler::new(&device, &input, [128, 128]).expect("spatial scaler creation");
    }
}
