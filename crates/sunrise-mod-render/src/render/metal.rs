//! Metal-Rust interoperability for native render mods.
//!
//! The game renders through wgpu. This module lets a macOS native mod import a 2D texture made
//! with Metal-Rust into the exact wgpu Metal device passed to its render callback.

use objc2::Message;
use objc2_metal::{MTLResource, MTLTextureType};

pub use metal_rust_ffi::{
    Device as MetalDevice, PixelFormat, ResourceOptions, Texture as MetalTexture,
    TextureDescriptor, TextureUsage,
};

/// Why a Metal texture could not be imported into a wgpu device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ImportTextureError {
    /// The supplied wgpu device is not backed by Metal.
    UnsupportedBackend,
    /// The Metal texture and wgpu device do not share one native device.
    DeviceMismatch,
    /// The texture is not a single-sampled, non-array 2D texture with a valid mip chain.
    UnsupportedTextureLayout,
    /// The texture is memoryless or belongs to a drawable's framebuffer-only surface.
    UnsupportedTextureStorage,
    /// The Metal pixel format has no supported wgpu texture format mapping.
    UnsupportedPixelFormat,
    /// Explicit Metal usage flags omit one or more usages requested through wgpu.
    UnsupportedUsage,
    /// The extent is zero, exceeds the wgpu device limit, or the extent or mip count cannot fit a
    /// descriptor type.
    ExtentOutOfRange,
}

/// Imports a Metal-Rust 2D texture into the game's wgpu Metal device.
///
/// The Metal-Rust device is provided alongside the texture so this function can verify that both
/// resources and the game's wgpu device use the same native `MTLDevice`. The returned wgpu texture
/// owns a retained reference to the same native Metal texture. wgpu registers and destroys its
/// HAL wrapper through `create_texture_from_hal`.
///
/// Supported Metal formats are RGBA8/BGRA8 unorm and sRGB, RGBA16 float, R16 float, RG16 float,
/// and Depth32 float. The Metal allocation must include every usage requested through `usage`;
/// `view_formats` additionally requires Metal's pixel-format-view usage.
///
/// # Safety
///
/// - Call this on a thread on which `metal_device` and `source` satisfy Metal-Rust's thread-bound
///   contracts. Do not move either wrapper across threads.
/// - The texture must be initialized before wgpu reads it, and `initial_state` must describe its
///   actual state when imported.
/// - The texture must be a base Metal texture, not a texture view. Its storage allocation and
///   mip layout must match the metadata this function reads from it.
/// - `usage` and `view_formats` must be valid for the texture and the wgpu device. Do not import
///   the same native allocation more than once into overlapping wgpu wrappers; wgpu tracks
///   hazards by wrapper, not by native Metal object identity.
/// - Synchronize external Metal work with wgpu work. Before wgpu accesses the texture, all
///   conflicting Metal command buffers must have completed; before Metal reuses it, all
///   conflicting wgpu submissions must have completed. Retaining the Objective-C object and Rust
///   borrows do not provide GPU synchronization.
/// - Do not destroy, alias for conflicting access, or reuse the underlying allocation while a
///   submitted wgpu command buffer can still access it. The imported wgpu texture owns an
///   additional retain, but does not extend a drawable's frame or presentation lifetime.
/// - If the texture was obtained from a drawable, stop using it when that drawable's frame ends.
pub unsafe fn import_texture_2d(
    device: &wgpu::Device,
    metal_device: &MetalDevice,
    source: &MetalTexture,
    label: Option<&str>,
    usage: wgpu::TextureUsages,
    view_formats: &[wgpu::TextureFormat],
    initial_state: wgpu::wgt::TextureUses,
) -> Result<wgpu::Texture, ImportTextureError> {
    if !matches!(source.texture_type(), Ok(metal_rust_ffi::TextureType::D2)) {
        return Err(ImportTextureError::UnsupportedTextureLayout);
    }
    let (depth, array_length, mip_count, sample_count) = source.layout();
    if depth != 1 || array_length != 1 || sample_count != 1 || mip_count == 0 {
        return Err(ImportTextureError::UnsupportedTextureLayout);
    }
    if source.is_framebuffer_only()
        || source.storage_mode() == metal_rust_ffi::StorageMode::Memoryless
    {
        return Err(ImportTextureError::UnsupportedTextureStorage);
    }

    let format =
        wgpu_format(source.pixel_format()).ok_or(ImportTextureError::UnsupportedPixelFormat)?;
    let mut required_metal_usage = 0usize;
    if usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        required_metal_usage |= TextureUsage::SHADER_READ.as_raw();
    }
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        required_metal_usage |= TextureUsage::SHADER_WRITE.as_raw();
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        required_metal_usage |= TextureUsage::RENDER_TARGET.as_raw();
    }
    if view_formats
        .iter()
        .any(|view_format| *view_format != format)
    {
        required_metal_usage |= TextureUsage::PIXEL_FORMAT_VIEW.as_raw();
    }
    let metal_usage = source.usage().as_raw();
    // Metal defines these flags as lifetime usage declarations that may guide driver
    // optimizations. Unknown means the producer supplied no explicit declaration to compare;
    // the caller still has to guarantee the requested usages are valid for the allocation.
    if metal_usage != TextureUsage::UNKNOWN.as_raw()
        && metal_usage & required_metal_usage != required_metal_usage
    {
        return Err(ImportTextureError::UnsupportedUsage);
    }

    let width = u32::try_from(source.width()).map_err(|_| ImportTextureError::ExtentOutOfRange)?;
    let height =
        u32::try_from(source.height()).map_err(|_| ImportTextureError::ExtentOutOfRange)?;
    let mip_level_count =
        u32::try_from(mip_count).map_err(|_| ImportTextureError::ExtentOutOfRange)?;
    let limits = device.limits();
    let largest_dimension = width.max(height);
    let max_mip_level_count = u32::BITS - largest_dimension.leading_zeros();
    if width == 0
        || height == 0
        || width > limits.max_texture_dimension_2d
        || height > limits.max_texture_dimension_2d
    {
        return Err(ImportTextureError::ExtentOutOfRange);
    }
    if mip_level_count > max_mip_level_count {
        return Err(ImportTextureError::UnsupportedTextureLayout);
    }

    // SAFETY: the source wrapper remains borrowed on its owning thread; its native device
    // identity is checked against both the Metal-Rust device and the wgpu device below.
    let raw_source = unsafe { source.as_mtl_texture() };
    let source_device = raw_source.device();
    // SAFETY: this access is limited to pointer identity on the source's owning thread; no
    // ownership is transferred and both wrappers remain borrowed for the duration of the check.
    let raw_metal_device = unsafe { metal_device.as_mtl_device() };
    if !std::ptr::eq(&*source_device, raw_metal_device) {
        return Err(ImportTextureError::DeviceMismatch);
    }
    // SAFETY: this function only imports into the existing wgpu device; the backend guard is held
    // through both HAL calls below, and the device identities are checked before import.
    let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }
        .ok_or(ImportTextureError::UnsupportedBackend)?;
    if !std::ptr::eq(&**hal_device.raw_device(), raw_metal_device) {
        return Err(ImportTextureError::DeviceMismatch);
    }

    let descriptor = wgpu::TextureDescriptor {
        label,
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats,
    };
    let retained_texture = raw_source.retain();
    // SAFETY: the checks above derive and verify the texture type, dimensions, sample count, mip
    // count, pixel format, usages, and native device. Initialization and GPU synchronization are
    // caller obligations documented on this function.
    let hal_texture = unsafe {
        wgpu::hal::metal::Device::texture_from_raw(
            retained_texture,
            format,
            MTLTextureType::Type2D,
            1,
            mip_level_count,
            wgpu::hal::CopyExtent {
                width,
                height,
                depth: 1,
            },
            None,
        )
    };
    // SAFETY: the HAL texture came from the guarded HAL device above, its descriptor metadata
    // matches the Metal resource, and `initial_state` is supplied by the caller under this
    // function's safety contract. wgpu-core registers and retires this raw texture.
    Ok(unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(
            hal_texture,
            &descriptor,
            initial_state,
        )
    })
}

fn wgpu_format(pixel_format: PixelFormat) -> Option<wgpu::TextureFormat> {
    Some(match pixel_format {
        PixelFormat::RGBA8_UNORM => wgpu::TextureFormat::Rgba8Unorm,
        PixelFormat::BGRA8_UNORM => wgpu::TextureFormat::Bgra8Unorm,
        PixelFormat::RGBA8_UNORM_SRGB => wgpu::TextureFormat::Rgba8UnormSrgb,
        PixelFormat::BGRA8_UNORM_SRGB => wgpu::TextureFormat::Bgra8UnormSrgb,
        PixelFormat::RGBA16_FLOAT => wgpu::TextureFormat::Rgba16Float,
        PixelFormat::R16_FLOAT => wgpu::TextureFormat::R16Float,
        PixelFormat::RG16_FLOAT => wgpu::TextureFormat::Rg16Float,
        PixelFormat::DEPTH32_FLOAT => wgpu::TextureFormat::Depth32Float,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_metal_formats_map_to_matching_wgpu_formats() {
        let formats = [
            (PixelFormat::RGBA8_UNORM, wgpu::TextureFormat::Rgba8Unorm),
            (PixelFormat::BGRA8_UNORM, wgpu::TextureFormat::Bgra8Unorm),
            (
                PixelFormat::RGBA8_UNORM_SRGB,
                wgpu::TextureFormat::Rgba8UnormSrgb,
            ),
            (
                PixelFormat::BGRA8_UNORM_SRGB,
                wgpu::TextureFormat::Bgra8UnormSrgb,
            ),
            (PixelFormat::RGBA16_FLOAT, wgpu::TextureFormat::Rgba16Float),
            (PixelFormat::R16_FLOAT, wgpu::TextureFormat::R16Float),
            (PixelFormat::RG16_FLOAT, wgpu::TextureFormat::Rg16Float),
            (
                PixelFormat::DEPTH32_FLOAT,
                wgpu::TextureFormat::Depth32Float,
            ),
        ];

        for (metal, expected_wgpu) in formats {
            assert_eq!(wgpu_format(metal), Some(expected_wgpu));
        }
        assert_eq!(wgpu_format(PixelFormat::INVALID), None);
    }

    #[test]
    #[ignore = "requires a macOS Metal adapter; run with --ignored --nocapture"]
    fn imports_a_metal_texture_into_the_matching_wgpu_device() {
        let metal_device = MetalDevice::system_default().expect("Metal system device");
        let metal_descriptor = TextureDescriptor::new_2d(
            PixelFormat::RGBA8_UNORM,
            4,
            4,
            ResourceOptions::SHARED,
            TextureUsage::SHADER_READ,
        )
        .expect("Metal texture descriptor");
        let metal_texture = metal_device
            .new_texture(&metal_descriptor)
            .expect("Metal texture");

        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal wgpu adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");

        // Exercise a real Metal 4 submission on the exact MTLDevice owned by wgpu-hal.
        // SAFETY: the guard stays alive through the interop operation; no wgpu resource is
        // accessed or destroyed by the Metal 4 submission, and the device remains alive.
        let hal_device =
            unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal HAL device");
        let metal4_device = hal_device.metal_rust_facade_device();
        let metal4_queue = metal4_device
            .new_mtl4_command_queue()
            .expect("Metal 4 command queue on wgpu device");
        let allocator = metal4_device
            .new_mtl4_command_allocator()
            .expect("Metal 4 command allocator");
        let buffer = metal4_device
            .new_buffer(16, metal_rust::ResourceOptions::SHARED)
            .expect("shared Metal buffer");
        let mut recording = metal4_device
            .new_mtl4_command_buffer()
            .expect("Metal 4 command buffer")
            .begin(&allocator, None)
            .expect("begin Metal 4 recording");
        recording
            .compute_encoder()
            .expect("Metal 4 compute encoder")
            .fill_buffer(&buffer, 0..16, 0xA5)
            .expect("encode Metal 4 buffer fill");
        let ended = recording.end().expect("end Metal 4 recording");
        let completed = metal4_queue
            .submit(vec![ended], None)
            .expect("submit Metal 4 command buffer")
            .wait()
            .expect("wait for Metal 4 completion");
        assert_eq!(completed.count(), 1);
        assert_eq!(buffer.read(0, 16).expect("read shared buffer"), [0xA5; 16]);

        // SAFETY: this test creates the texture and both devices on the same thread. It imports
        // the texture before any GPU access, uses its exact format and dimensions, and declares
        // UNINITIALIZED because the test never reads the texture contents.
        let imported = unsafe {
            import_texture_2d(
                &device,
                &metal_device,
                &metal_texture,
                Some("Metal-Rust interop smoke test"),
                wgpu::TextureUsages::TEXTURE_BINDING,
                &[],
                wgpu::wgt::TextureUses::UNINITIALIZED,
            )
        }
        .expect("Metal texture import");

        assert_eq!(imported.width(), 4);
        assert_eq!(imported.height(), 4);
    }
}
