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
/// - `initial_state` must describe the actual state when imported. Set
///   `contents_initialized` only if every subresource already has defined contents;
///   otherwise wgpu must initialize it before reads.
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
    contents_initialized: bool,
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
        texture_binding_view_dimension: None,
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
            contents_initialized,
        )
    })
}

/// Retains the native Metal allocation behind a wgpu texture as a Metal-Rust texture.
///
/// The returned wrapper owns an Objective-C retain of the same `MTLTexture`; it does not
/// transfer wgpu's resource tracking or establish GPU synchronization.
///
/// # Safety
///
/// - Keep `source` and its owning wgpu device alive until all Metal work using the returned
///   wrapper has completed.
/// - Call and use the wrapper on a thread that satisfies Metal-Rust's thread-bound contract.
/// - Synchronize conflicting wgpu and Metal accesses with an explicit GPU handoff. The retain
///   and the `as_hal` guard are not fences, and wgpu tracks hazards by wrapper rather than by
///   native object identity.
pub unsafe fn retain_wgpu_metal_texture(
    source: &wgpu::Texture,
) -> Result<MetalTexture, ImportTextureError> {
    // SAFETY: the caller upholds the wgpu raw-handle contract and keeps `source` alive for the
    // lifetime of external Metal work. The returned guard borrows the HAL wrapper.
    let Some(hal_texture) = (unsafe { source.as_hal::<wgpu::hal::api::Metal>() }) else {
        return Err(ImportTextureError::UnsupportedBackend);
    };
    // SAFETY: wgpu-hal owns this live MTLTexture for as long as `hal_texture` is borrowed; the
    // FFI constructor only retains that exact object, leaving GPU synchronization to the caller.
    Ok(unsafe { metal_rust_ffi::Texture::from_mtl_texture(hal_texture.raw_handle()) })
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
    #[ignore]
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
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");

        // Exercise a real Metal 4 submission on the exact MTLDevice owned by wgpu-hal.
        // SAFETY: the guard stays alive through the interop operation; no wgpu resource is
        // accessed or destroyed by the Metal 4 submission, and the device remains alive.
        let hal_device =
            unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal HAL device");
        const BUFFER_SIZE: u64 = 4096;
        let wgpu_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal-Rust HAL resource import"),
            size: BUFFER_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        // SAFETY: the buffer guard borrows a live HAL resource created by the
        // same wgpu device whose native Metal device is held above.
        let hal_buffer =
            unsafe { wgpu_buffer.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal buffer");
        // SAFETY: this buffer was created by `hal_device` and remains alive
        // through Metal 4 completion; no conflicting wgpu GPU access is active.
        let imported_buffer = unsafe { hal_device.metal_rust_buffer(&hal_buffer) }
            .expect("import wgpu MTLBuffer into Metal-Rust");
        assert_eq!(imported_buffer.length(), BUFFER_SIZE as usize);
        eprintln!(
            "HARDWARE_PASS: Metal-Rust retained wgpu MTLBuffer (length={}, storage={:?}) on the active wgpu Metal device",
            imported_buffer.length(),
            imported_buffer.storage_mode()
        );
        drop(hal_buffer);

        let metal4_device = hal_device.metal_rust_device();
        let metal4_queue = metal4_device
            .new_mtl4_command_queue()
            .expect("Metal 4 command queue on wgpu device");
        let readback = metal4_device
            .new_buffer(BUFFER_SIZE as usize, metal_rust::ResourceOptions::SHARED)
            .expect("shared Metal 4 readback buffer");
        let residency = metal4_device
            .new_residency_set(&metal_rust::metal::ResidencySetDescriptor::new().unwrap())
            .expect("Metal 4 residency set");
        residency
            .add_allocations(&[
                metal_rust::metal::ResidencyAllocation::Buffer(&imported_buffer),
                metal_rust::metal::ResidencyAllocation::Buffer(&readback),
            ])
            .expect("register imported and readback buffers");
        residency.commit().expect("commit residency set");
        metal4_queue
            .add_residency_set(&residency)
            .expect("add residency set to Metal 4 queue");
        let allocator = metal4_device
            .new_mtl4_command_allocator()
            .expect("Metal 4 command allocator");
        let fence = metal4_device.new_fence().expect("Metal fence");
        let mut recording = metal4_device
            .new_mtl4_command_buffer()
            .expect("Metal 4 command buffer")
            .begin(&allocator, None)
            .expect("begin Metal 4 recording");
        let compute = recording
            .compute_encoder()
            .expect("Metal 4 compute encoder");
        compute
            .fill_buffer(&imported_buffer, 0..BUFFER_SIZE as usize, 0xA5)
            .expect("write into the live wgpu-owned Metal buffer");
        compute
            .update_fence(&fence, metal_rust::metal::Stages::StageBlit)
            .expect("signal completion of the buffer fill");
        compute.end().expect("end Metal 4 fill encoder");
        let compute = recording.compute_encoder().expect("Metal 4 copy encoder");
        compute
            .wait_for_fence(&fence, metal_rust::metal::Stages::StageBlit)
            .expect("wait for the buffer fill before copying");
        compute
            .copy_buffer(&imported_buffer, 0..BUFFER_SIZE as usize, &readback, 0)
            .expect("copy the wgpu buffer into shared readback memory");
        compute.end().expect("end Metal 4 compute encoder");
        let ended = recording.end().expect("end Metal 4 recording");
        let completed = metal4_queue
            .submit(vec![ended], None)
            .expect("submit Metal 4 command buffer")
            .wait()
            .expect("wait for Metal 4 completion");
        assert_eq!(completed.count(), 1);
        assert_eq!(
            readback
                .read(0, BUFFER_SIZE as usize)
                .expect("read shared buffer"),
            [0xA5; BUFFER_SIZE as usize]
        );
        eprintln!(
            "HARDWARE_PASS: Metal 4 compute wrote all {BUFFER_SIZE} bytes of the retained wgpu buffer and copied them back"
        );
        drop(wgpu_buffer);

        let pixels: Vec<u8> = (0..64).map(|i| (i * 3 + 7) as u8).collect();
        metal_texture
            .replace_region_2d(metal_rust_ffi::Region::new_2d(0, 0, 4, 4), 0, &pixels, 16)
            .expect("initialize the entire shared texture before import");
        // SAFETY: CPU initialization is complete; the devices share the same native device,
        // and the initialized texture is not accessed externally until wgpu has finished.
        let imported = unsafe {
            import_texture_2d(
                &device,
                &metal_device,
                &metal_texture,
                Some("Metal-Rust interop smoke test"),
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                &[],
                wgpu::wgt::TextureUses::UNINITIALIZED,
                true,
            )
        }
        .expect("Metal texture import");

        assert_eq!(imported.width(), 4);
        assert_eq!(imported.height(), 4);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("imported Metal texture readback"),
            size: 256 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            imported.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            imported.size(),
        );
        queue
            .submit([encoder.finish()])
            .expect("submit texture readback");
        let (send, recv) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                send.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll readback");
        recv.recv()
            .expect("mapping callback")
            .expect("map readback");
        let mapped = readback.slice(..).get_mapped_range().expect("mapped bytes");
        for row in 0..4 {
            assert_eq!(
                &mapped[row * 256..row * 256 + 16],
                &pixels[row * 16..row * 16 + 16]
            );
        }
        drop(mapped);
        readback.unmap();
        eprintln!(
            "HARDWARE_PASS: initialized Metal texture survived import and wgpu pixel readback"
        );
    }

    #[test]
    #[ignore]
    fn creates_mtl4fx_spatial_scaler_on_the_wgpu_metal_device() {
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal wgpu adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");

        // Use the exact native device wgpu-hal selected. This verifies the Metal-Rust
        // MetalFX path against the game's actual device instead of system_default().
        // SAFETY: the HAL guard stays alive while the borrowed device is used below.
        let hal_device =
            unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal HAL device");
        let metal_device = hal_device.metal_rust_device();
        let descriptor = metal_rust::metal_fx::SpatialScalerDescriptor::new()
            .expect("MetalFX spatial scaler descriptor");
        assert!(
            descriptor.supports_device(&metal_device),
            "MetalFX spatial scaler unsupported on {}",
            metal_device.name()
        );
        assert!(
            descriptor.supports_metal4_fx(&metal_device),
            "Metal 4FX spatial scaler unsupported on {}",
            metal_device.name()
        );
        descriptor
            .configure(
                PixelFormat::RGBA16_FLOAT,
                PixelFormat::RGBA16_FLOAT,
                320,
                180,
                640,
                360,
            )
            .expect("configure MTL4FX spatial scaler");
        let compiler_descriptor =
            metal_rust::metal4::CompilerDescriptor::new().expect("Metal 4 compiler descriptor");
        let compiler = metal_device
            .new_mtl4_compiler(&compiler_descriptor)
            .expect("Metal 4 compiler on wgpu device");
        let scaler = descriptor
            .new_mtl4_scaler(&metal_device, &compiler)
            .expect("MTL4FX spatial scaler on wgpu device");

        assert_eq!(scaler.input_width().expect("scaler input width"), 320);
        assert_eq!(scaler.input_height().expect("scaler input height"), 180);
        assert_eq!(scaler.output_width().expect("scaler output width"), 640);
        assert_eq!(scaler.output_height().expect("scaler output height"), 360);
        eprintln!(
            "MTL4FX spatial scaler created on wgpu Metal device {} for 320x180 -> 640x360",
            metal_device.name()
        );
    }

    #[test]
    #[ignore]
    fn retains_a_wgpu_metal_texture_in_metal_rust() {
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal wgpu adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Metal-Rust retained wgpu texture"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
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

        // SAFETY: the source texture and device stay alive through the wrapper checks; no GPU
        // work is submitted, so there are no external accesses requiring synchronization.
        let retained = unsafe { retain_wgpu_metal_texture(&source) }
            .expect("retain the exact wgpu HAL texture");
        assert_eq!(retained.width(), 4);
        assert_eq!(retained.height(), 4);
        assert_eq!(retained.pixel_format(), PixelFormat::RGBA16_FLOAT);
        eprintln!("retained a wgpu Metal texture through the Metal-Rust FFI boundary");
    }

    #[test]
    #[ignore]
    fn metal4_gpu_culls_and_draws_using_wgpu_resources() {
        use metal_rust::metal::{
            IndexType, Region, ResidencyAllocation, ResidencySetDescriptor, Size, Stages,
        };
        use metal_rust::metal4::{
            ArgumentTableDescriptor, BufferImageLayout, RenderPassDescriptor,
            TextureRegionSelection,
        };

        const WIDTH: u32 = 16;
        const HEIGHT: u32 = 16;
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal wgpu adapter");
        let icb_test =
            std::env::var_os("SUNRISE_EXPERIMENTAL_METAL4_ICB_TEST").is_some_and(|v| v == "1");
        let executor_only =
            std::env::var_os("SUNRISE_TEST_TERRAIN_ICB_EXECUTOR").is_some_and(|v| v == "1");
        let hdr_test =
            executor_only && std::env::var_os("SUNRISE_TEST_TERRAIN_HDR").is_some_and(|v| v == "1");
        assert!(!executor_only || icb_test);
        let target_format = if hdr_test {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let (device, wgpu_queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Metal 4 interop render target"),
            size: wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Metal 4 interop depth target"),
            size: wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let target_view = target.create_view(&Default::default());
        let depth_view = depth.create_view(&Default::default());
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 interop index buffer"),
            size: 8,
            usage: wgpu::BufferUsages::INDEX,
            mapped_at_creation: true,
        });
        index_buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("map wgpu index buffer")
            .copy_from_slice(&[0_u8, 0, 1, 0, 2, 0, 0, 0]);
        index_buffer.unmap();
        let vertices: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 interop vertex buffer"),
            size: 24,
            usage: wgpu::BufferUsages::VERTEX,
            mapped_at_creation: true,
        });
        let vertex_bytes: Vec<u8> = vertices.iter().flat_map(|v| v.to_ne_bytes()).collect();
        vertex_buffer
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(&vertex_bytes);
        vertex_buffer.unmap();
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 interop indexed-indirect arguments"),
            size: 40,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgpu culling shader for Metal 4 interop"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var<storage, read> visible: array<u32>;\n\
                 @group(0) @binding(1) var<storage, read_write> args: array<u32>;\n\
                 @compute @workgroup_size(1) fn main() {\n\
                   if (arrayLength(&visible) >= 1u && arrayLength(&args) >= 10u) {\n\
                     args[0] = select(0u, 3u, visible[0] != 0u);\n\
                     args[1] = 1u; args[2] = 0u; args[3] = 0u; args[4] = 0u;\n\
                     args[5] = args[0]; args[6] = 1u; args[7] = 0u; args[8] = 0u; args[9] = 0u;\n\
                   }\n\
                 }"
                .into(),
            ),
        });
        let wgpu_cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wgpu culling pipeline for Metal 4 interop"),
            layout: None,
            module: &cull_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let packed_icb_test = icb_test
            && std::env::var_os("SUNRISE_EXPERIMENTAL_METAL4_ARGUMENT_BUFFER_TEST")
                .is_some_and(|v| v == "1");
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wgpu render pipeline interop"),
            source: wgpu::ShaderSource::Wgsl(if packed_icb_test {
                "@group(0) @binding(0) var<uniform> tint: vec4<f32>; @group(0) @binding(1) var image: texture_2d<f32>; @group(0) @binding(2) var image_sampler: sampler; @group(0) @binding(3) var image2: texture_2d<f32>; @group(0) @binding(4) var image_sampler2: sampler; @vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { let x = textureSampleLevel(image2, image_sampler2, vec2(0.5), 0.0).g; return vec4(p + vec2(x), 0., 1.); } @fragment fn fs() -> @location(0) vec4<f32> { return tint * textureSample(image, image_sampler, vec2(0.5)) * textureSample(image2, image_sampler2, vec2(0.5)).rrrr; }".into()
            } else if icb_test {
                "@vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0., 1.); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(0., 1., 0., 1.); }".into()
            } else {
                "@group(0) @binding(0) var<uniform> tint: vec4<f32>; @group(0) @binding(1) var image: texture_2d<f32>; @group(0) @binding(2) var image_sampler: sampler; @vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0., 1.); } @fragment fn fs() -> @location(0) vec4<f32> { return tint * textureSample(image, image_sampler, vec2(0.5, 0.5)); }".into()
            }),
        });
        let make_render_pipeline = || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wgpu render pipeline for Metal 4 interop"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &render_shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        }],
                    })],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &render_shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(target_format.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        if packed_icb_test {
            let ordinary = make_render_pipeline();
            let hal = unsafe { ordinary.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            assert!(
                hal.interop_resource_buffer_slot(wgpu::naga::ShaderStage::Fragment)
                    .is_none()
            );
        }
        let wgpu_render_pipeline = if packed_icb_test {
            wgpu::hal::metal::with_metal_rust_packed_icb(make_render_pipeline)
        } else {
            make_render_pipeline()
        };
        if icb_test && !packed_icb_test {
            // Record whether this device accepts wgpu's direct texture/sampler bindings in an
            // ICB-capable pipeline. The non-textured pipeline above remains the rendering test.
            let textured_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ICB direct texture compatibility probe"),
                source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var image: texture_2d<f32>; @group(0) @binding(1) var image_sampler: sampler; @vertex fn vs(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4(p, 0., 1.); } @fragment fn fs() -> @location(0) vec4<f32> { return textureSample(image, image_sampler, vec2(0.5)); }".into()),
            });
            let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let internal_errors = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wgpu render pipeline for Metal 4 interop"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &textured_shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 8,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        }],
                    })],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &textured_shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let internal_error = pollster::block_on(internal_errors.pop());
            let validation_error = pollster::block_on(errors.pop());
            if let Some(error) = internal_error.or(validation_error) {
                let message = error.to_string();
                assert!(
                    message
                        .contains("Fragment shader cannot be used with indirect command buffers"),
                    "unexpected ICB pipeline error: {message}"
                );
                eprintln!("ICB_TEXTURE_PIPELINE_UNAVAILABLE: {message}");
            } else if sunrise_metalfx::metal4_terrain::icb_pipeline_available(&device, &pipeline) {
                eprintln!("ICB_TEXTURE_PIPELINE_AVAILABLE");
            } else {
                eprintln!("ICB_TEXTURE_PIPELINE_UNAVAILABLE: no ICB-capable native variant");
            }
        }
        // Flush and complete wgpu's staging uploads before the independent Metal 4 queue reads
        // these resources. Retaining the MTLBuffer alone does not order producer GPU work.
        wgpu_queue.submit([]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("wait for wgpu buffer uploads before Metal 4");

        // SAFETY: every native object below comes from this device. Keep all wgpu owners alive
        // until Metal 4 completes, with no concurrent wgpu use of these resources.
        let hal_device =
            unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal HAL device");
        let metal_device = hal_device.metal_rust_device();
        // SAFETY: the render pipeline belongs to this device and stays live through submission.
        let hal_render = unsafe { wgpu_render_pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let vertex_slot = hal_render
            .interop_vertex_buffer_slot(0)
            .expect("vertex slot");
        assert_eq!(hal_render.interop_vertex_buffer_slot(1), None);
        let (_vertex_sizes_slot, storage_sizes, vertex_sizes) = hal_render
            .interop_sizes(wgpu::naga::ShaderStage::Vertex)
            .expect("vertex sizes metadata");
        assert!(storage_sizes.is_empty());
        assert_eq!(vertex_sizes, [vertex_slot]);
        if !icb_test || packed_icb_test {
            assert!(
                hal_render
                    .interop_binding(wgpu::naga::ShaderStage::Fragment, 0, 0)
                    .unwrap()
                    .buffer
                    .is_some()
            );
            assert!(
                hal_render
                    .interop_binding(wgpu::naga::ShaderStage::Fragment, 0, 1)
                    .unwrap()
                    .texture
                    .is_some()
            );
            assert!(
                hal_render
                    .interop_binding(wgpu::naga::ShaderStage::Fragment, 0, 2)
                    .unwrap()
                    .sampler
                    .is_some()
            );
        }
        if packed_icb_test {
            assert!(
                hal_render
                    .interop_resource_buffer_slot(wgpu::naga::ShaderStage::Fragment)
                    .is_some()
            );
        }
        let metal_pipeline = if icb_test {
            unsafe { hal_device.metal_rust_icb_render_pipeline(&hal_render) }
                .expect("ICB-capable Metal pipeline")
        } else {
            unsafe { hal_device.metal_rust_render_pipeline(&hal_render) }
                .expect("same-device Metal pipeline")
        };
        let metal_render_state = unsafe { hal_device.metal_rust_render_state(&hal_render) }
            .expect("import wgpu render state");
        assert!(metal_render_state.depth_stencil.is_some());
        drop(hal_render);
        // SAFETY: the pipeline was created by this device and both remain
        // alive through the Metal 4 submission.
        let hal_pipeline = unsafe { wgpu_cull_pipeline.as_hal::<wgpu::hal::api::Metal>() }
            .expect("wgpu Metal compute pipeline");
        let visibility_slot = hal_pipeline
            .interop_buffer_slot(0, 0)
            .expect("visibility slot");
        let indirect_slot = hal_pipeline
            .interop_buffer_slot(0, 1)
            .expect("indirect slot");
        let workgroup = hal_pipeline.interop_workgroup_size();
        let (sizes_slot, sizes_layout) = hal_pipeline.interop_buffer_sizes().expect("sizes slot");
        assert_eq!(sizes_layout.len(), 2);
        let cull_pipeline = unsafe { hal_device.metal_rust_compute_pipeline(&hal_pipeline) }
            .expect("same-device Metal pipeline");
        drop(hal_pipeline);
        let metal_target = metal_rust::Texture::from_ffi_texture(
            unsafe { retain_wgpu_metal_texture(&target) }.expect("retain wgpu render target"),
        );
        // SAFETY: both views and textures remain live through the synchronized Metal work.
        let metal_depth = {
            let view = unsafe { depth_view.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            unsafe { hal_device.metal_rust_render_attachment_texture(&view) }.unwrap()
        };
        let metal_indices = {
            // SAFETY: the guard borrows a live buffer from this device.
            let hal_buffer = unsafe { index_buffer.as_hal::<wgpu::hal::api::Metal>() }
                .expect("wgpu Metal index buffer");
            // SAFETY: it belongs to `hal_device` and stays alive through GPU completion.
            unsafe { hal_device.metal_rust_buffer(&hal_buffer) }.expect("retain wgpu index buffer")
        };
        let metal_vertices = {
            // SAFETY: both objects belong to this live device and remain live through completion.
            let hal = unsafe { vertex_buffer.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            unsafe { hal_device.metal_rust_buffer(&hal) }.unwrap()
        };
        let metal_indirect = {
            // SAFETY: the guard borrows a live buffer from this device.
            let hal_buffer = unsafe { indirect_buffer.as_hal::<wgpu::hal::api::Metal>() }
                .expect("wgpu Metal indirect buffer");
            // SAFETY: it belongs to `hal_device` and stays alive through GPU completion.
            unsafe { hal_device.metal_rust_buffer(&hal_buffer) }
                .expect("retain wgpu indirect buffer")
        };
        let visibility_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 interop GPU culling visibility"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cull_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Metal 4 interop bind group"),
            layout: &wgpu_cull_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: visibility_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indirect_buffer.as_entire_binding(),
                },
            ],
        });
        assert!(cull_group.belongs_to_device(&device));
        // SAFETY: only inspect the borrowed group, do not destroy or submit while the guard lives.
        let group_guard =
            unsafe { cull_group.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal bind group");
        drop(group_guard);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampled = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        wgpu_queue.write_buffer(&uniform, 0, &1_f32.to_ne_bytes().repeat(4));
        wgpu_queue.write_texture(
            sampled.as_image_copy(),
            &[0, 255, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view = sampled.create_view(&Default::default());
        let sampled2 = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        wgpu_queue.write_texture(
            sampled2.as_image_copy(),
            &[255, 0, 0, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let view2 = sampled2.create_view(&Default::default());
        let sampler = device.create_sampler(&Default::default());
        let mut layout_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        if packed_icb_test {
            let mut texture_entry = layout_entries[1];
            texture_entry.binding = 3;
            layout_entries.push(texture_entry);
            let mut sampler_entry = layout_entries[2];
            sampler_entry.binding = 4;
            layout_entries.push(sampler_entry);
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &layout_entries,
        });
        let mut group_entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ];
        if packed_icb_test {
            group_entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&view2),
            });
            group_entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(&sampler),
            });
        }
        let render_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &group_entries,
        });
        assert!(render_group.belongs_to_device(&device));
        // SAFETY: the guard keeps all bindings live and no GPU work runs during this inspection.
        let guard = unsafe { render_group.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let vertex = unsafe {
            hal_device.metal_rust_render_bindings(&guard, wgpu::naga::ShaderStage::Vertex)
        }
        .unwrap();
        let fragment = unsafe {
            hal_device.metal_rust_render_bindings(&guard, wgpu::naga::ShaderStage::Fragment)
        }
        .unwrap();
        use wgpu::hal::metal::MetalRustBindGroupResource as Binding;
        assert!(matches!(
            vertex.first(),
            Some(Binding::Buffer {
                binding: 0,
                offset: 0,
                dynamic_index: None,
                ..
            })
        ));
        assert_eq!(vertex.len(), if packed_icb_test { 5 } else { 3 });
        assert_eq!(fragment.len(), if packed_icb_test { 5 } else { 3 });
        // SAFETY: the group and its wgpu resources remain live through GPU completion.
        let imported_fragment = unsafe {
            hal_device.metal_rust_render_bindings(&guard, wgpu::naga::ShaderStage::Fragment)
        }
        .unwrap();
        assert_eq!(imported_fragment.len(), if packed_icb_test { 5 } else { 3 });
        drop(guard);
        // SAFETY: the guard borrows a live buffer created by this wgpu device.
        let hal_visibility = unsafe { visibility_buffer.as_hal::<wgpu::hal::api::Metal>() }
            .expect("wgpu Metal visibility buffer");
        // SAFETY: it belongs to `hal_device` and remains alive through completion.
        let metal_visibility = unsafe { hal_device.metal_rust_buffer(&hal_visibility) }
            .expect("retain wgpu visibility buffer");
        // Release wgpu's HAL guards before calling queue methods; queue submission acquires the
        // same internal resource lock used by `as_hal`.
        drop(hal_visibility);
        drop(hal_device);

        let mut table_descriptor = ArgumentTableDescriptor::new();
        table_descriptor
            .set_max_buffer_bind_count(
                (visibility_slot.max(indirect_slot).max(sizes_slot) + 1) as usize,
            )
            .unwrap();
        let table = metal_device
            .new_mtl4_argument_table(&table_descriptor)
            .expect("Metal 4 culling argument table");
        table
            .set_buffer(&metal_visibility, 0, visibility_slot as usize)
            .unwrap();
        table
            .set_buffer(&metal_indirect, 0, indirect_slot as usize)
            .unwrap();
        let sizes = metal_device
            .new_buffer(sizes_layout.len() * 4, ResourceOptions::SHARED)
            .expect("runtime array sizes buffer");
        let sizes_bytes: Vec<u8> = sizes_layout
            .iter()
            .flat_map(|&(group, binding, element)| {
                assert_eq!((group, element), (0, 0));
                match binding {
                    0 => 4_u32,
                    1 => 40_u32,
                    _ => panic!("unexpected binding"),
                }
                .to_ne_bytes()
            })
            .collect();
        sizes
            .write(0, &sizes_bytes)
            .expect("write runtime array sizes");
        table.set_buffer(&sizes, 0, sizes_slot as usize).unwrap();
        // SAFETY: the original wgpu pipeline, bind group and resources stay live through
        // the synchronized Metal 4 work; this group matches the shader bindings.
        let vertex_groups: &[(u32, &wgpu::BindGroup)] = if packed_icb_test {
            &[(0, &render_group)]
        } else {
            &[]
        };
        let vertex_table = unsafe {
            sunrise_metalfx::metal4_culling::render_bindings(
                &device,
                &wgpu_render_pipeline,
                vertex_groups,
                &[(0, &vertex_buffer, 0, 24)],
                wgpu::naga::ShaderStage::Vertex,
                icb_test,
            )
        }
        .expect("build Metal 4 vertex table from wgpu resources");
        let fragment_table = unsafe {
            sunrise_metalfx::metal4_culling::render_bindings(
                &device,
                &wgpu_render_pipeline,
                &[(0, &render_group)],
                &[],
                wgpu::naga::ShaderStage::Fragment,
                icb_test,
            )
        }
        .expect("build Metal 4 fragment table from wgpu resources");

        let readback = metal_device
            .new_buffer((WIDTH * HEIGHT * 4) as usize, ResourceOptions::SHARED)
            .expect("Metal 4 shared readback buffer");
        let residency = metal_device
            .new_residency_set(&ResidencySetDescriptor::new().unwrap())
            .expect("Metal 4 residency set");
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&metal_target),
                ResidencyAllocation::Texture(&metal_depth),
                ResidencyAllocation::Buffer(&metal_indices),
                ResidencyAllocation::Buffer(&metal_vertices),
                ResidencyAllocation::Buffer(&metal_indirect),
                ResidencyAllocation::Buffer(&metal_visibility),
                ResidencyAllocation::Buffer(&sizes),
                ResidencyAllocation::Buffer(&readback),
            ])
            .expect("add imported wgpu resources to residency set");
        vertex_table.add_to_residency(&residency).unwrap();
        fragment_table.add_to_residency(&residency).unwrap();
        residency.commit().expect("commit residency set");
        let metal_queue = metal_device
            .new_mtl4_command_queue()
            .expect("Metal 4 queue on wgpu device");
        metal_queue
            .add_residency_set(&residency)
            .expect("add residency set to Metal 4 queue");

        let render_pass = RenderPassDescriptor::new().unwrap();
        render_pass
            .set_color_attachment_load(0, &metal_target)
            .expect("load wgpu color target");
        render_pass
            .set_depth32_attachment_load(&metal_depth)
            .expect("load wgpu depth target");
        for (visible, initial_depth) in [(1_u32, 0.6_f32), (0, 0.6), (1, 0.0)]
            .into_iter()
            .filter(|_| !executor_only)
        {
            wgpu_queue.write_buffer(&visibility_buffer, 0, &visible.to_ne_bytes());
            let mut clear = device.create_command_encoder(&Default::default());
            {
                let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("initialize color and depth before Metal 4"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(initial_depth),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            wgpu_queue.submit([clear.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("wait for wgpu visibility upload before Metal 4");

            let fence = metal_device
                .new_fence()
                .expect("Metal 4 compute/render fence");
            let allocator = metal_device
                .new_mtl4_command_allocator()
                .expect("Metal 4 command allocator");
            let mut commands = metal_device
                .new_mtl4_command_buffer()
                .expect("Metal 4 command buffer")
                .begin(&allocator, None)
                .expect("begin Metal 4 command buffer");
            let compute = commands
                .compute_encoder()
                .expect("Metal 4 GPU culling encoder");
            compute
                .set_compute_pipeline_state(&cull_pipeline)
                .expect("bind GPU culling pipeline");
            compute
                .set_argument_table(Some(&table))
                .expect("bind visibility and indirect buffers");
            compute
                .dispatch_threads(
                    Size::new(1, 1, 1),
                    Size::new(workgroup[0], workgroup[1], workgroup[2]),
                )
                .expect("run GPU culling and generate indirect arguments");
            compute
                .update_fence(&fence, Stages::StageDispatch)
                .expect("signal GPU culling completion");
            compute.end().expect("end Metal 4 culling encoder");

            let render = commands
                .render_encoder(&render_pass, None)
                .expect("Metal 4 render encoder");
            render
                .wait_for_fence(&fence, Stages::StageVertex)
                .expect("wait for GPU culling before drawing");
            render
                .set_render_pipeline_state(&metal_pipeline)
                .expect("bind Metal 4 render pipeline");
            render.set_cull_mode(metal_render_state.cull_mode).unwrap();
            render
                .set_front_facing_winding(metal_render_state.front_winding)
                .unwrap();
            render
                .set_triangle_fill_mode(metal_render_state.fill_mode)
                .unwrap();
            if let Some(clip) = metal_render_state.depth_clip {
                render.set_depth_clip_mode(clip).unwrap();
            }
            render
                .set_depth_stencil_state(metal_render_state.depth_stencil.as_ref())
                .unwrap();
            if let Some((bias, slope, clamp)) = metal_render_state.depth_bias {
                render.set_depth_bias(bias, slope, clamp).unwrap();
            }
            render
                .set_argument_table(
                    Some(&vertex_table.table),
                    metal_rust::metal::RenderStages::RenderStageVertex,
                )
                .expect("bind imported wgpu vertex buffer");
            render
                .set_argument_table(
                    Some(&fragment_table.table),
                    metal_rust::metal::RenderStages::RenderStageFragment,
                )
                .expect("bind imported wgpu fragment resources");
            render
                .draw_indexed_primitives_indirect(
                    metal_rust::PrimitiveType::Triangle,
                    IndexType::IndexTypeUInt16,
                    &metal_indices,
                    0..6,
                    &metal_indirect,
                    0,
                )
                .expect("issue GPU-generated indexed-indirect draw");
            render
                .update_fence(&fence, Stages::StageFragment)
                .expect("signal render completion to readback");
            render.end().expect("end Metal 4 render encoder");

            let copy = commands
                .compute_encoder()
                .expect("Metal 4 readback encoder");
            copy.wait_for_fence(&fence, Stages::StageBlit)
                .expect("wait for render before readback");
            copy.copy_texture_to_buffer(
                &metal_target,
                TextureRegionSelection {
                    slice: 0,
                    level: 0,
                    region: Region::new_2d(0, 0, WIDTH as usize, HEIGHT as usize),
                },
                &readback,
                BufferImageLayout {
                    offset: 0,
                    bytes_per_row: (WIDTH * 4) as usize,
                    bytes_per_image: (WIDTH * HEIGHT * 4) as usize,
                },
                None,
            )
            .expect("copy rendered wgpu target to readback");
            copy.end().expect("end Metal 4 readback encoder");
            metal_queue
                .submit(
                    vec![commands.end().expect("end Metal 4 command buffer")],
                    None,
                )
                .expect("submit Metal 4 cull and render")
                .wait()
                .expect("wait for Metal 4 render completion");
            let pixels = readback
                .read(0, (WIDTH * HEIGHT * 4) as usize)
                .expect("read Metal 4 rendered pixels");
            let center = (((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4) as usize;
            let expected = if visible == 0 || initial_depth == 0.0 {
                [0, 0, 255, 255]
            } else {
                [0, 255, 0, 255]
            };
            assert_eq!(
                &pixels[center..center + 4],
                &expected,
                "visibility {visible} and depth {initial_depth} should control the indexed indirect draw"
            );
        }
        let indices32 = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 12,
            usage: wgpu::BufferUsages::INDEX,
            mapped_at_creation: true,
        });
        indices32
            .slice(..)
            .get_mapped_range_mut()
            .unwrap()
            .copy_from_slice(
                &[0_u32, 1, 2]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect::<Vec<_>>(),
            );
        indices32.unmap();
        // The first page contains a culled draw; the second must draw from
        // the next argument record, so drawing only page zero cannot pass.
        wgpu_queue.write_buffer(&indirect_buffer, 0, &0_u32.to_ne_bytes());
        if executor_only {
            let visible = [3_u32, 1, 0, 0, 0];
            let bytes: Vec<u8> = visible.iter().flat_map(|v| v.to_ne_bytes()).collect();
            wgpu_queue.write_buffer(&indirect_buffer, 20, &bytes);
        }
        let mut producer = device.create_command_encoder(&Default::default());
        {
            let _pass = producer.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.6),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        // SAFETY: all wgpu objects remain live; the helper waits for its producer and native draw.
        unsafe {
            sunrise_metalfx::metal4_terrain::draw_after_wgpu(
                &device,
                &wgpu_queue,
                producer.finish(),
                &target_view,
                &depth_view,
                &[&wgpu_render_pipeline, &wgpu_render_pipeline],
                &render_group,
                &indices32,
                &indirect_buffer,
                &vertex_buffer,
                &[
                    sunrise_metalfx::metal4_terrain::Page {
                        vertices: &vertex_buffer,
                        group: None,
                        first: 0,
                        count: 1,
                    },
                    sunrise_metalfx::metal4_terrain::Page {
                        vertices: &vertex_buffer,
                        group: None,
                        first: 1,
                        count: 1,
                    },
                ],
                packed_icb_test || executor_only,
            )
        }
        .expect("render with the terrain handoff executor");
        if packed_icb_test || executor_only {
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain ICB executor readback"),
                size: 256 * u64::from(HEIGHT),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut copy = device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
            wgpu_queue.submit([copy.finish()]);
            let (send, recv) = std::sync::mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                &device,
                &wgpu_queue,
                &readback.slice(..),
                move |data| send.send(data.unwrap().to_vec()).unwrap(),
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let pixels = recv.recv().unwrap();
            let pixel_bytes = if hdr_test { 8 } else { 4 };
            let center = (HEIGHT as usize / 2) * 256 + (WIDTH as usize / 2) * pixel_bytes;
            let green: &[u8] = if hdr_test {
                &[0, 0, 0, 60, 0, 0, 0, 60]
            } else {
                &[0, 255, 0, 255]
            };
            assert_eq!(
                &pixels[center..center + pixel_bytes],
                green,
                "the terrain ICB executor must draw before the independent ICB test"
            );

            // Run a second frame with both pages culled. This also exercises
            // reuse of the cached encoder pipeline without retaining commands.
            wgpu_queue.write_buffer(&indirect_buffer, 20, &0_u32.to_ne_bytes());
            let mut clear = device.create_command_encoder(&Default::default());
            {
                let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear before all-culled ICB frame"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.6),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            // SAFETY: the same live resources and synchronized ownership apply to this frame.
            unsafe {
                sunrise_metalfx::metal4_terrain::draw_after_wgpu(
                    &device,
                    &wgpu_queue,
                    clear.finish(),
                    &target_view,
                    &depth_view,
                    &[&wgpu_render_pipeline],
                    &render_group,
                    &indices32,
                    &indirect_buffer,
                    &vertex_buffer,
                    &[
                        sunrise_metalfx::metal4_terrain::Page {
                            vertices: &vertex_buffer,
                            group: None,
                            first: 0,
                            count: 1,
                        },
                        sunrise_metalfx::metal4_terrain::Page {
                            vertices: &vertex_buffer,
                            group: None,
                            first: 1,
                            count: 1,
                        },
                    ],
                    true,
                )
            }
            .expect("render all-culled ICB frame");
            let mut copy = device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
            wgpu_queue.submit([copy.finish()]);
            let (send, recv) = std::sync::mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                &device,
                &wgpu_queue,
                &readback.slice(..),
                move |data| send.send(data.unwrap().to_vec()).unwrap(),
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let pixels = recv.recv().unwrap();
            let blue: &[u8] = if hdr_test {
                &[0, 0, 0, 0, 0, 60, 0, 60]
            } else {
                &[0, 0, 255, 255]
            };
            assert_eq!(
                &pixels[center..center + pixel_bytes],
                blue,
                "an all-culled ICB frame must preserve the clear color"
            );
            if executor_only {
                eprintln!(
                    "HARDWARE_PASS: terrain ICB executor and all-culled frame (HDR={hdr_test})"
                );
                return;
            }

            let split_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ICB distinct terrain passes"),
                source: wgpu::ShaderSource::Wgsl("@group(0) @binding(1) var image: texture_2d<f32>; @group(0) @binding(2) var image_sampler: sampler; @group(0) @binding(3) var image2: texture_2d<f32>; @group(0) @binding(4) var image_sampler2: sampler; @group(1) @binding(0) var<storage, read> flags: array<u32>; @vertex fn vs_opaque(@location(0) p: vec2<f32>, @location(1) origin: vec4<f32>, @builtin(instance_index) i: u32, @builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> { return vec4(p + origin.xy + vec2(select(8., 0., i == 7u && flags[v] == 1u), 0.), 0., 1.); } @vertex fn vs_cutout(@location(0) p: vec2<f32>, @location(1) origin: vec4<f32>, @builtin(instance_index) i: u32, @builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> { return vec4(p + origin.xy + vec2(select(8., 0., i == 7u && flags[v] == 2u), 0.), 0., 1.); } @fragment fn opaque(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { if p.x >= 8.0 { discard; } return textureSample(image2, image_sampler2, vec2(0.5)); } @fragment fn cutout(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { if p.x < 8.0 { discard; } return textureSample(image, image_sampler, vec2(0.5)); }".into()),
            });
            let instance_origins = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ICB nonzero base-instance origins"),
                size: 8 * 16,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: true,
            });
            {
                let mut data = [0_u8; 8 * 16];
                for i in 0..7 {
                    data[i * 16..i * 16 + 4].copy_from_slice(&8_f32.to_ne_bytes());
                }
                instance_origins
                    .slice(..)
                    .get_mapped_range_mut()
                    .unwrap()
                    .copy_from_slice(&data);
            }
            instance_origins.unmap();
            let offset_vertices = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ICB nonzero base-vertex test"),
                size: 72,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: true,
            });
            let shifted_vertices = [
                8_f32, 8., 8., 8., 8., 8., -1., -1., 3., -1., -1., 3., -1., -1., 3., -1., -1., 3.,
            ];
            let data: Vec<u8> = shifted_vertices
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            offset_vertices
                .slice(..)
                .get_mapped_range_mut()
                .unwrap()
                .copy_from_slice(&data);
            offset_vertices.unmap();
            let offset_indices = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ICB nonzero index-offset test"),
                size: 36,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: true,
            });
            let data: Vec<u8> = [0_u32, 0, 0, 0, 1, 2, 3, 4, 5]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            offset_indices
                .slice(..)
                .get_mapped_range_mut()
                .unwrap()
                .copy_from_slice(&data);
            offset_indices.unmap();
            let split_pipeline = |vertex, fragment| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("wgpu render pipeline for Metal 4 interop"),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &split_shader,
                        entry_point: Some(vertex),
                        compilation_options: Default::default(),
                        buffers: &[
                            Some(wgpu::VertexBufferLayout {
                                array_stride: 8,
                                step_mode: wgpu::VertexStepMode::Vertex,
                                attributes: &[wgpu::VertexAttribute {
                                    format: wgpu::VertexFormat::Float32x2,
                                    offset: 0,
                                    shader_location: 0,
                                }],
                            }),
                            Some(wgpu::VertexBufferLayout {
                                array_stride: 16,
                                step_mode: wgpu::VertexStepMode::Instance,
                                attributes: &[wgpu::VertexAttribute {
                                    format: wgpu::VertexFormat::Float32x4,
                                    offset: 0,
                                    shader_location: 1,
                                }],
                            }),
                        ],
                    },
                    primitive: Default::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &split_shader,
                        entry_point: Some(fragment),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            let (opaque, cutout) = wgpu::hal::metal::with_metal_rust_packed_icb(|| {
                (
                    split_pipeline("vs_opaque", "opaque"),
                    split_pipeline("vs_cutout", "cutout"),
                )
            });
            let flags = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ICB terrain page flags"),
                size: 9 * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: true,
            });
            let flags_bytes: Vec<u8> = [0_u32, 0, 0, 1, 1, 1, 2, 2, 2]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect();
            flags
                .slice(..)
                .get_mapped_range_mut()
                .unwrap()
                .copy_from_slice(&flags_bytes);
            flags.unmap();
            let page_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ICB terrain page group"),
                layout: &opaque.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: flags.as_entire_binding(),
                }],
            });
            wgpu_queue.write_buffer(&indirect_buffer, 20, &6_u32.to_ne_bytes());
            wgpu_queue.write_buffer(&indirect_buffer, 28, &3_u32.to_ne_bytes());
            wgpu_queue.write_buffer(&indirect_buffer, 32, &3_i32.to_ne_bytes());
            wgpu_queue.write_buffer(&indirect_buffer, 36, &7_u32.to_ne_bytes());
            let mut clear = device.create_command_encoder(&Default::default());
            {
                let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear before two ICB pipelines"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.6),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            // SAFETY: the resources remain live and both queues are synchronized by the helper.
            unsafe {
                sunrise_metalfx::metal4_terrain::draw_after_wgpu(
                    &device,
                    &wgpu_queue,
                    clear.finish(),
                    &target_view,
                    &depth_view,
                    &[&opaque, &cutout],
                    &render_group,
                    &offset_indices,
                    &indirect_buffer,
                    &instance_origins,
                    &[sunrise_metalfx::metal4_terrain::Page {
                        vertices: &offset_vertices,
                        group: Some(&page_group),
                        first: 1,
                        count: 1,
                    }],
                    true,
                )
            }
            .expect("render distinct ICB terrain passes");
            let mut copy = device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
            wgpu_queue.submit([copy.finish()]);
            let (send, recv) = std::sync::mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                &device,
                &wgpu_queue,
                &readback.slice(..),
                move |data| send.send(data.unwrap().to_vec()).unwrap(),
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let pixels = recv.recv().unwrap();
            let left = (HEIGHT as usize / 2) * 256 + 4 * 4;
            let right = (HEIGHT as usize / 2) * 256 + 12 * 4;
            assert_eq!(
                &pixels[left..left + 4],
                &[255, 0, 0, 255],
                "opaque ICB pass"
            );
            assert_eq!(
                &pixels[right..right + 4],
                &[0, 255, 0, 255],
                "cutout ICB pass"
            );

            // Match the production sequence when CPU-owned terrain exists:
            // native opaque, wgpu draw, then native cutout. The wgpu draw
            // paints red on the right at depth 0.5; the cutout must replace it
            // with green at depth 0.0, proving both event handoffs are ordered.
            let cpu_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("interleaved CPU terrain fixture"),
                source: wgpu::ShaderSource::Wgsl(
                    "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { let p = array<vec2<f32>, 3>(vec2(-1., -1.), vec2(3., -1.), vec2(-1., 3.)); return vec4(p[i], 0.5, 1.); } @fragment fn fs() -> @location(0) vec4<f32> { return vec4(1., 0., 0., 1.); }".into(),
                ),
            });
            let cpu_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("interleaved CPU terrain pipeline"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &cpu_shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &cpu_shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let mut clear = device.create_command_encoder(&Default::default());
            {
                let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear before mixed terrain passes"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.6),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
            }
            let pages = [sunrise_metalfx::metal4_terrain::Page {
                vertices: &offset_vertices,
                group: Some(&page_group),
                first: 1,
                count: 1,
            }];
            // SAFETY: the helper orders both queues and retains all submitted resources.
            unsafe {
                sunrise_metalfx::metal4_terrain::draw_after_wgpu(
                    &device,
                    &wgpu_queue,
                    clear.finish(),
                    &target_view,
                    &depth_view,
                    &[&opaque],
                    &render_group,
                    &offset_indices,
                    &indirect_buffer,
                    &instance_origins,
                    &pages,
                    true,
                )
            }
            .expect("submit native opaque terrain");
            let mut cpu = device.create_command_encoder(&Default::default());
            {
                let mut pass = cpu.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("interleaved CPU terrain"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&cpu_pipeline);
                pass.set_scissor_rect(WIDTH / 2, 0, WIDTH / 2, HEIGHT);
                pass.draw(0..3, 0..1);
            }
            // SAFETY: the preceding wgpu draw is passed as the producer, and
            // the helper registers the reverse wait before returning.
            unsafe {
                sunrise_metalfx::metal4_terrain::draw_after_wgpu(
                    &device,
                    &wgpu_queue,
                    cpu.finish(),
                    &target_view,
                    &depth_view,
                    &[&cutout],
                    &render_group,
                    &offset_indices,
                    &indirect_buffer,
                    &instance_origins,
                    &pages,
                    true,
                )
            }
            .expect("submit native cutout terrain");
            let mut copy = device.create_command_encoder(&Default::default());
            copy.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
            wgpu_queue.submit([copy.finish()]);
            let (send, recv) = std::sync::mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                &device,
                &wgpu_queue,
                &readback.slice(..),
                move |data| send.send(data.unwrap().to_vec()).unwrap(),
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let pixels = recv.recv().unwrap();
            assert_eq!(
                &pixels[left..left + 4],
                &[255, 0, 0, 255],
                "native opaque before wgpu"
            );
            assert_eq!(
                &pixels[right..right + 4],
                &[0, 255, 0, 255],
                "native cutout after wgpu"
            );
            eprintln!("HARDWARE_PASS: native ICB / wgpu / native ICB mixed terrain handoffs");
        }
        if icb_test {
            wgpu_queue.write_buffer(&indirect_buffer, 0, &3_u32.to_ne_bytes());
            wgpu_queue.submit([]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            use metal_rust::metal::{
                ArgumentDescriptor, BindingAccess, DataType, IndirectCommandBufferDescriptor,
                IndirectCommandType,
            };
            use metal_rust::metal4::{
                CompilerDescriptor, ComputePipelineDescriptor, LibraryDescriptor,
                LibraryFunctionDescriptor,
            };
            let compiler = metal_device
                .new_mtl4_compiler(&CompilerDescriptor::new().unwrap())
                .unwrap();
            let source = LibraryDescriptor::new().unwrap();
            source.set_source("#include <metal_stdlib>\nusing namespace metal;\nstruct ICB { command_buffer commands [[id(0)]]; };\nstruct Draw { uint count; uint instances; uint first; int base_vertex; uint base_instance; };\nkernel void encode(device ICB& icb [[buffer(0)]], device const Draw* draws [[buffer(1)]], device const uint* indices [[buffer(2)]], uint i [[thread_position_in_grid]]) { Draw d = draws[i]; if (d.count > 0 && d.instances > 0) { render_command command(icb.commands, i); command.draw_indexed_primitives(primitive_type::triangle, d.count, indices + d.first, d.instances, d.base_vertex, d.base_instance); } }").unwrap();
            let library = compiler
                .new_library(&source)
                .expect("compile GPU ICB encoder library");
            let function = LibraryFunctionDescriptor::new().unwrap();
            function.set_library(Some(&library)).unwrap();
            function.set_name("encode").unwrap();
            let descriptor = ComputePipelineDescriptor::new().unwrap();
            descriptor
                .set_compute_function_descriptor(Some(&function.as_function_descriptor()))
                .unwrap();
            let encoder_pipeline = compiler
                .new_compute_pipeline(&descriptor, None, None)
                .unwrap();
            let icb_descriptor = IndirectCommandBufferDescriptor::new().unwrap();
            icb_descriptor
                .set_command_types(IndirectCommandType::IndirectCommandTypeDrawIndexed)
                .unwrap();
            icb_descriptor.set_inherit_pipeline_state(true).unwrap();
            icb_descriptor.set_inherit_buffers(true).unwrap();
            let icb = metal_device
                .new_indirect_command_buffer(&icb_descriptor, 1, ResourceOptions::default())
                .unwrap();
            let argument = ArgumentDescriptor::new().unwrap();
            argument.set_index(0).unwrap();
            argument
                .set_data_type(DataType::DataTypeIndirectCommandBuffer)
                .unwrap();
            argument
                .set_access(BindingAccess::BindingAccessReadWrite)
                .unwrap();
            let argument_encoder = metal_device.new_argument_encoder(&[argument]).unwrap();
            let icb_argument = metal_device
                .new_buffer(
                    argument_encoder.encoded_length().unwrap(),
                    ResourceOptions::SHARED,
                )
                .unwrap();
            argument_encoder
                .set_argument_buffer(&icb_argument, 0)
                .unwrap();
            argument_encoder
                .set_indirect_command_buffer(Some(&icb), 0)
                .unwrap();
            let metal_indices32 = {
                let dev = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                let buffer = unsafe { indices32.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                unsafe { dev.metal_rust_buffer(&buffer) }.unwrap()
            };
            let mut desc = ArgumentTableDescriptor::new();
            desc.set_max_buffer_bind_count(3).unwrap();
            let icb_table = metal_device.new_mtl4_argument_table(&desc).unwrap();
            icb_table.set_buffer(&icb_argument, 0, 0).unwrap();
            icb_table.set_buffer(&metal_indirect, 0, 1).unwrap();
            icb_table.set_buffer(&metal_indices32, 0, 2).unwrap();
            residency
                .add_allocations(&[
                    ResidencyAllocation::IndirectCommandBuffer(&icb),
                    ResidencyAllocation::Buffer(&icb_argument),
                    ResidencyAllocation::Buffer(&metal_indices32),
                ])
                .unwrap();
            residency.commit().unwrap();
            for visible in [0_u32, 1] {
                wgpu_queue.write_buffer(&visibility_buffer, 0, &visible.to_ne_bytes());
                let mut clear = device.create_command_encoder(&Default::default());
                {
                    let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &target_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0.6),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                }
                wgpu_queue.submit([clear.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let allocator = metal_device.new_mtl4_command_allocator().unwrap();
                let fence = metal_device.new_fence().unwrap();
                let mut commands = metal_device
                    .new_mtl4_command_buffer()
                    .unwrap()
                    .begin(&allocator, None)
                    .unwrap();
                let reset = commands.compute_encoder().unwrap();
                reset.reset_commands(&icb, 0..1).unwrap();
                reset.update_fence(&fence, Stages::StageBlit).unwrap();
                reset.end().unwrap();
                let cull = commands.compute_encoder().unwrap();
                cull.wait_for_fence(&fence, Stages::StageDispatch).unwrap();
                cull.set_compute_pipeline_state(&cull_pipeline).unwrap();
                cull.set_argument_table(Some(&table)).unwrap();
                cull.dispatch_threads(
                    Size::new(1, 1, 1),
                    Size::new(workgroup[0], workgroup[1], workgroup[2]),
                )
                .unwrap();
                cull.update_fence(&fence, Stages::StageDispatch).unwrap();
                cull.end().unwrap();
                let compute = commands.compute_encoder().unwrap();
                compute
                    .wait_for_fence(&fence, Stages::StageDispatch)
                    .unwrap();
                compute
                    .set_compute_pipeline_state(&encoder_pipeline)
                    .unwrap();
                compute.set_argument_table(Some(&icb_table)).unwrap();
                compute
                    .dispatch_threads(Size::new(1, 1, 1), Size::new(1, 1, 1))
                    .unwrap();
                compute.update_fence(&fence, Stages::StageDispatch).unwrap();
                compute.end().unwrap();
                let render = commands.render_encoder(&render_pass, None).unwrap();
                render.wait_for_fence(&fence, Stages::StageVertex).unwrap();
                render.set_render_pipeline_state(&metal_pipeline).unwrap();
                render
                    .set_depth_stencil_state(metal_render_state.depth_stencil.as_ref())
                    .unwrap();
                render
                    .set_argument_table(
                        Some(&vertex_table.table),
                        metal_rust::metal::RenderStages::RenderStageVertex,
                    )
                    .unwrap();
                render
                    .set_argument_table(
                        Some(&fragment_table.table),
                        metal_rust::metal::RenderStages::RenderStageFragment,
                    )
                    .unwrap();
                render
                    .execute_commands(&icb, 0..1)
                    .expect("execute GPU-encoded indexed ICB");
                render.update_fence(&fence, Stages::StageFragment).unwrap();
                render.end().unwrap();
                let copy = commands.compute_encoder().unwrap();
                copy.wait_for_fence(&fence, Stages::StageBlit).unwrap();
                copy.copy_texture_to_buffer(
                    &metal_target,
                    TextureRegionSelection {
                        slice: 0,
                        level: 0,
                        region: Region::new_2d(0, 0, WIDTH as usize, HEIGHT as usize),
                    },
                    &readback,
                    BufferImageLayout {
                        offset: 0,
                        bytes_per_row: WIDTH as usize * 4,
                        bytes_per_image: (WIDTH * HEIGHT * 4) as usize,
                    },
                    None,
                )
                .unwrap();
                copy.end().unwrap();
                metal_queue
                    .submit(vec![commands.end().unwrap()], None)
                    .unwrap()
                    .wait()
                    .unwrap();
                let pixels = readback.read(0, (WIDTH * HEIGHT * 4) as usize).unwrap();
                let center = (((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4) as usize;
                let expected = if visible == 0 {
                    [0, 0, 255, 255]
                } else {
                    [0, 255, 0, 255]
                };
                assert_eq!(
                    &pixels[center..center + 4],
                    &expected,
                    "GPU-generated ICB visibility {visible}"
                );
            }
            eprintln!(
                "HARDWARE_PASS: wgpu culling arguments generated Metal 4 ICB indexed draws; visible and culled pixels matched"
            );
            // The native ICB path accepts textures and samplers through an argument buffer,
            // while the wgpu pipeline probe above exposes them directly to the fragment stage.
            use metal_rust::metal::TextureType;
            use metal_rust::metal4::{
                IndirectCommandBufferSupportState, RenderPipelineBuildDescriptor,
                RenderPipelineDescriptor,
            };
            use wgpu::hal::metal::MetalRustBindGroupResource as NativeBinding;
            let texture = imported_fragment
                .iter()
                .find_map(|entry| match entry {
                    NativeBinding::Texture {
                        binding: 1,
                        texture,
                    } => Some(texture),
                    _ => None,
                })
                .unwrap();
            let sampler = imported_fragment
                .iter()
                .find_map(|entry| match entry {
                    NativeBinding::Sampler {
                        binding: 2,
                        sampler,
                    } => Some(sampler),
                    _ => None,
                })
                .unwrap();
            let tex_arg = ArgumentDescriptor::new().unwrap();
            tex_arg.set_index(0).unwrap();
            tex_arg.set_data_type(DataType::DataTypeTexture).unwrap();
            tex_arg.set_texture_type(TextureType::D2).unwrap();
            tex_arg
                .set_access(BindingAccess::BindingAccessReadOnly)
                .unwrap();
            let samp_arg = ArgumentDescriptor::new().unwrap();
            samp_arg.set_index(1).unwrap();
            samp_arg.set_data_type(DataType::DataTypeSampler).unwrap();
            let frag_encoder = metal_device
                .new_argument_encoder(&[tex_arg, samp_arg])
                .unwrap();
            let frag_buffer = metal_device
                .new_buffer(
                    frag_encoder.encoded_length().unwrap(),
                    ResourceOptions::SHARED,
                )
                .unwrap();
            frag_encoder.set_argument_buffer(&frag_buffer, 0).unwrap();
            frag_encoder.set_texture(Some(texture), 0).unwrap();
            frag_encoder.set_sampler_state(Some(sampler), 1).unwrap();
            let texture_source = LibraryDescriptor::new().unwrap();
            texture_source.set_source("#include <metal_stdlib>\nusing namespace metal;\nstruct FragmentArgs { texture2d<float> image [[id(0)]]; sampler image_sampler [[id(1)]]; };\nvertex float4 vert(uint i [[vertex_id]]) { float2 p = i == 0 ? float2(-1,-1) : (i == 1 ? float2(3,-1) : float2(-1,3)); return float4(p,0,1); }\nfragment float4 frag(constant FragmentArgs& a [[buffer(0)]]) { return a.image.sample(a.image_sampler, float2(0.5)); }").unwrap();
            let texture_library = compiler.new_library(&texture_source).unwrap();
            let vertex = LibraryFunctionDescriptor::new().unwrap();
            vertex.set_library(Some(&texture_library)).unwrap();
            vertex.set_name("vert").unwrap();
            let fragment = LibraryFunctionDescriptor::new().unwrap();
            fragment.set_library(Some(&texture_library)).unwrap();
            fragment.set_name("frag").unwrap();
            let render_descriptor = RenderPipelineDescriptor::new().unwrap();
            render_descriptor
                .set_vertex_function_descriptor(Some(&vertex.as_function_descriptor()))
                .unwrap();
            render_descriptor
                .set_fragment_function_descriptor(Some(&fragment.as_function_descriptor()))
                .unwrap();
            render_descriptor
                .set_support_indirect_command_buffers(
                    IndirectCommandBufferSupportState::IndirectCommandBufferSupportStateEnabled,
                )
                .unwrap();
            render_descriptor
                .color_attachments()
                .unwrap()
                .unwrap()
                .attachment(0)
                .unwrap()
                .unwrap()
                .set_pixel_format(metal_rust::PixelFormat::RGBA8_UNORM)
                .unwrap();
            let texture_pipeline = compiler
                .new_render_pipeline(
                    RenderPipelineBuildDescriptor::Render(&render_descriptor),
                    None,
                    None,
                )
                .unwrap();
            let mut frag_desc = ArgumentTableDescriptor::new();
            frag_desc.set_max_buffer_bind_count(1).unwrap();
            let frag_table = metal_device.new_mtl4_argument_table(&frag_desc).unwrap();
            frag_table.set_buffer(&frag_buffer, 0, 0).unwrap();
            residency
                .add_allocations(&[
                    ResidencyAllocation::Buffer(&frag_buffer),
                    ResidencyAllocation::Texture(texture),
                ])
                .unwrap();
            residency.commit().unwrap();
            let mut clear = device.create_command_encoder(&Default::default());
            {
                let _pass = clear.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLUE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
            }
            wgpu_queue.submit([clear.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let texture_pass = RenderPassDescriptor::new().unwrap();
            texture_pass
                .set_color_attachment_load(0, &metal_target)
                .unwrap();
            let allocator = metal_device.new_mtl4_command_allocator().unwrap();
            let mut commands = metal_device
                .new_mtl4_command_buffer()
                .unwrap()
                .begin(&allocator, None)
                .unwrap();
            let render = commands.render_encoder(&texture_pass, None).unwrap();
            render.set_render_pipeline_state(&texture_pipeline).unwrap();
            render
                .set_argument_table(
                    Some(&frag_table),
                    metal_rust::metal::RenderStages::RenderStageFragment,
                )
                .unwrap();
            render.execute_commands(&icb, 0..1).unwrap();
            render.end().unwrap();
            metal_queue
                .submit(vec![commands.end().unwrap()], None)
                .unwrap()
                .wait()
                .unwrap();
        }
        let pixels_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 * u64::from(HEIGHT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut copy = device.create_command_encoder(&Default::default());
        copy.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &pixels_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        wgpu_queue.submit([copy.finish()]);
        let (send, recv) = std::sync::mpsc::channel();
        wgpu::util::DownloadBuffer::read_buffer(
            &device,
            &wgpu_queue,
            &pixels_buffer.slice(..),
            move |data| send.send(data.unwrap().to_vec()).unwrap(),
        );
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let pixels = recv.recv().unwrap();
        let center = (HEIGHT as usize / 2) * 256 + (WIDTH as usize / 2) * 4;
        assert_eq!(
            &pixels[center..center + 4],
            &[0, 255, 0, 255],
            "terrain handoff pixel"
        );
        if icb_test {
            eprintln!(
                "HARDWARE_PASS: GPU-generated ICB sampled a wgpu texture through a Metal 4 argument buffer"
            );
        }
        if packed_icb_test {
            eprintln!(
                "HARDWARE_PASS: wgpu-generated textured pipeline rendered GPU-generated ICB draws through packed vertex and fragment resources"
            );
        }
        eprintln!(
            "HARDWARE_PASS: Metal 4 GPU culling wrote a wgpu-owned indirect buffer; visible and culled draws matched pixel readback"
        );
    }

    #[test]
    #[ignore]
    fn metal_terrain_culling_reports_interop_layouts() {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("Metal device");
        let entries: Vec<_> = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: matches!(binding, 2 | 3 | 8),
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain culling test layout"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain culling test pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sunrise terrain culling"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../sunrise-client-render/src/gfx/gpu_culling.wgsl").into(),
            ),
        });
        for name in ["apply", "cull", "scan", "scatter", "pad_draws"] {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            // SAFETY: the guard only reads metadata and the pipeline remains owned by wgpu.
            let hal =
                unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.expect("Metal pipeline");
            let slots: Vec<_> = (0..9)
                .map(|binding| hal.interop_buffer_slot(0, binding).expect("binding slot"))
                .collect();
            let mut unique = slots.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(slots.len(), unique.len(), "{name}: duplicate slots");
            let workgroup = hal.interop_workgroup_size();
            let threadgroup_memory = hal.interop_threadgroup_memory_sizes().to_vec();
            assert!(workgroup.into_iter().all(|axis| axis > 0));
            let (sizes_slot, sizes) = hal.interop_buffer_sizes().expect("sizes slot");
            assert!(!slots.contains(&sizes_slot));
            for &(group, binding, element) in &sizes {
                assert_eq!((group, element), (0, 0));
                assert!(hal.interop_buffer_slot(group, binding).is_some());
            }
            {
                use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor, Size};
                use metal_rust::metal4::ArgumentTableDescriptor;
                // SAFETY: both HAL guards refer to objects owned by the same live wgpu device.
                let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
                let metal_device = hal_device.metal_rust_device();
                let metal_pipeline = unsafe { hal_device.metal_rust_compute_pipeline(&hal) }
                    .expect("same-device Metal pipeline");
                let lengths = [256_usize, 80, 20, 96, 64, 80, 16, 44, 4];
                let buffers: Vec<_> = lengths
                    .iter()
                    .map(|&length| {
                        metal_device
                            .new_buffer(length, ResourceOptions::SHARED)
                            .unwrap()
                    })
                    .collect();
                buffers[0].write(4, &1_u32.to_ne_bytes()).unwrap();
                let record: Vec<u8> = (0..20_u32).flat_map(|n| (n + 100).to_ne_bytes()).collect();
                buffers[3].write(16, &record).unwrap();
                if name == "cull" {
                    buffers[0].write(0, &1_u32.to_ne_bytes()).unwrap();
                    buffers[0].write(8, &1_u32.to_ne_bytes()).unwrap();
                    buffers[0].write(20, &2_u32.to_ne_bytes()).unwrap();
                    for offset in [48, 52, 56] {
                        buffers[0].write(offset, &1_u32.to_ne_bytes()).unwrap();
                    }
                    let mut section = vec![0_u8; 80];
                    section[20..24].copy_from_slice(&1_u32.to_ne_bytes());
                    section[24..28].copy_from_slice(&0x8000_0000_u32.to_ne_bytes());
                    buffers[1].write(0, &section).unwrap();
                }
                if matches!(name, "scan" | "scatter" | "pad_draws") {
                    buffers[0].write(0, &1_u32.to_ne_bytes()).unwrap();
                    buffers[0].write(8, &1_u32.to_ne_bytes()).unwrap();
                    buffers[0].write(12, &3_u32.to_ne_bytes()).unwrap();
                    buffers[2].write(16, &4_u32.to_ne_bytes()).unwrap();
                }
                if name == "scan" {
                    buffers[4].write(56, &1_u32.to_ne_bytes()).unwrap();
                }
                if name == "scatter" {
                    buffers[1].write(16, &4_u32.to_ne_bytes()).unwrap();
                    buffers[7].write(0, &1_u32.to_ne_bytes()).unwrap();
                    buffers[7].write(8, &1_u32.to_ne_bytes()).unwrap();
                }
                if name == "pad_draws" {
                    buffers[4].write(48, &1_u32.to_ne_bytes()).unwrap();
                    buffers[5].write(0, &[0xff; 80]).unwrap();
                }
                let size_bytes: Vec<u8> = sizes
                    .iter()
                    .flat_map(|&(_, binding, _)| (lengths[binding as usize] as u32).to_ne_bytes())
                    .collect();
                let size_buffer = metal_device
                    .new_buffer(size_bytes.len(), ResourceOptions::SHARED)
                    .unwrap();
                size_buffer.write(0, &size_bytes).unwrap();
                let mut table_desc = ArgumentTableDescriptor::new();
                table_desc
                    .set_max_buffer_bind_count((sizes_slot + 1) as usize)
                    .unwrap();
                let table = metal_device.new_mtl4_argument_table(&table_desc).unwrap();
                for (binding, buffer) in buffers.iter().enumerate() {
                    table
                        .set_buffer(buffer, 0, slots[binding] as usize)
                        .unwrap();
                }
                table
                    .set_buffer(&size_buffer, 0, sizes_slot as usize)
                    .unwrap();
                let residency = metal_device
                    .new_residency_set(&ResidencySetDescriptor::new().unwrap())
                    .unwrap();
                for buffer in buffers.iter().chain(std::iter::once(&size_buffer)) {
                    residency
                        .add_allocations(&[ResidencyAllocation::Buffer(buffer)])
                        .unwrap();
                }
                residency.commit().unwrap();
                let queue = metal_device.new_mtl4_command_queue().unwrap();
                queue.add_residency_set(&residency).unwrap();
                let allocator = metal_device.new_mtl4_command_allocator().unwrap();
                let mut command = metal_device
                    .new_mtl4_command_buffer()
                    .unwrap()
                    .begin(&allocator, None)
                    .unwrap();
                let compute = command.compute_encoder().unwrap();
                compute.set_compute_pipeline_state(&metal_pipeline).unwrap();
                for (index, &size) in threadgroup_memory.iter().enumerate() {
                    compute
                        .set_threadgroup_memory_length(size.next_multiple_of(16) as usize, index)
                        .unwrap();
                }
                compute.set_argument_table(Some(&table)).unwrap();
                compute
                    .dispatch_threads(
                        Size::new(workgroup[0], 1, 1),
                        Size::new(workgroup[0], workgroup[1], workgroup[2]),
                    )
                    .unwrap();
                compute.end().unwrap();
                queue
                    .submit(vec![command.end().unwrap()], None)
                    .unwrap()
                    .wait()
                    .unwrap();
                if name == "apply" {
                    assert_eq!(buffers[1].read(0, record.len()).unwrap(), record);
                    eprintln!(
                        "HARDWARE_PASS: Metal 4 executed Sunrise terrain apply and copied the section record"
                    );
                } else if name == "cull" {
                    assert_eq!(buffers[4].read(0, 4).unwrap(), 1_u32.to_ne_bytes());
                    assert_eq!(buffers[7].read(0, 4).unwrap(), 1_u32.to_ne_bytes());
                    eprintln!(
                        "HARDWARE_PASS: Metal 4 executed Sunrise terrain cull and kept the visible section"
                    );
                } else if name == "scan" {
                    assert_eq!(buffers[4].read(48, 4).unwrap(), 1_u32.to_ne_bytes());
                    assert_eq!(buffers[4].read(56, 4).unwrap(), 0_u32.to_ne_bytes());
                } else if name == "scatter" {
                    let expected: Vec<u8> = [6_u32, 1, 0, 4, 0]
                        .into_iter()
                        .flat_map(u32::to_ne_bytes)
                        .collect();
                    assert_eq!(buffers[5].read(0, 20).unwrap(), expected);
                } else {
                    assert_eq!(buffers[5].read(0, 20).unwrap(), [0xff; 20]);
                    assert_eq!(buffers[5].read(20, 60).unwrap(), [0; 60]);
                }
            }
            eprintln!(
                "{name}: slots={slots:?}, sizes={sizes_slot}:{sizes:?}, workgroup={workgroup:?}"
            );
        }
    }

    #[test]
    #[ignore]
    fn metal4_terrain_culling_runs_all_stages_in_one_submission() {
        use metal_rust::metal::{
            IndexType, Region, ResidencyAllocation, ResidencySetDescriptor, Size, Stages,
        };
        use metal_rust::metal4::{
            ArgumentTableDescriptor, BufferImageLayout, CompilerDescriptor, LibraryDescriptor,
            LibraryFunctionDescriptor, RenderPassDescriptor, RenderPipelineBuildDescriptor,
            RenderPipelineDescriptor, TextureRegionSelection,
        };
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, _) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let entries: Vec<_> = (0..9)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 0 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: matches!(binding, 2 | 3 | 8),
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../sunrise-client-render/src/gfx/gpu_culling.wgsl").into(),
            ),
        });
        let pipelines: Vec<_> = ["apply", "cull", "scan", "scatter", "pad_draws"]
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&layout),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        // SAFETY: the HAL objects are borrowed from this device and stay alive through submission.
        let hal_device = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        let metal = hal_device.metal_rust_device();
        let lengths = [256_usize, 80, 20, 96, 64, 80, 16, 44, 4];
        let buffers: Vec<_> = lengths
            .iter()
            .map(|&n| {
                let b = metal.new_buffer(n, ResourceOptions::SHARED).unwrap();
                b.write(0, &vec![0; n]).unwrap();
                b
            })
            .collect();
        for (offset, value) in [
            (0, 1_u32),
            (4, 1),
            (8, 1),
            (12, 3),
            (20, 2),
            (48, 1),
            (52, 1),
            (56, 1),
        ] {
            buffers[0].write(offset, &value.to_ne_bytes()).unwrap();
        }
        buffers[2].write(16, &4_u32.to_ne_bytes()).unwrap();
        buffers[3].write(16 + 16, &4_u32.to_ne_bytes()).unwrap();
        buffers[3].write(16 + 20, &1_u32.to_ne_bytes()).unwrap();
        buffers[3]
            .write(16 + 24, &0x8000_0000_u32.to_ne_bytes())
            .unwrap();
        buffers[5].write(0, &[0xff; 80]).unwrap();
        let residency = metal
            .new_residency_set(&ResidencySetDescriptor::new().unwrap())
            .unwrap();
        for b in &buffers {
            residency
                .add_allocations(&[ResidencyAllocation::Buffer(b)])
                .unwrap();
        }
        let mut stages = Vec::new();
        for pipeline in &pipelines {
            // SAFETY: this pipeline is owned by the same live device and used with its compatible bindings.
            let hal = unsafe { pipeline.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
            let native = unsafe { hal_device.metal_rust_compute_pipeline(&hal) }
                .expect("same-device Metal pipeline");
            let slots: Vec<_> = (0..9)
                .map(|i| hal.interop_buffer_slot(0, i).unwrap())
                .collect();
            let (size_slot, sizes) = hal.interop_buffer_sizes().unwrap();
            let size_bytes: Vec<u8> = sizes
                .iter()
                .flat_map(|&(_, binding, _)| (lengths[binding as usize] as u32).to_ne_bytes())
                .collect();
            let size_buffer = metal
                .new_buffer(size_bytes.len(), ResourceOptions::SHARED)
                .unwrap();
            size_buffer.write(0, &size_bytes).unwrap();
            residency
                .add_allocations(&[ResidencyAllocation::Buffer(&size_buffer)])
                .unwrap();
            let mut table_desc = ArgumentTableDescriptor::new();
            table_desc
                .set_max_buffer_bind_count((size_slot + 1) as usize)
                .unwrap();
            let table = metal.new_mtl4_argument_table(&table_desc).unwrap();
            for (i, buffer) in buffers.iter().enumerate() {
                table.set_buffer(buffer, 0, slots[i] as usize).unwrap();
            }
            table
                .set_buffer(&size_buffer, 0, size_slot as usize)
                .unwrap();
            stages.push((
                native,
                table,
                size_buffer,
                hal.interop_workgroup_size(),
                hal.interop_threadgroup_memory_sizes().to_vec(),
            ));
        }
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("terrain indirect draw target"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        // SAFETY: the wgpu texture remains alive until the submitted work completes.
        let target_native = metal_rust::Texture::from_ffi_texture(
            unsafe { retain_wgpu_metal_texture(&target) }.unwrap(),
        );
        let indices = metal.new_buffer(12, ResourceOptions::SHARED).unwrap();
        let index_bytes: Vec<u8> = [0_u16, 1, 2, 2, 1, 3]
            .into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect();
        indices.write(0, &index_bytes).unwrap();
        let pixels = metal
            .new_buffer(16 * 16 * 4, ResourceOptions::SHARED)
            .unwrap();
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&target_native),
                ResidencyAllocation::Buffer(&indices),
                ResidencyAllocation::Buffer(&pixels),
            ])
            .unwrap();
        let compiler = metal
            .new_mtl4_compiler(&CompilerDescriptor::new().unwrap())
            .unwrap();
        let lib_desc = LibraryDescriptor::new().unwrap();
        lib_desc.set_source("#include <metal_stdlib>\nusing namespace metal;\nconstant float2 p[] = {float2(-1,-1),float2(1,-1),float2(-1,1),float2(1,1)};\nvertex float4 vs(uint i [[vertex_id]]) {return float4(p[i-4],0,1);}\nfragment float4 fs(){return float4(0,1,0,1);}").unwrap();
        let library = compiler.new_library(&lib_desc).unwrap();
        let vertex = LibraryFunctionDescriptor::new().unwrap();
        vertex.set_library(Some(&library)).unwrap();
        vertex.set_name("vs").unwrap();
        let fragment = LibraryFunctionDescriptor::new().unwrap();
        fragment.set_library(Some(&library)).unwrap();
        fragment.set_name("fs").unwrap();
        let render_desc = RenderPipelineDescriptor::new().unwrap();
        render_desc
            .set_vertex_function_descriptor(Some(&vertex.as_function_descriptor()))
            .unwrap();
        render_desc
            .set_fragment_function_descriptor(Some(&fragment.as_function_descriptor()))
            .unwrap();
        render_desc
            .color_attachments()
            .unwrap()
            .unwrap()
            .attachment(0)
            .unwrap()
            .unwrap()
            .set_pixel_format(PixelFormat::RGBA8_UNORM)
            .unwrap();
        let render_pipeline = compiler
            .new_render_pipeline(
                RenderPipelineBuildDescriptor::Render(&render_desc),
                None,
                None,
            )
            .unwrap();
        let render_pass = RenderPassDescriptor::new().unwrap();
        render_pass
            .set_color_attachment(
                0,
                &target_native,
                metal_rust::metal::ClearColor::new(0.0, 0.0, 0.0, 1.0),
            )
            .unwrap();
        residency.commit().unwrap();
        let queue = metal.new_mtl4_command_queue().unwrap();
        queue.add_residency_set(&residency).unwrap();
        for visible in [true, false] {
            buffers[0]
                .write(20, &(if visible { 2_u32 } else { 0 }).to_ne_bytes())
                .unwrap();
            buffers[4].write(0, &[0; 64]).unwrap();
            buffers[7].write(0, &[0; 44]).unwrap();
            buffers[5].write(0, &[0xff; 80]).unwrap();
            let allocator = metal.new_mtl4_command_allocator().unwrap();
            let fence = metal.new_fence().unwrap();
            let mut command = metal
                .new_mtl4_command_buffer()
                .unwrap()
                .begin(&allocator, None)
                .unwrap();
            for (index, (pipeline, table, _sizes, workgroup, memory)) in stages.iter().enumerate() {
                let compute = command.compute_encoder().unwrap();
                if index != 0 {
                    compute
                        .wait_for_fence(&fence, Stages::StageDispatch)
                        .unwrap();
                }
                compute.set_compute_pipeline_state(pipeline).unwrap();
                for (i, &n) in memory.iter().enumerate() {
                    compute
                        .set_threadgroup_memory_length(n.next_multiple_of(16) as usize, i)
                        .unwrap();
                }
                compute.set_argument_table(Some(table)).unwrap();
                compute
                    .dispatch_threads(
                        Size::new(workgroup[0], 1, 1),
                        Size::new(workgroup[0], workgroup[1], workgroup[2]),
                    )
                    .unwrap();
                compute.update_fence(&fence, Stages::StageDispatch).unwrap();
                compute.end().unwrap();
            }
            let render = command.render_encoder(&render_pass, None).unwrap();
            render.wait_for_fence(&fence, Stages::StageVertex).unwrap();
            render.set_render_pipeline_state(&render_pipeline).unwrap();
            render
                .draw_indexed_primitives_indirect(
                    metal_rust::PrimitiveType::Triangle,
                    IndexType::IndexTypeUInt16,
                    &indices,
                    0..12,
                    &buffers[5],
                    0,
                )
                .unwrap();
            render.update_fence(&fence, Stages::StageFragment).unwrap();
            render.end().unwrap();
            let copy = command.compute_encoder().unwrap();
            copy.wait_for_fence(&fence, Stages::StageBlit).unwrap();
            copy.copy_texture_to_buffer(
                &target_native,
                TextureRegionSelection {
                    slice: 0,
                    level: 0,
                    region: Region::new_2d(0, 0, 16, 16),
                },
                &pixels,
                BufferImageLayout {
                    offset: 0,
                    bytes_per_row: 64,
                    bytes_per_image: 1024,
                },
                None,
            )
            .unwrap();
            copy.end().unwrap();
            queue
                .submit(vec![command.end().unwrap()], None)
                .unwrap()
                .wait()
                .unwrap();
            let expected_pixel = if visible {
                [0, 255, 0, 255]
            } else {
                [0, 0, 0, 255]
            };
            assert_eq!(
                &pixels.read(0, 1024).unwrap()[(8 * 16 + 8) * 4..][..4],
                &expected_pixel
            );
            let words = if visible { [6_u32, 1, 0, 4, 0] } else { [0; 5] };
            let expected: Vec<u8> = words.into_iter().flat_map(u32::to_ne_bytes).collect();
            assert_eq!(buffers[5].read(0, 20).unwrap(), expected);
            assert_eq!(buffers[5].read(20, 60).unwrap(), [0; 60]);
        }
        eprintln!(
            "HARDWARE_PASS: visible and rejected sections produced correct indirect draws and pixels"
        );
    }

    #[test]
    #[ignore]
    fn metal4_mesh_shader_culls_wgpu_resources_through_metal_rust() {
        use metal_rust::metal::{
            GPUFamily, Region, ResidencyAllocation, ResidencySetDescriptor, Size, Stages,
        };
        use metal_rust::metal4::{
            ArgumentTableDescriptor, BufferImageLayout, CompilerDescriptor, LibraryDescriptor,
            LibraryFunctionDescriptor, MeshRenderPipelineDescriptor, RenderPassDescriptor,
            RenderPipelineBuildDescriptor, TextureRegionSelection,
        };

        const WIDTH: u32 = 16;
        const HEIGHT: u32 = 16;
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_descriptor.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(instance_descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("Metal wgpu adapter");
        let (device, wgpu_queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("wgpu device");

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Metal 4 mesh culling target"),
            size: wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let visibility_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 mesh culling visibility"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        wgpu_queue.submit([]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("complete wgpu resource initialization before Metal 4");

        // SAFETY: these resources and the native device are owned by the same wgpu Metal HAL
        // device. This test keeps their wgpu owners alive, and serializes access across queues.
        let hal_device =
            unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.expect("wgpu Metal HAL device");
        let metal_device = hal_device.metal_rust_device();
        assert!(
            metal_device
                .supports_family(GPUFamily::GPUFamilyApple9)
                .expect("query Apple 9 mesh draw support"),
            "Metal 4 mesh culling requires Apple 9 GPU family support"
        );
        let metal_target = metal_rust::Texture::from_ffi_texture(
            unsafe { retain_wgpu_metal_texture(&target) }.expect("retain wgpu render target"),
        );
        let hal_visibility = unsafe { visibility_buffer.as_hal::<wgpu::hal::api::Metal>() }
            .expect("wgpu Metal visibility buffer");
        let metal_visibility = unsafe { hal_device.metal_rust_buffer(&hal_visibility) }
            .expect("retain wgpu visibility buffer");
        drop(hal_visibility);
        drop(hal_device);

        let compiler = metal_device
            .new_mtl4_compiler(&CompilerDescriptor::new().expect("Metal 4 compiler descriptor"))
            .expect("Metal 4 compiler");
        let library_descriptor = LibraryDescriptor::new().expect("Metal library descriptor");
        library_descriptor
            .set_source(
                "#include <metal_stdlib>\n#include <metal_mesh>\nusing namespace metal;\n\
                 struct VertexOut { float4 position [[position]]; float4 color; };\n\
                 using TriangleMesh = metal::mesh<VertexOut, void, 3, 1, metal::topology::triangle>;\n\
                 [[object, max_total_threadgroups_per_mesh_grid(1)]]\n\
                 void object_main(object_data uint& payload [[payload]], const device uint* visible [[buffer(0)]], uint lane [[thread_index_in_threadgroup]], mesh_grid_properties grid) {\n\
                     if (lane == 0) { payload = visible[0]; if (payload != 0) grid.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n\
                 }\n\
                 [[mesh, max_total_threads_per_threadgroup(1)]]\n\
                 void mesh_main(TriangleMesh output, const object_data uint& payload [[payload]]) {\n\
                     VertexOut a; a.position = float4(-1.0, -1.0, 0.0, 1.0); a.color = float4(0.0, 1.0, 0.0, 1.0);\n\
                     VertexOut b; b.position = float4( 3.0, -1.0, 0.0, 1.0); b.color = float4(0.0, 1.0, 0.0, 1.0);\n\
                     VertexOut c; c.position = float4(-1.0,  3.0, 0.0, 1.0); c.color = float4(0.0, 1.0, 0.0, 1.0);\n\
                     output.set_vertex(0, a); output.set_vertex(1, b); output.set_vertex(2, c);\n\
                     output.set_index(0, 0); output.set_index(1, 1); output.set_index(2, 2);\n\
                     output.set_primitive_count(1);\n\
                 }\n\
                 fragment float4 fragment_main(VertexOut input [[stage_in]]) { return input.color; }\n",
            )
            .expect("set mesh culling MSL");
        let library = compiler
            .new_library(&library_descriptor)
            .expect("compile Metal 4 mesh culling shader");
        let function = |name: &str| {
            let function = LibraryFunctionDescriptor::new().expect("function descriptor");
            function.set_library(Some(&library)).expect("set library");
            function.set_name(name).expect("set function name");
            function
        };
        let object_function = function("object_main");
        let mesh_function = function("mesh_main");
        let fragment_function = function("fragment_main");
        let pipeline_descriptor = MeshRenderPipelineDescriptor::new().expect("mesh descriptor");
        pipeline_descriptor
            .set_object_function_descriptor(Some(&object_function.as_function_descriptor()))
            .expect("set object shader");
        pipeline_descriptor
            .set_mesh_function_descriptor(Some(&mesh_function.as_function_descriptor()))
            .expect("set mesh shader");
        pipeline_descriptor
            .set_fragment_function_descriptor(Some(&fragment_function.as_function_descriptor()))
            .expect("set fragment shader");
        pipeline_descriptor
            .set_payload_memory_length(std::mem::size_of::<u32>())
            .expect("set object payload size");
        pipeline_descriptor
            .set_max_total_threads_per_object_threadgroup(1)
            .expect("set object threadgroup limit");
        pipeline_descriptor
            .set_max_total_threads_per_mesh_threadgroup(1)
            .expect("set mesh threadgroup limit");
        pipeline_descriptor
            .set_max_total_threadgroups_per_mesh_grid(1)
            .expect("set mesh grid limit");
        pipeline_descriptor
            .color_attachments()
            .expect("mesh color attachments")
            .expect("mesh color attachment array")
            .attachment(0)
            .expect("mesh color attachment")
            .expect("mesh color attachment descriptor")
            .set_pixel_format(PixelFormat::RGBA8_UNORM)
            .expect("set mesh output format");
        let pipeline = compiler
            .new_render_pipeline(
                RenderPipelineBuildDescriptor::Mesh(&pipeline_descriptor),
                None,
                None,
            )
            .expect("compile Metal 4 mesh render pipeline");

        let mut table_descriptor = ArgumentTableDescriptor::new();
        table_descriptor
            .set_max_buffer_bind_count(1)
            .expect("configure mesh object argument table");
        let table = metal_device
            .new_mtl4_argument_table(&table_descriptor)
            .expect("mesh object argument table");
        table
            .set_buffer(&metal_visibility, 0, 0)
            .expect("bind wgpu visibility buffer to object stage");

        let readback = metal_device
            .new_buffer((WIDTH * HEIGHT * 4) as usize, ResourceOptions::SHARED)
            .expect("mesh readback buffer");
        let residency = metal_device
            .new_residency_set(&ResidencySetDescriptor::new().expect("residency descriptor"))
            .expect("mesh residency set");
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&metal_target),
                ResidencyAllocation::Buffer(&metal_visibility),
                ResidencyAllocation::Buffer(&readback),
            ])
            .expect("make mesh resources resident");
        residency.commit().expect("commit mesh residency");
        let metal_queue = metal_device
            .new_mtl4_command_queue()
            .expect("Metal 4 mesh command queue");
        metal_queue
            .add_residency_set(&residency)
            .expect("attach mesh residency");
        let render_pass = RenderPassDescriptor::new().expect("mesh render pass");
        render_pass
            .set_color_attachment(
                0,
                &metal_target,
                metal_rust::metal::ClearColor::new(0.0, 0.0, 0.0, 1.0),
            )
            .expect("configure mesh render target");

        for visible in [1_u32, 0] {
            wgpu_queue.write_buffer(&visibility_buffer, 0, &visible.to_ne_bytes());
            wgpu_queue.submit([]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("wait for wgpu visibility upload before mesh culling");

            let fence = metal_device
                .new_fence()
                .expect("mesh render/readback fence");
            let allocator = metal_device
                .new_mtl4_command_allocator()
                .expect("mesh command allocator");
            let mut commands = metal_device
                .new_mtl4_command_buffer()
                .expect("mesh command buffer")
                .begin(&allocator, None)
                .expect("begin mesh command buffer");
            let render = commands
                .render_encoder(&render_pass, None)
                .expect("mesh render encoder");
            render
                .set_argument_table(
                    Some(&table),
                    metal_rust::metal::RenderStages::RenderStageObject,
                )
                .expect("bind visibility to object shader");
            render
                .set_render_pipeline_state(&pipeline)
                .expect("bind mesh culling pipeline");
            render
                .draw_mesh_threadgroups(Size::new(1, 1, 1), Size::new(1, 1, 1), Size::new(1, 1, 1))
                .expect("cull object grid and draw visible meshlets");
            render
                .update_fence(&fence, Stages::StageFragment)
                .expect("signal mesh render completion");
            render.end().expect("end mesh render encoder");

            let copy = commands.compute_encoder().expect("mesh readback encoder");
            copy.wait_for_fence(&fence, Stages::StageBlit)
                .expect("wait for mesh render before readback");
            copy.copy_texture_to_buffer(
                &metal_target,
                TextureRegionSelection {
                    slice: 0,
                    level: 0,
                    region: Region::new_2d(0, 0, WIDTH as usize, HEIGHT as usize),
                },
                &readback,
                BufferImageLayout {
                    offset: 0,
                    bytes_per_row: (WIDTH * 4) as usize,
                    bytes_per_image: (WIDTH * HEIGHT * 4) as usize,
                },
                None,
            )
            .expect("copy mesh result to readback");
            copy.end().expect("end mesh readback encoder");
            metal_queue
                .submit(vec![commands.end().expect("end mesh command buffer")], None)
                .expect("submit mesh culling and rendering")
                .wait()
                .expect("wait for mesh culling completion");
            let pixels = readback
                .read(0, (WIDTH * HEIGHT * 4) as usize)
                .expect("read mesh render result");
            let center = (((HEIGHT / 2) * WIDTH + WIDTH / 2) * 4) as usize;
            let expected = if visible == 0 {
                [0, 0, 0, 255]
            } else {
                [0, 255, 0, 255]
            };
            assert_eq!(
                &pixels[center..center + 4],
                &expected,
                "object-stage visibility {visible} should control mesh dispatch"
            );
        }
        eprintln!(
            "HARDWARE_PASS: Metal-Rust MTL4 object shader culled or dispatched a mesh shader from a wgpu-owned visibility buffer; both pixel readbacks matched"
        );
    }
}
