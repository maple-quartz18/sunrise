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

        let metal4_device = hal_device.metal_rust_facade_device();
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

    #[test]
    #[ignore = "requires macOS 26+ Metal 4FX hardware; run with --ignored --nocapture"]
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
        let metal_device = hal_device.metal_rust_facade_device();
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
    #[ignore = "requires a macOS Metal adapter; run with --ignored --nocapture"]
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
    #[ignore = "requires macOS Metal 4 hardware; run with --ignored --nocapture"]
    fn metal4_gpu_culls_and_draws_using_wgpu_resources() {
        use metal_rust::metal::{
            IndexType, Region, ResidencyAllocation, ResidencySetDescriptor, Size, Stages,
        };
        use metal_rust::metal4::{
            ArgumentTableDescriptor, BufferImageLayout, CompilerDescriptor,
            ComputePipelineDescriptor, LibraryDescriptor, LibraryFunctionDescriptor,
            RenderPassDescriptor, RenderPipelineBuildDescriptor, RenderPipelineDescriptor,
            TextureRegionSelection,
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
            label: Some("Metal 4 interop render target"),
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
        });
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
        let indirect_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Metal 4 interop indexed-indirect arguments"),
            size: 20,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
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
        let metal_device = hal_device.metal_rust_facade_device();
        let metal_compiler = metal_device
            .new_mtl4_compiler(&CompilerDescriptor::new().unwrap())
            .expect("Metal 4 compiler on wgpu device");
        let library_descriptor = LibraryDescriptor::new().unwrap();
        library_descriptor
            .set_source(
                "#include <metal_stdlib>\nusing namespace metal;\n\
                 constant float2 p[] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n\
                 vertex float4 vertex_main(uint i [[vertex_id]]) { return float4(p[i],0,1); }\n\
                 fragment float4 fragment_main() { return float4(0,1,0,1); }\n\
                 kernel void cull_and_write_args(device const uint *visible [[buffer(0)]], device uint *args [[buffer(1)]]) {\n\
                     args[0] = visible[0] != 0 ? 3 : 0;\n\
                     args[1] = 1; args[2] = 0; args[3] = 0; args[4] = 0;\n\
                 }",
            )
            .expect("compile Metal 4 indirect draw shader");
        let library = metal_compiler
            .new_library(&library_descriptor)
            .expect("Metal 4 render shader library");
        let vertex_function = LibraryFunctionDescriptor::new().unwrap();
        vertex_function.set_library(Some(&library)).unwrap();
        vertex_function.set_name("vertex_main").unwrap();
        let fragment_function = LibraryFunctionDescriptor::new().unwrap();
        fragment_function.set_library(Some(&library)).unwrap();
        fragment_function.set_name("fragment_main").unwrap();
        let pipeline_descriptor = RenderPipelineDescriptor::new().unwrap();
        pipeline_descriptor
            .set_vertex_function_descriptor(Some(&vertex_function.as_function_descriptor()))
            .unwrap();
        pipeline_descriptor
            .set_fragment_function_descriptor(Some(&fragment_function.as_function_descriptor()))
            .unwrap();
        pipeline_descriptor
            .color_attachments()
            .unwrap()
            .unwrap()
            .attachment(0)
            .unwrap()
            .unwrap()
            .set_pixel_format(PixelFormat::RGBA8_UNORM)
            .unwrap();
        let metal_pipeline = metal_compiler
            .new_render_pipeline(
                RenderPipelineBuildDescriptor::Render(&pipeline_descriptor),
                None,
                None,
            )
            .expect("Metal 4 indexed-indirect render pipeline");
        let cull_function = LibraryFunctionDescriptor::new().unwrap();
        cull_function.set_library(Some(&library)).unwrap();
        cull_function.set_name("cull_and_write_args").unwrap();
        let compute_descriptor = ComputePipelineDescriptor::new().unwrap();
        compute_descriptor
            .set_compute_function_descriptor(Some(&cull_function.as_function_descriptor()))
            .unwrap();
        let cull_pipeline = metal_compiler
            .new_compute_pipeline(&compute_descriptor, None, None)
            .expect("Metal 4 GPU culling pipeline");
        let metal_target = metal_rust::Texture::from_ffi_texture(
            unsafe { retain_wgpu_metal_texture(&target) }.expect("retain wgpu render target"),
        );
        let metal_indices = {
            // SAFETY: the guard borrows a live buffer from this device.
            let hal_buffer = unsafe { index_buffer.as_hal::<wgpu::hal::api::Metal>() }
                .expect("wgpu Metal index buffer");
            // SAFETY: it belongs to `hal_device` and stays alive through GPU completion.
            unsafe { hal_device.metal_rust_buffer(&hal_buffer) }.expect("retain wgpu index buffer")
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
        table_descriptor.set_max_buffer_bind_count(2).unwrap();
        let table = metal_device
            .new_mtl4_argument_table(&table_descriptor)
            .expect("Metal 4 culling argument table");
        table.set_buffer(&metal_visibility, 0, 0).unwrap();
        table.set_buffer(&metal_indirect, 0, 1).unwrap();

        let readback = metal_device
            .new_buffer((WIDTH * HEIGHT * 4) as usize, ResourceOptions::SHARED)
            .expect("Metal 4 shared readback buffer");
        let residency = metal_device
            .new_residency_set(&ResidencySetDescriptor::new().unwrap())
            .expect("Metal 4 residency set");
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&metal_target),
                ResidencyAllocation::Buffer(&metal_indices),
                ResidencyAllocation::Buffer(&metal_indirect),
                ResidencyAllocation::Buffer(&metal_visibility),
                ResidencyAllocation::Buffer(&readback),
            ])
            .expect("add imported wgpu resources to residency set");
        residency.commit().expect("commit residency set");
        let metal_queue = metal_device
            .new_mtl4_command_queue()
            .expect("Metal 4 queue on wgpu device");
        metal_queue
            .add_residency_set(&residency)
            .expect("add residency set to Metal 4 queue");

        let render_pass = RenderPassDescriptor::new().unwrap();
        render_pass
            .set_color_attachment(
                0,
                &metal_target,
                metal_rust::metal::ClearColor::new(0.0, 0.0, 0.0, 1.0),
            )
            .expect("configure Metal 4 color target");
        for visible in [1_u32, 0] {
            wgpu_queue.write_buffer(&visibility_buffer, 0, &visible.to_ne_bytes());
            wgpu_queue.submit([]);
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
                .dispatch_threads(Size::new(1, 1, 1), Size::new(1, 1, 1))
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
            let expected = if visible == 0 {
                [0, 0, 0, 255]
            } else {
                [0, 255, 0, 255]
            };
            assert_eq!(
                &pixels[center..center + 4],
                &expected,
                "GPU visibility value {visible} should control the indexed indirect draw"
            );
        }
        eprintln!(
            "HARDWARE_PASS: Metal 4 GPU culling wrote a wgpu-owned indirect buffer; visible and culled draws matched pixel readback"
        );
    }

    #[test]
    #[ignore = "requires macOS Metal 4 mesh-shader hardware; run with --ignored --nocapture"]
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
        let metal_device = hal_device.metal_rust_facade_device();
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
