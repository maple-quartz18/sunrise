//! Metal 4 MetalFX frame interpolation on the renderer's native device.
//!
//! Construction alone does not synchronize wgpu work or submit frames. The caller
//! must arrange GPU ownership and ordering before using this in the frame pipeline.

use metal_rust::metal::PixelFormat;
use metal_rust::metal_fx::FrameInterpolatorDescriptor;
use metal_rust::metal4::CompilerDescriptor;

const SURPLUS_IDLE_SUBMISSIONS: u64 = 120;

/// Metal completion event used to gate one wgpu consumer submission.
pub struct ConsumerWait(wgpu::hal::metal::ExternalSharedEvent);

impl ConsumerWait {
    pub(crate) fn new(event: metal_rust::metal::SharedEvent) -> Self {
        // SAFETY: submit's caller guarantees queue and event device identity.
        Self(unsafe { wgpu::hal::metal::ExternalSharedEvent::from_metal_rust(&event) })
    }
    /// Submit consumers after the Metal 4 producer, without a CPU GPU wait.
    ///
    /// # Safety
    /// The queue must belong to the event's device. Strict Metal event sync must
    /// be enabled before consumer command buffers are encoded. Every consumer
    /// of the native output must be included in this or a later ordered submit.
    pub unsafe fn submit(
        self,
        queue: &wgpu::Queue,
        commands: Vec<wgpu::CommandBuffer>,
    ) -> Result<wgpu::SubmissionIndex, String> {
        let event = self.0;
        let rollback = event.clone();
        // SAFETY: the caller guarantees device identity and consumer ordering;
        // wgpu holds its submission lock across staging and rollback.
        unsafe {
            queue.submit_with_hal_prepare(
                commands,
                Box::new(move |raw| {
                    let metal = raw
                        .as_any()
                        .downcast_ref::<wgpu::hal::metal::Queue>()
                        .expect("Metal queue required");
                    event.stage_wait(metal, 1);
                }),
                Box::new(move |raw| {
                    let metal = raw
                        .as_any()
                        .downcast_ref::<wgpu::hal::metal::Queue>()
                        .expect("Metal queue required");
                    rollback.remove_wait(metal);
                }),
            )
        }
        .ok_or_else(|| "wgpu consumer submission failed".into())
    }
}

/// Native interpolator associated with the exact device backing a wgpu device.
pub struct Interpolator {
    #[cfg(test)]
    motion_scale_override: Option<[f32; 2]>,
    // Slots are dropped before the queue and keep submitted resources alive.
    slots: Vec<InterpolationSlot>,
    sequence: u64,
    effect: metal_rust::metal4_fx::FrameInterpolator,
    device: metal_rust::Device,
    wgpu_device: wgpu::Device,
    queue: metal_rust::metal4::CommandQueue,
    poisoned: bool,
    history_frames: u8,
    input_size: [u32; 2],
    output_size: [u32; 2],
    color_format: wgpu::TextureFormat,
    required_usage: [usize; 5],
    camera_matrices_supported: bool,
    camera_matrices_active: bool,
}

struct InterpolationSlot {
    // Drop the pending work before its allocator and residency set.
    pending: Option<PendingInterpolation>,
    allocator: metal_rust::metal4::CommandAllocator,
    residency: metal_rust::metal::ResidencySet,
    last_used: u64,
}

impl InterpolationSlot {
    fn new(
        device: &metal_rust::Device,
        queue: &metal_rust::metal4::CommandQueue,
    ) -> Result<Self, String> {
        let map = |error: metal_rust::Error| error.to_string();
        let allocator = device.new_mtl4_command_allocator().map_err(map)?;
        let residency = device
            .new_residency_set(&metal_rust::metal::ResidencySetDescriptor::new().map_err(map)?)
            .map_err(map)?;
        queue.add_residency_set(&residency).map_err(map)?;
        Ok(Self {
            pending: None,
            allocator,
            residency,
            last_used: 0,
        })
    }

    fn available(&self) -> Result<bool, String> {
        match &self.pending {
            None => Ok(true),
            Some(pending) => pending
                .submission
                .as_ref()
                .expect("pending submission")
                .is_complete()
                .map_err(|error| error.to_string()),
        }
    }
}

/// Keeps the native textures alive for as long as Metal can access them.
struct PendingInterpolation {
    submission: Option<metal_rust::metal4::SubmittedCommandBuffers>,
    _textures: Vec<metal_rust::Texture>,
}

impl PendingInterpolation {
    fn wait(mut self) -> Result<(), String> {
        self.submission
            .take()
            .expect("pending submission")
            .wait()
            .map(|_| ())
            .map_err(|error| error.to_string())
    }
}

impl Drop for PendingInterpolation {
    fn drop(&mut self) {
        if let Some(submission) = self.submission.take() {
            let _ = submission.wait();
        }
    }
}

/// Column-major matrices for camera-relative scene coordinates with a stable origin.
#[derive(Clone, Copy, Debug)]
pub struct CameraMatrices {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_clip: [[f32; 4]; 4],
}

/// wgpu-owned textures and camera values for one frame.
pub struct WgpuFrame<'a> {
    pub previous: &'a wgpu::Texture,
    pub current: &'a wgpu::Texture,
    pub depth: &'a wgpu::Texture,
    pub motion: &'a wgpu::Texture,
    pub output: &'a wgpu::Texture,
    pub delta_seconds: f32,
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect_ratio: f32,
    pub camera_matrices: Option<CameraMatrices>,
    pub reset: bool,
}

/// Metal textures for a single interpolation. Motion vectors must use MetalFX's
/// expected pixel-space convention; scene color excludes the HUD.
pub struct Frame<'a> {
    pub previous: &'a metal_rust::Texture,
    pub current: &'a metal_rust::Texture,
    pub depth: &'a metal_rust::Texture,
    pub motion: &'a metal_rust::Texture,
    pub output: &'a metal_rust::Texture,
    pub delta_seconds: f32,
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect_ratio: f32,
    pub camera_matrices: Option<CameraMatrices>,
    pub reset: bool,
}

impl Interpolator {
    /// Whether the most recently submitted frame supplied macOS 27 camera matrices.
    pub fn camera_matrices_active(&self) -> bool {
        self.camera_matrices_active
    }

    /// Whether the active wgpu device supports Metal 4 frame interpolation.
    pub fn supported(device: &wgpu::Device) -> bool {
        // SAFETY: the native facade retains the same Metal device while queried.
        let Some(hal) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
            return false;
        };
        FrameInterpolatorDescriptor::supports_metal4_fx(&hal.metal_rust_device()).unwrap_or(false)
    }

    /// Create a full-resolution interpolator for linear HDR scene color, reverse-Z
    /// depth and two-component motion vectors. Zero-sized inputs are rejected.
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Result<Self, String> {
        Self::new_with_sizes(device, size, size)
    }

    /// Configure input depth and motion independently from full-resolution colors.
    pub fn new_with_sizes(
        device: &wgpu::Device,
        input_size: [u32; 2],
        output_size: [u32; 2],
    ) -> Result<Self, String> {
        Self::new_with_color_format(
            device,
            input_size,
            output_size,
            wgpu::TextureFormat::Rgba16Float,
        )
    }

    /// Create the interpolator for the renderer's exact native scene format.
    pub fn new_with_color_format(
        device: &wgpu::Device,
        input_size: [u32; 2],
        output_size: [u32; 2],
        color_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        if input_size.contains(&0) || output_size.contains(&0) {
            return Err("MetalFX interpolation dimensions must be non-zero".into());
        }
        let native_color = super::metal_format(color_format)
            .ok_or_else(|| format!("unsupported MetalFX color format {color_format:?}"))?;
        // SAFETY: the guard borrows the active device only while obtaining a retained facade.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("active wgpu device is not Metal")?;
        let native = hal.metal_rust_device();
        let map = |error: metal_rust::Error| error.to_string();
        if !FrameInterpolatorDescriptor::supports_metal4_fx(&native).map_err(map)? {
            return Err("Metal 4 frame interpolation is unavailable on this device".into());
        }
        let desc = FrameInterpolatorDescriptor::new().map_err(map)?;
        desc.set_input_width(input_size[0] as usize).map_err(map)?;
        desc.set_input_height(input_size[1] as usize).map_err(map)?;
        desc.set_output_width(output_size[0] as usize)
            .map_err(map)?;
        desc.set_output_height(output_size[1] as usize)
            .map_err(map)?;
        desc.set_color_texture_format(native_color).map_err(map)?;
        desc.set_depth_texture_format(PixelFormat::PixelFormatR32Float)
            .map_err(map)?;
        desc.set_motion_texture_format(PixelFormat::RG16_FLOAT)
            .map_err(map)?;
        desc.set_output_texture_format(PixelFormat::RGBA16_FLOAT)
            .map_err(map)?;
        let compiler = native
            .new_mtl4_compiler(&CompilerDescriptor::new().map_err(map)?)
            .map_err(map)?;
        let effect = desc
            .new_frame_interpolator(&native, &compiler)
            .map_err(map)?;
        let camera_matrices_supported = match effect.world_to_view_matrix() {
            Ok(_) => true,
            Err(error) if error.kind() == metal_rust::ErrorKind::Unsupported => false,
            Err(error) => return Err(error.to_string()),
        };
        let color_usage = effect.color_texture_usage().map_err(map)?.as_raw();
        let required_usage = [
            color_usage,
            color_usage,
            effect.depth_texture_usage().map_err(map)?.as_raw(),
            effect.motion_texture_usage().map_err(map)?.as_raw(),
            effect.output_texture_usage().map_err(map)?.as_raw(),
        ];
        let queue = native.new_mtl4_command_queue().map_err(map)?;
        let slots = vec![
            InterpolationSlot::new(&native, &queue)?,
            InterpolationSlot::new(&native, &queue)?,
        ];
        Ok(Self {
            #[cfg(test)]
            motion_scale_override: None,
            effect,
            device: native,
            wgpu_device: device.clone(),
            queue,
            slots,
            sequence: 0,
            poisoned: false,
            history_frames: 0,
            input_size,
            output_size,
            color_format,
            required_usage,
            camera_matrices_supported,
            camera_matrices_active: false,
        })
    }

    /// Import wgpu textures and perform a synchronous Metal 4 interpolation.
    ///
    /// # Safety
    /// `device` must be the same wgpu device used to construct this interpolator.
    /// `submission` must include every producer of these initialized textures;
    /// no thread may submit accesses to them until this call returns. The output
    /// must not alias an input. Textures must have usages required by MetalFX;
    /// depth and motion must use the documented reverse-Z and pixel conventions.
    pub unsafe fn interpolate_wgpu_and_wait(
        &mut self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        frame: WgpuFrame<'_>,
    ) -> Result<bool, String> {
        // SAFETY: inherited from this method's caller.
        unsafe { self.interpolate_wgpu_impl(device, submission, frame, None) }
    }

    /// Submit interpolation and return its GPU completion event without waiting.
    ///
    /// # Safety
    /// The `interpolate_wgpu_and_wait` requirements apply until the returned
    /// event is signaled. Consumers must wait on that event before access.
    pub unsafe fn interpolate_wgpu_async(
        &mut self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        frame: WgpuFrame<'_>,
    ) -> Result<(bool, ConsumerWait), String> {
        let event = self.device.new_shared_event().map_err(|e| e.to_string())?;
        // SAFETY: inherited from this method's caller.
        let ready = unsafe { self.interpolate_wgpu_impl(device, submission, frame, Some(&event)) }?;
        Ok((ready, ConsumerWait::new(event)))
    }

    unsafe fn interpolate_wgpu_impl(
        &mut self,
        device: &wgpu::Device,
        submission: wgpu::SubmissionIndex,
        frame: WgpuFrame<'_>,
        completion: Option<&metal_rust::metal::SharedEvent>,
    ) -> Result<bool, String> {
        if device != &self.wgpu_device {
            return Err("MetalFX interpolator belongs to a different wgpu device".into());
        }
        if [frame.previous, frame.current, frame.depth, frame.motion].contains(&frame.output) {
            return Err("MetalFX output must not alias an input texture".into());
        }
        let textures = [
            frame.previous,
            frame.current,
            frame.depth,
            frame.motion,
            frame.output,
        ];
        let formats = [
            self.color_format,
            self.color_format,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureFormat::Rg16Float,
            wgpu::TextureFormat::Rgba16Float,
        ];
        for (index, (texture, format)) in textures.iter().zip(formats).enumerate() {
            let size = if index == 2 || index == 3 {
                self.input_size
            } else {
                self.output_size
            };
            if texture.width() != size[0]
                || texture.height() != size[1]
                || texture.dimension() != wgpu::TextureDimension::D2
                || texture.format() != format
                || texture.sample_count() != 1
                || texture.depth_or_array_layers() != 1
                || texture.mip_level_count() != 1
            {
                return Err(format!(
                    "MetalFX incompatible texture: {:?}, {}x{}",
                    texture.format(),
                    texture.width(),
                    texture.height()
                ));
            }
        }
        // An asynchronous call must never silently wait for the producer on
        // the CPU. The synchronous API can still use that fallback.
        let event = unsafe { device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.and_then(
            |fence| {
                fence
                    .metal_rust_shared_event()
                    .map(|event| event.as_event())
            },
        );
        let producer_wait = if let Some(event) = event {
            Some((event, submission.hal_fence_value()))
        } else if completion.is_some() {
            return Err("Metal submission event unavailable for asynchronous interpolation".into());
        } else {
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .map_err(|e| format!("wgpu producer wait failed: {e:?}"))?;
            None
        };
        // SAFETY: this guard only retains native views belonging to the supplied device;
        // caller guarantees external queue synchronization and lifetime through the wait.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }
            .ok_or("Metal device unavailable")?;
        let views: Vec<_> = textures
            .iter()
            .map(|texture| texture.create_view(&Default::default()))
            .collect();
        let mut native = Vec::with_capacity(views.len());
        for view in &views {
            let view_hal = unsafe { view.as_hal::<wgpu::hal::api::Metal>() }
                .ok_or("Metal texture view unavailable")?;
            native.push(
                unsafe { hal.metal_rust_texture_view(&view_hal) }
                    .ok_or("texture belongs to another Metal device")?,
            );
        }
        drop(hal);
        // SAFETY: caller supplies the ordering and non-aliasing contract; the
        // views, wgpu owners and retained Metal textures remain live until completion.
        unsafe {
            self.interpolate_with_wait(
                Frame {
                    previous: &native[0],
                    current: &native[1],
                    depth: &native[2],
                    motion: &native[3],
                    output: &native[4],
                    delta_seconds: frame.delta_seconds,
                    near: frame.near,
                    far: frame.far,
                    fov_degrees: frame.fov_degrees,
                    aspect_ratio: frame.aspect_ratio,
                    camera_matrices: frame.camera_matrices,
                    reset: frame.reset,
                },
                producer_wait.as_ref().map(|(event, value)| (event, *value)),
                completion,
            )
        }
    }

    /// Encode and wait for one interpolation on a dedicated Metal 4 queue.
    ///
    /// # Safety
    /// All textures must belong to this device, match the descriptor's formats
    /// and dimensions, and remain exclusively accessible for this call. Inputs
    /// must be initialized; the output must use private Metal storage. The caller
    /// must wait for all wgpu producers before calling,
    /// and must not submit consumers until it returns. Output must not alias an
    /// input. The motion/depth conventions must match the effect configuration.
    /// Returns `true` only after two prior frames have seeded effect history.
    pub unsafe fn interpolate_and_wait(&mut self, frame: Frame<'_>) -> Result<bool, String> {
        // SAFETY: inherited from the caller; there is no external GPU wait.
        unsafe { self.interpolate_with_wait(frame, None, None) }
    }

    unsafe fn interpolate_with_wait(
        &mut self,
        frame: Frame<'_>,
        producer_wait: Option<(&metal_rust::metal::Event, u64)>,
        completion: Option<&metal_rust::metal::SharedEvent>,
    ) -> Result<bool, String> {
        use metal_rust::metal::ResidencyAllocation;
        let err = |e: metal_rust::Error| e.to_string();
        if self.poisoned {
            return Err("MetalFX queue requires recreation after an earlier error".into());
        }
        for (index, (label, texture)) in [
            ("previous color", frame.previous),
            ("current color", frame.current),
            ("depth", frame.depth),
            ("motion", frame.motion),
            ("interpolated output", frame.output),
        ]
        .into_iter()
        .enumerate()
        {
            super::validate_native_texture(texture, self.required_usage[index], label, index == 4)?;
        }
        // Keep burst capacity briefly so a steady three-frame pipeline doesn't
        // repeatedly recreate its allocator and residency set.
        self.sequence = self.sequence.wrapping_add(1);
        while self.slots.len() > 2
            && self
                .sequence
                .wrapping_sub(self.slots.last().expect("slot exists").last_used)
                >= SURPLUS_IDLE_SUBMISSIONS
            && self.slots.last().expect("slot exists").available()?
        {
            let mut slot = self.slots.pop().expect("slot exists");
            if let Some(previous) = slot.pending.take() {
                self.poisoned = true;
                previous.wait()?;
                self.poisoned = false;
            }
            self.queue
                .remove_residency_set(&slot.residency)
                .map_err(err)?;
        }
        // The allocator and residency set cannot be reused until the preceding
        // submission completes. A dropped interpolator waits in Pending's Drop.
        let mut slot_index = None;
        for candidate in 0..self.slots.len() {
            if self.slots[candidate].available()? {
                slot_index = Some(candidate);
                break;
            }
        }
        // Never block the render thread on an in-flight allocator. Keep each
        // allocator, residency set and its textures alive until GPU completion.
        let slot_index = match slot_index {
            Some(index) => index,
            None => {
                self.slots
                    .push(InterpolationSlot::new(&self.device, &self.queue)?);
                self.slots.len() - 1
            }
        };
        let slot = &mut self.slots[slot_index];
        slot.last_used = self.sequence;
        if let Some(previous) = slot.pending.take() {
            self.poisoned = true;
            previous.wait()?;
            self.poisoned = false;
        }
        // A failed encoding or wait leaves allocator reuse unproven.
        self.poisoned = true;
        let fx = &self.effect;
        // A failed submission cannot leave the next frame believing history is valid.
        let matrices_active = self.camera_matrices_supported && frame.camera_matrices.is_some();
        let prior = if frame.reset || matrices_active != self.camera_matrices_active {
            0
        } else {
            self.history_frames
        };
        let reset = prior == 0;
        self.history_frames = 0;
        fx.set_prev_color_texture(Some(frame.previous))
            .map_err(err)?;
        fx.set_color_texture(Some(frame.current)).map_err(err)?;
        fx.set_depth_texture(Some(frame.depth)).map_err(err)?;
        fx.set_motion_texture(Some(frame.motion)).map_err(err)?;
        fx.set_output_texture(Some(frame.output)).map_err(err)?;
        fx.set_depth_reversed(true).map_err(err)?;
        // The motion texture is expressed in configured input-resolution pixels.
        // Doubling its scale for an upscaled color texture displaced the midpoint
        // in the half-resolution real-device comparison below.
        #[cfg(test)]
        let scale = self.motion_scale_override.unwrap_or([1.0, 1.0]);
        #[cfg(not(test))]
        let scale = [1.0, 1.0];
        fx.set_motion_vector_scale_x(scale[0]).map_err(err)?;
        fx.set_motion_vector_scale_y(scale[1]).map_err(err)?;
        // Sunrise supplies the post-processed, non-jittered color image. The
        // motion preparation already removes the camera jitter from vectors.
        fx.set_jitter_offset_x(0.0).map_err(err)?;
        fx.set_jitter_offset_y(0.0).map_err(err)?;
        fx.set_delta_time(frame.delta_seconds).map_err(err)?;
        fx.set_near_plane(frame.near).map_err(err)?;
        fx.set_far_plane(frame.far).map_err(err)?;
        fx.set_field_of_view(frame.fov_degrees).map_err(err)?;
        fx.set_aspect_ratio(frame.aspect_ratio).map_err(err)?;
        if self.camera_matrices_supported {
            let (world, projection) = match frame.camera_matrices {
                Some(matrices) => (
                    metal_rust::Matrix4x4::new(matrices.world_to_view)
                        .map_err(|e| e.to_string())?,
                    metal_rust::Matrix4x4::new(matrices.view_to_clip).map_err(|e| e.to_string())?,
                ),
                None => (
                    metal_rust::Matrix4x4::identity(),
                    metal_rust::Matrix4x4::identity(),
                ),
            };
            fx.set_world_to_view_matrix(world).map_err(err)?;
            fx.set_view_to_clip_matrix(projection).map_err(err)?;
        }
        fx.set_should_reset_history(reset).map_err(err)?;
        slot.allocator.reset_safe().map_err(err)?;
        slot.residency.remove_all_allocations().map_err(err)?;
        slot.residency
            .add_allocations(&[
                ResidencyAllocation::Texture(frame.previous),
                ResidencyAllocation::Texture(frame.current),
                ResidencyAllocation::Texture(frame.depth),
                ResidencyAllocation::Texture(frame.motion),
                ResidencyAllocation::Texture(frame.output),
            ])
            .map_err(err)?;
        slot.residency.commit().map_err(err)?;
        if let Some((event, value)) = producer_wait {
            self.queue.wait_for_event(event, value).map_err(err)?;
        }
        let mut command = self
            .device
            .new_mtl4_command_buffer()
            .map_err(err)?
            .begin(&slot.allocator, None)
            .map_err(err)?;
        fx.encode_to_command_buffer(&mut command).map_err(err)?;
        let submission = self
            .queue
            .submit(vec![command.end().map_err(err)?], None)
            .map_err(err)?;
        slot.pending = Some(PendingInterpolation {
            submission: Some(submission),
            _textures: vec![
                frame.previous.clone(),
                frame.current.clone(),
                frame.depth.clone(),
                frame.motion.clone(),
                frame.output.clone(),
            ],
        });
        if let Some(event) = completion {
            self.queue.signal_event(&event.as_event(), 1).map_err(err)?;
        } else {
            slot.pending.take().expect("submitted above").wait()?;
        }
        self.history_frames = prior.saturating_add(1).min(2);
        self.camera_matrices_active = matrices_active;
        self.poisoned = false;
        Ok(prior >= 2)
    }
}

#[cfg(test)]
mod tests {
    use super::{Frame, Interpolator, WgpuFrame};
    use metal_rust::ResourceOptions;
    use metal_rust::metal::{PixelFormat, Region, TextureDescriptor, TextureUsage};

    #[test]
    fn consumer_wait_can_be_moved_to_a_submit_thread() {
        fn requires_send<T: Send>() {}
        requires_send::<super::ConsumerWait>();
    }

    #[test]
    #[ignore]
    fn interpolates_with_half_resolution_depth_and_motion() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let make = |side, format, stride| {
            let size = wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            queue.write_texture(
                texture.as_image_copy(),
                &vec![0u8; (side * side * stride) as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(side * stride),
                    rows_per_image: None,
                },
                size,
            );
            texture
        };
        let previous = make(128, wgpu::TextureFormat::Rgba16Float, 8);
        let current = make(128, wgpu::TextureFormat::Rgba16Float, 8);
        let output = make(128, wgpu::TextureFormat::Rgba16Float, 8);
        let depth = make(64, wgpu::TextureFormat::R32Float, 4);
        let motion = make(64, wgpu::TextureFormat::Rg16Float, 4);
        let bar = |start: usize, vertical: bool| {
            let mut pixels = vec![0_u8; 128 * 128 * 8];
            for across in 40..88 {
                for along in start..start + 24 {
                    let (x, y) = if vertical {
                        (across, along)
                    } else {
                        (along, across)
                    };
                    for c in 0..4 {
                        let i = (y * 128 + x) * 8 + c * 2;
                        pixels[i..i + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    }
                }
            }
            pixels
        };
        let upload = |texture: &wgpu::Texture, bytes: &[u8], row| {
            queue.write_texture(
                texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
                texture.size(),
            )
        };
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128 * 128 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for vertical in [false, true] {
            upload(&previous, &bar(32, vertical), 1024);
            upload(&current, &bar(48, vertical), 1024);
            let mut depth_data = vec![0_u8; 64 * 64 * 4];
            let mut motion_data = depth_data.clone();
            for across in 20..44 {
                for along in 24..36 {
                    let (x, y) = if vertical {
                        (across, along)
                    } else {
                        (along, across)
                    };
                    let i = (y * 64 + x) * 4;
                    depth_data[i..i + 4].copy_from_slice(&1.0_f32.to_le_bytes());
                    let component = i + usize::from(vertical) * 2;
                    motion_data[component..component + 2]
                        .copy_from_slice(&0xc800_u16.to_le_bytes()); // -8 input pixels
                }
            }
            upload(&depth, &depth_data, 256);
            upload(&motion, &motion_data, 256);
            for (scale, matrices, camera_fraction) in [
                (1.0, false, 0.0),
                (2.0, false, 0.0),
                (1.0, true, 1.0),
                (1.0, true, 0.25),
            ] {
                let mut fx = Interpolator::new_with_sizes(&device, [64, 64], [128, 128]).unwrap();
                fx.motion_scale_override = Some([scale, scale]);
                for index in 0..3 {
                    let submission = queue.submit([]).unwrap();
                    // A near-plane camera translation projects to the same
                    // 16 output pixels as the supplied motion vector.
                    let camera_matrices = matrices.then(|| {
                        let tangent = (70.0_f32.to_radians() * 0.5).tan();
                        let mut view = metal_rust::Matrix4x4::identity().columns;
                        if index == 2 {
                            let displacement = 0.25 * 0.1 * tangent * camera_fraction;
                            view[3][usize::from(vertical)] = if vertical {
                                -displacement
                            } else {
                                displacement
                            };
                        }
                        super::CameraMatrices {
                            world_to_view: view,
                            view_to_clip: [
                                [1.0 / tangent, 0.0, 0.0, 0.0],
                                [0.0, 1.0 / tangent, 0.0, 0.0],
                                [0.0, 0.0, 0.1 / 511.9, -1.0],
                                [0.0, 0.0, 51.2 / 511.9, 0.0],
                            ],
                        }
                    });
                    // SAFETY: the submitted writes initialize all textures, there are
                    // no concurrent accesses, and the call waits for Metal completion.
                    let ready = unsafe {
                        fx.interpolate_wgpu_and_wait(
                            &device,
                            submission,
                            WgpuFrame {
                                previous: &previous,
                                current: if index < 2 { &previous } else { &current },
                                depth: &depth,
                                motion: &motion,
                                output: &output,
                                delta_seconds: 1.0 / 60.0,
                                near: 0.1,
                                far: 512.0,
                                fov_degrees: 70.0,
                                aspect_ratio: 1.0,
                                camera_matrices,
                                reset: false,
                            },
                        )
                    }
                    .unwrap();
                    assert_eq!(ready, index == 2);
                    if matrices {
                        assert_eq!(fx.camera_matrices_active, fx.camera_matrices_supported);
                        if fx.camera_matrices_supported {
                            let expected = camera_matrices.unwrap();
                            assert_eq!(
                                fx.effect.world_to_view_matrix().unwrap().columns,
                                expected.world_to_view
                            );
                            assert_eq!(
                                fx.effect.view_to_clip_matrix().unwrap().columns,
                                expected.view_to_clip
                            );
                        }
                    }
                }
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_texture_to_buffer(
                    output.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(1024),
                            rows_per_image: Some(128),
                        },
                    },
                    output.size(),
                );
                queue.submit([encoder.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                    tx.send(r).unwrap();
                });
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let data = readback.slice(..).get_mapped_range().unwrap();
                let red = |along: usize| {
                    let (x, y) = if vertical { (64, along) } else { (along, 64) };
                    let i = (y * 128 + x) * 8;
                    u16::from_le_bytes([data[i], data[i + 1]])
                };
                let mismatch = (0..128)
                    .filter(|&x| (red(x) > 0x3800) != (40..64).contains(&x))
                    .count();
                eprintln!(
                    "half-resolution {} motion scale {scale}, camera matrices {matrices}, camera fraction {camera_fraction}, supported {}: midpoint scanline mismatch={mismatch}, p44={:#x}, p68={:#x}",
                    if vertical { "vertical" } else { "horizontal" },
                    fx.camera_matrices_supported,
                    red(44),
                    red(68)
                );
                if scale == 1.0 {
                    assert!(mismatch <= 2, "midpoint scanline mismatch: {mismatch}");
                    assert!(
                        red(44) > 0x3000 && red(68) < 0x2000,
                        "half-resolution motion midpoint: x44={:#x} x68={:#x}",
                        red(44),
                        red(68)
                    );
                }
                drop(data);
                readback.unmap();
            }
        }
    }

    #[test]
    #[ignore]
    fn creates_interpolator_on_wgpu_metal_device() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, _) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        assert!(Interpolator::supported(&device));
        assert!(Interpolator::new(&device, [0, 64]).is_err());
        Interpolator::new_with_sizes(&device, [64, 64], [128, 128])
            .expect("half-resolution input interpolator creation");
        Interpolator::new_with_color_format(
            &device,
            [128, 128],
            [128, 128],
            wgpu::TextureFormat::Bgra8UnormSrgb,
        )
        .expect("SDR interpolator creation");
        let mut interpolator =
            Interpolator::new(&device, [128, 128]).expect("MetalFX interpolator creation");
        eprintln!(
            "MetalFX required usage color={} depth={} motion={} output={}",
            interpolator.effect.color_texture_usage().unwrap().as_raw(),
            interpolator.effect.depth_texture_usage().unwrap().as_raw(),
            interpolator.effect.motion_texture_usage().unwrap().as_raw(),
            interpolator.effect.output_texture_usage().unwrap().as_raw()
        );
        let native = &interpolator.device;
        let usage = TextureUsage::SHADER_READ
            .union(TextureUsage::SHADER_WRITE)
            .union(TextureUsage::RENDER_TARGET);
        let make = |format| {
            native
                .new_texture(
                    &TextureDescriptor::new_2d(format, 128, 128, ResourceOptions::SHARED, usage)
                        .unwrap(),
                )
                .unwrap()
        };
        let previous = make(PixelFormat::RGBA16_FLOAT);
        let current = make(PixelFormat::RGBA16_FLOAT);
        let depth = make(PixelFormat::PixelFormatR32Float);
        let motion = make(PixelFormat::RG16_FLOAT);
        let output = native
            .new_texture(
                &TextureDescriptor::new_2d(
                    PixelFormat::RGBA16_FLOAT,
                    128,
                    128,
                    ResourceOptions::PRIVATE,
                    usage,
                )
                .unwrap(),
            )
            .unwrap();
        let region = Region::new_2d(0, 0, 128, 128);
        let moving_bar = |left: usize| {
            let mut color = vec![0u8; 128 * 128 * 8];
            for y in 40..88 {
                for x in left..left + 24 {
                    for component in 0..4 {
                        let offset = (y * 128 + x) * 8 + component * 2;
                        color[offset..offset + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    }
                }
            }
            color
        };
        let prev_color = moving_bar(32);
        let curr_color = moving_bar(48);
        previous
            .replace_region_2d(region, 0, &prev_color, 128 * 8)
            .unwrap();
        current
            .replace_region_2d(region, 0, &curr_color, 128 * 8)
            .unwrap();
        let mut depth_bytes = vec![0_u8; 128 * 128 * 4];
        for y in 40..88 {
            for x in 48..72 {
                let i = (y * 128 + x) * 4;
                depth_bytes[i..i + 4].copy_from_slice(&1.0_f32.to_ne_bytes());
            }
        }
        depth
            .replace_region_2d(region, 0, &depth_bytes, 128 * 4)
            .unwrap();
        let mut mv = vec![0_u8; 128 * 128 * 4];
        for y in 40..88 {
            for x in 48..72 {
                let i = (y * 128 + x) * 4;
                mv[i..i + 2].copy_from_slice(&0xcc00_u16.to_le_bytes()); // -16 pixels
            }
        }
        motion.replace_region_2d(region, 0, &mv, 128 * 4).unwrap();
        // The reference waits for two history frames before presenting output.
        for (index, color) in [&previous, &previous, &current].into_iter().enumerate() {
            // SAFETY: inputs were initialized on the CPU; the private output
            // and all inputs belong to this device and are exclusively accessed
            // until the queue wait completes.
            let ready = unsafe {
                interpolator.interpolate_and_wait(Frame {
                    previous: &previous,
                    current: color,
                    depth: &depth,
                    motion: &motion,
                    output: &output,
                    delta_seconds: 1.0 / 60.0,
                    near: 0.1,
                    far: 512.0,
                    fov_degrees: 70.0,
                    aspect_ratio: 1.0,
                    camera_matrices: None,
                    reset: false,
                })
            }
            .expect("MetalFX frame submission");
            assert_eq!(ready, index >= 2);
        }
        assert_eq!(interpolator.history_frames, 2);
        use metal_rust::metal::{ResidencyAllocation, ResidencySetDescriptor};
        use metal_rust::metal4::{BufferImageLayout, TextureRegionSelection};
        let native = &interpolator.device;
        let buffer = native
            .new_buffer(128 * 128 * 8, ResourceOptions::SHARED)
            .unwrap();
        let residency = native
            .new_residency_set(&ResidencySetDescriptor::new().unwrap())
            .unwrap();
        residency
            .add_allocations(&[
                ResidencyAllocation::Texture(&output),
                ResidencyAllocation::Buffer(&buffer),
            ])
            .unwrap();
        residency.commit().unwrap();
        let queue = native.new_mtl4_command_queue().unwrap();
        queue.add_residency_set(&residency).unwrap();
        let allocator = native.new_mtl4_command_allocator().unwrap();
        let mut command = native
            .new_mtl4_command_buffer()
            .unwrap()
            .begin(&allocator, None)
            .unwrap();
        let encoder = command.compute_encoder().unwrap();
        encoder
            .copy_texture_to_buffer(
                &output,
                TextureRegionSelection {
                    slice: 0,
                    level: 0,
                    region,
                },
                &buffer,
                BufferImageLayout {
                    offset: 0,
                    bytes_per_row: 128 * 8,
                    bytes_per_image: 128 * 128 * 8,
                },
                None,
            )
            .unwrap();
        encoder.end().unwrap();
        queue
            .submit(vec![command.end().unwrap()], None)
            .unwrap()
            .wait()
            .unwrap();
        let bytes = buffer.read(0, 128 * 128 * 8).unwrap();
        let pixel = &bytes[(64 * 128 + 56) * 8..][..8];
        let red = |x: usize| {
            let i = (64 * 128 + x) * 8;
            u16::from_le_bytes([bytes[i], bytes[i + 1]])
        };
        eprintln!(
            "moving bar samples: x36={:#x} x44={:#x} x52={:#x} x60={:#x} x68={:#x}",
            red(36),
            red(44),
            red(52),
            red(60),
            red(68)
        );
        assert!(
            pixel
                .as_chunks::<2>()
                .0
                .iter()
                .any(|c| u16::from_le_bytes([c[0], c[1]]) > 0x3000),
            "output pixel: {pixel:?}"
        );
        assert!(
            red(44) > 0x3000 && red(68) < 0x2000,
            "expected a halfway bar at x=40..64; samples indicate a non-intermediate output"
        );
    }

    #[test]
    #[ignore]
    fn interpolates_wgpu_owned_textures_after_producer_submission() {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let mut fx = Interpolator::new(&device, [128, 128]).unwrap();
        // SAFETY: this only reads and retains the device's submission event.
        let event = unsafe { device.submission_fence_as_hal::<wgpu::hal::api::Metal>() }.and_then(
            |fence| {
                fence
                    .metal_rust_shared_event()
                    .map(|event| event.as_event())
            },
        );
        assert!(
            event.is_some(),
            "this test requires the native shared submission fence"
        );
        let make = |format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 128,
                    height: 128,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let previous = make(wgpu::TextureFormat::Rgba16Float);
        let current = make(wgpu::TextureFormat::Rgba16Float);
        let depth = make(wgpu::TextureFormat::R32Float);
        let motion = make(wgpu::TextureFormat::Rg16Float);
        let output = make(wgpu::TextureFormat::Rgba16Float);
        for (texture, stride) in [
            (&previous, 8),
            (&current, 8),
            (&depth, 4),
            (&motion, 4),
            (&output, 8),
        ] {
            queue.write_texture(
                texture.as_image_copy(),
                &vec![0_u8; 128 * 128 * stride],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((128 * stride) as u32),
                    rows_per_image: None,
                },
                texture.size(),
            );
        }
        let moving_bar = |left: usize| {
            let mut pixels = vec![0_u8; 128 * 128 * 8];
            for y in 40..88 {
                for x in left..left + 24 {
                    for c in 0..4 {
                        let i = (y * 128 + x) * 8 + c * 2;
                        pixels[i..i + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
                    }
                }
            }
            pixels
        };
        let upload = |texture: &wgpu::Texture, bytes: &[u8], stride| {
            queue.write_texture(
                texture.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
                texture.size(),
            )
        };
        upload(&previous, &moving_bar(32), 1024);
        upload(&current, &moving_bar(48), 1024);
        let mut depth_values = vec![0u8; 128 * 128 * 4];
        let mut motion_values = depth_values.clone();
        for y in 40..88 {
            for x in 48..72 {
                let i = (y * 128 + x) * 4;
                depth_values[i..i + 4].copy_from_slice(&1.0_f32.to_le_bytes());
                motion_values[i..i + 2].copy_from_slice(&0xcc00_u16.to_le_bytes());
            }
        }
        upload(&depth, &depth_values, 512);
        upload(&motion, &motion_values, 512);
        // Keep the Metal 4 queue busy while all three frames are encoded, so
        // the third frame must acquire a new slot without waiting on the CPU.
        let gate = fx.device.new_shared_event().unwrap();
        fx.queue.wait_for_event(&gate.as_event(), 1).unwrap();
        let mut completions = Vec::new();
        for index in 0..3 {
            let submission = queue.submit([]).unwrap();
            // SAFETY: uploads precede each submission, and the same Metal 4
            // queue orders the writes until the final consumer waits below.
            let (ready, completion) = unsafe {
                fx.interpolate_wgpu_async(
                    &device,
                    submission,
                    WgpuFrame {
                        previous: &previous,
                        current: if index < 2 { &previous } else { &current },
                        depth: &depth,
                        motion: &motion,
                        output: &output,
                        delta_seconds: 1.0 / 60.0,
                        near: 0.1,
                        far: 512.0,
                        fov_degrees: 70.0,
                        aspect_ratio: 1.0,
                        camera_matrices: None,
                        reset: false,
                    },
                )
            }
            .unwrap();
            completions.push(completion);
            assert_eq!(ready, index == 2);
        }
        assert_eq!(fx.slots.len(), 3);
        fx.device
            .new_mtl4_command_queue()
            .unwrap()
            .signal_event(&gate.as_event(), 1)
            .unwrap();
        // SAFETY: the queue belongs to the same device and is gated before
        // creating the consumer command encoder.
        let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.unwrap();
        hal_queue.enable_strict_event_sync().unwrap();
        drop(hal_queue);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128 * 128 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(1024),
                    rows_per_image: Some(128),
                },
            },
            output.size(),
        );
        // SAFETY: the final completion orders all earlier Metal 4 submissions.
        unsafe {
            completions
                .pop()
                .unwrap()
                .submit(&queue, vec![encoder.finish()])
        }
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let red = |x: usize| {
            let i = (64 * 128 + x) * 8;
            u16::from_le_bytes([data[i], data[i + 1]])
        };
        assert!(
            red(44) > 0x3000 && red(68) < 0x2000,
            "wgpu output is not the midpoint: x44={:#x}, x68={:#x}",
            red(44),
            red(68)
        );
        drop(data);
        readback.unmap();
        for index in 0..3 {
            let submission = queue.submit([]).unwrap();
            // SAFETY: the previous GPU operation has completed; these textures
            // remain exclusively owned by this test during the synchronous call.
            let ready = unsafe {
                fx.interpolate_wgpu_and_wait(
                    &device,
                    submission,
                    WgpuFrame {
                        previous: &current,
                        current: &current,
                        depth: &depth,
                        motion: &motion,
                        output: &output,
                        delta_seconds: 1.0 / 60.0,
                        near: 0.1,
                        far: 512.0,
                        fov_degrees: 70.0,
                        aspect_ratio: 1.0,
                        camera_matrices: None,
                        reset: index == 0,
                    },
                )
            }
            .unwrap();
            assert_eq!(
                ready,
                index == 2,
                "history reset must restart both warm-up frames"
            );
            if index == 0 {
                assert_eq!(
                    fx.slots.len(),
                    3,
                    "recent burst capacity should be retained"
                );
                fx.sequence += super::SURPLUS_IDLE_SUBMISSIONS;
            }
        }
        assert_eq!(
            fx.slots.len(),
            2,
            "completed surplus slots should be released"
        );
        let (other_device, _) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        // SAFETY: rejection occurs before any GPU access or submission wait.
        let rejected = unsafe {
            fx.interpolate_wgpu_and_wait(
                &other_device,
                queue.submit([]).unwrap(),
                WgpuFrame {
                    previous: &previous,
                    current: &current,
                    depth: &depth,
                    motion: &motion,
                    output: &output,
                    delta_seconds: 1.0 / 60.0,
                    near: 0.1,
                    far: 512.0,
                    fov_degrees: 70.0,
                    aspect_ratio: 1.0,
                    camera_matrices: None,
                    reset: false,
                },
            )
        };
        assert!(rejected.unwrap_err().contains("different wgpu device"));
        // SAFETY: output aliasing is rejected before any GPU access.
        let rejected = unsafe {
            fx.interpolate_wgpu_and_wait(
                &device,
                queue.submit([]).unwrap(),
                WgpuFrame {
                    previous: &previous,
                    current: &current,
                    depth: &depth,
                    motion: &motion,
                    output: &previous,
                    delta_seconds: 1.0 / 60.0,
                    near: 0.1,
                    far: 512.0,
                    fov_degrees: 70.0,
                    aspect_ratio: 1.0,
                    camera_matrices: None,
                    reset: false,
                },
            )
        };
        assert!(rejected.unwrap_err().contains("must not alias"));
    }
}
