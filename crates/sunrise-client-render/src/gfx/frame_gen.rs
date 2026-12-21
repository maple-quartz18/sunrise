//! Frame generation (a Sunrise setting, off by default): FSR 3.1's frame interpolation
//! makes a frame halfway between each two real ones. The world, without the hand and
//! HUD, is kept at the screen's size each frame; optical flow and the interpolation run
//! on it, the hand and HUD are drawn over the made frame as over the real one, and a
//! present thread shows the made frame, then the real one half a real frame later.
//!
//! The renderer draws into frames of its own while this is on; the present thread
//! copies each to the swapchain, which it alone acquires and presents.
//!
//! With HDR output (the float frame with the HUD's layer) the world kept is light, as the
//! frame holds it before the tone curve; the made frame's light goes through the frame's
//! own passes, the tone curve, the HUD's layer and `Hdr::present`, as the real frame's
//! does (`Renderer::draw_generated`).

mod fixture;
#[cfg(test)]
mod hdr_tests;
mod interpolation;
#[cfg(all(test, target_os = "macos"))]
mod live_fixture_tests;
#[cfg(target_os = "macos")]
mod metalfx;
pub(in crate::gfx) mod motion;
mod optical_flow;

use glam::{DMat4, DVec3, Mat4};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

/// Frames to draw into: a pair being drawn, a pair waiting and a pair being shown.
const FRAMES: usize = 6;

/// `SUNRISE_FRAMEGEN_DEBUG=generated`: show only made frames (AMD's debug view), so a
/// screenshot or an offscreen frame is the made one; `motion`: the same, each made frame
/// showing what moved on its own in blue (its motion vectors in red and green).
pub(super) fn generated_only() -> bool {
    debug().is_some()
}

fn debug() -> Option<&'static str> {
    static DEBUG: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DEBUG
        .get_or_init(|| {
            std::env::var("SUNRISE_FRAMEGEN_DEBUG")
                .ok()
                .filter(|v| v == "generated" || v == "motion")
        })
        .as_deref()
}

/// Measure the actual interval between input frames. A long discontinuity
/// invalidates temporal history; the present thread has its own smoothed pace.
fn interpolation_delta(
    previous: Option<Instant>,
    now: Instant,
    fallback: Duration,
) -> (Duration, bool) {
    let delta = previous
        .and_then(|previous| now.checked_duration_since(previous))
        .filter(|delta| !delta.is_zero())
        .unwrap_or(fallback);
    (
        delta,
        previous.is_some() && delta > Duration::from_millis(250),
    )
}

pub struct FrameGen {
    pub on: bool,
    pub metal_requested: bool,
    #[cfg(target_os = "macos")]
    reported_async_submit: bool,
    /// The present thread failed to show a frame (or died): until the renderer has
    /// acquired a frame itself, the normal path runs and handles the surface.
    pub paused: bool,
    /// The surface refused its last configuration (HDR's colour space, once the window is on
    /// a display without it) and kept its old swapchain, while wgpu describes its frames by
    /// the new size: the present thread's copy would overrun, a validation error that is
    /// fatal there. Frame generation stays off until the next attempt (`stop_to_configure`).
    pub refused: bool,
    gpu: Option<Gpu>,
    presenter: Option<Presenter>,
    /// When the last real frame was handed over, and the time between real frames.
    last: Option<Instant>,
    interval: Duration,
    /// Render start for the previous interpolation input, independent of present pacing.
    last_interpolation: Option<Instant>,
    /// The last frame's unjittered `view_proj` and camera.
    previous: Option<(DMat4, DVec3)>,
    /// Stable origin for MetalFX's world-to-view matrix, rebased on long travel.
    camera_matrix_origin: Option<DVec3>,
    /// The last frame's hand vertices and the bob and view they were drawn with.
    hand: Vec<crate::mesher::Vertex>,
    hand_view: Mat4,
    /// Offscreen, the frame the made frame is drawn into.
    offscreen_generated: Option<wgpu::Texture>,
    /// Motion vectors for what moves on its own, made on the first frame.
    motion: Option<motion::ObjectMotion>,
    /// Real frames and made ones handed to the screen since `shown_since`, and the share
    /// of real frames that had a made frame over the last half second (the F3 screen's),
    /// `None` while off.
    real: u32,
    made: u32,
    shown_since: Instant,
    pub made_share: Option<f32>,
    /// Opt-in real-scene capture for the MetalFX interpolation hardware test.
    fixture: fixture::Capture,
    #[cfg(target_os = "macos")]
    metalfx: Option<metalfx::Inputs>,
}

/// What runs on the GPU for one screen size.
struct Gpu {
    size: [u32; 2],
    format: wgpu::TextureFormat,
    flow: Option<optical_flow::OpticalFlow>,
    interpolation: interpolation::Interpolation,
    /// This frame's world at the screen's size, and bindings that copy it or the
    /// interpolation's output (`Post::finish_with`).
    world: wgpu::TextureView,
    world_group: wgpu::BindGroup,
    output_group: wgpu::BindGroup,
    /// The actual source used by the generated-frame debug view this frame.
    debug_group: Option<wgpu::BindGroup>,
    /// Whether the last MetalFX frame used a separately prepared color source.
    metalfx_external_color: Option<bool>,
    #[cfg(target_os = "macos")]
    metalfx_toned: Option<wgpu::Texture>,
    #[cfg(target_os = "macos")]
    metalfx_tone_params: Option<[u32; 20]>,
    /// The next interpolation has no previous frame.
    reset: bool,
}

/// This frame's camera, for the interpolation.
pub struct Camera {
    /// Start of the render that sampled this camera and scene.
    pub frame_time: Instant,
    /// The world's projection this frame (with TAA's jitter) and without the jitter.
    pub jittered: Mat4,
    pub view_proj: Mat4,
    pub depth: wgpu::TextureView,
    pub render_size: [u32; 2],
    pub jitter: [f32; 2],
    /// This frame's unjittered clip space to the previous frame's, `None` without one.
    pub reproject: Option<Mat4>,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub matrices: Option<CameraMatrices>,
}

#[derive(Clone, Copy)]
pub struct CameraMatrices {
    pub world_to_view: Mat4,
    pub view_to_clip: Mat4,
}

impl FrameGen {
    #[cfg(target_os = "macos")]
    pub(super) fn take_metalfx_completion(
        &mut self,
    ) -> Option<sunrise_metalfx::interpolation::ConsumerWait> {
        self.metalfx
            .as_mut()
            .and_then(metalfx::Inputs::take_completion)
    }
    pub fn new() -> Self {
        Self {
            on: false,
            metal_requested: false,
            #[cfg(target_os = "macos")]
            reported_async_submit: false,
            paused: false,
            refused: false,
            gpu: None,
            presenter: None,
            last: None,
            interval: Duration::from_millis(16),
            last_interpolation: None,
            previous: None,
            camera_matrix_origin: None,
            hand: Vec::new(),
            hand_view: Mat4::IDENTITY,
            offscreen_generated: None,
            motion: None,
            real: 0,
            made: 0,
            shown_since: Instant::now(),
            made_share: None,
            fixture: fixture::Capture::from_env(),
            #[cfg(target_os = "macos")]
            metalfx: None,
        }
    }

    /// `stop`, before the surface is configured again: what it `refused` no longer counts.
    pub fn stop_to_configure(&mut self) {
        self.refused = false;
        self.stop();
    }

    /// Ends frame generation's frames and present thread: before the surface is
    /// reconfigured or the renderer acquires from it itself.
    pub fn stop(&mut self) {
        self.presenter = None;
        self.made_share = None;
        (self.real, self.made) = (0, 0);
        self.last = None;
        #[cfg(target_os = "macos")]
        {
            self.metalfx = None;
            self.reported_async_submit = false;
        }
        self.reset_history();
    }

    #[cfg(target_os = "macos")]
    pub(super) fn report_async_submit(&mut self) {
        if !self.reported_async_submit {
            log::info!("Sunrise MetalFX frame interpolation: consumer handed to submit thread");
            self.reported_async_submit = true;
        }
    }

    /// Forget the prior scene without tearing down the presentation thread.
    pub(super) fn reset_history(&mut self) {
        self.previous = None;
        self.camera_matrix_origin = None;
        self.last_interpolation = None;
        self.hand.clear();
        if let Some(motion) = &mut self.motion {
            motion.reset();
        }
        if let Some(gpu) = &mut self.gpu {
            gpu.reset = true;
        }
    }

    /// The hand for the made frame, appended to `out`: each vertex halfway between where
    /// it was on screen last frame and where it is now (the hand swings and bobs on its
    /// own, so the world's interpolation can't move it), in this frame's space
    /// (`view`: this frame's bob and view). This frame's hand where the two differ in
    /// shape (another item, the first frame).
    pub fn halfway_hand(
        &mut self,
        hand: &[crate::mesher::Vertex],
        view: Mat4,
        out: &mut Vec<crate::mesher::Vertex>,
    ) {
        let same = self.hand.len() == hand.len()
            && self
                .hand
                .iter()
                .zip(hand)
                .all(|(a, b)| a.layer == b.layer && a.uv == b.uv);
        if same {
            let back = view.inverse();
            out.extend(self.hand.iter().zip(hand).map(|(before, now)| {
                let then = self.hand_view.transform_point3(before.pos.into());
                let mid = (then + view.transform_point3(now.pos.into())) * 0.5;
                crate::mesher::Vertex {
                    pos: back.transform_point3(mid).into(),
                    ..*now
                }
            }));
        } else {
            out.extend_from_slice(hand);
        }
        self.hand.clear();
        self.hand.extend_from_slice(hand);
        self.hand_view = view;
    }

    /// This frame's entity vertices (relative to `camera`) and the entity ids of their
    /// spans (`Frame::entity_motion`), for their own motion vectors; `atlas`: the
    /// entities' textures. Before `generate`, every frame.
    pub fn track_entities(
        &mut self,
        device: &wgpu::Device,
        atlas: &wgpu::TextureView,
        entities: &[crate::mesher::Vertex],
        spans: &[(u32, u64)],
        camera: DVec3,
    ) {
        self.motion
            .get_or_insert_with(|| motion::ObjectMotion::new(device, Some(atlas.clone()), false))
            .track(entities, spans, camera);
    }

    /// This frame's unjittered clip space to the last frame's, from their `view_proj`s
    /// (relative to `camera`); `None` on the first frame, a camera cut, or an
    /// invalid projection, so interpolation starts a fresh history.
    pub fn camera_motion(&mut self, view_proj: Mat4, camera: DVec3) -> Option<Mat4> {
        // A jump of more than four chunks in one rendered frame is not useful
        // motion for interpolation. Seed a new history instead of blending two
        // unrelated locations. Ordinary high-speed movement stays continuous.
        const MAX_FRAME_TRAVEL: f64 = 64.0;
        // A turn greater than 120 degrees in one frame is a camera cut, not
        // useful temporal motion. Project two points along the view centre;
        // their difference also works with perspective and orthographic views.
        const MIN_VIEW_DIRECTION_DOT: f64 = -0.5;
        let current = view_proj.as_dmat4();
        let determinant = current.determinant();
        if !camera.is_finite()
            || !current.is_finite()
            || !determinant.is_finite()
            || determinant == 0.0
        {
            self.previous = None;
            return None;
        }
        let view_direction = |matrix: DMat4| {
            let inverse = matrix.inverse();
            let a = inverse.project_point3(DVec3::new(0.0, 0.0, 0.25));
            let b = inverse.project_point3(DVec3::new(0.0, 0.0, 0.75));
            let direction = (b - a).normalize_or_zero();
            (direction.is_finite() && direction.length_squared() > 0.0).then_some(direction)
        };
        let Some(current_direction) = view_direction(current) else {
            self.previous = None;
            return None;
        };
        let previous = self.previous.replace((current, camera));
        previous.and_then(|(p, pc)| {
            let distance = (camera - pc).length();
            let previous_direction = view_direction(p)?;
            if !distance.is_finite()
                || distance > MAX_FRAME_TRAVEL
                || current_direction.dot(previous_direction) < MIN_VIEW_DIRECTION_DOT
            {
                return None;
            }
            let transform = super::world_post::reprojection(p, pc, current, camera).as_mat4();
            transform.is_finite().then_some(transform)
        })
    }

    /// Match the actual scene's view and lens while keeping the world origin
    /// close enough to the camera for stable f32 matrices at large coordinates.
    pub fn camera_matrices(
        &mut self,
        view: Mat4,
        projection: Mat4,
        camera: DVec3,
    ) -> Option<CameraMatrices> {
        const REBASE_DISTANCE: f64 = 4096.0;
        let view_determinant = view.determinant();
        let projection_determinant = projection.determinant();
        if !view.is_finite()
            || !projection.is_finite()
            || !camera.is_finite()
            || !view_determinant.is_finite()
            || !projection_determinant.is_finite()
            || view_determinant == 0.0
            || projection_determinant == 0.0
        {
            self.camera_matrix_origin = None;
            return None;
        }
        let rebase = self
            .camera_matrix_origin
            .is_none_or(|origin| (camera - origin).length() > REBASE_DISTANCE);
        if rebase {
            if self.camera_matrix_origin.is_some()
                && let Some(gpu) = &mut self.gpu
            {
                gpu.reset = true;
            }
            self.camera_matrix_origin = Some(camera);
        }
        let origin = self.camera_matrix_origin?;
        let world_to_view = view * Mat4::from_translation((origin - camera).as_vec3());
        world_to_view.is_finite().then_some(CameraMatrices {
            world_to_view,
            view_to_clip: projection,
        })
    }

    /// Frames to draw the real and the made frame into, from the present thread's
    /// (started for this `config`'s surface) or, offscreen, the offscreen target and
    /// one of its own. `None` once the present thread failed or died: it is stopped and
    /// frame generation `paused`.
    pub fn frames(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<&Arc<wgpu::Surface<'static>>>,
        offscreen: Option<&wgpu::Texture>,
        window: &Arc<winit::window::Window>,
        config: &wgpu::SurfaceConfiguration,
    ) -> Option<(wgpu::Texture, wgpu::Texture)> {
        let Some(surface) = surface else {
            let real = offscreen.cloned().unwrap_or_else(|| frame(device, config));
            if self
                .offscreen_generated
                .as_ref()
                .is_none_or(|t| t.size() != real.size())
            {
                self.offscreen_generated = Some(frame(device, config));
            }
            let generated = self.offscreen_generated.clone().expect("made above");
            return Some((real, generated));
        };
        if self.presenter.as_ref().is_some_and(|p| p.config != *config) {
            self.presenter = None;
        }
        let presenter = self.presenter.get_or_insert_with(|| {
            Presenter::start(device, queue, surface.clone(), window.clone(), config)
        });
        // A closed channel: the thread died.
        let pair = if presenter.failed() {
            None
        } else {
            presenter.free.recv().ok().zip(presenter.free.recv().ok())
        };
        if pair.is_none() {
            self.stop();
            self.paused = true;
        }
        pair
    }

    /// The world's target at the screen's size this frame, where `Post::finish` draws, in
    /// the frame's `format`.
    pub fn world(
        &mut self,
        device: &wgpu::Device,
        post: &super::world_post::Post,
        config: &wgpu::SurfaceConfiguration,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureView {
        let size = [config.width, config.height];
        if self
            .gpu
            .as_ref()
            .is_none_or(|g| g.size != size || g.format != format)
        {
            let world = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Frame generation world"),
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    // COPY_SRC: the interpolation keeps it as the previous frame.
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default());
            let interpolation = interpolation::Interpolation::new(device, size);
            self.gpu = Some(Gpu {
                size,
                format,
                flow: None,
                world_group: post.bind(device, &world),
                output_group: post.bind(device, interpolation.output()),
                debug_group: None,
                metalfx_external_color: None,
                #[cfg(target_os = "macos")]
                metalfx_toned: None,
                #[cfg(target_os = "macos")]
                metalfx_tone_params: None,
                interpolation,
                world,
                reset: true,
            });
        }
        self.gpu.as_ref().expect("made above").world.clone()
    }

    #[cfg(target_os = "macos")]
    fn tonemap_metalfx_input(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &super::hdr::Hdr,
    ) -> Option<wgpu::Texture> {
        let gpu = self.gpu.as_mut()?;
        let binding = hdr.tonemap_binding(device, &gpu.world)?;
        let params = hdr.params(true, false).map(f32::to_bits);
        if gpu
            .metalfx_tone_params
            .is_some_and(|previous| previous != params)
        {
            gpu.reset = true;
        }
        gpu.metalfx_tone_params = Some(params);
        let target = gpu.metalfx_toned.get_or_insert_with(|| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Tone-mapped MetalFX input"),
                size: gpu.world.texture().size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: gpu.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        });
        hdr.begin(queue, true);
        hdr.tonemap_into(
            encoder,
            &binding,
            &target.create_view(&Default::default()),
            None,
        );
        Some(target.clone())
    }

    /// Copy this frame's world onto `screen` for the real frame, or the made frame's
    /// (`made`, after `generate`).
    pub fn show_world(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        post: &super::world_post::Post,
        screen: &wgpu::TextureView,
        made: bool,
    ) {
        let gpu = self.gpu.as_ref().expect("world() ran this frame");
        let group = if made {
            gpu.debug_group.as_ref().unwrap_or(&gpu.output_group)
        } else {
            &gpu.world_group
        };
        post.finish_with(encoder, screen, group, None);
    }

    /// Draw the made frame's world onto `generated`. `peak`: on the float frame, the
    /// display's peak in paper whites (`OpticalFlow::dispatch`). Returns false when there is
    /// no made frame (the first after a reset): `generated` then holds this frame's world.
    /// `metalfx_color` optionally replaces only the native interpolator's color
    /// input; the caller must submit its producer in `encoder` and compose the
    /// returned frame in the same color space as that input.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        post: &super::world_post::Post,
        generated: &wgpu::TextureView,
        camera: &Camera,
        peak: Option<f32>,
        metalfx_color: Option<&wgpu::Texture>,
    ) -> bool {
        let now = camera.frame_time;
        let (frame_delta, long_gap) =
            interpolation_delta(self.last_interpolation.replace(now), now, self.interval);
        let gpu = self.gpu.as_mut().expect("world() ran this frame");
        gpu.debug_group = None;
        let color_changed = self.metal_requested
            && gpu
                .metalfx_external_color
                .is_some_and(|previous| previous != metalfx_color.is_some());
        if self.metal_requested {
            gpu.metalfx_external_color = Some(metalfx_color.is_some());
        } else {
            gpu.metalfx_external_color = None;
        }
        let reset = gpu.reset
            || camera.reproject.is_none()
            || long_gap
            || color_changed
            || (!self.metal_requested && gpu.flow.is_none());
        let reproject = camera.reproject.unwrap_or(Mat4::IDENTITY);
        let motion = self
            .motion
            .as_mut()
            .expect("track_entities() ran this frame");
        motion.prepare(
            device,
            queue,
            camera.render_size,
            camera.jittered,
            camera.view_proj,
            reproject * camera.view_proj,
        );
        let object_motion = motion.draw(device, encoder, &camera.depth);
        if self.metal_requested {
            gpu.flow = None;
        } else {
            gpu.flow
                .get_or_insert_with(|| optical_flow::OpticalFlow::new(device, gpu.size))
                .dispatch(device, queue, encoder, &gpu.world, peak, reset);
        }
        gpu.interpolation.dispatch(
            device,
            queue,
            encoder,
            &interpolation::Inputs {
                color: &gpu.world,
                depth: &camera.depth,
                render_size: camera.render_size,
                jitter: camera.jitter,
                reproject,
                object_motion: &object_motion,
                near: camera.near,
                far: camera.far,
                fov_y: camera.fov_y,
                reset,
                optical_flow: gpu
                    .flow
                    .as_ref()
                    .map(|flow| (flow.vectors(), flow.scene_change())),
            },
            self.metal_requested,
        );
        #[cfg(not(target_os = "macos"))]
        let _ = metalfx_color;
        #[cfg(target_os = "macos")]
        let mut metalfx_output = None;
        if let Some((depth, motion)) = gpu.interpolation.fixture_inputs() {
            #[cfg(target_os = "macos")]
            if self.metal_requested {
                if self
                    .metalfx
                    .as_ref()
                    .is_none_or(|inputs| !inputs.matches(camera.render_size, gpu.size, gpu.format))
                {
                    self.metalfx = Some(metalfx::Inputs::new(
                        device,
                        camera.render_size,
                        gpu.size,
                        gpu.format,
                    ));
                }
                let inputs = self.metalfx.as_mut().expect("created above");
                inputs.prepare(device, encoder, motion, camera.render_size);
                let color = metalfx_color.unwrap_or_else(|| gpu.world.texture());
                match inputs.generate(
                    device,
                    queue,
                    encoder,
                    color,
                    depth,
                    camera,
                    frame_delta.as_secs_f32(),
                    reset,
                ) {
                    Ok(output) => {
                        if output.is_some() {
                            let (motion, midpoint) = inputs.fixture_outputs();
                            self.fixture.record(
                                device,
                                encoder,
                                color,
                                depth,
                                motion,
                                midpoint,
                                fixture::CameraMetadata {
                                    delta_time: frame_delta.as_secs_f32(),
                                    near_plane: camera.near,
                                    far_plane: camera.far,
                                    field_of_view_degrees: camera.fov_y.to_degrees(),
                                    camera_matrices: camera.matrices,
                                    motion_in_pixels: true,
                                },
                            );
                        }
                        metalfx_output = output;
                    }
                    Err(error) => {
                        log::warn!("Sunrise MetalFX frame interpolation failed: {error}");
                    }
                }
            }
            if !self.metal_requested {
                self.fixture.record(
                    device,
                    encoder,
                    gpu.world.texture(),
                    depth,
                    motion,
                    gpu.interpolation.output().texture(),
                    fixture::CameraMetadata {
                        delta_time: frame_delta.as_secs_f32(),
                        near_plane: camera.near,
                        far_plane: camera.far,
                        field_of_view_degrees: camera.fov_y.to_degrees(),
                        camera_matrices: camera.matrices,
                        motion_in_pixels: false,
                    },
                );
            }
        }
        gpu.reset = false;
        if debug() == Some("motion") {
            let group = post.bind(device, &object_motion);
            post.finish_with(encoder, generated, &group, None);
            gpu.debug_group = Some(group);
            return true;
        }
        #[cfg(target_os = "macos")]
        if let Some(output) = metalfx_output {
            let group = post.bind(device, &output);
            post.finish_with(encoder, generated, &group, None);
            if generated_only() {
                gpu.debug_group = Some(group);
            }
            return true;
        }
        #[cfg(target_os = "macos")]
        if self.metal_requested {
            // During MetalFX warm-up, or if the requested effect is unavailable,
            // present only real frames instead of silently substituting FSR.
            post.finish_with(encoder, generated, &gpu.world_group, None);
            return false;
        }
        if reset {
            post.finish_with(encoder, generated, &gpu.world_group, None);
        } else {
            post.finish_with(encoder, generated, &gpu.output_group, None);
        }
        !reset
    }

    /// The present thread presented a frame.
    pub fn shown(&self) -> bool {
        self.presenter
            .as_ref()
            .is_some_and(|p| p.shown.load(Ordering::Relaxed))
    }

    /// Hand this frame's pair to the present thread, after the frame's submission: the
    /// made frame (when `made`) goes first.
    pub fn present(&mut self, real: wgpu::Texture, generated: wgpu::Texture, made: bool) {
        if let Some(present) = self.prepare_present(real, generated, made) {
            present();
        }
    }

    /// Build the handoff on the render thread; the submit thread calls it only
    /// once the generated and real frame commands have been submitted.
    pub(super) fn prepare_present(
        &mut self,
        real: wgpu::Texture,
        generated: wgpu::Texture,
        made: bool,
    ) -> Option<super::submit::AfterSubmit> {
        let now = Instant::now();
        if let Some(last) = self.last {
            // A real frame's time, smoothed: the made frame shows for half of it.
            let dt = (now - last).min(Duration::from_millis(250));
            self.interval = self.interval.mul_f32(0.9) + dt.mul_f32(0.1);
        }
        self.last = Some(now);
        self.real += 1;
        self.made += u32::from(made && !generated_only());
        if now - self.shown_since >= Duration::from_millis(500) {
            self.made_share = Some(self.made as f32 / self.real as f32);
            (self.real, self.made, self.shown_since) = (0, 0, now);
        }
        let send = self.presenter.as_ref()?.send.as_ref()?.clone();
        let pair = if generated_only() && made {
            Pair {
                first: None,
                second: generated,
                spare: Some(real),
                interval: self.interval,
                metalfx: self.metal_requested,
            }
        } else if made {
            Pair {
                first: Some(generated),
                second: real,
                spare: None,
                interval: self.interval,
                metalfx: self.metal_requested,
            }
        } else {
            Pair {
                first: None,
                second: real,
                spare: Some(generated),
                interval: self.interval,
                metalfx: false,
            }
        };
        Some(Box::new(move || {
            let _ = send.send(pair);
        }))
    }
}

impl FrameGen {
    /// Start the opt-in fixture's readback after the frame submission that recorded its copies.
    pub(super) fn fixture_after_submit(
        &mut self,
        device: wgpu::Device,
    ) -> Option<super::submit::AfterSubmit> {
        self.fixture.after_submit(device)
    }
}

impl super::Renderer {
    /// Frame generation's part of a frame once the world is drawn (`scaled`): the world at the
    /// screen's size becomes the real frame's on `view_target` (`target`'s), and the made
    /// frame is drawn onto `generated`, the hand and HUD over it (`overlay`) as over the real
    /// one. Returns whether there is a made frame.
    ///
    /// With HDR output the made frame's world is light, as the real one's: it takes the frame
    /// first and goes through the same passes, the tone curve, the HUD's layer and the last
    /// pass into `generated`, so the two match in brightness, tone curve and HUD; then this
    /// frame's world takes the frame. Under `SUNRISE_FRAMEGEN_DEBUG` it is the made frame's
    /// world again, so screenshots, drawn from HDR's targets, show the made frame too.
    #[allow(unsafe_code)] // The spatial completion gates this renderer's same-device consumer.
    pub(super) fn draw_generated(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &super::Frame,
        camera: &Camera,
        overlay: &super::Overlay,
        (view_target, target, generated): (&wgpu::TextureView, &wgpu::Texture, &wgpu::Texture),
        lifts_world: bool,
    ) -> Result<bool, String> {
        let format = self.output.frame.format;
        let world = self
            .frame_gen
            .world(&self.device, &self.world_post, &self.config, format);
        #[cfg(target_os = "macos")]
        let spatial = self.world_post.prepare_spatial(encoder);
        #[cfg(not(target_os = "macos"))]
        let spatial = false;
        if spatial {
            #[cfg(target_os = "macos")]
            {
                // The scaler must own an otherwise-unused native encoder. Close
                // mapped staging allocations before submitting the producer.
                self.uploads.finish(encoder);
                self.section_uploads.finish(encoder);
                self.section_copy_bytes = 0;
                let next = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Frame generation spatial producer replacement"),
                    });
                let producer = std::mem::replace(encoder, next);
                let submitted = self
                    .queue
                    .submit([producer.finish()])
                    .ok_or("wgpu spatial producer submission failed")?;
                let (group, completion) =
                    self.world_post
                        .encode_spatial(&self.device, &self.queue, submitted)?;
                // The replacement above was created before strict gates were enabled.
                *encoder = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Frame generation spatial consumer"),
                    });
                self.world_post
                    .finish_spatial(encoder, &world, group, self.own_timing.as_mut());
                let next = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Frame generation after spatial composite"),
                    });
                let consumer = std::mem::replace(encoder, next);
                // SAFETY: the consumer was created after strict gates were enabled.
                unsafe { completion.submit(&self.queue, vec![consumer.finish()]) }?;
            }
        } else {
            self.world_post
                .finish(&self.queue, encoder, &world, self.own_timing.as_mut());
        }
        let peak = self
            .hdr
            .as_ref()
            .map(|h| (h.peak / h.paper_white.max(1.0)).max(1.0));
        let generated_view = generated.create_view(&wgpu::TextureViewDescriptor {
            format: Some(generated.format().remove_srgb_suffix()),
            ..Default::default()
        });
        let made_onto = match peak {
            Some(_) => (view_target, target),
            None => {
                self.frame_gen
                    .show_world(encoder, &self.world_post, view_target, false);
                (&generated_view, generated)
            }
        };
        #[cfg(target_os = "macos")]
        if self.frame_gen.metal_requested {
            // MetalFX submits the current encoder before the ordinary end-of-frame
            // submission. Every staging allocation referenced by it must be unmapped
            // and registered for recall before that earlier submission.
            self.uploads.finish(encoder);
            self.section_uploads.finish(encoder);
            self.section_copy_bytes = 0;
        }
        // The native interpolator consumes display-mapped color. Keep the
        // original world for the real frame and the tone-mapped input separate.
        #[cfg(target_os = "macos")]
        let metalfx_color = if self.frame_gen.metal_requested && !overlay.pack_tonemap {
            self.hdr.as_ref().and_then(|hdr| {
                self.frame_gen
                    .tonemap_metalfx_input(&self.device, &self.queue, encoder, hdr)
            })
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let metalfx_color: Option<wgpu::Texture> = None;
        let (device, queue) = (&self.device, &self.queue);
        let made = self.frame_gen.generate(
            device,
            queue,
            encoder,
            &self.world_post,
            made_onto.0,
            camera,
            peak,
            metalfx_color.as_ref(),
        );
        // With HDR output, a reset's world too under the debug view, which shows `generated`.
        if made || peak.is_some() && generated_only() {
            self.draw_overlay(
                encoder,
                frame,
                made_onto.0,
                made_onto.1,
                overlay,
                made && metalfx_color.is_some(),
            );
            if let Some(hdr) = &self.hdr {
                hdr.present(&self.queue, encoder, generated, lifts_world, None);
            }
        }
        if peak.is_some() {
            let debug = made && generated_only();
            self.frame_gen
                .show_world(encoder, &self.world_post, view_target, debug);
        }
        Ok(made)
    }

    /// Hands this frame's pair to the present thread (`FrameGen::present`); once it has
    /// presented, HDR output has shown a frame (`hdr_start`).
    pub(super) fn present_generated(
        &mut self,
        real: wgpu::Texture,
        generated: wgpu::Texture,
        made: bool,
    ) {
        self.frame_gen.present(real, generated, made);
        if self.frame_gen.shown() {
            self.drop_hdr_marker();
        }
    }
}

/// A frame to draw into, like the swapchain's.
fn frame(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Frame generation frame"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &config.view_formats,
        texture_binding_view_dimension: None,
    })
}

/// One real frame's frames for the present thread: `first` (the made frame) now,
/// `second` (the real one) half an `interval` later; `spare` goes straight back.
struct Pair {
    first: Option<wgpu::Texture>,
    second: wgpu::Texture,
    spare: Option<wgpu::Texture>,
    interval: Duration,
    metalfx: bool,
}

/// Whether the present thread may call `Window::pre_present_notify`.
///
/// On macOS winit implements that call as `dispatch_sync` onto the main queue,
/// and the callback it runs there is empty. This thread is not the main thread.
/// The main thread is blocked in the pair channel until `show` returns, so the
/// sync never runs and the window stops (spinning cursor). Wayland is the
/// platform that uses the notify.
fn notify_before_present(vsync: bool) -> bool {
    vsync && cfg!(not(target_os = "macos"))
}

/// The thread that copies frames to the swapchain and presents them on time.
struct Presenter {
    config: wgpu::SurfaceConfiguration,
    send: Option<mpsc::SyncSender<Pair>>,
    free: mpsc::Receiver<wgpu::Texture>,
    /// The surface gave something other than a frame: the renderer takes it back.
    failed: Arc<AtomicBool>,
    /// A frame was presented.
    shown: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Presenter {
    fn start(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Arc<wgpu::Surface<'static>>,
        window: Arc<winit::window::Window>,
        config: &wgpu::SurfaceConfiguration,
    ) -> Self {
        // One pair waiting at most: the renderer then waits as for a swapchain image.
        let (send, receive) = mpsc::sync_channel::<Pair>(1);
        let (give, free) = mpsc::channel();
        for _ in 0..FRAMES {
            let _ = give.send(frame(device, config));
        }
        let (device, queue) = (device.clone(), queue.clone());
        let vsync = config.present_mode == wgpu::PresentMode::Fifo;
        let failed = Arc::new(AtomicBool::new(false));
        let failed_here = failed.clone();
        let shown = Arc::new(AtomicBool::new(false));
        let shown_here = shown.clone();
        let thread = thread::Builder::new()
            .name("Frame generation present".into())
            .spawn(move || {
                let show = |texture: &wgpu::Texture, trace_metalfx: Option<bool>| -> bool {
                    if failed_here.load(Ordering::Relaxed) {
                        return false;
                    }
                    // Anything but a frame (outdated, lost, occluded...): the renderer
                    // stops this thread and acquires itself, handling it as it does
                    // without frame generation. A suboptimal frame still shows.
                    // This runs off the main thread. On macOS the Metal acquire must
                    // not call into AppKit here, and `nextDrawable` must be able to
                    // time out: the main thread waits on this thread for targets.
                    let target = match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(t) => t,
                        wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                            failed_here.store(true, Ordering::Relaxed);
                            t
                        }
                        _ => {
                            failed_here.store(true, Ordering::Relaxed);
                            return false;
                        }
                    };
                    let mut encoder = device.create_command_encoder(&Default::default());
                    encoder.copy_texture_to_texture(
                        texture.as_image_copy(),
                        target.texture.as_image_copy(),
                        target.texture.size(),
                    );
                    queue.submit([encoder.finish()]);
                    if notify_before_present(vsync) {
                        window.pre_present_notify();
                    }
                    #[cfg(target_os = "macos")]
                    if let Some(generated) = trace_metalfx {
                        wgpu::hal::metal::trace_next_metalfx_present(generated);
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = trace_metalfx;
                    queue.present(target);
                    shown_here.store(true, Ordering::Relaxed);
                    true
                };
                let mut logged_metalfx_present = false;
                while let Ok(pair) = receive.recv() {
                    if let Some(first) = pair.first {
                        let shown = Instant::now();
                        if show(&first, pair.metalfx.then_some(true)) && pair.metalfx && !logged_metalfx_present {
                            log::info!("Sunrise MetalFX frame interpolation: generated frame submitted for presentation");
                            logged_metalfx_present = true;
                        }
                        let _ = give.send(first);
                        // ponytail: sleep pacing; a spin for the last half millisecond
                        // if it shows uneven on some systems.
                        let due = shown + pair.interval / 2;
                        if let Some(wait) = due.checked_duration_since(Instant::now()) {
                            thread::sleep(wait);
                        }
                    }
                    show(&pair.second, pair.metalfx.then_some(pair.spare.is_some()));
                    let _ = give.send(pair.second);
                    if let Some(spare) = pair.spare {
                        let _ = give.send(spare);
                    }
                }
            })
            .expect("spawn the frame generation present thread");
        Self {
            config: config.clone(),
            send: Some(send),
            free,
            failed,
            shown,
            thread: Some(thread),
        }
    }

    /// The surface failed it or the thread died (a panic).
    fn failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed) || self.thread.as_ref().is_none_or(|t| t.is_finished())
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        self.send = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::Vertex;
    use glam::Vec3;

    #[test]
    fn interpolation_uses_actual_frame_delta_and_resets_after_long_gap() {
        let start = Instant::now();
        let fallback = Duration::from_millis(16);
        assert_eq!(
            interpolation_delta(None, start, fallback),
            (fallback, false)
        );
        assert_eq!(
            interpolation_delta(Some(start), start + Duration::from_millis(9), fallback),
            (Duration::from_millis(9), false)
        );
        assert_eq!(
            interpolation_delta(Some(start), start + Duration::from_millis(400), fallback),
            (Duration::from_millis(400), true)
        );
    }

    fn vertex(pos: Vec3) -> Vertex {
        Vertex {
            pos: pos.into(),
            ..bytemuck::Zeroable::zeroed()
        }
    }

    #[test]
    fn camera_teleport_restarts_interpolation_history() {
        let mut fg = FrameGen::new();
        assert!(fg.camera_motion(Mat4::IDENTITY, DVec3::ZERO).is_none());
        assert!(fg.camera_motion(Mat4::IDENTITY, DVec3::X).is_some());
        assert!(
            fg.camera_motion(Mat4::IDENTITY, DVec3::new(200.0, 0.0, 0.0))
                .is_none()
        );
        assert!(
            fg.camera_motion(Mat4::IDENTITY, DVec3::new(201.0, 0.0, 0.0))
                .is_some()
        );
    }

    #[test]
    fn camera_cut_and_invalid_projection_restart_interpolation_history() {
        let mut fg = FrameGen::new();
        let projection = Mat4::perspective_rh(1.2, 16.0 / 9.0, 0.05, 512.0);
        assert!(fg.camera_motion(projection, DVec3::ZERO).is_none());
        assert!(
            fg.camera_motion(projection * Mat4::from_rotation_y(0.2), DVec3::ZERO)
                .is_some()
        );
        let cut = projection * Mat4::from_rotation_y(std::f32::consts::PI);
        assert!(fg.camera_motion(cut, DVec3::ZERO).is_none());
        assert!(fg.camera_motion(cut, DVec3::ZERO).is_some());
        assert!(fg.camera_motion(Mat4::ZERO, DVec3::ZERO).is_none());
        assert!(fg.camera_motion(cut, DVec3::ZERO).is_none());
        assert!(fg.camera_motion(cut, DVec3::ZERO).is_some());
        assert!(fg.camera_motion(cut, DVec3::splat(f64::NAN)).is_none());
        assert!(fg.camera_motion(cut, DVec3::ZERO).is_none());
    }

    #[test]
    fn camera_matrices_preserve_render_transform_at_large_world_coordinates() {
        let mut fg = FrameGen::new();
        let projection = super::super::world_projection(70.0, 16.0 / 9.0, 512.0);
        let view =
            Mat4::from_rotation_y(0.3) * Mat4::from_translation(glam::Vec3::new(0.0, 0.1, 0.0));
        let camera = DVec3::new(29_999_000.25, 64.0, -29_998_000.5);
        let first = fg.camera_matrices(view, projection, camera).unwrap();
        assert_eq!(first.view_to_clip, projection);
        let next = camera + DVec3::new(0.125, 1.0, -0.25);
        let matrices = fg.camera_matrices(view, projection, next).unwrap();
        let anchored_point = glam::Vec3::new(2.0, 3.0, -7.0);
        let actual =
            (matrices.view_to_clip * matrices.world_to_view).transform_point3(anchored_point);
        let expected =
            (projection * view).transform_point3(anchored_point + (camera - next).as_vec3());
        assert!((actual - expected).length() < 1e-5);
        let far = next + DVec3::new(5000.0, 0.0, 0.0);
        fg.camera_matrices(view, projection, far).unwrap();
        assert_eq!(fg.camera_matrix_origin, Some(far));
    }

    #[test]
    fn scene_reset_forgets_camera_and_hand_history() {
        let mut fg = FrameGen::new();
        fg.camera_motion(Mat4::IDENTITY, DVec3::ZERO);
        fg.last_interpolation = Some(Instant::now());
        fg.hand.push(vertex(Vec3::ZERO));
        fg.reset_history();
        assert!(fg.hand.is_empty());
        assert!(fg.last_interpolation.is_none());
        assert!(fg.camera_motion(Mat4::IDENTITY, DVec3::ZERO).is_none());
        assert!(fg.camera_motion(Mat4::IDENTITY, DVec3::X).is_some());
    }

    /// macOS must not hop to the main queue from the present thread. That hop is
    /// what froze the window with upscaling and frame generation on.
    #[test]
    fn the_present_thread_does_not_wait_on_the_main_queue() {
        assert!(!notify_before_present(false));
        assert_eq!(notify_before_present(true), cfg!(not(target_os = "macos")));
    }

    /// A swing lands halfway; a hand still on screen while the camera turns stays still;
    /// another item shows as it is.
    #[test]
    fn the_made_frame_s_hand_is_halfway_on_screen() {
        let mut fg = FrameGen::new();
        let mut out = Vec::new();
        fg.halfway_hand(
            &[vertex(Vec3::new(0.0, 0.0, -1.0))],
            Mat4::IDENTITY,
            &mut out,
        );
        fg.halfway_hand(
            &[vertex(Vec3::new(0.4, 0.0, -1.0))],
            Mat4::IDENTITY,
            &mut out,
        );
        assert!((Vec3::from(out[1].pos) - Vec3::new(0.2, 0.0, -1.0)).length() < 1e-6);
        // The camera turned: the vertex turned with it, the same on screen.
        let turned = Mat4::from_rotation_y(0.3);
        let on_screen = Vec3::new(0.4, 0.0, -1.0);
        let pos = turned.inverse().transform_point3(on_screen);
        fg.halfway_hand(&[vertex(pos)], turned, &mut out);
        assert!((Vec3::from(out[2].pos) - pos).length() < 1e-6);
        let mut other = vertex(Vec3::ZERO);
        other.uv = [0.5, 0.5];
        fg.halfway_hand(&[other], turned, &mut out);
        assert_eq!(out[3].pos, [0.0; 3]);
    }
}
