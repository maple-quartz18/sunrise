//! Frame generation on the float frame with HDR output (#12989): the made frame keeps the
//! light above paper white, lands halfway, and HDR's last pass shows it as a real frame.

use super::optical_flow::tests as of;
use super::{Camera, FrameGen};
use crate::gfx::{hdr, hud_coverage, world_post::Post};
use glam::Mat4;

const SIZE: [u32; 2] = [512, 288];
const FLOAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The display's peak over paper white: 1000 nits over 203.
const PEAK: f32 = 1000.0 / 203.0;

/// 8 times paper white, as the float frame stores light (vanilla's gamma).
fn bright() -> f32 {
    8f32.powf(1.0 / 2.2)
}

/// The float frame's light: cells of one primary each (`of::pattern`), and every fifth cell
/// across and down at 8 times paper white, all moved by `shift` pixels.
fn light(shift: [i32; 2]) -> Vec<[f32; 4]> {
    let primaries = of::pattern(SIZE, 100, shift);
    (0..(SIZE[0] * SIZE[1]) as usize)
        .map(|i| {
            let (x, y) = ((i as u32 % SIZE[0]) as i32, (i as u32 / SIZE[0]) as i32);
            let cell = [(x - shift[0]).div_euclid(4), (y - shift[1]).div_euclid(4)];
            if cell.iter().all(|c| c.rem_euclid(5) == 0) {
                [bright(), bright(), bright(), 1.0]
            } else {
                let [r, g, b] = [0, 1, 2].map(|c| f32::from(primaries[i * 4 + c]) / 255.0);
                [r, g, b, 1.0]
            }
        })
        .collect()
}

fn texture(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        texture_binding_view_dimension: None,
        label: None,
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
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
    })
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, pixels: &[[f32; 4]]) -> wgpu::TextureView {
    let t = texture(device, FLOAT);
    let halves: Vec<u16> = pixels
        .iter()
        .flat_map(|p| p.map(|v| half::f16::from_f32(v).to_bits()))
        .collect();
    queue.write_texture(
        t.as_image_copy(),
        bytemuck::cast_slice(&halves),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SIZE[0] * 8),
            rows_per_image: None,
        },
        t.size(),
    );
    t.create_view(&Default::default())
}

fn read_float(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<[f32; 4]> {
    of::read(device, queue, t, 8)
        .chunks(8)
        .map(|c| {
            std::array::from_fn(|i| half::f16::from_le_bytes([c[2 * i], c[2 * i + 1]]).to_f32())
        })
        .collect()
}

/// Frame generation as the renderer runs it on the float frame, the camera still.
struct Run {
    device: wgpu::Device,
    queue: wgpu::Queue,
    post: Post,
    fg: FrameGen,
    camera: Camera,
    config: wgpu::SurfaceConfiguration,
    format: wgpu::TextureFormat,
}

impl Run {
    fn new() -> Option<Self> {
        let (device, queue) = of::device()?;
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth = depth.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.01),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        queue.submit([encoder.finish()]);
        let mut fg = FrameGen::new();
        #[cfg(target_os = "macos")]
        {
            fg.metal_requested = super::metalfx::requested();
        }
        let atlas = of::upload(&device, &queue, [1, 1], &[0; 4]);
        fg.track_entities(&device, &atlas, &[], &[], glam::DVec3::ZERO);
        Some(Self {
            post: Post::new(&device, FLOAT),
            fg,
            camera: Camera {
                frame_time: std::time::Instant::now(),
                jittered: Mat4::IDENTITY,
                view_proj: Mat4::IDENTITY,
                depth,
                render_size: SIZE,
                jitter: [0.0; 2],
                reproject: None,
                near: 0.05,
                far: 512.0,
                fov_y: 1.2,
                matrices: Some(super::CameraMatrices {
                    world_to_view: Mat4::IDENTITY,
                    view_to_clip: super::super::world_projection(
                        1.2_f32.to_degrees(),
                        SIZE[0] as f32 / SIZE[1] as f32,
                        512.0,
                    ),
                }),
            },
            config: wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
                format: wgpu::TextureFormat::Rgb10a2Unorm,
                width: SIZE[0],
                height: SIZE[1],
                present_mode: wgpu::PresentMode::Fifo,
                desired_maximum_frame_latency: 2,
                alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                view_formats: vec![],
                color_space: wgpu::SurfaceColorSpace::default(),
            },
            device,
            queue,
            format: FLOAT,
        })
    }

    /// One frame: `pixels` drawn onto the world at the screen's size, and the made frame's
    /// world onto `made`. Whether there is a made frame.
    #[allow(unsafe_code)] // The test owns the queue, event and consumer textures.
    fn frame(&mut self, pixels: &[[f32; 4]], made: &wgpu::TextureView) -> bool {
        self.frame_with_tone(pixels, made, None)
    }

    #[allow(unsafe_code)] // The test owns the queue, event and consumer textures.
    fn frame_with_tone(
        &mut self,
        pixels: &[[f32; 4]],
        made: &wgpu::TextureView,
        tone: Option<&hdr::Hdr>,
    ) -> bool {
        self.camera.frame_time = std::time::Instant::now();
        let (device, queue) = (&self.device, &self.queue);
        let world = self.fg.world(device, &self.post, &self.config, self.format);
        let mut encoder = device.create_command_encoder(&Default::default());
        let source = upload(device, queue, pixels);
        self.post
            .finish_with(&mut encoder, &world, &self.post.bind(device, &source), None);
        #[cfg(target_os = "macos")]
        let toned = tone.and_then(|hdr| {
            self.fg
                .tonemap_metalfx_input(device, queue, &mut encoder, hdr)
        });
        #[cfg(not(target_os = "macos"))]
        let toned: Option<wgpu::Texture> = {
            let _ = tone;
            None
        };
        let made = self.fg.generate(
            device,
            queue,
            &mut encoder,
            &self.post,
            made,
            &self.camera,
            (self.format == FLOAT).then_some(PEAK),
            toned.as_ref(),
        );
        #[cfg(target_os = "macos")]
        if let Some(completion) = self.fg.take_metalfx_completion() {
            let submitter = crate::gfx::submit::Queue::new(queue.clone(), true);
            assert!(submitter.threaded());
            submitter
                .submit_later(crate::gfx::submit::Job {
                    prior: Vec::new(),
                    encoder,
                    metalfx_wait: Some(completion),
                    surface: None,
                    after: None,
                    lost: None,
                })
                .unwrap_or_else(|_| panic!("MetalFX submit thread unavailable"));
            assert!(submitter.landed().is_some());
        } else {
            queue.submit([encoder.finish()]);
        }
        #[cfg(not(target_os = "macos"))]
        queue.submit([encoder.finish()]);
        if let Some(readback) = self.fg.fixture_after_submit(device.clone()) {
            readback();
        }
        self.camera.reproject = Some(Mat4::IDENTITY);
        made
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_unavailable_returns_to_real_frames() {
    let _gpu = crate::gfx::test_gpu::lock();
    assert!(super::metalfx::requested());
    let mut run = Run::new().expect("GPU adapter required for this hardware test");
    let output = texture(&run.device, run.format);
    let view = output.create_view(&Default::default());
    let pixels = light([0, 0]);
    for _ in 0..4 {
        run.frame(&pixels, &view);
    }
    run.fg.metalfx.as_mut().unwrap().disable_for_test();
    assert!(!run.frame(&pixels, &view));
    let actual = read_float(&run.device, &run.queue, &output);
    assert!(
        actual
            .iter()
            .all(|pixel| pixel.iter().all(|c| c.is_finite()))
            && actual
                .iter()
                .any(|pixel| pixel[..3].iter().any(|c| *c > 0.1)),
        "fallback frame has invalid or black RGB pixels"
    );
    assert!(!run.frame(&pixels, &view));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_fixture_records_pixel_motion_and_generated_frames() {
    let _gpu = crate::gfx::test_gpu::lock();
    assert!(super::metalfx::requested());
    let mut run = Run::new().expect("GPU adapter required for this hardware test");
    let directory = tempfile::tempdir().unwrap();
    run.fg.fixture = super::fixture::Capture::in_directory(directory.path().to_owned());
    let output = texture(&run.device, run.format);
    let view = output.create_view(&Default::default());
    for x in 0..5 {
        run.frame(&light([x, 0]), &view);
    }
    let manifest = std::fs::read_to_string(directory.path().join("frame-01.toml")).unwrap();
    assert!(manifest.contains("previous_minus_current in render pixels"));
    assert!(manifest.contains("motion_format = \"Rg16Float\""));
    assert!(manifest.contains("world_to_view_column_major = "));
    assert!(manifest.contains("view_to_clip_column_major = "));
    assert!(manifest.contains("sunrise-midpoint_format = \"Rgba16Float\""));
    assert!(
        directory
            .path()
            .join("frame-01-sunrise-midpoint.raw")
            .is_file()
    );
    assert!(directory.path().join("COMPLETE").is_file());
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_sdr_frames_flow_through_sunrise_renderer() {
    let _gpu = crate::gfx::test_gpu::lock();
    assert!(
        super::metalfx::requested(),
        "set SUNRISE_EXPERIMENTAL_METALFX_FRAMEGEN=1"
    );
    let mut run = Run::new().expect("GPU adapter required for this hardware test");
    run.format = wgpu::TextureFormat::Bgra8UnormSrgb;
    run.post = Post::new(&run.device, run.format);
    let output = texture(&run.device, run.format);
    let view = output.create_view(&Default::default());
    let still = light([0, 0]);
    for _ in 0..3 {
        run.frame(&still, &view);
    }
    assert!(run.frame(&light([4, 0]), &view));
    assert!(
        run.fg.metalfx.as_ref().is_some_and(|fx| fx.generated > 0),
        "MetalFX did not generate an SDR frame"
    );
    let pixels = of::read(&run.device, &run.queue, &output, 4);
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0] > 32 || p[1] > 32 || p[2] > 32),
        "SDR output was blank"
    );
    let reference = |shift| {
        let target = texture(&run.device, run.format);
        let view = target.create_view(&Default::default());
        let source = upload(&run.device, &run.queue, &light([shift, 0]));
        let mut encoder = run.device.create_command_encoder(&Default::default());
        run.post.finish_with(
            &mut encoder,
            &view,
            &run.post.bind(&run.device, &source),
            None,
        );
        run.queue.submit([encoder.finish()]);
        of::read(&run.device, &run.queue, &target, 4)
    };
    let truth = reference(2);
    let before = reference(0);
    let after = reference(4);
    let error = |image: &[u8]| -> u64 {
        image
            .as_chunks::<4>()
            .0
            .iter()
            .zip(truth.as_chunks::<4>().0.iter())
            .enumerate()
            .filter(|(i, _)| {
                let x = i % SIZE[0] as usize;
                let y = i / SIZE[0] as usize;
                (32..SIZE[0] as usize - 32).contains(&x) && (32..SIZE[1] as usize - 32).contains(&y)
            })
            .map(|(_, (a, b))| (0..3).map(|c| u64::from(a[c].abs_diff(b[c]))).sum::<u64>())
            .sum()
    };
    let (generated_error, before_error, after_error) =
        (error(&pixels), error(&before), error(&after));
    assert!(
        generated_error < before_error.min(after_error),
        "SDR midpoint error {generated_error}, endpoints {before_error}/{after_error}"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_hdr_debug_shows_the_generated_texture() {
    let _gpu = crate::gfx::test_gpu::lock();
    assert_eq!(
        super::debug(),
        Some("generated"),
        "set SUNRISE_FRAMEGEN_DEBUG=generated"
    );
    let mut run = Run::new().expect("Metal device required");
    run.fg.metal_requested = true;
    let generated = texture(&run.device, FLOAT);
    let generated_view = generated.create_view(&Default::default());
    let still = light([0, 0]);
    for _ in 0..3 {
        run.frame(&still, &generated_view);
    }
    assert!(run.frame(&light([4, 0]), &generated_view));

    let displayed = texture(&run.device, FLOAT);
    let displayed_view = displayed.create_view(&Default::default());
    let mut encoder = run.device.create_command_encoder(&Default::default());
    run.fg
        .show_world(&mut encoder, &run.post, &displayed_view, true);
    run.queue.submit([encoder.finish()]);
    let expected = read_float(&run.device, &run.queue, &generated);
    let actual = read_float(&run.device, &run.queue, &displayed);
    assert!(
        expected
            .iter()
            .any(|pixel| pixel[0] > 0.1 || pixel[1] > 0.1 || pixel[2] > 0.1)
    );
    assert_eq!(
        actual, expected,
        "HDR debug view must reproduce the MetalFX-generated frame"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn switching_backends_allocates_only_the_needed_fsr_resources() {
    let _gpu = crate::gfx::test_gpu::lock();
    let mut run = Run::new().expect("Metal device required");
    let output = texture(&run.device, FLOAT);
    let view = output.create_view(&Default::default());
    let pixels = light([0, 0]);
    run.fg.metal_requested = true;
    run.frame(&pixels, &view);
    assert!(run.fg.gpu.as_ref().unwrap().flow.is_none());
    assert!(
        !run.fg
            .gpu
            .as_ref()
            .unwrap()
            .interpolation
            .fsr_resources_allocated()
    );

    run.fg.stop();
    run.fg.metal_requested = false;
    run.frame(&pixels, &view);
    assert!(run.fg.gpu.as_ref().unwrap().flow.is_some());
    assert!(
        run.fg
            .gpu
            .as_ref()
            .unwrap()
            .interpolation
            .fsr_resources_allocated()
    );

    run.fg.stop();
    run.fg.metal_requested = true;
    run.frame(&pixels, &view);
    assert!(run.fg.gpu.as_ref().unwrap().flow.is_none());
    assert!(
        !run.fg
            .gpu
            .as_ref()
            .unwrap()
            .interpolation
            .fsr_resources_allocated()
    );
    run.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
#[allow(unsafe_code)] // This test owns the queue and its consumer resources.
fn metalfx_spatial_and_interpolation_share_the_render_pipeline() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(mut run) = Run::new() else {
        panic!("Metal device required")
    };
    assert!(run.post.supports_spatial_scaling());
    run.fg.metal_requested = true;
    run.post.upscale = 2.0;
    run.post.set_spatial_scaling(true);
    let made = texture(&run.device, FLOAT);
    let made_view = made.create_view(&Default::default());
    // Compare the same scene with and without its real camera motion.
    let projection = run.camera.matrices.unwrap().view_to_clip;
    let mut render = |supply_motion: bool, supply_matrices: bool| {
        run.fg.stop();
        run.fg.metal_requested = true;
        run.camera.reproject = None;
        run.camera.matrices = supply_matrices.then_some(super::CameraMatrices {
            world_to_view: Mat4::IDENTITY,
            view_to_clip: projection,
        });
        // Seed history with a still scene, then move by four output pixels.
        for i in 0..21 {
            let (scene, depth) = run
                .post
                .prepare(&run.device, SIZE, true)
                .expect("spatial scene targets");
            run.camera.depth = depth.clone();
            run.camera.render_size = [SIZE[0] / 2, SIZE[1] / 2];
            let world = run.fg.world(&run.device, &run.post, &run.config, FLOAT);
            let source = upload(
                &run.device,
                &run.queue,
                &light([if i == 20 { 4 } else { 0 }, 0]),
            );
            let mut producer = run.device.create_command_encoder(&Default::default());
            run.post.finish_with(
                &mut producer,
                &scene,
                &run.post.bind(&run.device, &source),
                None,
            );
            drop(producer.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.01),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            }));
            assert!(run.post.prepare_spatial(&mut producer));
            let submitted = run
                .queue
                .submit([producer.finish()])
                .expect("GPU submission failed");
            let (group, completion) = run
                .post
                .encode_spatial(&run.device, &run.queue, submitted)
                .expect("spatial scaler encoding");
            let mut continuation = run.device.create_command_encoder(&Default::default());
            run.post
                .finish_spatial(&mut continuation, &world, group, None);
            // SAFETY: the consumer was encoded after strict gating was enabled.
            unsafe { completion.submit(&run.queue, vec![continuation.finish()]) }.unwrap();
            let mut continuation = run.device.create_command_encoder(&Default::default());
            run.camera.frame_time = std::time::Instant::now();
            if i == 20 && supply_motion {
                // The synthetic image moves right by four output pixels. Give the
                // depth-derived motion pass the equivalent camera translation for
                // its constant reverse-Z depth, as a real camera movement would.
                let z = -projection.w_axis.z / (0.01 + projection.z_axis.z);
                let offset = (8.0 / SIZE[0] as f32) * -z / projection.x_axis.x;
                let view = Mat4::from_translation(glam::Vec3::new(offset, 0.0, 0.0));
                if let Some(matrices) = &mut run.camera.matrices {
                    matrices.world_to_view = view;
                }
                run.camera.reproject = Some(projection * view.inverse() * projection.inverse());
            }
            let generated = run.fg.generate(
                &run.device,
                &run.queue,
                &mut continuation,
                &run.post,
                &made_view,
                &run.camera,
                Some(PEAK),
                None,
            );
            if let Some(completion) = run.fg.take_metalfx_completion() {
                // SAFETY: this test owns the device, queue and consumer resources.
                unsafe { completion.submit(&run.queue, vec![continuation.finish()]) }.unwrap();
            } else {
                run.queue.submit([continuation.finish()]);
            }
            run.camera.reproject = Some(Mat4::IDENTITY);
            if i == 20 {
                assert!(
                    generated,
                    "MetalFX interpolation did not become ready after spatial scaling"
                );
            }
        }
        assert!(run.fg.metalfx.as_ref().is_some_and(|fx| fx.generated > 0));
        read_float(&run.device, &run.queue, &made)
    };
    let untracked_without_matrices = render(false, false);
    let untracked = render(false, true);
    let pixels = render(true, true);
    assert!(pixels.iter().flatten().all(|v| v.is_finite()));
    assert!(
        pixels
            .iter()
            .any(|p| p[0] > 0.1 || p[1] > 0.1 || p[2] > 0.1),
        "combined output is blank"
    );

    // Compare against the same input rendered at the two endpoints and the
    // actual halfway position through the same spatial scaling path. This
    // catches returning an endpoint while merely reporting a generated frame.
    let mut reference = |shift| {
        let (scene, _) = run.post.prepare(&run.device, SIZE, true).unwrap();
        let input = upload(&run.device, &run.queue, &light([shift, 0]));
        let mut producer = run.device.create_command_encoder(&Default::default());
        run.post.finish_with(
            &mut producer,
            &scene,
            &run.post.bind(&run.device, &input),
            None,
        );
        assert!(run.post.prepare_spatial(&mut producer));
        let submission = run
            .queue
            .submit([producer.finish()])
            .expect("GPU submission failed");
        let (group, completion) = run
            .post
            .encode_spatial(&run.device, &run.queue, submission)
            .unwrap();
        let target = texture(&run.device, FLOAT);
        let view = target.create_view(&Default::default());
        let mut consumer = run.device.create_command_encoder(&Default::default());
        run.post.finish_spatial(&mut consumer, &view, group, None);
        // SAFETY: the queue and the output belong to this test's device.
        unsafe { completion.submit(&run.queue, vec![consumer.finish()]) }.unwrap();
        read_float(&run.device, &run.queue, &target)
    };
    let truth = reference(2);
    let first = reference(0);
    let last = reference(4);
    let error = |image: &[[f32; 4]]| -> f64 {
        image
            .iter()
            .zip(&truth)
            .enumerate()
            .filter(|(index, _)| {
                let x = index % SIZE[0] as usize;
                let y = index / SIZE[0] as usize;
                (32..SIZE[0] as usize - 32).contains(&x) && (32..SIZE[1] as usize - 32).contains(&y)
            })
            .map(|(_, (actual, expected))| {
                (0..3)
                    .map(|channel| f64::from((actual[channel] - expected[channel]).abs()))
                    .sum::<f64>()
            })
            .sum()
    };
    let (mid, missing_motion, no_matrices, before, after) = (
        error(&pixels),
        error(&untracked),
        error(&untracked_without_matrices),
        error(&first),
        error(&last),
    );
    eprintln!(
        "spatial + MetalFX midpoint absolute RGB error: tracked={mid:.2}, missing motion={missing_motion:.2}, missing motion and matrices={no_matrices:.2}, previous={before:.2}, current={after:.2}"
    );
    assert!(
        mid < missing_motion,
        "camera motion should improve this moving scene"
    );
    assert!(
        mid < before.min(after),
        "spatial + MetalFX midpoint error {mid}, endpoints {before}/{after}"
    );
}

/// A highlight at 8 times paper white among primaries, moving 4 pixels: the made frame has
/// it halfway, as bright, and holds no negative or non-finite value. Light past 1 would
/// spill out of the optical flow's 8-bit luma without the float frame's.
#[test]
#[ignore = "daily"]
fn a_made_frame_of_the_float_frame_keeps_its_light_and_lands_halfway() {
    let _gpu = crate::gfx::test_gpu::lock();
    let mut run = Run::new().expect("GPU adapter required for this hardware test");
    let made = texture(&run.device, FLOAT);
    let made_view = made.create_view(&Default::default());
    // FSR uses the game's vectors only for 10 frames after a reset; the camera is still.
    let still = light([0, 0]);
    for _ in 0..20 {
        run.frame(&still, &made_view);
    }
    let moved = light([4, 0]);
    assert!(run.frame(&moved, &made_view));
    #[cfg(target_os = "macos")]
    if super::metalfx::requested() {
        assert!(
            run.fg.metalfx.as_ref().is_some_and(|fx| fx.generated > 0),
            "MetalFX path did not generate a frame"
        );
    }
    let got = read_float(&run.device, &run.queue, &made);
    assert!(
        got.iter().flatten().all(|v| v.is_finite() && *v >= 0.0),
        "a negative or non-finite value"
    );
    let truth = light([2, 0]);
    let inside = |i: usize| {
        let (x, y) = (i % SIZE[0] as usize, i / SIZE[0] as usize);
        (32..SIZE[0] as usize - 32).contains(&x) && (32..SIZE[1] as usize - 32).contains(&y)
    };
    let error = |frame: &[[f32; 4]]| {
        let (mut sum, mut count) = (0.0, 0.0);
        for (i, (p, t)) in frame.iter().zip(&truth).enumerate() {
            if inside(i) {
                sum += (0..3).map(|c| (p[c] - t[c]).abs()).sum::<f32>();
                count += 3.0;
            }
        }
        sum / count
    };
    let (made_error, before, after) = (error(&got), error(&still), error(&moved));
    assert!(
        made_error * 3.0 < before.min(after),
        "{made_error} against {before} and {after}"
    );
    // The highlight's pixels where it is halfway keep its light: none clipped at paper
    // white (1) or past 8 times it. FSR mixes in a little of the still camera's estimate
    // where the two frames' colours differ (white against a primary), so they sit a few
    // percent under it.
    let mut highlight: Vec<f32> = (0..truth.len())
        .filter(|&i| inside(i) && truth[i][0] == bright())
        .map(|i| got[i][0])
        .collect();
    highlight.sort_by(f32::total_cmp);
    let n = highlight.len();
    let (tenth, median, top) = (highlight[n / 10], highlight[n / 2], highlight[n - 1]);
    assert!(
        tenth > 2.0 && median > bright() * 0.95 && top <= bright() * 1.001,
        "highlight {tenth} {median} {top} against {}",
        bright()
    );
}

/// HDR output's last pass on a made frame gives the same nits as on a real frame with the
/// same content: the made frame takes the frame and goes through the same passes.
#[test]
#[ignore = "daily"]
fn hdr_output_shows_a_made_frame_as_the_real_one() {
    let _gpu = crate::gfx::test_gpu::lock();
    let mut run = Run::new().expect("GPU adapter required for this hardware test");
    let mut hdr = hdr::Hdr::new(&run.device, &run.queue, FLOAT, hdr::Output::Pq, true);
    hdr.paper_white = 203.0;
    hdr.peak = 1000.0;
    let pixels = light([0, 0]);
    // Through HDR's passes from the tone curve on: what the frame holds, onto `target`.
    let show = |run: &Run, hdr: &mut hdr::Hdr, made: bool| {
        let frame = hdr.frame(&run.device, SIZE);
        let view = frame.create_view(&Default::default());
        let mut encoder = run.device.create_command_encoder(&Default::default());
        if !made {
            let source = upload(&run.device, &run.queue, &pixels);
            let group = run.post.bind(&run.device, &source);
            run.post.finish_with(&mut encoder, &view, &group, None);
        }
        hdr.begin(&run.queue, true);
        hdr.tonemap(&mut encoder, None);
        hdr.keep_world(&mut encoder, None);
        hud_coverage::clear(&mut encoder, &hdr.coverage_view().unwrap());
        let target = texture(&run.device, hdr::Output::Pq.format());
        hdr.present(&run.queue, &mut encoder, &target, true, None);
        run.queue.submit([encoder.finish()]);
        of::read(&run.device, &run.queue, &target, 4)
    };
    let real = show(&run, &mut hdr, false);
    let frame = hdr
        .frame(&run.device, SIZE)
        .create_view(&Default::default());
    for _ in 0..3 {
        run.frame(&pixels, &frame);
    }
    let made = show(&run, &mut hdr, true);
    let codes = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .chunks(4)
            .flat_map(|c| {
                let pixel = u32::from_le_bytes(c.try_into().unwrap());
                [0, 10, 20].map(|shift| (pixel >> shift) & 0x3ff)
            })
            .collect()
    };
    let (real, made) = (codes(&real), codes(&made));
    // The highlight shows above paper white (203 nits is PQ code 592 of 1023).
    assert!(real.iter().any(|&c| c > 700), "no light above paper white");
    // The interpolation samples the two frames bilinearly in float, a hair off a pixel's
    // centre at most: a channel may round to the next half float, one PQ code at most.
    let off = real.iter().zip(&made).filter(|(a, b)| a != b).count();
    let most = real.iter().zip(&made).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(
        most <= Some(1) && off * 100 <= real.len(),
        "{off} of {} channels differ, by {most:?} PQ codes at most",
        real.len()
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_worker_hands_frames_to_presenter_after_submission() {
    use std::sync::{Arc, atomic::AtomicBool, mpsc};
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(mut run) = Run::new() else {
        panic!("Metal GPU required")
    };
    run.fg.metal_requested = true;
    let pixels = light([0, 0]);
    let generated = texture(&run.device, FLOAT);
    let generated_view = generated.create_view(&Default::default());
    for _ in 0..3 {
        run.frame(&pixels, &generated_view);
    }

    let world = run.fg.world(&run.device, &run.post, &run.config, FLOAT);
    let source = upload(&run.device, &run.queue, &pixels);
    let mut encoder = run.device.create_command_encoder(&Default::default());
    run.post.finish_with(
        &mut encoder,
        &world,
        &run.post.bind(&run.device, &source),
        None,
    );
    run.camera.frame_time = std::time::Instant::now();
    assert!(run.fg.generate(
        &run.device,
        &run.queue,
        &mut encoder,
        &run.post,
        &generated_view,
        &run.camera,
        Some(PEAK),
        None
    ));
    let completion = run
        .fg
        .take_metalfx_completion()
        .expect("MetalFX completion");
    let (send, receive) = mpsc::sync_channel(1);
    let (_give, free) = mpsc::channel();
    run.fg.presenter = Some(super::Presenter {
        config: run.config.clone(),
        send: Some(send),
        free,
        failed: Arc::new(AtomicBool::new(false)),
        shown: Arc::new(AtomicBool::new(false)),
        thread: None,
    });
    let real = texture(&run.device, FLOAT);
    let handoff = run
        .fg
        .prepare_present(real.clone(), generated.clone(), true)
        .unwrap();
    assert!(matches!(receive.try_recv(), Err(mpsc::TryRecvError::Empty)));
    let submitter = crate::gfx::submit::Queue::new(run.queue.clone(), true);
    submitter
        .submit_later(crate::gfx::submit::Job {
            prior: Vec::new(),
            encoder,
            metalfx_wait: Some(completion),
            surface: None,
            after: Some(handoff),
            lost: None,
        })
        .unwrap_or_else(|_| panic!("MetalFX submit thread unavailable"));
    assert!(submitter.landed().is_some());
    let pair = receive.recv().unwrap();
    if super::generated_only() {
        assert!(pair.first.is_none());
        assert_eq!(pair.second, generated);
        assert_eq!(pair.spare, Some(real));
    } else {
        assert_eq!(pair.first, Some(generated));
        assert_eq!(pair.second, real);
        assert!(pair.spare.is_none());
    }
    let projection = run.camera.matrices.unwrap().view_to_clip;
    run.fg
        .camera_matrices(Mat4::IDENTITY, projection, glam::DVec3::ZERO)
        .unwrap();
    run.fg.gpu.as_mut().unwrap().reset = false;
    run.fg
        .camera_matrices(Mat4::IDENTITY, projection, glam::DVec3::X * 5000.0)
        .unwrap();
    assert!(
        run.fg.gpu.as_ref().unwrap().reset,
        "camera-origin rebase must reset interpolation history"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_interpolates_a_separately_tonemapped_hdr_world() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(mut run) = Run::new() else {
        panic!("Metal GPU required")
    };
    run.fg.metal_requested = true;
    let mut hdr = hdr::Hdr::new(&run.device, &run.queue, FLOAT, hdr::Output::Pq, true);
    hdr.paper_white = 203.0;
    hdr.peak = 1000.0;
    let pixels = vec![[4.0, 3.0, 2.0, 1.0]; (SIZE[0] * SIZE[1]) as usize];
    let source = upload(&run.device, &run.queue, &pixels);
    let expected = texture(&run.device, FLOAT);
    let mut encoder = run.device.create_command_encoder(&Default::default());
    hdr.begin(&run.queue, true);
    let binding = hdr.tonemap_binding(&run.device, &source).unwrap();
    hdr.tonemap_into(
        &mut encoder,
        &binding,
        &expected.create_view(&Default::default()),
        None,
    );
    run.queue.submit([encoder.finish()]);
    let made = texture(&run.device, FLOAT);
    let view = made.create_view(&Default::default());
    for _ in 0..3 {
        run.frame(&pixels, &view);
    }
    assert!(run.frame(&pixels, &view));
    assert!(
        !run.frame_with_tone(&pixels, &view, Some(&hdr)),
        "changing the color source must reset temporal history"
    );
    for _ in 0..20 {
        run.frame_with_tone(&pixels, &view, Some(&hdr));
    }
    assert!(run.frame_with_tone(&pixels, &view, Some(&hdr)));
    let expected = read_float(&run.device, &run.queue, &expected);
    let actual = read_float(&run.device, &run.queue, &made);
    let center = (SIZE[1] / 2 * SIZE[0] + SIZE[0] / 2) as usize;
    assert!(
        expected[center][0] < 3.9,
        "HDR tone curve must change the input"
    );
    for channel in 0..3 {
        assert!(
            (actual[center][channel] - expected[center][channel]).abs() < 0.05,
            "channel {channel}: interpolated {:?}, expected {:?}",
            actual[center],
            expected[center]
        );
    }
    hdr.peak = 600.0;
    assert!(
        !run.frame_with_tone(&pixels, &view, Some(&hdr)),
        "changing HDR tone settings must reset interpolation history"
    );
}

#[cfg(target_os = "macos")]
#[test]
#[ignore]
fn metalfx_motion_after_hdr_tonemap_matches_midpoint_better_than_endpoints() {
    let _gpu = crate::gfx::test_gpu::lock();
    let Some(mut run) = Run::new() else {
        panic!("Metal GPU required")
    };
    run.fg.metal_requested = true;
    let mut hdr = hdr::Hdr::new(&run.device, &run.queue, FLOAT, hdr::Output::Pq, true);
    hdr.paper_white = 203.0;
    hdr.peak = 1000.0;
    let tone = |run: &Run, hdr: &mut hdr::Hdr, source: Option<&[[f32; 4]]>, apply_curve: bool| {
        let frame = hdr.frame(&run.device, SIZE);
        let view = frame.create_view(&Default::default());
        let mut encoder = run.device.create_command_encoder(&Default::default());
        if let Some(pixels) = source {
            let image = upload(&run.device, &run.queue, pixels);
            run.post.finish_with(
                &mut encoder,
                &view,
                &run.post.bind(&run.device, &image),
                None,
            );
        }
        hdr.begin(&run.queue, true);
        if apply_curve {
            hdr.tonemap(&mut encoder, None);
        }
        hdr.keep_world(&mut encoder, None);
        hud_coverage::clear(&mut encoder, &hdr.coverage_view().unwrap());
        let target = texture(&run.device, hdr::Output::Pq.format());
        hdr.present(&run.queue, &mut encoder, &target, true, None);
        run.queue.submit([encoder.finish()]);
        of::read(&run.device, &run.queue, &target, 4)
    };
    let still = light([0, 0]);
    let moved = light([4, 0]);
    let before = tone(&run, &mut hdr, Some(&still), true);
    let truth = tone(&run, &mut hdr, Some(&light([2, 0])), true);
    let after = tone(&run, &mut hdr, Some(&moved), true);
    let view = hdr
        .frame(&run.device, SIZE)
        .create_view(&Default::default());
    for _ in 0..20 {
        run.frame_with_tone(&still, &view, Some(&hdr));
    }
    assert!(run.frame_with_tone(&moved, &view, Some(&hdr)));
    assert!(run.fg.metalfx.as_ref().is_some_and(|fx| fx.generated > 0));
    let generated = tone(&run, &mut hdr, None, false);
    let error = |bytes: &[u8]| -> u64 {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(truth.as_chunks::<4>().0.iter())
            .enumerate()
            .filter(|(i, _)| {
                let x = i % SIZE[0] as usize;
                let y = i / SIZE[0] as usize;
                (32..SIZE[0] as usize - 32).contains(&x) && (32..SIZE[1] as usize - 32).contains(&y)
            })
            .map(|(_, (a, b))| {
                let a = u32::from_le_bytes(*a);
                let b = u32::from_le_bytes(*b);
                [0, 10, 20]
                    .into_iter()
                    .map(|s| u64::from(((a >> s) & 1023).abs_diff((b >> s) & 1023)))
                    .sum::<u64>()
            })
            .sum()
    };
    let (mid, first, last) = (error(&generated), error(&before), error(&after));
    assert!(
        mid < first.min(last),
        "PQ midpoint error {mid}, endpoints {first}/{last}"
    );
}
