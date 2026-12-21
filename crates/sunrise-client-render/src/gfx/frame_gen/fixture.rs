//! One-shot export of live Sunrise frame-generation inputs for the MetalFX hardware test.
//!
//! Set `SUNRISE_METALFX_FIXTURE_DIR` when launching Sunrise. The first two real frames
//! are copied without changing the render path; GPU mapping is performed after submission.
//! Mapping waits for completion on the submit thread, so enable this only for capture runs,
//! not when measuring normal frame pacing.

use std::{fs, path::PathBuf, sync::mpsc};

use super::super::submit::AfterSubmit;

const FRAME_COUNT: u32 = 2;

#[derive(Clone, Copy)]
pub(super) struct CameraMetadata {
    pub delta_time: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub field_of_view_degrees: f32,
    pub camera_matrices: Option<super::CameraMatrices>,
    /// MetalFX receives pixel displacement; Sunrise's FSR path uses UVs.
    pub motion_in_pixels: bool,
}

struct Plane {
    name: &'static str,
    buffer: wgpu::Buffer,
    width: u32,
    height: u32,
    bytes_per_row: u32,
    format: wgpu::TextureFormat,
}

struct PendingFrame {
    index: u32,
    planes: Vec<Plane>,
    camera: CameraMetadata,
}

pub(super) struct Capture {
    directory: Option<PathBuf>,
    next_frame: u32,
    pending: Option<PendingFrame>,
}

impl Capture {
    #[cfg(test)]
    pub fn in_directory(directory: PathBuf) -> Self {
        Self {
            directory: Some(directory),
            next_frame: 0,
            pending: None,
        }
    }

    pub fn from_env() -> Self {
        let directory = std::env::var_os("SUNRISE_METALFX_FIXTURE_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        Self {
            directory,
            next_frame: 0,
            pending: None,
        }
    }

    pub fn record(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::Texture,
        depth: &wgpu::Texture,
        motion: &wgpu::Texture,
        sunrise_midpoint: &wgpu::Texture,
        camera: CameraMetadata,
    ) {
        let Some(directory) = &self.directory else {
            return;
        };
        if self.next_frame >= FRAME_COUNT || self.pending.is_some() {
            return;
        }
        if let Err(error) = fs::create_dir_all(directory) {
            log::warn!(
                "Sunrise MetalFX fixture: cannot create {}: {error}",
                directory.display()
            );
            self.directory = None;
            return;
        }
        let index = self.next_frame;
        let sources = [
            ("color", color),
            ("depth", depth),
            ("motion", motion),
            ("sunrise-midpoint", sunrise_midpoint),
        ];
        let mut planes = Vec::with_capacity(sources.len());
        for (name, source) in sources {
            let size = source.size();
            let Some(texel_bytes) = source.format().block_copy_size(None) else {
                log::warn!(
                    "Sunrise MetalFX fixture: unsupported block format {:?}",
                    source.format()
                );
                self.directory = None;
                return;
            };
            let Some(row_bytes) = size.width.checked_mul(texel_bytes) else {
                self.directory = None;
                return;
            };
            let bytes_per_row = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let Some(buffer_bytes) = u64::from(bytes_per_row).checked_mul(u64::from(size.height))
            else {
                self.directory = None;
                return;
            };
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Sunrise live MetalFX fixture readback"),
                size: buffer_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                source.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(size.height),
                    },
                },
                wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
            );
            planes.push(Plane {
                name,
                buffer,
                width: size.width,
                height: size.height,
                bytes_per_row,
                format: source.format(),
            });
        }
        self.pending = Some(PendingFrame {
            index,
            planes,
            camera,
        });
        self.next_frame += 1;
    }

    pub fn after_submit(&mut self, device: wgpu::Device) -> Option<AfterSubmit> {
        let pending = self.pending.take()?;
        let directory = self.directory.clone()?;
        Some(Box::new(move || {
            let (sender, receiver) = mpsc::channel();
            for plane in &pending.planes {
                let sender = sender.clone();
                plane
                    .buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = sender.send(result);
                    });
            }
            drop(sender);
            if let Err(error) = device.poll(wgpu::PollType::wait_indefinitely()) {
                log::warn!("Sunrise MetalFX fixture: GPU readback poll failed: {error}");
                return;
            }
            for _ in 0..pending.planes.len() {
                match receiver.recv() {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        log::warn!("Sunrise MetalFX fixture: buffer map failed: {error}");
                        return;
                    }
                    Err(error) => {
                        log::warn!("Sunrise MetalFX fixture: map callback ended: {error}");
                        return;
                    }
                }
            }
            let mut manifest = format!(
                "frame = {}\nsource = \"Sunrise live world render\"\ndelta_time = {}\nnear_plane = {}\nfar_plane = {}\nfield_of_view_degrees = {}\n",
                pending.index,
                pending.camera.delta_time,
                pending.camera.near_plane,
                pending.camera.far_plane,
                pending.camera.field_of_view_degrees,
            );
            if let Some(matrices) = pending.camera.camera_matrices {
                for (name, matrix) in [
                    ("world_to_view", matrices.world_to_view),
                    ("view_to_clip", matrices.view_to_clip),
                ] {
                    let values = matrix
                        .to_cols_array()
                        .into_iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    manifest.push_str(&format!("{name}_column_major = \"{values}\"\n"));
                }
            }
            for plane in &pending.planes {
                let bytes = match plane.buffer.slice(..).get_mapped_range() {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        log::warn!("Sunrise MetalFX fixture: mapped range failed: {error}");
                        return;
                    }
                };
                let filename = format!("frame-{:02}-{}.raw", pending.index, plane.name);
                if let Err(error) = fs::write(directory.join(&filename), &bytes) {
                    log::warn!("Sunrise MetalFX fixture: cannot write {filename}: {error}");
                    return;
                }
                manifest.push_str(&format!(
                    "{} = \"{}\"\n{}_width = {}\n{}_height = {}\n{}_format = \"{:?}\"\n{}_bytes_per_row = {}\n",
                    plane.name,
                    filename,
                    plane.name,
                    plane.width,
                    plane.name,
                    plane.height,
                    plane.name,
                    plane.format,
                    plane.name,
                    plane.bytes_per_row,
                ));
                drop(bytes);
                plane.buffer.unmap();
            }
            let motion_convention = if pending.camera.motion_in_pixels {
                "previous_minus_current in render pixels; MetalFX scale_x=1; scale_y=1"
            } else {
                "previous_uv_minus_current_uv; scale_x=motion_width; scale_y=motion_height"
            };
            manifest.push_str(&format!("motion_convention = \"{motion_convention}\"\n"));
            manifest.push_str(
                "depth_convention = \"Sunrise reversed-Z dilated depth (0 far, 1 near), R32Float\"\n",
            );
            let manifest_path = directory.join(format!("frame-{:02}.toml", pending.index));
            if let Err(error) = fs::write(manifest_path, manifest) {
                log::warn!("Sunrise MetalFX fixture: cannot write frame manifest: {error}");
                return;
            }
            if pending.index + 1 == FRAME_COUNT
                && let Err(error) = fs::write(
                    directory.join("COMPLETE"),
                    "2 real Sunrise frames captured\n",
                )
            {
                log::warn!("Sunrise MetalFX fixture: cannot write completion marker: {error}");
            }
        }))
    }
}
