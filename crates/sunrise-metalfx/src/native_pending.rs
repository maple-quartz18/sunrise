//! Thread-bound ownership of asynchronous native submissions.
use metal_rust::{
    metal::SharedEvent,
    metal4::{CommandQueue, EndedCommandBuffer},
};
use std::{
    any::Any,
    cell::RefCell,
    sync::atomic::{AtomicU64, Ordering},
};
struct Pending {
    id: u64,
    stage: &'static str,
    signal: Option<SharedEvent>,
    work: Option<metal_rust::metal4::SubmittedCommandBuffers>,
    _resources: Box<dyn Any>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(work) = self.work.take()
            && let Err(error) = work.wait()
        {
            eprintln!(
                "Metal 4 {} #{} retirement failed: {error:?}",
                self.stage, self.id
            );
        }
        if let Some(event) = self.signal.take()
            && !matches!(
                event.wait_until_signaled_value(1, std::time::Duration::from_secs(5)),
                Ok(true)
            )
        {
            // A queued signal can survive the work's feedback on device loss.
            eprintln!(
                "Metal 4 {} #{} signal incomplete; retaining native owners",
                self.stage, self.id
            );
            std::mem::forget(event);
            std::mem::forget(std::mem::replace(&mut self._resources, Box::new(())));
        }
    }
}
thread_local! {
    static PENDING: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
}
pub(crate) fn enable(queue: &wgpu::Queue) -> Result<(), String> {
    let hal =
        unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }.ok_or("Metal queue unavailable")?;
    hal.enable_strict_event_sync().map_err(|e| format!("{e:?}"))
}
// A signal is a queue operation *after* the submitted command. Its event
// and queue must survive independently of the command's feedback callback.
pub(crate) fn submit(
    stage: &'static str,
    queue: &CommandQueue,
    command: EndedCommandBuffer,
    producer: Option<(&metal_rust::metal::Event, u64)>,
    completion: SharedEvent,
    resources: impl Any,
) -> Result<SharedEvent, String> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let value = producer.map(|(_, value)| value);
    let work = queue
        .submit_with_callback(vec![command], None, move |result| {
            if let Err(error) = result {
                if stage == "terrain-icb" {
                    crate::metal4_terrain::report_icb_failure();
                }
                eprintln!("Metal 4 {stage} #{id} GPU failed (producer={value:?}): {error:?}");
            }
        })
        .map_err(|e| format!("Metal 4 {stage} #{id} submit failed: {e:?}"))?;
    let signal = queue.signal_event(&completion.as_event(), 1);
    let pending = Pending {
        id,
        stage,
        work: Some(work),
        signal: signal.is_ok().then(|| completion.clone()),
        _resources: Box::new((
            queue.clone(),
            producer.map(|(event, _)| event.clone()),
            resources,
        )),
    };
    PENDING.with(|list| {
        let mut list = list.borrow_mut();
        list.retain_mut(|entry| {
            if let Some(work) = &entry.work {
                match work.is_complete() {
                    Ok(false) => return true,
                    Err(error) => {
                        eprintln!(
                            "Metal 4 {} #{} poll failed: {error:?}",
                            entry.stage, entry.id
                        );
                        return true;
                    }
                    Ok(true) => {}
                }
                // Already complete. Consume the result once; GPU errors are
                // reported immediately by the callback even if no frame follows.
                if let Err(error) = entry.work.take().unwrap().wait() {
                    eprintln!(
                        "Metal 4 {} #{} retirement failed: {error:?}",
                        entry.stage, entry.id
                    );
                    return false;
                }
            }
            match entry.signal.as_ref().map(SharedEvent::signaled_value) {
                Some(Ok(0)) => true,
                Some(Err(error)) => {
                    eprintln!(
                        "Metal 4 {} #{} event query failed: {error:?}",
                        entry.stage, entry.id
                    );
                    true
                }
                Some(Ok(_)) | None => false,
            }
        });
        list.push(pending);
    });
    if let Err(error) = signal {
        // The consumer cannot be gated. Retire native work before returning.
        settle_failed_handoff();
        return Err(format!("Metal 4 {stage} #{id} signal failed: {error:?}"));
    }
    Ok(completion)
}

// On a failed handoff, wait for every outstanding native submission on this
// thread before allowing its caller to continue using shared resources.
fn settle_failed_handoff() {
    PENDING.with(|list| {
        let mut list = list.borrow_mut();
        for entry in list.iter_mut() {
            if let Some(work) = entry.work.take()
                && let Err(error) = work.wait()
            {
                eprintln!(
                    "Metal 4 {} #{} handoff failed: {error:?}",
                    entry.stage, entry.id
                );
            }
        }
        // A queued signal can outlive the command feedback. Preserve its event
        // and queue until Metal reports the signal, including on error paths.
        list.retain(
            |entry| match entry.signal.as_ref().map(SharedEvent::signaled_value) {
                None | Some(Ok(1..)) => false,
                Some(Ok(0)) | Some(Err(_)) => true,
            },
        );
    });
}

fn finish_handoff<T>(result: Result<T, String>) -> Result<T, String> {
    if result.is_err() {
        settle_failed_handoff();
    }
    result
}

pub(crate) fn prepare_gate(device: &wgpu::Device) -> wgpu::CommandBuffer {
    device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Native Metal completion gate"),
        })
        .finish()
}

pub(crate) fn gate(
    queue: &wgpu::Queue,
    event: metal_rust::metal::SharedEvent,
    command: wgpu::CommandBuffer,
) -> Result<(), String> {
    // SAFETY: callers use the same device and create the gate after enabling strict synchronization.
    finish_handoff(unsafe {
        crate::interpolation::ConsumerWait::new(event).submit(queue, vec![command])
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::Duration;

    struct Lifetime(Arc<AtomicBool>);
    impl Drop for Lifetime {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    #[ignore]
    fn failed_consumer_handoff_keeps_events_and_resources_until_completion() {
        let native = metal_rust::Device::system_default().expect("Metal device required");
        let queue = native.new_mtl4_command_queue().unwrap();
        let allocator = native.new_mtl4_command_allocator().unwrap();
        let command = native
            .new_mtl4_command_buffer()
            .unwrap()
            .begin(&allocator, None)
            .unwrap()
            .end()
            .unwrap();
        let finished = native.new_shared_event().unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        let event = submit(
            "test-handoff",
            &queue,
            command,
            None,
            finished,
            (allocator, Lifetime(dropped.clone())),
        )
        .unwrap();
        let result = finish_handoff::<()>(Err("injected registration failure".into()));
        assert!(result.is_err());
        assert!(
            event
                .wait_until_signaled_value(1, Duration::from_secs(5))
                .unwrap()
        );
        settle_failed_handoff();
        assert!(dropped.load(Ordering::Acquire));
    }
}
