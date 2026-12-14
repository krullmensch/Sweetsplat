//! GPU device bring-up (WebGPU in the browser, wgpu/Metal natively).
//!
//! The wgpu runtime is set up once per process and cached; every trainer uses
//! the default `WgpuDevice` that setup registered. Setup failures (no WebGPU,
//! no adapter) come back as errors, not panics, so JS can report them.

use std::sync::OnceLock;

use burn::tensor::Device;
use burn_wgpu::{
    MemoryConfiguration, RuntimeOptions, WgpuDevice, WgpuSetup, graphics::AutoGraphicsApi,
};

use crate::types::DeviceInfo;

static DEVICE_INFO: OnceLock<DeviceInfo> = OnceLock::new();

/// Same runtime options Brush uses (`brush-process::burn_options`).
fn runtime_options() -> RuntimeOptions {
    RuntimeOptions {
        tasks_max: 64,
        memory_config: MemoryConfiguration::ExclusivePages,
    }
}

fn describe(setup: &WgpuSetup) -> DeviceInfo {
    let adapter = setup.adapter.get_info();
    let backend = match format!("{:?}", adapter.backend).as_str() {
        "BrowserWebGpu" => "WebGPU".to_string(),
        other => other.to_string(),
    };
    let name = if adapter.name.is_empty() {
        "unknown adapter".to_string()
    } else {
        adapter.name.clone()
    };
    DeviceInfo {
        adapter: name,
        backend,
    }
}

/// Initialise the wgpu runtime (once) and return the plain (non-autodiff)
/// device plus a description of the adapter.
#[cfg(not(target_family = "wasm"))]
pub async fn init_device() -> Result<(Device, DeviceInfo), String> {
    use std::sync::Mutex;
    // Tests run on several threads; registration must happen exactly once.
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    static DEVICE: OnceLock<WgpuDevice> = OnceLock::new();
    if DEVICE_INFO.get().is_none() {
        // `MVSPLAT_MAX_STORAGE_BUFFERS=10` emulates Chrome/macOS WebGPU limits
        // natively, so kernels that only fail in the browser fail in `cargo test`.
        let cap = std::env::var("MVSPLAT_MAX_STORAGE_BUFFERS").ok().and_then(|v| v.parse::<u32>().ok());
        // Publish DEVICE_INFO / DEVICE only after init succeeded, so a failed
        // attempt can be retried instead of poisoning the cells.
        let (device, info) = match cap {
            Some(cap) => {
                let setup = limited_setup(cap)?;
                let info = describe(&setup);
                let device = burn_wgpu::try_init_device(setup, runtime_options())
                    .map_err(|e| format!("GPU initialisation failed: {e}"))?;
                (device, info)
            }
            None => {
                let setup = burn_wgpu::try_init_setup::<AutoGraphicsApi>(
                    &WgpuDevice::default(),
                    runtime_options(),
                )
                .map_err(|e| format!("GPU initialisation failed: {e}"))?;
                (WgpuDevice::default(), describe(&setup))
            }
        };
        let _ = DEVICE.set(device);
        let _ = DEVICE_INFO.set(info);
    }
    let info = DEVICE_INFO.get().expect("set above").clone();
    Ok((Device::from(DEVICE.get().expect("set above").clone()), info))
}

/// Native wgpu device whose storage-buffer limits match a WebGPU browser adapter.
#[cfg(not(target_family = "wasm"))]
fn limited_setup(max_storage_buffers: u32) -> Result<WgpuSetup, String> {
    use burn_wgpu::wgpu;
    let instance = wgpu::Instance::default();
    let adapter = pollster_block(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format!("no adapter: {e}"))?;
    let mut limits = adapter.limits();
    limits.max_storage_buffers_per_shader_stage = max_storage_buffers;
    let (device, queue) = pollster_block(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("mvsplat-limited"),
        // Same features cubecl-wgpu requests: it picks shader types (e.g. u64)
        // from `adapter.features()`, so the device must enable all of them.
        required_features: adapter.features().difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
        required_limits: limits,
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        // SAFETY: as in cubecl-wgpu's own device request.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .map_err(|e| format!("request_device: {e}"))?;
    let backend = adapter.get_info().backend;
    Ok(WgpuSetup { instance, adapter, device, queue, backend })
}

#[cfg(not(target_family = "wasm"))]
fn pollster_block<F: std::future::Future>(f: F) -> F::Output {
    // Minimal executor: wgpu's native futures resolve after a device poll.
    use std::task::{Context, Poll, Waker};
    let mut f = std::pin::pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// Initialise the WebGPU runtime (once) and return the plain (non-autodiff)
/// device plus a description of the adapter. Single-threaded: a second call
/// while the first is still pending is rejected instead of racing it.
#[cfg(target_family = "wasm")]
pub async fn init_device() -> Result<(Device, DeviceInfo), String> {
    use std::cell::Cell;
    thread_local! {
        static IN_FLIGHT: Cell<bool> = const { Cell::new(false) };
    }
    if DEVICE_INFO.get().is_none() {
        if IN_FLIGHT.get() {
            return Err("WebGPU initialisation already in progress; await initDevice() first.".into());
        }
        /// Clears `IN_FLIGHT` even if the future is dropped mid-await.
        struct ResetOnDrop;
        impl Drop for ResetOnDrop {
            fn drop(&mut self) {
                IN_FLIGHT.set(false);
            }
        }
        IN_FLIGHT.set(true);
        let guard = ResetOnDrop;
        let setup = burn_wgpu::try_init_setup_async::<AutoGraphicsApi>(
            &WgpuDevice::default(),
            runtime_options(),
        )
        .await;
        drop(guard);
        let setup = setup.map_err(|e| format!("WebGPU unavailable: {e}"))?;
        let _ = DEVICE_INFO.set(describe(&setup));
    }
    let info = DEVICE_INFO.get().expect("set above").clone();
    Ok((Device::from(WgpuDevice::default()), info))
}
