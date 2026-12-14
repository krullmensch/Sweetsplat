//! Thin wasm-bindgen layer over [`crate::Trainer`]. Names and shapes follow
//! `web/src/lib/wasm/protocol.ts`; all logic lives in the plain-Rust modules.

use std::cell::RefCell;

use serde::{Deserialize, Serialize, de};
use wasm_bindgen::prelude::*;

use crate::types::{PlyCoord, TrainSettings, ViewInput};

/// Serialise as plain JS objects / arrays (not `Map`s).
fn to_js<T: Serialize>(value: &T) -> Result<JsValue, JsError> {
    value
        .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
        .map_err(|e| JsError::new(&e.to_string()))
}

/// `Uint8Array` / `ArrayBuffer` copied in one go instead of element by element.
struct ByteBuf(Vec<u8>);

impl<'de> Deserialize<'de> for ByteBuf {
    fn deserialize<D: de::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> de::Visitor<'de> for V {
            type Value = ByteBuf;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a Uint8Array")
            }
            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<ByteBuf, E> {
                Ok(ByteBuf(v.to_vec()))
            }
            fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<ByteBuf, E> {
                Ok(ByteBuf(v))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<ByteBuf, A::Error> {
                let mut out = Vec::new();
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(ByteBuf(out))
            }
        }
        d.deserialize_byte_buf(V)
    }
}

/// `WasmViewInput` from protocol.ts.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct JsViewInput {
    name: String,
    width: u32,
    height: u32,
    rgba: ByteBuf,
    has_alpha: bool,
    yaw_deg: f32,
    pitch_deg: f32,
    distance: f32,
    fov_deg: f32,
    weight: f32,
}

impl From<JsViewInput> for ViewInput {
    fn from(v: JsViewInput) -> Self {
        Self {
            name: v.name,
            width: v.width,
            height: v.height,
            rgba: v.rgba.0,
            has_alpha: v.has_alpha,
            yaw_deg: v.yaw_deg,
            pitch_deg: v.pitch_deg,
            distance: v.distance,
            fov_deg: v.fov_deg,
            weight: v.weight,
        }
    }
}

/// Create (once) and cache the WebGPU device. Resolves to `DeviceInfo`.
#[wasm_bindgen(js_name = initDevice)]
pub async fn init_device() -> Result<JsValue, JsError> {
    console_error_panic_hook::set_once();
    let (_, info) = crate::device::init_device().await.map_err(|e| JsError::new(&e))?;
    to_js(&info)
}

/// Ingest + cameras + visual-hull init + SH LSQ init.
#[wasm_bindgen(js_name = createTrainer)]
pub async fn create_trainer(views: JsValue, settings: JsValue) -> Result<Trainer, JsError> {
    console_error_panic_hook::set_once();
    let views: Vec<JsViewInput> = serde_wasm_bindgen::from_value(views)
        .map_err(|e| JsError::new(&format!("Invalid views: {e}")))?;
    let views: Vec<ViewInput> = views.into_iter().map(Into::into).collect();
    let settings: TrainSettings = serde_wasm_bindgen::from_value(settings)
        .map_err(|e| JsError::new(&format!("Invalid settings: {e}")))?;
    let (device, _) = crate::device::init_device().await.map_err(|e| JsError::new(&e))?;
    let inner = crate::Trainer::new(device, &views, settings)
        .await
        .map_err(|e| JsError::new(&e))?;
    Ok(Trainer {
        inner: RefCell::new(inner),
    })
}

/// JS handle of a training run. Methods take `&self`; overlapping async calls
/// are rejected with a "busy" error instead of aliasing the trainer.
#[wasm_bindgen]
pub struct Trainer {
    inner: RefCell<crate::Trainer>,
}

const BUSY: &str = "Trainer is busy (await the previous call first).";

#[wasm_bindgen]
impl Trainer {
    pub fn plan(&self) -> Result<JsValue, JsError> {
        let t = self.inner.try_borrow().map_err(|_| JsError::new(BUSY))?;
        to_js(&t.plan())
    }

    /// Run up to `n` steps (never across a stage boundary); resolves to `StepReport`.
    pub async fn step(&self, n: u32) -> Result<JsValue, JsError> {
        let mut t = self.inner.try_borrow_mut().map_err(|_| JsError::new(BUSY))?;
        let report = t.step(n).await.map_err(|e| JsError::new(&e))?;
        to_js(&report)
    }

    /// Binary PLY, `coord` = "yup" | "colmap".
    #[wasm_bindgen(js_name = exportPly)]
    pub async fn export_ply(&self, coord: String) -> Result<Vec<u8>, JsError> {
        let coord = match coord.as_str() {
            "yup" => PlyCoord::Yup,
            "colmap" => PlyCoord::Colmap,
            other => return Err(JsError::new(&format!("Unknown PLY frame {other:?}"))),
        };
        let t = self.inner.try_borrow().map_err(|_| JsError::new(BUSY))?;
        t.export_ply(coord).await.map_err(|e| JsError::new(&e))
    }

    /// `{ width, height, rgba: Uint8Array }`, straight alpha, transparent background.
    #[wasm_bindgen(js_name = renderView)]
    pub async fn render_view(&self, index: u32, size: u32) -> Result<JsValue, JsError> {
        let t = self.inner.try_borrow().map_err(|_| JsError::new(BUSY))?;
        let img = t
            .render_view(index as usize, size)
            .await
            .map_err(|e| JsError::new(&e))?;
        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v);
        set("width", img.width.into()).map_err(|_| JsError::new("Reflect.set failed"))?;
        set("height", img.height.into()).map_err(|_| JsError::new("Reflect.set failed"))?;
        set("rgba", js_sys::Uint8Array::from(img.rgba.as_slice()).into())
            .map_err(|_| JsError::new("Reflect.set failed"))?;
        Ok(obj.into())
    }

    /// Per-view metrics (same definitions as `optimize.evaluate_views`).
    pub async fn evaluate(&self) -> Result<JsValue, JsError> {
        let t = self.inner.try_borrow().map_err(|_| JsError::new(BUSY))?;
        to_js(&t.evaluate().await.map_err(|e| JsError::new(&e))?)
    }
}
