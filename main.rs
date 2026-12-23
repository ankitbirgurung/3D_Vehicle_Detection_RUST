use anyhow::{Context, Result};
use eframe::egui;
use egui::{
    Color32, Pos2, Rect, Rounding, Stroke, ViewportBuilder, Align2, FontId, Vec2,
    RichText, ComboBox, LayerId, Order, Id,
    Ui,
};
use image::{ImageBuffer, Rgba};
use ndarray::Array4;
use ort::{init, environment::Environment};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::ep::cuda::CUDA;
use ort::value::Tensor;
use parking_lot::Mutex;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::thread;
use std::time::{Duration, Instant};
use windows::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows::Win32::UI::WindowsAndMessaging::{
    GetCursorPos,
};
use windows::Win32::Foundation::{CloseHandle, POINT};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::core::PWSTR;

// ─── Constants ──────────────────────────────────────────────────────────────
const MODEL_PATH: &str = "model/urbanomnidetect_v2_x_640.onnx";
// Per-class confidence gates — lower defaults for UrbanOmniDetect (quick start uses 0.1)
const PERSON_CONF_THRESHOLD: f32 = 0.55;
const VEHICLE_CONF_THRESHOLD: f32 = 0.25;
const OTHER_CONF_THRESHOLD: f32 = 0.35;
const KP_CONF_THRESHOLD: f32 = 0.5; // keypoint/cuboid corner visibility threshold
const IOU_THRESHOLD: f32 = 0.45;
const INPUT_SIZE: usize = 640;
const PERSON_CLASS_ID: i64 = 0;
// COCO vehicle classes that get 3D cuboids
const CUBOID_CLASS_IDS: &[i64] = &[0, 1, 2, 3, 5, 7]; // person, bicycle, car, motorcycle, bus, truck
const DEFAULT_FPS: u32 = 10;
const MIN_FPS: u32 = 5;
const MAX_FPS: u32 = 30;

/// Confidence a detection must reach to be kept and drawn.
fn conf_threshold(class_id: i64) -> f32 {
    if class_id == PERSON_CLASS_ID {
        PERSON_CONF_THRESHOLD
    } else if CUBOID_CLASS_IDS.contains(&class_id) {
        VEHICLE_CONF_THRESHOLD
    } else {
        OTHER_CONF_THRESHOLD
    }
}

// COCO-80 class names (same as reference)
const COCO_NAMES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

fn class_name(id: i64) -> &'static str {
    COCO_NAMES.get(id as usize).copied().unwrap_or("object")
}

fn has_cuboid(class_id: i64) -> bool {
    CUBOID_CLASS_IDS.contains(&class_id)
}

// ─── Types ─────────────────────────────────────────────────────────────────
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AppState {
    Idle,
    BoxDrawn,
    Detecting,
    Selecting,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CaptureRegion {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

/// 3D Cuboid corners in model-input (letterbox) space.
/// 8 corners × (x, y, confidence)
#[derive(Clone, Debug)]
struct Cuboid {
    corners: [[f32; 3]; 8], // [x, y, conf] for each of 8 corners
}

impl Cuboid {
    fn from_flat(data: &[f32]) -> Option<Self> {
        if data.len() < 24 { return None; }
        let mut corners = [[0.0f32; 3]; 8];
        for i in 0..8 {
            corners[i][0] = data[i * 3];
            corners[i][1] = data[i * 3 + 1];
            corners[i][2] = data[i * 3 + 2];
        }
        Some(Cuboid { corners })
    }
}

/// Detection with optional 3D cuboid
#[derive(Clone, Debug)]
struct Detection {
    class_id: i64,
    confidence: f32,
    bbox: [f32; 4], // x1, y1, x2, y2 in model-input space
    cuboid: Option<Cuboid>,
}

#[derive(Clone, Debug, PartialEq)]
struct CaptureTarget {
    title: String,
    label: String,
    is_fullscreen: bool,
    id: Option<u32>,
}

impl CaptureTarget {
    fn fullscreen() -> Self {
        Self {
            title: "Full Screen".to_string(),
            label: "Full Screen".to_string(),
            is_fullscreen: true,
            id: None,
        }
    }
}

#[derive(Clone, Debug)]
struct FrameData {
    image: ImageBuffer<Rgba<u8>, Vec<u8>>,
    detections: Vec<Detection>,
    inference_ms: f32,
    capture_ms: f32,
}

// ─── YOLO Model ────────────────────────────────────────────────────────────
struct YoloModel {
    session: Session,
    input_name: String,
}

impl YoloModel {
    fn new(env: &Environment, model_path: &str) -> Result<Self> {
        // Try GPU providers first (DirectML needs no cuDNN), then fall back to CPU.
        let attempts: Vec<(&str, Vec<ort::ep::ExecutionProviderDispatch>)> = vec![
            ("DirectML (GPU)", vec![ort::ep::DirectML::default().build()]),
            ("CUDA (GPU)", vec![CUDA::default().build()]),
            ("CPU", vec![ort::ep::CPU::default().build()]),
        ];

        let mut last_err = String::new();
        for (name, providers) in attempts {
            println!("Trying provider: {}...", name);
            let session = match Self::try_load_with_provider(env, model_path, || providers) {
                Ok(s) => s,
                Err(e) => {
                    println!("  {} failed to build session: {:?}", name, e);
                    last_err = format!("{:?}", e);
                    continue;
                }
            };

            let input_name = session.inputs()[0].name().to_string();
            let mut model = Self { session, input_name };

            // Validate the provider with a dummy inference before trusting it
            let dummy = Array4::<f32>::zeros((1, 3, INPUT_SIZE, INPUT_SIZE));
            match model.detect(dummy) {
                Ok(_) => {
                    println!("Model loaded successfully on {}!", name);
                    println!("  Input: {}", model.input_name);
                    return Ok(model);
                }
                Err(e) => {
                    println!("  {} failed validation inference: {}", name, e);
                    last_err = e.to_string();
                }
            }
        }

        anyhow::bail!("All execution providers failed. Last error: {}", last_err)
    }

    fn try_load_with_provider<F>(env: &Environment, model_path: &str, provider_fn: F) -> Result<Session>
    where
        F: FnOnce() -> Vec<ort::ep::ExecutionProviderDispatch>,
    {
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create session builder: {:?}", e))?;

        builder = builder.with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Failed to set optimization level: {:?}", e))?;

        let providers = provider_fn();
        builder = builder.with_execution_providers(providers)
            .map_err(|e| anyhow::anyhow!("Failed to set execution providers: {:?}", e))?;

        let session = builder.commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load model: {:?}", e))?;

        Ok(session)
    }

    fn detect(&mut self, input_tensor: Array4<f32>) -> Result<Vec<Detection>> {
        let shape = input_tensor.shape().to_vec();
        let data = input_tensor.into_raw_vec_and_offset().0;
        let input_value = Tensor::from_array((shape, data))?;

        let inputs = ort::inputs![self.input_name.as_str() => &input_value];
        let outputs = self.session.run(inputs)
            .map_err(|e| anyhow::anyhow!("Inference failed: {:?}", e))?;

        // Extract EVERY output tensor
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for (name, value) in &outputs {
            let (s, d) = value.try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("Failed to extract output tensor: {:?}", e))?;
            tensors.push((name.to_string(), s.iter().map(|&x| x as usize).collect(), d.to_vec()));
        }
        drop(outputs);

        // Debug: print every output once
        static DEBUG_PRINTED: AtomicBool = AtomicBool::new(false);
        if !DEBUG_PRINTED.swap(true, Ordering::SeqCst) {
            for (name, s, d) in &tensors {
                println!("YOLO Output '{}': shape={:?}, data_len={}, first 12 values: {:?}",
                    name, s, d.len(), &d[..12.min(d.len())]);
            }
        }

        // UrbanOmniDetect-2 ONNX typically outputs:
        // - detections: [1, N, 6+24] or [1, N, 38] where:
        //   6 = x1,y1,x2,y2,score,class
        //   24 = 8 corners × 3 (x,y,conf) for cuboid keypoints
        // OR standard format: [1, 84, 8400] / [1, 8400, 84] + separate keypoints
        
        // Find detection tensor (has 6+ values per detection)
        // and keypoint tensor (has 24 values per detection = 8*3)
        let det_idx = tensors.iter().position(|(_, s, _)| {
            s.len() == 3 && (s[2] >= 6 || s[1] >= 6)
        });

        let Some(det_idx) = det_idx else {
            let shapes: Vec<&Vec<usize>> = tensors.iter().map(|(_, s, _)| s).collect();
            anyhow::bail!("Unrecognized model output shapes: {:?}", shapes);
        };

        let (_, det_shape, det_data) = &tensors[det_idx];
        
        // Look for separate keypoint tensor (shape [..., 24] or [..., 8, 3])
        let kpt_idx = tensors.iter().position(|(_, s, _)| {
            (s.len() == 3 && s[2] == 24) || 
            (s.len() == 4 && s[2] == 8 && s[3] == 3) ||
            (s.len() == 4 && s[1] == 8 && s[2] == 3)
        });

        let kpt_data = kpt_idx.map(|i| &tensors[i].2);

        let kpt_slice = kpt_data.as_deref().map(|v| v.as_slice());
        let detections = if det_shape.len() == 3 && det_shape[2] >= 6 {
            self.parse_end_to_end(det_data, det_shape, kpt_slice)
        } else {
            self.parse_standard(det_data, det_shape, kpt_slice)
        }?;

        Ok(detections)
    }

    fn parse_end_to_end(
        &self,
        data: &[f32],
        shape: &[usize],
        kpt_data: Option<&[f32]>,
    ) -> Result<Vec<Detection>> {
        let num_dets = shape[1];
        let stride = shape[2];
        // Expecting at least 6 (box+score+class) + 24 (8 corners * 3) = 30
        // But could be 38 (6 + 32) if model has extra
        let has_kpts_inline = stride >= 30;
        let mut detections = Vec::new();

        for i in 0..num_dets {
            let base = i * stride;
            if base + 5 >= data.len() { break; }
            let x1 = data[base + 0];
            let y1 = data[base + 1];
            let x2 = data[base + 2];
            let y2 = data[base + 3];
            let score = data[base + 4];
            let class_id = data[base + 5] as i64;

            if score >= conf_threshold(class_id) {
                // Extract cuboid keypoints if available inline
                let cuboid = if has_cuboid(class_id) && has_kpts_inline && base + 30 <= data.len() {
                    Cuboid::from_flat(&data[base + 6..base + 30])
                } else if has_cuboid(class_id) {
                    // Try separate keypoint tensor
                    kpt_data.and_then(|kd| {
                        let kpt_per_det = kd.len() / num_dets;
                        if kpt_per_det >= 24 && i * kpt_per_det + 24 <= kd.len() {
                            Cuboid::from_flat(&kd[i * kpt_per_det..i * kpt_per_det + 24])
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                detections.push(Detection {
                    class_id,
                    confidence: score,
                    bbox: [x1, y1, x2, y2],
                    cuboid,
                });
            }
        }
        Ok(detections)
    }

    fn parse_standard(&self, data: &[f32], shape: &[usize], kpt_data: Option<&[f32]>) -> Result<Vec<Detection>> {
        // Standard YOLO format: [1, C, N] or [1, N, C] where C = 4 + num_classes (84)
        // or [1, 84, 8400] / [1, 8400, 84]
        let (num_classes, num_boxes, is_transposed) = if shape.len() == 3 {
            if shape[1] == 84 && shape[2] == 8400 {
                (80, 8400, false)
            } else if shape[1] == 8400 && shape[2] == 84 {
                (80, 8400, true)
            } else if shape[1] > shape[2] {
                ((shape[2].saturating_sub(4)) as usize, shape[1], false)
            } else {
                ((shape[1].saturating_sub(4)) as usize, shape[2], true)
            }
        } else {
            (80, 8400, false)
        };

        let mut detections = Vec::new();

        for i in 0..num_boxes {
            let (cx, cy, w, h) = if is_transposed {
                let base = i * (4 + num_classes);
                if base + 3 >= data.len() { continue; }
                (data[base + 0], data[base + 1], data[base + 2], data[base + 3])
            } else {
                let stride = num_boxes;
                if i >= stride { continue; }
                if 3 * stride + i >= data.len() { continue; }
                (data[0 * stride + i], data[1 * stride + i], data[2 * stride + i], data[3 * stride + i])
            };

            let mut best_class = 0;
            let mut best_score = 0.0f32;

            for c in 0..num_classes {
                let score = if is_transposed {
                    let base = i * (4 + num_classes);
                    if base + 4 + c >= data.len() { continue; }
                    data[base + 4 + c]
                } else {
                    let stride = num_boxes;
                    if (4 + c) * stride + i >= data.len() { continue; }
                    data[(4 + c) * stride + i]
                };
                if score > best_score {
                    best_score = score;
                    best_class = c as i64;
                }
            }

            if best_score >= conf_threshold(best_class) {
                let x1 = cx - w / 2.0;
                let y1 = cy - h / 2.0;
                let x2 = cx + w / 2.0;
                let y2 = cy + h / 2.0;

                // Extract cuboid from separate keypoint tensor
                let cuboid = if has_cuboid(best_class) {
                    kpt_data.and_then(|kd| {
                        let kpt_per_det = kd.len() / num_boxes;
                        if kpt_per_det >= 24 && i * kpt_per_det + 24 <= kd.len() {
                            Cuboid::from_flat(&kd[i * kpt_per_det..i * kpt_per_det + 24])
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                detections.push(Detection {
                    class_id: best_class,
                    confidence: best_score,
                    bbox: [x1, y1, x2, y2],
                    cuboid,
                });
            }
        }
        Ok(nms(detections, IOU_THRESHOLD))
    }
}

fn nms(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap());
    let mut keep: Vec<Detection> = Vec::new();
    while let Some(current) = detections.pop() {
        if !keep.iter().any(|k: &Detection| iou(&current.bbox, &k.bbox) > iou_threshold) {
            keep.push(current);
        }
    }
    keep
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]) * (a[3] - a[1]);
    let area_b = (b[2] - b[0]) * (b[3] - b[1]);
    if area_a + area_b - inter <= 0.0 { 0.0 } else { inter / (area_a + area_b - inter) }
}

// ─── Screen Capture ────────────────────────────────────────────────────────
fn capture_screen_region(region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    let monitors = xcap::Monitor::all()?;
    let mut best: Option<(i64, xcap::Monitor, i32, i32, u32, u32)> = None;
    for m in monitors {
        let (Ok(mx), Ok(my), Ok(mw), Ok(mh)) = (m.x(), m.y(), m.width(), m.height()) else { continue };
        let ix1 = region.x.max(mx);
        let iy1 = region.y.max(my);
        let ix2 = (region.x + region.width as i32).min(mx + mw as i32);
        let iy2 = (region.y + region.height as i32).min(my + mh as i32);
        if ix2 <= ix1 || iy2 <= iy1 { continue; }
        let area = (ix2 - ix1) as i64 * (iy2 - iy1) as i64;
        if best.as_ref().map_or(true, |b| area > b.0) {
            best = Some((area, m, mx, my, mw, mh));
        }
    }
    let (_, monitor, mx, my, mw, mh) = best.context("No monitor found covering the capture region")?;

    let x1 = region.x.max(mx);
    let y1 = region.y.max(my);
    let x2 = (region.x + region.width as i32).min(mx + mw as i32);
    let y2 = (region.y + region.height as i32).min(my + mh as i32);
    let cw = (x2 - x1) as u32;
    let ch = (y2 - y1) as u32;
    let image = monitor.capture_region((x1 - mx) as u32, (y1 - my) as u32, cw, ch)?;
    let buffer: Vec<u8> = image.to_vec();
    ImageBuffer::<Rgba<u8>, _>::from_raw(cw, ch, buffer)
        .context("Failed to create image buffer from capture")
}

fn capture_window_region(target: &CaptureTarget, region: CaptureRegion) -> Result<ImageBuffer<Rgba<u8>, Vec<u8>>> {
    if target.is_fullscreen {
        return capture_screen_region(region);
    }
    let windows = xcap::Window::all()?;
    let window = windows.into_iter()
        .find(|w| match (target.id, w.id().ok()) {
            (Some(a), Some(b)) => a == b,
            _ => w.title().ok().map_or(false, |t| t == target.title),
        })
        .context("Target window not found (click 🔄 Refresh if the window was recreated)")?;
    let image = window.capture_image().context("Failed to capture window")?;
    let (img_w, img_h) = image.dimensions();
    let wx = window.x().unwrap_or(0);
    let wy = window.y().unwrap_or(0);

    let x1 = region.x.max(wx);
    let y1 = region.y.max(wy);
    let x2 = (region.x + region.width as i32).min(wx + img_w as i32);
    let y2 = (region.y + region.height as i32).min(wy + img_h as i32);
    if x2 <= x1 || y2 <= y1 {
        return Ok(image);
    }
    let rel_x = (x1 - wx) as u32;
    let rel_y = (y1 - wy) as u32;
    Ok(image::imageops::crop_imm(&image, rel_x, rel_y, (x2 - x1) as u32, (y2 - y1) as u32).to_image())
}

fn capture_selection_screenshot() -> Result<(ImageBuffer<Rgba<u8>, Vec<u8>>, (i32, i32))> {
    let monitors = xcap::Monitor::all().context("Failed to enumerate monitors")?;
    if monitors.is_empty() { anyhow::bail!("No monitors found"); }

    let mut cursor = POINT { x: 0, y: 0 };
    unsafe { let _ = GetCursorPos(&mut cursor); };

    let under_cursor = monitors.iter().find(|m| {
        matches!(
            (m.x(), m.y(), m.width(), m.height()),
            (Ok(mx), Ok(my), Ok(mw), Ok(mh))
                if cursor.x >= mx && cursor.x < mx + mw as i32
                    && cursor.y >= my && cursor.y < my + mh as i32
        )
    });
    let monitor = under_cursor
        .or_else(|| monitors.iter().find(|m| m.is_primary().unwrap_or(false)))
        .unwrap_or(&monitors[0]);

    let image = monitor.capture_image().context("Failed to capture monitor")?;
    let origin = (monitor.x().unwrap_or(0), monitor.y().unwrap_or(0));
    Ok((image, origin))
}

fn preprocess_image(img: &ImageBuffer<Rgba<u8>, Vec<u8>>) -> Array4<f32> {
    let (w, h) = img.dimensions();
    let mut input = Array4::zeros((1, 3, INPUT_SIZE, INPUT_SIZE));
    let scale = (INPUT_SIZE as f32 / w as f32).min(INPUT_SIZE as f32 / h as f32);
    let new_w = (w as f32 * scale) as u32;
    let new_h = (h as f32 * scale) as u32;
    let pad_x = ((INPUT_SIZE as u32 - new_w) / 2) as usize;
    let pad_y = ((INPUT_SIZE as u32 - new_h) / 2) as usize;
    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);
    for y in 0..new_h {
        for x in 0..new_w {
            let pixel = resized.get_pixel(x, y);
            let dst_x = x as usize + pad_x;
            let dst_y = y as usize + pad_y;
            if dst_x < INPUT_SIZE && dst_y < INPUT_SIZE {
                input[[0, 0, dst_y, dst_x]] = pixel[0] as f32 / 255.0;
                input[[0, 1, dst_y, dst_x]] = pixel[1] as f32 / 255.0;
                input[[0, 2, dst_y, dst_x]] = pixel[2] as f32 / 255.0;
            }
        }
    }
    for c in 0..3 {
        for y in 0..INPUT_SIZE {
            for x in 0..INPUT_SIZE {
                if x < pad_x || x >= pad_x + new_w as usize || y < pad_y || y >= pad_y + new_h as usize {
                    input[[0, c, y, x]] = 0.5;
                }
            }
        }
    }
    input
}

/// Map bounding boxes from the 640x640 letterboxed model input space
/// back to original frame pixel coordinates.
fn map_detections_to_frame(mut dets: Vec<Detection>, frame_w: u32, frame_h: u32) -> Vec<Detection> {
    if frame_w == 0 || frame_h == 0 { return dets; }
    let scale = (INPUT_SIZE as f32 / frame_w as f32).min(INPUT_SIZE as f32 / frame_h as f32);
    let new_w = (frame_w as f32 * scale) as u32;
    let new_h = (frame_h as f32 * scale) as u32;
    let pad_x = ((INPUT_SIZE as u32 - new_w) / 2) as f32;
    let pad_y = ((INPUT_SIZE as u32 - new_h) / 2) as f32;

    for d in dets.iter_mut() {
        let [x1, y1, x2, y2] = d.bbox;
        d.bbox = [
            ((x1 - pad_x) / scale).clamp(0.0, frame_w as f32),
            ((y1 - pad_y) / scale).clamp(0.0, frame_h as f32),
            ((x2 - pad_x) / scale).clamp(0.0, frame_w as f32),
            ((y2 - pad_y) / scale).clamp(0.0, frame_h as f32),
        ];
        
        // Also map cuboid corners
        if let Some(cuboid) = &mut d.cuboid {
            for corner in &mut cuboid.corners {
                corner[0] = ((corner[0] - pad_x) / scale).clamp(0.0, frame_w as f32);
                corner[1] = ((corner[1] - pad_y) / scale).clamp(0.0, frame_h as f32);
            }
        }
    }
    dets
}

fn enumerate_windows() -> Vec<CaptureTarget> {
    let mut targets = vec![CaptureTarget::fullscreen()];
    if let Ok(windows) = xcap::Window::all() {
        for w in windows {
            if let Ok(title) = w.title() {
                if !title.is_empty() {
                    let label = window_label(w.pid().unwrap_or(0), &title);
                    targets.push(CaptureTarget { title, label, is_fullscreen: false, id: w.id().ok() });
                }
            }
        }
    }
    let labels: Vec<String> = targets.iter().map(|t| t.label.clone()).collect();
    for t in targets.iter_mut() {
        if labels.iter().filter(|l| **l == t.label).count() > 1 {
            let hint: String = t.title.chars().take(24).collect();
            t.label = format!("{} — {}", t.label, hint);
        }
    }
    targets
}

fn window_label(pid: u32, title: &str) -> String {
    if let Some(name) = process_name(pid) {
        if let Some(friendly) = friendly_app_name(&name) {
            return friendly;
        }
        let mut c = name.chars();
        return match c.next() {
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            None => title.to_string(),
        };
    }
    if let Some((_, app)) = title.rsplit_once(" - ").or_else(|| title.rsplit_once(" — ")) {
        let app = app.trim();
        if !app.is_empty() { return app.to_string(); }
    }
    title.to_string()
}

fn process_name(pid: u32) -> Option<String> {
    if pid == 0 { return None; }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 1024];
        let mut size = buf.len() as u32;
        let result = QueryFullProcessImageNameW(handle, PROCESS_NAME_FORMAT(0), PWSTR(buf.as_mut_ptr()), &mut size);
        let _ = CloseHandle(handle);
        result.ok()?;
        let path = String::from_utf16_lossy(&buf[..size as usize]);
        std::path::Path::new(&path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
    }
}

fn friendly_app_name(exe: &str) -> Option<String> {
    let name = match exe.to_ascii_lowercase().as_str() {
        "brave" => "Brave Browser",
        "chrome" => "Google Chrome",
        "msedge" => "Microsoft Edge",
        "firefox" => "Mozilla Firefox",
        "opera" => "Opera",
        "vivaldi" => "Vivaldi",
        "chromium" => "Chromium",
        "code" => "Visual Studio Code",
        "spotify" => "Spotify",
        "discord" => "Discord",
        "steam" => "Steam",
        "telegram" => "Telegram",
        "whatsapp" => "WhatsApp",
        "explorer" => "File Explorer",
        "searchhost" | "searchapp" => "Windows Search",
        "urbanomnidetect-gui" => "UrbanOmniDetect GUI",
        _ => return None,
    };
    Some(name.to_string())
}

// ─── Region Selector ───────────────────────────────────────────────────────
struct RegionSelector {
    start_pos: Option<Pos2>,
    current_pos: Option<Pos2>,
    selecting: bool,
}

impl RegionSelector {
    fn new() -> Self { Self { start_pos: None, current_pos: None, selecting: false } }
    fn start(&mut self, pos: Pos2) { self.start_pos = Some(pos); self.current_pos = Some(pos); self.selecting = true; }
    fn update(&mut self, pos: Pos2) { if self.selecting { self.current_pos = Some(pos); } }
    fn reset(&mut self) { self.selecting = false; self.start_pos = None; self.current_pos = None; }
    fn cancel(&mut self) { self.reset(); }
    fn is_selecting(&self) -> bool { self.selecting }
    fn rect(&self) -> Option<Rect> {
        if let (Some(s), Some(e)) = (self.start_pos, self.current_pos) {
            Some(Rect::from_min_max(Pos2::new(s.x.min(e.x), s.y.min(e.y)), Pos2::new(s.x.max(e.x), s.y.max(e.y))))
        } else { None }
    }
}

// ─── Shared State ──────────────────────────────────────────────────────────
struct SharedState {
    model: Arc<Mutex<Option<YoloModel>>>,
    capture_region: Arc<Mutex<Option<CaptureRegion>>>,
    capture_target: Arc<Mutex<CaptureTarget>>,
    available_targets: Arc<Mutex<Vec<CaptureTarget>>>,
    last_frame: Arc<Mutex<Option<FrameData>>>,
    running: Arc<AtomicBool>,
    selector: Arc<Mutex<RegionSelector>>,
    app_state: Arc<Mutex<AppState>>,
    fps: Arc<AtomicU32>,
    target_fps: Arc<AtomicU32>,
    last_error: Arc<Mutex<Option<String>>>,
    selection_screenshot: Arc<Mutex<Option<ImageBuffer<Rgba<u8>, Vec<u8>>>>>,
    selection_origin: Arc<Mutex<(i32, i32)>>,
    screenshot_version: Arc<AtomicU64>,
    model_loaded: Arc<AtomicBool>,
    frame_version: Arc<AtomicU64>,
}

impl SharedState {
    fn new(env: Environment) -> Self {
        let model = Arc::new(Mutex::new(None));
        let model_clone = model.clone();
        let env_clone = env.clone();
        let model_loaded = Arc::new(AtomicBool::new(false));
        let model_loaded_clone = model_loaded.clone();

        thread::spawn(move || {
            match YoloModel::new(&env_clone, MODEL_PATH) {
                Ok(m) => { *model_clone.lock() = Some(m); model_loaded_clone.store(true, Ordering::SeqCst); }
                Err(e) => { eprintln!("Failed to load model: {}", e); }
            }
        });

        let available_targets = enumerate_windows();

        Self {
            model,
            capture_region: Arc::new(Mutex::new(None)),
            capture_target: Arc::new(Mutex::new(CaptureTarget::fullscreen())),
            available_targets: Arc::new(Mutex::new(available_targets)),
            last_frame: Arc::new(Mutex::new(None)),
            running: Arc::new(AtomicBool::new(false)),
            selector: Arc::new(Mutex::new(RegionSelector::new())),
            app_state: Arc::new(Mutex::new(AppState::Idle)),
            fps: Arc::new(AtomicU32::new(0)),
            target_fps: Arc::new(AtomicU32::new(DEFAULT_FPS)),
            last_error: Arc::new(Mutex::new(None)),
            selection_screenshot: Arc::new(Mutex::new(None)),
            selection_origin: Arc::new(Mutex::new((0, 0))),
            screenshot_version: Arc::new(AtomicU64::new(0)),
            model_loaded,
            frame_version: Arc::new(AtomicU64::new(0)),
        }
    }

    fn start_detection(&self) {
        if self.capture_region.lock().is_some() && !self.running.load(Ordering::SeqCst) {
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_worker();
        }
    }

    fn start_fullscreen_test(&self) {
        if !self.running.load(Ordering::SeqCst) {
            if let Ok(monitors) = xcap::Monitor::all() {
                let monitor = monitors.iter()
                    .find(|m| m.is_primary().unwrap_or(false))
                    .or_else(|| monitors.first());
                if let Some(monitor) = monitor {
                    if let (Ok(x), Ok(y), Ok(w), Ok(h)) = (monitor.x(), monitor.y(), monitor.width(), monitor.height()) {
                        let fullscreen_region = CaptureRegion { x, y, width: w, height: h };
                        *self.capture_region.lock() = Some(fullscreen_region);
                    }
                }
            }
            self.running.store(true, Ordering::SeqCst);
            *self.app_state.lock() = AppState::Detecting;
            self.clear_error();
            self.spawn_worker();
        }
    }

    fn stop_detection(&self) {
        self.running.store(false, Ordering::SeqCst);
        let state = *self.app_state.lock();
        if state != AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn start_selection(&self) {
        self.stop_detection();
        self.selector.lock().reset();
        match capture_selection_screenshot() {
            Ok((image, origin)) => {
                *self.selection_screenshot.lock() = Some(image);
                *self.selection_origin.lock() = origin;
                self.screenshot_version.fetch_add(1, Ordering::SeqCst);
                self.clear_error();
                *self.app_state.lock() = AppState::Selecting;
            }
            Err(e) => {
                *self.last_error.lock() = Some(format!("Screenshot failed: {}", e));
            }
        }
    }

    fn apply_selection(&self, region: CaptureRegion) {
        self.selector.lock().reset();
        *self.capture_region.lock() = Some(region);
        *self.app_state.lock() = AppState::BoxDrawn;
    }

    fn retry_selection(&self) {
        self.selector.lock().reset();
    }

    fn cancel_selection(&self) {
        self.selector.lock().cancel();
        let state = *self.app_state.lock();
        if state == AppState::Selecting {
            *self.app_state.lock() = if self.capture_region.lock().is_some() { AppState::BoxDrawn } else { AppState::Idle };
        }
    }

    fn update_selection(&self, pos: Pos2) { self.selector.lock().update(pos); }

    fn refresh_targets(&self) { *self.available_targets.lock() = enumerate_windows(); }

    fn clear_error(&self) { *self.last_error.lock() = None; }
    fn get_error(&self) -> Option<String> { self.last_error.lock().clone() }

    fn set_target_fps(&self, fps: u32) {
        let fps = fps.clamp(MIN_FPS, MAX_FPS);
        self.target_fps.store(fps, Ordering::SeqCst);
    }

    fn get_target_fps(&self) -> u32 { self.target_fps.load(Ordering::SeqCst) }

    fn get_app_state(&self) -> AppState { *self.app_state.lock() }
    fn get_selection_rect(&self) -> Option<Rect> { self.selector.lock().rect() }

    fn spawn_worker(&self) {
        let capture_region = self.capture_region.clone();
        let capture_target = self.capture_target.clone();
        let model = self.model.clone();
        let last_frame = self.last_frame.clone();
        let running = self.running.clone();
        let fps_counter = self.fps.clone();
        let target_fps = self.target_fps.clone();
        let last_error = self.last_error.clone();
        let frame_version = self.frame_version.clone();
        let app_state = self.app_state.clone();

        thread::spawn(move || {
            let mut frame_count = 0;
            let mut last_fps_time = Instant::now();

            while running.load(Ordering::SeqCst) {
                let frame_start = Instant::now();

                let frame_result = catch_unwind(AssertUnwindSafe(|| {
                    let region_opt = *capture_region.lock();
                    let Some(region) = region_opt else { return; };
                    let target = capture_target.lock().clone();
                    let capture_start = Instant::now();
                    let result = if target.is_fullscreen {
                        capture_screen_region(region)
                    } else {
                        capture_window_region(&target, region)
                    };
                    let capture_ms = capture_start.elapsed().as_secs_f32() * 1000.0;

                    match result {
                        Ok(frame) => {
                            let input = preprocess_image(&frame);
                            let infer_start = Instant::now();
                            let detections = {
                                let mut model_guard = model.lock();
                                if let Some(model) = model_guard.as_mut() {
                                    // Retry inference up to 2 times on transient errors
                                    let mut last_err = None;
                                    let mut detections = Vec::new();
                                    for _ in 0..3 {
                                        match model.detect(input.clone()) {
                                            Ok(d) => { detections = d; last_err = None; break; }
                                            Err(e) => {
                                                last_err = Some(e);
                                                thread::sleep(Duration::from_millis(5));
                                            }
                                        }
                                    }
                                    if let Some(e) = last_err {
                                        let err = format!("Inference error after retries: {}", e);
                                        *last_error.lock() = Some(err.clone());
                                        eprintln!("{}", err);
                                        Vec::new()
                                    } else {
                                        detections
                                    }
                                } else { Vec::new() }
                            };
                            let inference_ms = infer_start.elapsed().as_secs_f32() * 1000.0;

                            let (fw, fh) = frame.dimensions();
                            let detections = map_detections_to_frame(detections, fw, fh);

                            *last_frame.lock() = Some(FrameData { image: frame, detections, inference_ms, capture_ms });
                            frame_version.fetch_add(1, Ordering::SeqCst);
                            
                            // Print timing every 30 frames
                            static FRAME_COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                            let fc = FRAME_COUNTER.fetch_add(1, Ordering::Relaxed);
                            if fc % 30 == 0 {
                                eprintln!("Timing: capture={:.1}ms infer={:.1}ms total={:.1}ms fps={:.1}", 
                                    capture_ms, inference_ms, capture_ms + inference_ms, 1000.0 / (capture_ms + inference_ms).max(1.0));
                            }
                        }
                        Err(e) => {
                            let err = format!("Capture error: {}", e);
                            *last_error.lock() = Some(err.clone());
                            eprintln!("{}", err);
                            thread::sleep(Duration::from_millis(100));
                        }
                    }
                }));

                if let Err(payload) = frame_result {
                    let msg = payload.downcast_ref::<String>().cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown panic".to_string());
                    let err = format!("Capture worker crashed: {}", msg);
                    eprintln!("{}", err);
                    *last_error.lock() = Some(err);
                    running.store(false, Ordering::SeqCst);
                    *app_state.lock() = if capture_region.lock().is_some() {
                        AppState::BoxDrawn
                    } else {
                        AppState::Idle
                    };
                    break;
                }

                frame_count += 1;
                if last_fps_time.elapsed() >= Duration::from_secs(1) {
                    fps_counter.store(frame_count, Ordering::SeqCst);
                    last_fps_time = Instant::now();
                    frame_count = 0;
                }

                let target_ms = 1000 / target_fps.load(Ordering::SeqCst).max(1) as u64;
                let elapsed_ms = frame_start.elapsed().as_millis() as u64;
                if elapsed_ms < target_ms {
                    thread::sleep(Duration::from_millis(target_ms - elapsed_ms));
                }
            }
        });
    }
}

// ─── Control Panel / UI ────────────────────────────────────────────────────
struct ControlPanel {
    shared: Arc<SharedState>,
    preview_texture: Option<egui::TextureHandle>,
    preview_size: (u32, u32),
    last_frame_version: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum UiZone { Controls, Preview, Info }

impl ControlPanel {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, preview_texture: None, preview_size: (0, 0), last_frame_version: 0 }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let state = self.shared.get_app_state();
        let model_loaded = self.shared.model_loaded.load(Ordering::SeqCst);
        let targets = self.shared.available_targets.lock().clone();
        let current_target = self.shared.capture_target.lock().clone();
        let error_msg = self.shared.get_error();
        let current_fps = self.shared.fps.load(Ordering::SeqCst);
        let target_fps = self.shared.get_target_fps();

        let frame_version = self.shared.frame_version.load(Ordering::SeqCst);
        if frame_version != self.last_frame_version {
            self.last_frame_version = frame_version;
            let frame_data = self.shared.last_frame.lock().clone();
            if let Some(frame_data) = frame_data {
                let (w, h) = frame_data.image.dimensions();
                if w > 0 && h > 0 {
                    let color_image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], frame_data.image.as_raw());
                    self.preview_texture = Some(ctx.load_texture("preview", color_image, Default::default()));
                    self.preview_size = (w, h);
                }
            }
        }

        egui::TopBottomPanel::top("control_bar").show(ctx, |ui| {
            self.render_ui(ui, UiZone::Controls, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::TopBottomPanel::bottom("info_bar").exact_height(40.0).show(ctx, |ui| {
            self.render_ui(ui, UiZone::Info, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
        egui::CentralPanel::default().show(ctx, |ui| {
            self.render_ui(ui, UiZone::Preview, state, model_loaded, &targets, &current_target, &error_msg, current_fps, target_fps);
        });
    }

    fn render_ui(&mut self, ui: &mut Ui, zone: UiZone, state: AppState, model_loaded: bool, targets: &Vec<CaptureTarget>, current_target: &CaptureTarget, error_msg: &Option<String>, current_fps: u32, target_fps: u32) {
        match zone {
        UiZone::Controls => {
            ui.horizontal(|ui| {
                ui.add_space(8.0);

                // Source picker
                ComboBox::from_id_salt("source_picker")
                    .selected_text(&current_target.label)
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        for t in targets {
                            ui.selectable_value(&mut *self.shared.capture_target.lock(), t.clone(), &t.label);
                        }
                    });

                ui.add_space(12.0);

                // Action buttons
                match state {
                    AppState::Idle => {
                        if ui.button("🖥 Full Screen").clicked() {
                            self.shared.start_fullscreen_test();
                        }
                        if ui.button("🎯 Select Region").clicked() {
                            self.shared.start_selection();
                        }
                    }
                    AppState::BoxDrawn => {
                        if ui.button("▶ Start Detection").clicked() {
                            self.shared.start_detection();
                        }
                        if ui.button("🔄 Re-select").clicked() {
                            self.shared.start_selection();
                        }
                    }
                    AppState::Detecting => {
                        if ui.button("⏹ Stop").clicked() {
                            self.shared.stop_detection();
                        }
                    }
                    AppState::Selecting => {
                        ui.label(RichText::new("Drag to select region…").color(Color32::YELLOW));
                        if ui.button("✕ Cancel").clicked() {
                            self.shared.cancel_selection();
                        }
                    }
                }

                ui.add_space(12.0);

                if ui.button("🔄 Refresh").clicked() {
                    self.shared.refresh_targets();
                }

                ui.add_space(12.0);

                // FPS slider
                ui.label("Target FPS:");
                let mut fps = target_fps as f32;
                if ui.add(egui::Slider::new(&mut fps, MIN_FPS as f32..=MAX_FPS as f32).integer()).changed() {
                    self.shared.set_target_fps(fps as u32);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(8.0);
                    if model_loaded {
                        ui.label(RichText::new("🟢 Model Ready").color(Color32::GREEN));
                    } else {
                        ui.label(RichText::new("🟡 Loading Model…").color(Color32::YELLOW));
                    }
                });
            });
        }

        UiZone::Preview => {
            // Draw selection rectangle overlay if selecting
            if state == AppState::Selecting {
                if let Some(screenshot) = self.shared.selection_screenshot.lock().as_ref() {
                    let (sw, sh) = screenshot.dimensions();
                    if sw > 0 && sh > 0 {
                        let color_image = egui::ColorImage::from_rgba_unmultiplied([sw as usize, sh as usize], screenshot.as_raw());
                        let tex = ui.ctx().load_texture("selection_bg", color_image, Default::default());
                        let rect = ui.max_rect();
                        let img_size = egui::Vec2::new(sw as f32, sh as f32);
                        let scale = (rect.width() / img_size.x).min(rect.height() / img_size.y);
                        let scaled_size = img_size * scale;
                        let pos = rect.min + (rect.size() - scaled_size) * 0.5;
                        let img_rect = Rect::from_min_size(pos, scaled_size);
                        ui.painter().image(tex.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                        // Draw selection rectangle
                        if let Some(sel_rect) = self.shared.get_selection_rect() {
                            let sel_rect = Rect::from_min_max(
                                pos + sel_rect.min.to_vec2() * scale,
                                pos + sel_rect.max.to_vec2() * scale,
                            );
                            ui.painter().rect_stroke(sel_rect, Rounding::ZERO, Stroke::new(2.0_f32, Color32::GREEN));
                        }
                    }
                }
            } else if let Some(texture) = &self.preview_texture {
                let (pw, ph) = self.preview_size;
                let rect = ui.max_rect();
                let img_size = egui::Vec2::new(pw as f32, ph as f32);
                let scale = (rect.width() / img_size.x).min(rect.height() / img_size.y);
                let scaled_size = img_size * scale;
                let pos = rect.min + (rect.size() - scaled_size) * 0.5;
                let img_rect = Rect::from_min_size(pos, scaled_size);
                ui.painter().image(texture.id(), img_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                // Draw detections
                let frame_data = self.shared.last_frame.lock().clone();
                if let Some(frame_data) = frame_data {
                    let scale_x = scaled_size.x / pw as f32;
                    let scale_y = scaled_size.y / ph as f32;
                    
                    for det in &frame_data.detections {
                        let [x1, y1, x2, y2] = det.bbox;
                        let has_cuboid = has_cuboid(det.class_id);
                        let color = if det.class_id == PERSON_CLASS_ID { Color32::GREEN } else if has_cuboid { Color32::LIGHT_BLUE } else { Color32::YELLOW };
                        
                        let bbox_rect = Rect::from_min_max(
                            pos + egui::Vec2::new(x1 * scale_x, y1 * scale_y),
                            pos + egui::Vec2::new(x2 * scale_x, y2 * scale_y),
                        );
                        
                        // For vehicles with cuboids, only draw the 3D cuboid (no 2D rectangle)
                        // For person and other classes, draw the 2D rectangle
                        if has_cuboid {
                            // Draw 3D cuboid only
                            if let Some(cuboid) = &det.cuboid {
                                self.draw_cuboid(ui, pos, scale_x, scale_y, cuboid, color);
                            }
                        } else {
                            // Draw 2D bbox for person and other non-cuboid classes
                            ui.painter().rect_stroke(bbox_rect, Rounding::same(2.0), Stroke::new(2.0_f32, color));
                            
                            // Label
                            let label = format!("{} {:.0}%", class_name(det.class_id), det.confidence * 100.0);
                            ui.painter().text(
                                bbox_rect.min + egui::Vec2::new(2.0, -18.0),
                                Align2::LEFT_BOTTOM,
                                label,
                                FontId::proportional(12.0),
                                color,
                            );
                        }
                    }
                }
            } else {
                ui.centered_and_justified(|ui| {
                    match state {
                        AppState::Idle => ui.label("Select a source and click \"Full Screen\" or \"Select Region\" to begin"),
                        AppState::BoxDrawn => ui.label("Region set. Click \"Start Detection\" to begin."),
                        AppState::Selecting => ui.label("Drag on the screenshot to select a region"),
                        AppState::Detecting => ui.label("Running detection…"),
                    }
                });
            }
        }

        UiZone::Info => {
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                if let Some(err) = error_msg {
                    ui.label(RichText::new(err).color(Color32::RED));
                } else {
                    let (infer_ms, cap_ms) = self.shared.last_frame.lock().as_ref()
                        .map(|f| (f.inference_ms, f.capture_ms))
                        .unwrap_or((0.0, 0.0));
                    ui.label(format!("FPS: {} | Target: {} | Inference: {:.1}ms | Capture: {:.1}ms | Total: {:.1}ms ({:.1} FPS)", 
                        current_fps, target_fps, infer_ms, cap_ms, infer_ms + cap_ms, 1000.0 / (infer_ms + cap_ms).max(1.0)));
                }
            });
        }
        }
    }

    fn draw_cuboid(&self, ui: &mut Ui, origin: Pos2, scale_x: f32, scale_y: f32, cuboid: &Cuboid, color: Color32) {
        // Cuboid corner indices for 3D box wireframe:
        // Bottom face: 0,1,2,3 (clockwise)
        // Top face:    4,5,6,7 (clockwise)
        // Vertical edges: 0-4, 1-5, 2-6, 3-7
        let corners: Vec<Pos2> = cuboid.corners.iter()
            .map(|c| origin + egui::Vec2::new(c[0] * scale_x, c[1] * scale_y))
            .collect();
        
        if corners.len() != 8 { return; }

        // Only draw corners with confidence > threshold
        let visible: Vec<bool> = cuboid.corners.iter().map(|c| c[2] > KP_CONF_THRESHOLD).collect();
        
        // Semi-transparent fill color (25% alpha) - use unmultiplied for correct colors
        let fill_color = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 64);
        let stroke_color = color;

        // Fill faces (with transparency) - draw all visible faces
        let faces = [
            // (face_vertices, visibility_check)
            (vec![0, 1, 2, 3], (visible[0], visible[1], visible[2], visible[3])), // bottom
            (vec![4, 5, 6, 7], (visible[4], visible[5], visible[6], visible[7])), // top
            (vec![0, 1, 5, 4], (visible[0], visible[1], visible[5], visible[4])), // front
            (vec![1, 2, 6, 5], (visible[1], visible[2], visible[6], visible[5])), // right
            (vec![2, 3, 7, 6], (visible[2], visible[3], visible[7], visible[6])), // back
            (vec![3, 0, 4, 7], (visible[3], visible[0], visible[4], visible[7])), // left
        ];

        // Draw filled faces inset by 1px to avoid white line artifacts at edges
        for (indices, (v0, v1, v2, v3)) in faces {
            if v0 && v1 && v2 && v3 {
                let mut points = indices.iter().map(|&i| corners[i]).collect::<Vec<_>>();
                // Inset the polygon slightly by moving each point toward center
                let center_x = points.iter().map(|p| p.x).sum::<f32>() / 4.0;
                let center_y = points.iter().map(|p| p.y).sum::<f32>() / 4.0;
                for p in &mut points {
                    let dx = center_x - p.x;
                    let dy = center_y - p.y;
                    let dist = (dx * dx + dy * dy).sqrt().max(0.001);
                    p.x += dx / dist * 0.5;
                    p.y += dy / dist * 0.5;
                }
                ui.painter().add(egui::Shape::convex_polygon(
                    points,
                    fill_color,
                    Stroke::NONE,
                ));
            }
        }

        // Draw wireframe edges on top (1px to minimize artifacts)
        let edges = [
            // Bottom
            (0, 1), (1, 2), (2, 3), (3, 0),
            // Top
            (4, 5), (5, 6), (6, 7), (7, 4),
            // Vertical
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];

        for (a, b) in edges {
            if visible[a] && visible[b] {
                draw_line(ui, corners[a], corners[b], stroke_color);
            }
        }
        
        // Draw corner points
        for (i, &corner) in corners.iter().enumerate() {
            if visible[i] {
                ui.painter().circle_filled(corner, 3.0, stroke_color);
            }
        }
    }
}

fn draw_line(ui: &mut Ui, a: Pos2, b: Pos2, color: Color32) {
    ui.painter().line_segment([a, b], Stroke::new(1.5_f32, color));
}

// ─── Selection Overlay (frozen screenshot, full-window) ──────────────────────
struct SelectionOverlay {
    shared: Arc<SharedState>,
    texture: Option<egui::TextureHandle>,
    texture_version: u64,
    img_size: (u32, u32),
}

impl SelectionOverlay {
    fn new(shared: Arc<SharedState>) -> Self {
        Self { shared, texture: None, texture_version: 0, img_size: (0, 0) }
    }

    fn show(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        let painter = ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("selector_overlay")));

        // (Re)load the screenshot texture whenever a new selection starts
        let version = self.shared.screenshot_version.load(Ordering::SeqCst);
        if version != self.texture_version {
            self.texture_version = version;
            self.texture = None;
            if let Some(img) = self.shared.selection_screenshot.lock().as_ref() {
                let (w, h) = img.dimensions();
                if w > 0 && h > 0 {
                    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], img.as_raw());
                    self.texture = Some(ctx.load_texture("selection_screenshot", color, Default::default()));
                    self.img_size = (w, h);
                }
            }
        }

        let Some(tex) = &self.texture else {
            overlay_label(&painter, screen.center(), "Capturing screen…", 18.0, Color32::WHITE);
            return;
        };

        // The frozen screenshot fills our window — the live video behind the
        // window keeps playing untouched.
        painter.image(tex.id(), screen, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

        if let Some(rect) = self.shared.get_selection_rect() {
            // Dim everything, then redraw the selected part at full brightness
            painter.rect_filled(screen, Rounding::ZERO, Color32::from_black_alpha(110));
            let uv = Rect::from_min_max(
                Pos2::new((rect.min.x - screen.min.x) / screen.width().max(1.0),
                          (rect.min.y - screen.min.y) / screen.height().max(1.0)),
                Pos2::new((rect.max.x - screen.min.x) / screen.width().max(1.0),
                          (rect.max.y - screen.min.y) / screen.height().max(1.0)),
            );
            painter.image(tex.id(), rect, uv, Color32::WHITE);
            painter.rect_stroke(rect, Rounding::ZERO, Stroke::new(3.0_f32, Color32::GREEN));

            // Size in real screen pixels (what will actually be captured)
            let kx = self.img_size.0 as f32 / screen.width().max(1.0);
            let ky = self.img_size.1 as f32 / screen.height().max(1.0);
            let dim = format!("{} × {} px",
                (rect.width() * kx).round() as u32,
                (rect.height() * ky).round() as u32);
            overlay_label(&painter, rect.center(), &dim, 16.0, Color32::WHITE);
        } else {
            overlay_label(&painter, screen.center(), "Click and drag to draw the capture box", 18.0, Color32::WHITE);
        }

        overlay_label(&painter,
            screen.center() + Vec2::new(0.0, screen.height() * 0.5 - 30.0),
            "Release to confirm  •  ESC to cancel", 13.0, Color32::from_gray(210));
    }
}

/// Centered label with a dark backing so it stays readable over any content.
fn overlay_label(painter: &egui::Painter, center: Pos2, text: &str, size: f32, color: Color32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(size), color);
    let r = Rect::from_center_size(center, galley.size()).expand(5.0);
    painter.rect_filled(r, Rounding::same(3.0), Color32::from_black_alpha(150));
    painter.galley(center - galley.size() * 0.5, galley, color);
}

// ─── Main App ──────────────────────────────────────────────────────────────
struct UrbanOmniApp {
    shared: Arc<SharedState>,
    panel: ControlPanel,
    selection_overlay: SelectionOverlay,
}

impl UrbanOmniApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        // Set up DPI awareness
        unsafe { let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2); }
        // Exclude our own window from capture (web_view_handle not available in this eframe version)
        // if let Some(hwnd) = cc.integration_info.web_view_handle {
        //     exclude_window_from_capture(HWND(hwnd as *mut _));
        // }

        let env = init().with_name("UrbanOmniDetect").build().expect("Failed to initialize ONNX Runtime environment");
        let shared = Arc::new(SharedState::new(env));
        let panel = ControlPanel::new(shared.clone());
        let selection_overlay = SelectionOverlay::new(shared.clone());
        Self { shared, panel, selection_overlay }
    }
}

impl eframe::App for UrbanOmniApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let state = self.shared.get_app_state();

        // Hotkeys
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Escape) && state == AppState::Selecting {
                self.shared.cancel_selection();
            }
        });

        if state == AppState::Selecting {
            // Mouse handling for selection - use window coordinates directly
            let screen = ctx.screen_rect();
            ctx.input(|i| {
                if i.pointer.button_pressed(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.selector.lock().start(pos);
                    }
                } else if i.pointer.button_down(egui::PointerButton::Primary) {
                    if let Some(pos) = i.pointer.latest_pos() {
                        self.shared.update_selection(pos);
                    }
                }

                if i.pointer.button_released(egui::PointerButton::Primary) && self.shared.selector.lock().is_selecting() {
                    if let Some(rect) = self.shared.get_selection_rect() {
                        // Map window (point) coordinates to physical screen pixels
                        let (iw, ih) = self.selection_overlay.img_size;
                        let origin = *self.shared.selection_origin.lock();
                        let kx = iw as f32 / screen.width().max(1.0);
                        let ky = ih as f32 / screen.height().max(1.0);
                        let x = origin.0 as f32 + (rect.min.x - screen.min.x) * kx;
                        let y = origin.1 as f32 + (rect.min.y - screen.min.y) * ky;
                        let w = rect.width() * kx;
                        let h = rect.height() * ky;
                        if w >= 10.0 && h >= 10.0 {
                            self.shared.apply_selection(CaptureRegion {
                                x: x.round() as i32,
                                y: y.round() as i32,
                                width: w.round() as u32,
                                height: h.round() as u32,
                            });
                        } else {
                            self.shared.retry_selection();
                        }
                    }
                }
            });

            // Show selection overlay
            self.selection_overlay.show(ctx);
        } else {
            // Render control panel
            self.panel.show(ctx);
        }

        ctx.request_repaint();
    }
}

fn main() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_title("UrbanOmniDetect-2 — 3D Cuboid Detection")
            .with_visible(true),
        ..Default::default()
    };
    eframe::run_native("UrbanOmniDetect-2", options, Box::new(|cc| Ok(Box::new(UrbanOmniApp::new(cc)))))
        .map_err(|e| anyhow::anyhow!("eframe error: {:?}", e))
}