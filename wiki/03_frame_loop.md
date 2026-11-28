# 03 — The frame loop (`CYOLOAI::run`)

One thread, one loop, in `src/yolo_ai/yolo_ai.cpp`. This is the module's
core function — everything else exists to feed it or report what it
finds.

![frame loop](diagrams/frame_loop.svg)

## Setup (once, before the loop)

- HailoRT: `VDevice` → `InferModel` from the `.hef` → NMS thresholds on
  the model (`score 0.5`, `IoU 0.45`) → `configure()` → `Bindings`.
- Reads the network input size from the model (`nnWidth`×`nnHeight`,
  640×640 for the shipped `yolov8s.hef`).
- `cv::VideoCapture` on the source device: `CAP_V4L2`, 30 fps, MJPG.
- Output fd: `open(O_WRONLY|O_NONBLOCK)` on the loopback device, then
  `VIDIOC_S_FMT` with `YUV420` at **camera** resolution (not NN size).
- Pre-allocates the three Mats and one output buffer per NMS tensor —
  no allocation inside the loop.

## Per frame

1. **Capture** — `video_capture.read(original_bgr_frame)`. An empty
   frame logs and retries; the loop keeps running.
2. **Gate** — work only if `m_is_AI_yolo_active_initial` (set by
   `detect()`, cleared by `pause()`/`stop()`). When false, skip to the
   write step: the pass-through never stops.
3. **Resize** — `cv::resize` into `nn_input_rgb_frame` at NN size.
   No letterboxing: the frame is stretched, so detections map back to
   normalized coordinates without un-padding.
4. **Infer** — `set_buffer` on the input binding →
   `wait_for_async_ready(1s)` → `run_async` → `job.wait(1s)`. A
   failure at any of these `break`s the loop (fatal).
5. **Parse NMS output** — the first output tensor is the on-chip NMS
   result (`is_nms()` checked; CPU-side NMS is not implemented). Layout
   per class: `float count`, then `count × {ymin, xmin, ymax, xmax,
   confidence}` — all normalized floats. Classes not in
   `m_allowed_class_indices` are skipped by index arithmetic (count +
   `count*5` floats).
6. **Score and pick best** — for every surviving box:

   ```
   score = 0.50 * confidence
         + 0.30 * (1 - dist_to_frame_center / 0.5)
         + 0.15 * (1 - dist_to_prev_best  / 0.5)
         + 0.05 * normalized_area
   ```

   Confidence dominates; center bias prefers central targets; the
   previous-best term keeps the same target sticky across frames; area
   is a small tiebreaker. Highest score wins the frame's best box.
7. **Report** —
   - best box → `onBestObject(yoloBestBoxJson(...))`
   - full list (only under `DEBUG`) → `onTrack(list)`
   - first appearance → `DETECTED`, first all-empty frame → `LOST`
     (edge-triggered via `m_object_found`)
   - `de_camera_draw` on → overlay list every
     `frames_to_skip_between_messages` frames
8. **Draw or skip** — with `de_camera_draw` off, boxes are painted
   directly on `original_bgr_frame`: green rect + label per detection,
   the best one in black. With it on, the frame stays clean — de_camera
   draws instead (see [05_overlay.md](05_overlay.md)).
9. **Write through** — `cv::cvtColor(BGR→YUV_I420)` then a single
   `write()` to the loopback fd. `EAGAIN` logs a warning (consumer not
   reading) and continues; other write errors break the loop.

## Notes

- Bounding boxes reach consumers **normalized** (0..1, top-left +
  w/h) — resolution-independent on both ends.
- `m_prev_best_object_json` is cleared on the first empty frame, so a
  re-acquired target is scored fresh, not biased toward the old spot.
- In `TEST_MODE_NO_HAILO_LINK` steps 4–6 are compiled out; the loop is
  capture → (no AI) → write.
- The inference is synchronous-serial per frame: wait ready → run →
  wait done. There is no frame queue and no batching — throughput is
  one Hailo inference per captured frame at best.
