# 05 — Camera overlay (`de_camera_draw`)

Two ways detection boxes reach the viewer:

| `de_camera_draw` | Who draws | Where |
|---|---|---|
| `false` (default) | `de_ai` itself — `cv::rectangle`/`putText` on the BGR frame before I420 conversion | baked into the loopback video |
| `true` | `de_camera`'s overlay library | on the streamed frame, plus recordings and stills |

The remote path is preferred on real units: boxes appear in the WebRTC
stream at full stream resolution, survive a `de_ai` restart (de_camera
re-renders from its shape store on every new frame batch), and can be
cleared without touching the video.

## Wire shape

Every overlay update is a `CAMERA_OVERLAY_ACTION` (6539) intermodule
message. `CYOLOAI_Facade::sendCameraOverlayDetections` converts each
detection `{x,y,w,h,label,best}` into up to two shapes:

- **rect** — id `9300 + slot`, `x1..y2` = box edges, thickness 2,
  color `[0,200,0,255]`, or `[0,0,0,255]` (black) when `best` is true.
- **text** — id `9350 + slot`, the `class: conf` label 0.035 above the
  box top, `text_height` 0.03 (≈3% of frame height).

`slot` runs 0..49 (`YOLOAI_OVERLAY_MAX_DETECTIONS`). Shape ids are
slot-stable: detection i always rewrites ids `9300+i`/`9350+i`.

## Coordinates and cadence

All geometry is normalized 0..1 — the same numbers the NMS parser
produces, no rescaling. Updates go out every
`frames_to_skip_between_messages` frames (default 3, ~10 Hz at 30 fps
capture) — the same cadence as the UDP build's overlay sends.

## Cleanup rules

- Fewer detections than last update → `REMOVE_SHAPE` for the now-unused
  id range (`m_overlay_drawn_count` tracks it).
- `pause()`, `stop()`, `setCameraDraw(false)`, or an empty detection
  frame → remove all drawn ids.
- Every update is a **full re-SET** of all current ids, so de_camera
  recovers the shapes after its own restart or a CLEAR without de_ai
  knowing.

## Overlay target (`t`)

`applyOverlayTarget` adds `"t": <overlay_target>` to every 6539 message
when configured. Resolution order (`de_common/de_libs/overlay_target.hpp`):

```
overlay_target > cam_id > output_video_device_name
               > output_video_device > source_video_device_name
               > source_video_device
```

de_camera matches `t` against its cameras' identities (`cam_id`,
`<cap_ns>.<key>`, `unique_name`, card name, `/dev/videoN`); empty `t`
draws on all cameras — the legacy single-camera behaviour. Set `cam_id`
(or `overlay_target`) when more than one camera/module pair exists so
boxes land on the right stream.

Id ranges across modules (from the facade comment): tracker 900x,
precland 910x, ir_camera 920x, **de_ai 930x**, yolo_ai_generic 940x —
no collisions when several draw on one camera.
