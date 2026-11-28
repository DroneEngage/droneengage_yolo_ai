# 06 — Configuration

Two files, standard module convention:

- `de_ai_tracker.config.module.json` — the published config.
- `de_ai_tracker.config.local` — machine-local fields (`module_key`).

## Bus block

| Field | Shipped | Meaning |
|---|---|---|
| `module_id` | `"AI-Detection"` | module name on the bus |
| `s2s_udp_target_ip` / `s2s_udp_target_port` | `127.0.0.1:60000` | de_comm address |
| `s2s_udp_listening_ip` / `s2s_udp_listening_port` | `127.0.0.1:60054` | this module's listen socket |
| `s2s_udp_packet_size` | `8192` | UDP chunk size |

## Video fields (Hailo build only; fatal if missing)

| Field | Meaning |
|---|---|
| `source_video_device` | `/dev/videoN` to read |
| `source_video_device_name` | V4L2 card/loopback name — resolved via `/sys/devices/virtual/video4linux/*/name` and wins over `source_video_device` |
| `output_video_device` | `/dev/videoM` loopback to write |
| `output_video_device_name` | same name-resolution for the output side |

## AI fields

| Field | Meaning |
|---|---|
| `model_path` | `.hef` file path (Hailo build; required) |
| `class_names` | array of labels in model index order (required, all builds — names index the `i` array of the SEARCH action) |
| `external_ai_feed_port` | UDP listen port for the IMX500 feed (UDP build only; default `12347`) |

## `advanced_tracking`

| Field | Default | Meaning |
|---|---|---|
| `de_camera_draw` | `false` | send detections to de_camera's overlay instead of painting them locally — see [05_overlay.md](05_overlay.md) |
| `frames_to_skip_between_messages` | `3` | send every Nth frame's overlay/status update; clamped to ≥1 |

## Overlay targeting

Top-level fields consumed by `resolveOverlayTarget` (in priority order):
`overlay_target`, `cam_id`, then the `*_video_device*` fallbacks above.
Sets `t` on all outbound 6539 messages — see
[05_overlay.md](05_overlay.md#overlay-target-t).

## Example (Hailo, one camera)

```json
{
    "module_id": "AI-Detection",
    "source_video_device": "/dev/video0",
    "output_video_device_name": "DE-TRK",
    "cam_id": "DE-CAM1",
    "model_path": "yolov8s.hef",
    "advanced_tracking": {
        "frames_to_skip_between_messages": 3,
        "de_camera_draw": true
    },
    "class_names": ["person", "bicycle", "car", "..."]
}
```
