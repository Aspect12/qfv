# Display and output switches

Environment variables read when the title starts. In the launcher they go in
**Advanced > Extra settings**, one `KEY=VALUE` a line. What they do in detail is
in [ultrawide.md](ultrawide.md); DLSS has [its own page](dlss.md).

| Switch | Default | Effect |
|---|---|---|
| `VICTORY_OUTPUT=WxH` | 3840x2160 on Series X, 1920x1080 on Series S | The title's output size. |
| `VICTORY_RESOLUTION=WxH` | unset | The same, for bench kits; used where `VICTORY_OUTPUT` is unset. |
| `VICTORY_DISPLAY_MODE=WxH` | 3840x2160 | The display the console reports to the title. It does not change the output size. |
| `VICTORY_RENDER_SCALE=S` | 2/3 | The scene's size as a share of the output, 0.5 to 1.0. A scene above 2560x1440 needs more card memory ([why](ultrawide.md#render-scale-without-dlss)). |
| `VICTORY_LARGE_RENDER_POOLS=0` | on | Do not enlarge the title's render memory for a scene above 2560x1440. The scene is kept to 2560x1440 instead. |
| `VICTORY_FIT_BARS=0` | on | Stretch the picture to a window of another shape instead of adding black bars. |
| `VICTORY_ULTRAWIDE=0` | on | No change to the title's interface or cameras, and only its own five sizes. The memory is still sized for the output. |
| `VICTORY_ULTRAWIDE_UI=0` | on | Leave the interface at the title's own size. |
| `VICTORY_ULTRAWIDE_PROMPTS=0` | on | Leave button prompts stretched on wide outputs. |
| `VICTORY_ULTRAWIDE_LOADING_ART=0` | on | Zoom the loading art to fill a wide output, which cuts its top and bottom. |
| `VICTORY_ULTRAWIDE_SAFE_ZONE=F` | the output's shape | How far the title's safe zone setting goes sideways, 0.1 to 0.93. `0` keeps the title's own 0.93. |
