---
name: Field report
about: Results from running Adaptive EVI on your own cameras
labels: field-report
---

The plugin has been tested on few scenes. Reports from real deployments,
good or bad, are what moves it towards production use.

**Scene**
Indoor or outdoor, day or night, static or PTZ camera, what moves in it.

**Setup**
DeepStream version, GPU, number of cameras, detector, tracker, and the
`nvdsevigate` configuration (excluded areas, `exclusion-as-exit`, timings).

**Results**
Inference saved (`frames-skip / frames` from `stats`), and anything missed
or any camera that never went idle, with the reason shown by the debug
overlay if you looked.
