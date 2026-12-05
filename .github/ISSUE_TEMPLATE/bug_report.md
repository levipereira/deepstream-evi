---
name: Bug report
about: Something does not work as documented
labels: bug
---

**What happened**

**What you expected**

**How to reproduce**
Pipeline (`gst-launch-1.0` line or code), the `nvdsevigate` configuration
file, and the properties set on `nvdsevigate` and `nvdseviungate`.

**Environment**
- Adaptive EVI version or commit:
- DeepStream version and container image:
- GPU and driver:
- Stream muxer (legacy or new), number of sources, batch size:
- Primary detector (`nvinfer` or `nvinferserver`, model, static or dynamic batch):
- Tracker, if any:

**Statistics and logs**
The `stats` property of both elements at the time of the problem, and the
output with `GST_DEBUG=nvdsevigate:6,nvdseviungate:6` if you can share it.
