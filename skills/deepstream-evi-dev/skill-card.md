## Description: <br>
Development skill for the Adaptive EVI (Efficient Video Inference) DeepStream plugin: rules, workflow and conventions for changing its C++/CUDA GStreamer element, change detector, state machine, metadata, build and tests. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
Levi Pereira <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and coding agents contributing to the deepstream-evi repository, or writing a DeepStream GStreamer plugin in C++/CUDA that follows the SDK conventions. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** No <br>
**Credential Type(s):** None <br>

Building and testing require Docker with the NVIDIA Container Toolkit, an NVIDIA GPU and a DeepStream 9.x development image. <br>

## Known Risks and Mitigations: <br>
Risk: The DeepStream behaviour recorded in the references was read from the 9.2 source and can change between releases. <br>
Mitigation: Re-check the cited code before relying on it, and run the unit and pipeline tests in each supported container. <br>

## Reference(s): <br>
- [Plugin conventions](references/plugin_conventions.md) <br>
- [DeepStream behaviour the design rests on](references/deepstream_facts.md) <br>

## Signature: <br>
This skill is not signed. NVIDIA skills ship a `skill.oms.sig` bundle signed by NVIDIA; that signature cannot be produced for a third-party skill. <br>
