# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This project is released under GPL-3.0.

## [Unreleased]

### Removed

- Two-stage sampling. The low-resolution first pass, the latent lift and the short full-resolution refinement doubled every segment's graph and made a long render's cost and failure modes hard to reason about, for a result that sampling at the target size directly already reaches. The planner no longer shows the enable switch, the upscaler dropdown, the refinement-step count or the sharpness tier, and saved timelines that still carry `secondPass*` simply keep those keys as inert data. `MiniMaxH3FiniteLowResPlan` is gone; `MiniMaxH3LatentLift` stays, because it is a standalone node rather than part of the retired loop.

### Fixed

- A reference video set to the boundary mode silenced the render. That mode pins the first and last frame and nothing else, and the editor already marks such a clip `hasAudio: false` when it builds the guide pieces, but the backend judged audio from the raw clip fields. With the video-audio track switch off, `_finite_video_audio_muted` saw "a reference video exists and the switch is off" and forced a digitally silent 44.1 kHz track; with the switch on, the clip's own soundtrack was locked into the AV latent and, because a boundary clip is usually far shorter than the generation range, padded with silence for the rest of the render. One shared rule (`_clip_carries_sound`) now keeps boundary clips out of every audio path - lock, mute, mix, and the paired `<Audio N>` reference list - so H3 generates the audio itself, while `guide` and `edit` clips keep their existing behaviour.
- A spilled segment video had no audio track. The archive node saved the decoded frames with `VideoComponents(images=...)` and kept the waveform only in the loop state for assembly, so every `segment_NNN.mp4` was a silent preview and, worse, a silent rescue: a render that died at segment 60 could be joined back into a picture with no sound even though every segment's audio had been decoded. Each segment is now saved with the slice of the accumulated waveform that matches the frames it holds. Final assembly passes the complete waveform, and `VideoFromList` ignores per-file audio whenever `complete_audio` is set, so the soundtrack is still muxed once. Locked-soundtrack and muted plans keep video-only segments, because their audio is not generated per segment.
- A long plan appeared to hang before the first segment. Every expanded archive node carried the whole finite plan as a literal input, so ComfyUI's input-signature cache key inlined the plan once per segment, and once the archive state was chained through the continuation node every segment's signature also included all of its ancestors' copies. A 79-window plan meant hashing the plan ~3000 times inside `to_hashable`: one core pinned for minutes, host memory climbing past 20 GB, no log line and no GPU use, and a cancel that took two minutes to be noticed. The archive reads the plan from the loop state it already receives, so the plan is a literal only on the initialize node and the signature stays linear: a 79-window plan now reaches segment 1 in about 24 seconds.
- Output Mode `video` now writes one segment before the next one is sampled. The expanded graph chained the loop through the sampled latent only, so the archive chain - initialize, archive, finish - hung off the final output node as a separate branch that depended on nothing else. ComfyUI was therefore free to run the whole sampling chain first: a 79-segment render had finished four segments while `segment_video_initialize` had still never executed and the spill folder did not exist, which is the opposite of the crash-resilience the mode is for. The continuation node takes an optional loop state, and video mode wires the previous archive's state into it, so segment N cannot be denoised before segment N-1 is decoded, encoded and on disk. A mismatch between the state's iteration and the segment also raises instead of silently producing a seam from the wrong window.
- Assembling the finished video is a single allocation, so a plan whose finished batch exceeded host RAM was answered by the OOM reaper *after* the last segment had already been sampled - no exception, no message, and a run key that died with the process. `merge_images` now sizes the batch first: it assembles as float16 when only that fits, and otherwise raises a `MemoryError` that leaves the spill on disk and names the rescue command. A 11446-frame 1280x736 plan needs 129 GiB as float32 and 64 GiB as float16, which is what a 94 GiB host was being asked for.
- The sampler reports that frame budget before the first segment, instead of letting the operator find out at the end of a long render.
- The first GEN window can be dragged. It had no predecessor, so the chain editor forced its start frame back to zero and a single-window plan could not be moved at all. Dragging it now slides the whole plan along the timeline, the backend accepts a first window that starts after zero (reference clips are sampled from that offset), and the render still contains only the plan's own frames instead of prefixing the empty gap. Trimming the head keeps the seam shared with the next window and quantizes the length to 5 + 17*n, so the chain below cannot overtake the new start.
- A press anywhere inside a GEN window now grabs that window. The windows are transparent so clips stay clickable, which meant only the 18px label strip could start a drag and a press in the middle moved the playhead instead.

### Added

- Add an `Output Mode` switch to the finite segment sampler. `video` (the new default) encodes each segment to mp4 as soon as it is decoded and joins the files, so peak host memory no longer scales with the render length and assembly cannot be OOM-killed; `frames` keeps the previous single `IMAGE` batch for downstream processing, and `auto` picks `video` only when the merged batch would be refused. The node gained a fifth `VIDEO` output, and the all-in-one example workflow now wires `Final Video` straight into `SaveVideo`.
- The video-mode staging folder also moved out of `temp/` to `user/minimax_h3_segment_videos`, for the same reason as the frame spill: ComfyUI wipes `temp/` on every start, which is when a crashed render needs its encoded segments. `H3_SEGMENT_VIDEO_DIR` can move it to a larger disk.
- `tools/rescue_segments.py` now recognises both spill shapes: `segment_*.mp4` is joined with a stream copy (no re-encode, no memory), `segment_*.pt` is still encoded one segment at a time.
- Add `tools/rescue_segments.py`, which encodes a spilled segment directory straight to mp4 one segment at a time, so a render that cannot be assembled in RAM still yields a finished (silent) file without re-sampling.
- Add `segment_store.adopt()` so a fresh process can re-register a spill directory left behind by a crash, when the run key only ever existed in the dead process.
- Move the segment spill from `temp/minimax_h3_finite_segments` to `user/minimax_h3_finite_segments`. Every ComfyUI start `shutil.rmtree`s the entire temp tree, which deleted exactly the frames a crashed render needed; `H3_SEGMENT_STORE_DIR` can point the spill at a larger disk.
- Raise the timeline segment ceiling from 64 to 9999 in both the planner UI and the backend compile step. Each window is sampled and spilled on its own, so the count costs time and disk rather than memory.
- Add independent per-video reference width and height controls. Values are aligned to H3's 32-pixel grid and flow through reference-video and Guide decoding without changing the generated-video canvas.
- Add a low-memory finite segment VIDEO sampler that encodes each decoded segment to ComfyUI's temporary directory and joins encoded sources without retaining the full RGB timeline. It saves no latent checkpoints and cleans temporary spill files.
- Add a matching all-in-one low-memory example workflow that connects the sampler's `VIDEO` output directly to `SaveVideo`.
- Add local configuration-only and complete-media preset folders, a preset browser/loader node, an export node accepting either Material Plan or Segment Plan, and an editable preset-import input on Material Planner.
- Persist an executed preset back into the Material Planner UI so imported materials, segment timing, prompts, and assignments remain editable after disconnecting the loader.
- Add a native ComfyUI `Start Loop` / `End Loop` workflow path with public nodes for loop-state initialization, per-iteration segment selection, continuation preparation, overlap-aware accumulation, and final output resolution.
- Add two-stage segment sampling built on a learned MiniMax H3 2D latent upscaler: a complete low-resolution pass, a latent-space lift through `MiniMaxH3LatentLift`, and a short full-resolution refinement pass. The Material Planner exposes the toggle, checkpoint selector, refinement step count and sharpness tier; presets keep the portable settings and drop the machine-specific model filename.

### Changed

- New video uploads default to Editable Reference. Remove the Material Planner's Global Prompt textarea in favor of the per-segment prompt editors while retaining old serialized prompt data for workflow compatibility.
- Make the H3 Plan Encoder visible for explicit native Loop workflow construction.
- Keep the original Finite Segment Sampler as a backward-compatible one-node workflow path.

### Removed

- Remove two-stage (SelfLift progressive-resolution) sampling entirely: the bundled `selflift_runtime` package, the `MiniMaxH3TimelineSelfLiftSampler` node, the `selflift_runtime` dependency in the finite and low-memory samplers, the SelfLift mask branch in Drift-Control, and the `configure_selflift_stage` hook.
- Remove the Material Planner's SelfLift two-stage toggle wiring: the SelfLift upscaler selector and high-resolution step control, their SelfLift-specific translations, the preset `sampling` metadata, and the `Use Two-Stage Sampling` / `Two-Stage Model` / `High-Resolution Steps` outputs on **Select Loop Segment**. Two-stage sampling itself is now provided by the learned 2D latent upscaler path listed above.
- Older workflows and presets that still carry `secondPass`, `secondPassModel`, and `secondPassHighSteps` keep working: those fields now drive the new two-stage path, and an unavailable checkpoint name falls back to an installed 2D upscaler.

### Fixed

- Default the two-stage refinement pass to 75% denoise instead of a fixed four steps. Measured on an AMD R9700, a refinement denoise of 0.50 leaves the per-frame exposure flickering (brightness standard deviation 0.055-0.108 across a clip) because the short second pass only nudges the lifted latent and never corrects the upscaler's brightness flattening; 0.67 and above is stable (0.0016-0.0040). The planner's refinement count now derives from the schedule as `round(steps * 0.75)` and the frontend default moves from 4 to 6 steps.
- Clamp an explicitly requested refinement step count that exceeds the Basic Scheduler's step count instead of failing the run, since the planner cannot see what the scheduler emits.
- Keep the nested AV latent on a single device across the latent lift. ComfyUI hands sampled latents to the next node on CPU while the upscaler runs on the compute device, which left the lifted video stream on CUDA and the audio stream on CPU and made `SamplerCustomAdvanced` fail with `Expected all tensors to be on the same device`. `lift_video` now returns to the caller's device and `MiniMaxH3LatentLift` re-unifies both streams.
- Reject latent-upscaler checkpoints that are not installed instead of guessing from the filename, so a preset that names a missing or 3D checkpoint fails at planning time instead of deep inside the refinement pass.
- Keep uploaded image/audio removal controls above thumbnails and drag surfaces so their delete buttons remain clickable.
- Reset the active segment before applying imported preset widget values, allowing repeated imports when the next preset has fewer segments than the previous one.
- Stop long-video assembly from growing quadratically. Every segment used to return `cat(previous_segments, this_segment)`, and ComfyUI keeps every node output until the prompt ends, so a plan with N segments pinned N·(N+1)/2 frame batches in host RAM: a four-window 1280x720 render held about 20 GB of superseded merged batches plus a redundant 8 GB clone, and longer plans ended in an out-of-memory kill on the last windows. `MiniMaxH3FiniteSegmentCollect` now decodes one segment, drops its opening overlap and writes the frames to `ComfyUI/temp/minimax_h3_finite_segments/<run>/` in float16; `MiniMaxH3FiniteSegmentCombine` assembles them once into a preallocated batch and trims it to the source duration. Peak host memory is now roughly one copy of the finished video plus one segment instead of quadratic growth, and the same store replaces the growing merged batch in the native Loop path (`MiniMaxH3FiniteLoopAccumulate` now reports its own iteration's frames, `MiniMaxH3FiniteLoopOutput` assembles). `H3_MERGED_FP16=1` keeps the finished frames in float16 (halves retained bytes; blind-tested, no perceivable difference) and `H3_SEGMENT_STORE_FP32=1` disables the float16 spill.
- The overlap removal, decode and audio head trim moved from `MiniMaxH3FiniteSegmentFinalize` into the new internal nodes, and the old finalizer is removed.

## [0.8.0] - 2026-09-17

### Added

- Bundle the MiniMax H3 progressive-resolution runtime so two-stage segmented generation works without a separate `comfyui-SelfLift` installation.
- Support locked-audio long-video digital humans through the native AV mask/sigma path while preserving low- and high-resolution continuation state between segments.
- Add Material Planner controls for enabling two-stage sampling, selecting any checkpoint from `models/latent_upscale_models`, and choosing the number of high-resolution steps.

### Changed

- In both one-stage and two-stage reference-video generation, enabling Video Original Audio now promotes the edited soundtrack to the locked native AV path: every segment receives the exact timeline slice with a zero audio denoise mask, and final output uses the continuous original waveform. Disabling it fixes the AV audio stream and final master to silence instead of asking H3 to generate replacement sound; an explicitly uploaded locked audio asset still takes priority.
- Reduce routine two-stage timing, memory, upscaler, and tiling messages to debug logging.
- Give the retained side of a learned 3D latent lift real low-resolution predecessor context, eliminating the fixed dark/bright pulse at a trimmed segment boundary without restoring a high-resolution latent paste.
- Preserve both native low-resolution tails and final high-resolution Drift-Control anchors across every segmented generation mode, including text, image, audio, image-plus-audio, reference video, and digital-human workflows.

### Fixed

- Eliminate progressive blur, white flashes, and visible joins at two-stage long-video boundaries by applying continuation consistently at both resolution stages.
- Keep locked digital-human audio on the native AV mask/sigma path through both SelfLift stages and restore one continuous original waveform during final assembly.
- Preserve the PR #9 DOM-widget host width pin while integrating the two-stage Material Planner UI.

## [0.7.0] - 2026-09-15

### Added

- Add a compact all-in-one workflow covering material-free T2V, image/audio reference generation, editable-video reference, character replacement, motion transfer, digital humans, and manually segmented long-form generation.
- Support user-authored GEN windows, global or per-segment prompts, per-segment media assignments, seam overlap calculation, and final tail trimming directly in Material Planner plans.
- Add locked-original-audio generation for long-form digital humans and singing avatars. Source audio is sliced per segment, injected through the native AV-latent mask/sigma path for lip-sync guidance, and restored unchanged during final assembly.
- Remove global upload-count limits from the standalone image and audio libraries. Each generated segment continues to enforce MiniMax H3's native maximum of 9 reference images and 3 reference audio clips.

### Changed

- Simplify the primary long-video architecture to Material Planner → Finite Segment Sampling. Remove Long Reference Auto Segmentation, keep all segment boundaries user-authored, and hide Plan Encoder from the new-node menu while retaining it for internal expanded graphs and legacy workflows.
- Consolidate the shipped examples to the all-in-one workflow and the Omni prompt-generation workflow, and rewrite both READMEs around these two entry points.
- Make adaptive Drift-Control the only finite-segment video continuation path and remove the public continuation-mode selector. The mask derives its temporal prefix from the H3-aligned overlap selected by the user, preserves up to four clean-boundary taper steps, and follows the connected external sigma schedule, including accelerated 4-step and 8-step configurations. Continued audio uses Soft AV: its final eight latent ticks follow a half-cosine release, and assembly gives the incoming segment ownership of the same aligned overlap so the transition reaches the final soundtrack.
- Use English as the base language for node definitions, tooltips, status messages, and the custom timeline UI. Add official ComfyUI `locales/en` and `locales/zh` resources; the dynamic timeline follows the active ComfyUI locale and safely falls back to English.
- Simplify finite-segment sampling by removing the per-segment seed-increment and Guide-mask switches. Every segment now reuses the same seed.

### Fixed

- Merge community Pull Request #9 to keep the timeline DOM-widget host width pinned to the current node width after ComfyUI frontend layout passes.

### Security

- Replace the plugin-owned network-reachable chunk writer with ComfyUI's official `/upload/image` endpoint and keep all timeline uploads in a fixed input subfolder.
- Restrict media inspection and preview generation to direct Timeline Director uploads, change both helpers to POST, and add file-size, duration, dimension, concurrency, timeout, and proxy-cache limits.
- Keep detailed decoder/FFmpeg failures in server logs while returning only bounded public errors to browser clients.

## [0.6.0] - 2026-09-01

### Added

- Add optional `提示词序号` input to the material planner for per-segment image/audio selection.
- Add an explicit segment-count setup flow and drag-and-drop per-segment material boards; Picture/Audio ordinals restart from 1 inside every segment.
- Add a Chinese Agent specification for writing parseable finite-segment prompts.

### Compatibility

- Existing workflows with no prompt-index connection or a segment count of 0 continue to use the complete reference library.

### Fixed

- Restore full timeline editing under Nodes 2.0: timeline presses are captured before canvas gestures, active pointers remain captured outside the node, video clips explicitly select their host node, and the cyan generation range now has a full-width move rail plus in-bounds resize handles.
- Allow an empty material plan to run as native MiniMax H3 text-to-video instead of raising “no reference materials”. Empty plans now tokenize only the prompt, create the normal empty AV latent, and skip the Guide dependency entirely.
- Keep timeline dragging and preview playback responsive in Nodes 2.0 by updating only the active clip, generation range, playhead, snap guide, and paired audio geometry during animation frames; the expensive timeline/media DOM rebuild now happens once after drag release.
- Stop the cyan generation-range overlay from stealing pointer input from overlapping video clips. Video bodies and trim handles remain directly draggable, while the `GEN` grip, cyan edge handles, and empty cyan area move or resize the generation range.
- Remove stale invisible DOM hit areas after node resizing or segment-panel contraction: the director now measures natural content height, shrinks as well as grows, and leaves unused DOM-widget space transparent to ComfyUI canvas pointer events.
- Keep the hidden `timeline_data` multiline widget hidden after ComfyUI recreates or resets its DOM wrapper during resize/configure. Its real `.dom-widget` host is now collapsed to zero and cannot intercept canvas drags.
- Allow independent image/audio cards to be copied into per-prompt segment bins while retaining move-based reordering inside the source library. This fixes drag-over highlighting followed by a cancelled drop.
- Lay out multiple image/audio cards horizontally inside each per-prompt segment bin.
- Keep the custom director DOM host at its measured content height and retain a stable node-chrome allowance, preventing Nodes 2.0 from shrinking the node to half-height after selection or resize.

### Changed

- Split the finite long-video path into a pure `MiniMax H3 有限分段展开` planning node and a separate `MiniMax H3 有限分段采样` graph-expansion node. Sampler, scheduler, model, CLIP, and VAEs are no longer inputs of the planning node.

### Removed

- Remove the old generic-loop helper nodes, Loop-dependent workflows/tests/docs, and the ComfyUI PR #15923 runtime dependency.

### Experimental

- Add plugin-owned finite planning and sampling for known segment counts. It performs per-segment selection/encoding/sampling, direct AV-latent continuation, linear temporal masking, overlap removal, and ordered image/audio assembly.
- Add `MiniMax时间线插件内置有限分段工作流.json`, using standard sampler/scheduler/video nodes around the two finite nodes.
- Verify the finite path end to end at 512x288: two 56-frame segments with a 22-frame overlap produced exactly 90 frames at 24 fps with audio.
- Add a dynamic 0→1 linear temporal noise mask to latent-loop continuation. The mask length follows the aligned overlap frames, directly places the previous sampled AV-latent tail at the next segment's opening, and progressively releases video/audio denoising toward the end of the overlap.
- Add an opt-in `MiniMax H3 Direct Latent Guide` node for controlled continuation tests that reuse a sampled H3 video-latent tail without an RGB decode/encode round trip.
- Add an objective video-difference node and a reproducible API workflow comparing native RGB Guide, direct latent Guide, and a single VAE round trip. Production planner, encoder, and compatibility-director behavior is unchanged.

## [0.4.1] - 2026-08-27

### Fixed

- Keep the director DOM fully inside the node after manual width/height resizing by measuring wrapped content, accounting for ComfyUI DOM-widget chrome, and automatically enforcing the resulting minimum node height.
- Allow narrow layouts to wrap settings and inspector controls as complete fields instead of squeezing Chinese labels into vertical characters.

## [0.4.0] - 2026-08-27

### Added

- Split workflow architecture with `MiniMax H3 Material Planner` and `MiniMax H3 Plan Encoder`, removing the dependency cycle when timeline media is inspected by `MiniMax-H3 Prompt Rewriter Omni`.
- Compact `MINIMAX_H3_OMNI_MEDIA_BUNDLE` connection that carries exact Picture, Video, standalone Audio, and paired video-soundtrack order through one socket.
- `MiniMax H3 Omni Media-Bundle Prompt Bridge`, which calls the installed Prompt Rewriter Omni backend and returns only `rewritten_prompt`.

### Changed

- Material Planner outputs were reduced from 23 sockets to two: the H3 plan and the ordered Omni media bundle.
- Every reference video is now strictly cropped to its intersection with the cyan generation range. Outside source frames no longer enter prompt rewriting, H3 video-reference encoding, or per-clip Guides.
- Intersecting videos are numbered left-to-right on the timeline, and the same interval plan is shared by the Omni bridge and final H3 encoder.
- The original monolithic Timeline Director remains available as a backward-compatible node.

### Documentation

- Added a Chinese operational guide for video-generation agents covering long-video segmentation, fixed-Guide overlap, H3 prompt alignment, audio continuity, reference ordering, and deduplicated assembly.
- Added three lightweight example workflows for the compatibility timeline, split planner/encoder, and Prompt Rewriter Omni pipeline.
- Reworked the Chinese and English READMEs into a shorter quick-start guide with compressed workflow screenshots, explicit Prompt Rewriter dependency information, and project credits.

## [0.3.2] - 2026-08-27

### Added

- Video, image, and audio picker buttons now support selecting and importing multiple files in one operation.

### Fixed

- Mouse-wheel events over the director DOM are forwarded to the ComfyUI canvas so canvas zoom continues to work under the cursor.
- Reduced the director DOM widget height from 750 to its 674-pixel content height and removed the forced oversized node height.

## [0.3.1] - 2026-08-26

### Added

- Drop image, audio, and video files directly anywhere inside the director widget to upload them to the correct media collection.
- A full-widget drop overlay provides clear visual feedback during external file dragging.

### Fixed

- External file drops are captured inside the director and prevented from reaching ComfyUI's canvas handlers, avoiding unwanted Load Image nodes or embedded-workflow loading.

## [0.3.0] - 2026-08-26

### Added

- Per-clip video-purpose selector with `Fixed Guide`, `Editable Reference`, and `Boundary Only` modes.
- Editable-reference mode for character, clothing, and style replacement: the selected overlap becomes `<Video N>` without any hard guide.
- Boundary-only mode keeps the overlap as `<Video N>` while anchoring only its first and last frames.
- Drag-and-drop reordering for standalone image and audio bins; prompt ordinals and backend `ref_image_N` / `ref_audio_N` inputs update immediately.

### Compatibility

- Existing workflows and newly uploaded clips default to `Fixed Guide`, preserving the 0.2 behavior until the user explicitly changes a clip mode.

## [0.2.0] - 2026-08-26

### Added

- Native `MiniMaxH3AddGuide` integration for fixed image, video-clip, and optional soundtrack guides at generated-frame positions.
- Timeline visualization of legal fixed-guide frame counts.

### Changed

- Video overlap inside the cyan range is now hard-anchored as a guide; only source context outside crossed edges becomes an ordinary `<Video N>` reference.
- Empty gaps now anchor the nearest left/right stills at the generated first/last frame without consuming `<Picture>` slots.
- Multi-frame guides follow H3's official `5 + 17n` constraint; legal batches plus single-frame guides preserve every source frame (24 frames become `22 + 1 + 1`).
- Long fixed overlaps are decoded in bounded 15-second windows at the node canvas resolution to avoid materializing an oversized source-frame tensor.

## [0.1.1] - 2026-08-24

### Added

- Global video-soundtrack reference toggle on the original-audio track. Disabling it keeps video references active while omitting `ref_video_audio_N` inputs.

### Fixed

- Do not create automatic boundary frames when the cyan selection fully contains a reference video or exactly matches its edges.
- Keep the front-end reference-label preview consistent with the backend boundary-frame rules.

## [0.1.0] - 2026-08-23

### Added

- Editable multi-video reference timeline for MiniMax H3 Ref2VA.
- Bound original-audio waveform track for uploaded videos.
- Clip move, trim, split, delete, and precision editing controls.
- Draggable red playhead with low-resolution proxy monitoring.
- Cached `480×270 / 12fps` silent preview proxies.
- Cyan generation range with move, resize, snapping, and gap matching.
- Bidirectional synchronization between the cyan range and `generation_seconds`.
- Partial-overlap reference extraction with paired soundtrack timing.
- Automatic selection-edge boundary frames and empty-gap bridging.
- Standalone reference image and audio bins with independent numbering from 1.
- H3 presentation ordering that keeps independent media labels stable.
- Reference-media resizing to the node output canvas during decoding.
- Chunked media upload endpoints.
- `视频原声合并` timeline-mixed audio output.
- `独立音频合并` concatenated standalone-audio output.
- Workflow JSON persistence, example workflow, and media smoke tests.
- English and Simplified Chinese documentation.
