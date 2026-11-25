"""Structure smoke test for pure finite planning plus finite sampling."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
from aiohttp import web
from server import PromptServer


def _load_package(plugin_dir: Path):
    if not hasattr(PromptServer, "instance"):
        PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    package_name = "minimax_h3_finite_smoke"
    spec = importlib.util.spec_from_file_location(
        package_name, plugin_dir / "__init__.py",
        submodule_search_locations=[str(plugin_dir)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.minimax_h3_finite_segments"]


def _plan():
    return {
        "type": "MINIMAX_H3_TIMELINE_PLAN", "version": 1,
        "width": 640, "height": 352, "generation_seconds": 8.0, "length": 192,
        "prompt_index": None, "segment_count": 3,
        "timeline": {
            "selection": {"start": 0.0, "duration": 8.0}, "clips": [],
            "images": [{"id": "p1", "file": "one.png"}, {"id": "p2", "file": "two.png"}],
            "audios": [{"id": "a1", "file": "one.wav"}, {"id": "a2", "file": "two.wav"}],
            "segmentConfig": {
                "count": 3,
                "segments": [
                    {"images": ["p1", "p2"], "audios": ["a1"]},
                    {"images": ["p2"], "audios": ["a2"]},
                    {"images": ["p1"], "audios": []},
                ],
            },
        },
    }


def _prompt(label: str):
    return (
        "integrated_multimodal_description:\n"
        f"[Shot 1] {label}.\n"
        "overall_soundscape:\nRoom.\nnon_diegetic_music:\nNone."
    )


def main():
    finite = _load_package(Path(__file__).resolve().parents[1])

    # Dragging the first GEN window slides the whole plan.  The backend accepts a
    # first window that starts after zero, samples references from that offset,
    # and still renders only the plan's own span instead of prefixing the gap.
    offset_plan = _plan()
    offset_plan["timeline"]["segmentConfig"] = {
        "count": 2, "mode": "timeline",
        "segments": [
            {"startFrame": 48, "endFrame": 240, "prompt": _prompt("One")},
            {"startFrame": 218, "endFrame": 410, "prompt": _prompt("Two")},
        ],
    }
    offset_finite = finite._prepare_timeline_segments(offset_plan)
    assert offset_finite["segment_plans"][0]["timeline"]["selection"] == {
        "start": 2.0, "duration": 8.0,
    }
    assert offset_finite["segment_overlaps"] == [0, 22]
    assert offset_finite["target_output_frames"] == 410 - 48

    # The window count is a planning decision: each segment is sampled and
    # spilled on its own, so the backend must accept far more than the old
    # arbitrary 64-window ceiling.
    wide_length = 175
    wide_plan = _plan()
    wide_plan["timeline"]["segmentConfig"] = {
        "count": 200, "mode": "timeline",
        "segments": [
            {"startFrame": index * wide_length, "endFrame": (index + 1) * wide_length,
             "prompt": _prompt(f"Wide {index + 1}")}
            for index in range(200)
        ],
    }
    wide_finite = finite._prepare_timeline_segments(wide_plan)
    assert wide_finite["segment_count"] == 200, wide_finite["segment_count"]
    assert wide_finite["target_output_frames"] == 200 * wide_length

    # The pre-flight budget check only reports; it must never raise on a plan
    # whose finished batch cannot fit in RAM.
    finite._warn_batch_budget(wide_finite, wide_finite["target_output_frames"])
    finite._warn_batch_budget(wide_finite, 48)
    finite._warn_batch_budget({"segment_plans": [{"width": 1280, "height": 736}]}, 0)

    # Enabling an embedded reference-video soundtrack turns it into the same
    # zero-denoise/final-master path used by explicit locked audio. Disabling
    # video audio fixes every segment to silence instead of asking H3 for sound.
    video_plan = _plan()
    video_plan["timeline"]["videoAudioEnabled"] = True
    video_plan["timeline"]["videoClips"] = [{
        "id": "v1", "file": "reference.mp4", "start": 0.0,
        "trimStart": 1.25, "duration": 8.0, "hasAudio": True,
    }]
    video_finite = {
        "type": "minimax_h3_finite_segment_plan", "version": 4,
        "mode": "single_segment", "source_plan": video_plan,
        "segment_count": 1, "segment_plans": [video_plan],
        "prompts": [_prompt("Video")],
        "overlap_frames": 0, "segment_overlaps": [0],
        "segment_lengths": [192], "target_output_frames": 192,
    }
    automatic_video_lock = finite._finite_locked_audio_asset(video_finite)
    assert automatic_video_lock["lockKind"] == "timeline_video_audio"
    one_pass_video_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=video_finite, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="frames",
    )
    one_pass_video_types = [
        node["class_type"] for node in one_pass_video_output.expand.values()
    ]
    assert "SamplerCustomAdvanced" in one_pass_video_types
    assert "MiniMaxH3LockedAudioSlice" in one_pass_video_types
    assert "MiniMaxH3LockAudioLatent" in one_pass_video_types
    assert "MiniMaxH3LockedAudioMaster" in one_pass_video_types
    assert "AudioConcat" not in one_pass_video_types
    video_plan["timeline"]["videoAudioEnabled"] = False
    assert finite._finite_locked_audio_asset(video_finite) is None
    assert finite._finite_video_audio_muted(video_finite) is True
    muted_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=video_finite, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="frames",
    )
    muted_types = [node["class_type"] for node in muted_output.expand.values()]
    assert "MiniMaxH3SilentAudioSlice" in muted_types
    assert "MiniMaxH3LockAudioLatent" in muted_types
    assert "MiniMaxH3SilentAudioMaster" in muted_types
    assert "AudioConcat" not in muted_types
    assert "final output is silent" in muted_output[3]

    video_plan["timeline"]["videoAudioEnabled"] = True
    assert finite._finite_video_audio_muted(video_finite) is False

    # Retired two-stage fields may survive in older workflows; they must be
    # ignored rather than routed into a missing sampler node.
    legacy_finite = dict(video_finite, second_pass=True)
    legacy_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=legacy_finite, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="frames",
    )
    legacy_types = {node["class_type"] for node in legacy_output.expand.values()}
    assert "SamplerCustomAdvanced" in legacy_types
    assert "MiniMaxH3TimelineSelfLiftSampler" not in legacy_types
    assert "MiniMaxH3LockedAudioSlice" in legacy_types
    assert "MiniMaxH3LockAudioLatent" in legacy_types
    assert "MiniMaxH3LockedAudioMaster" in legacy_types
    assert "AudioConcat" not in legacy_types
    assert "exact edited timeline waveform" in legacy_output[3]

    planner_schema = finite.MiniMaxH3FiniteSegmentExpansion.define_schema()
    sampler_schema = finite.MiniMaxH3FiniteSegmentSampler.define_schema()
    planner_inputs = {item.id for item in planner_schema.inputs}
    assert not planner_inputs.intersection({"model", "clip", "vae", "audio_vae", "sampler", "sigmas", "seed"})
    assert sampler_schema.enable_expand is True
    sampler_input_ids = {item.id for item in sampler_schema.inputs}
    assert "increment_seed" not in sampler_input_ids
    assert "gradient_temporal_mask" not in sampler_input_ids
    assert "continuation_mode" not in sampler_input_ids
    # One sampler serves both output shapes: the mode decides whether the
    # segments become one IMAGE batch or a joined VIDEO. Video is the default,
    # because assembly is the step that can be OOM-killed after sampling.
    mode_input = next(item for item in sampler_schema.inputs if item.id == "output_mode")
    assert mode_input.options == ["video", "auto", "frames"], mode_input.options
    assert mode_input.default == "video", mode_input.default
    assert [item.get_io_type() for item in sampler_schema.outputs] == [
        "LATENT", "IMAGE", "AUDIO", "STRING", "VIDEO",
    ]

    prompts = "\n--- SEGMENT ---\n".join(
        [_prompt("First"), _prompt("Second"), _prompt("Third")]
    )
    planned = finite.MiniMaxH3FiniteSegmentExpansion.execute(
        plan=_plan(), segment_prompts=prompts, segment_count=3,
        overlap_frames=48, inject_continuity_instruction=True,
    )
    finite_plan = planned[0]
    assert planned[1] == 39
    assert "performs no sampling" in planned[2]
    assert "carried latent continuation" not in finite_plan["prompts"][0]
    assert "carried latent continuation" in finite_plan["prompts"][1]

    output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=finite_plan, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="frames",
    )
    graph = output.expand
    by_type = {}
    for node_id, node in graph.items():
        by_type.setdefault(node["class_type"], []).append((node_id, node["inputs"]))
    assert len(by_type["MiniMaxH3TimelineEncoder"]) == 3
    assert len(by_type["MiniMaxH3FiniteLatentContinuation"]) == 3
    assert len(by_type["SamplerCustomAdvanced"]) == 3
    # Segments are decoded and stored one at a time; only the final assembly
    # holds the whole timeline, and no node re-concatenates the previous ones.
    assert len(by_type["MiniMaxH3FiniteSegmentCollect"]) == 3
    assert len(by_type["MiniMaxH3FiniteSegmentCombine"]) == 1
    assert "VAEDecode" not in by_type
    assert "ImageBatch" not in by_type
    assert len(by_type["AudioConcat"]) == 2

    encoders = sorted(by_type["MiniMaxH3TimelineEncoder"])
    assert [node[1]["plan"]["prompt_index"] for node in encoders] == [1, 2, 3]
    assert [len(node[1]["plan"]["timeline"]["images"]) for node in encoders] == [2, 1, 1]
    assert [len(node[1]["plan"]["timeline"]["audios"]) for node in encoders] == [1, 1, 0]
    noises = sorted(by_type["RandomNoise"])
    assert [node[1]["noise_seed"] for node in noises] == [100, 100, 100]
    continuations = sorted(by_type["MiniMaxH3FiniteLatentContinuation"])
    assert "previous_latent" not in continuations[0][1]
    assert "previous_latent" in continuations[1][1]
    assert all("gradient_temporal_mask" not in item[1] for item in continuations)
    assert all("continuation_mode" not in item[1] for item in continuations)
    collectors = sorted(by_type["MiniMaxH3FiniteSegmentCollect"])
    assert [item[1]["iteration"] for item in collectors] == [0, 1, 2]
    assert all(item[1]["trim_audio_head"] is False for item in collectors)
    assert all("accumulated_images" not in item[1] for item in collectors)
    store_keys = {item[1]["store_key"] for item in collectors}
    assert len(store_keys) == 1 and store_keys != {""}
    assembled = by_type["MiniMaxH3FiniteSegmentCombine"][0][1]
    assert assembled["store_key"] in store_keys
    assert len(by_type["MiniMaxH3FiniteAudioTrimTail"]) == 2
    assert "Drift-Control AV 39-frame" in output[3]
    assert "Soft AV half-cosine release" in output[3]
    assert "all segments use seed 100" in output[3]
    assert all(
        node["class_type"] not in {
            "Loop", "LoopVariable", "CloseLoop", "MiniMaxH3LoopPromptSelector",
            "MiniMaxH3LoopLatentGuide", "MiniMaxH3LoopSegmentFinalize",
        }
        for node in graph.values()
    )

    # Output Mode video: the same sampling chain, but every segment is encoded
    # to mp4 as soon as it is decoded and the files are joined as VIDEO, so the
    # frame store and the whole-timeline merge disappear from the graph.
    video_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=finite_plan, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="video",
    )
    video_types = [node["class_type"] for node in video_output.expand.values()]
    assert video_types.count("MiniMaxH3SegmentVideoInitialize") == 1
    assert video_types.count("MiniMaxH3SegmentVideoArchive") == 3
    assert video_types.count("MiniMaxH3SegmentVideoOutput") == 1
    assert video_types.count("SamplerCustomAdvanced") == 3
    assert "MiniMaxH3FiniteSegmentCollect" not in video_types
    assert "MiniMaxH3FiniteSegmentCombine" not in video_types
    assert "VAEDecodeAudio" not in video_types
    assert "MiniMaxH3LockedAudioMaster" not in video_types
    assert video_output[4] is not None, "Final Video must carry the joined VIDEO"
    assert "Output Mode is video" in video_output[3]
    # The archive nodes form a state chain: the first one starts from the
    # initialize node, and each later one reads the state of its predecessor.
    graph_types = {
        node_id: node["class_type"] for node_id, node in video_output.expand.items()
    }
    archived_nodes = [
        node_id for node_id, kind in graph_types.items()
        if kind == "MiniMaxH3SegmentVideoArchive"
    ]
    predecessors = [
        video_output.expand[node_id]["inputs"]["state"][0] for node_id in archived_nodes
    ]
    assert len(set(predecessors)) == 3
    assert sorted(graph_types[item] for item in predecessors) == [
        "MiniMaxH3SegmentVideoArchive", "MiniMaxH3SegmentVideoArchive",
        "MiniMaxH3SegmentVideoInitialize",
    ]
    final_state = video_output.expand[
        next(node_id for node_id, kind in graph_types.items()
             if kind == "MiniMaxH3SegmentVideoOutput")
    ]["inputs"]["state"][0]
    assert graph_types[final_state] == "MiniMaxH3SegmentVideoArchive"

    # `auto` keeps merging frames whenever the finished batch fits, so an
    # untouched workflow behaves exactly as before.
    auto_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=finite_plan, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="auto",
    )
    auto_types = [node["class_type"] for node in auto_output.expand.values()]
    assert "MiniMaxH3FiniteSegmentCombine" in auto_types
    assert auto_output[4] is None
    # Omitting the mode must take the video road, because it is the default.
    default_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=finite_plan, sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match",
    )
    default_types = [node["class_type"] for node in default_output.expand.values()]
    assert "MiniMaxH3SegmentVideoOutput" in default_types
    assert "MiniMaxH3FiniteSegmentCombine" not in default_types
    # A plan whose merged batch cannot fit must fall over to video on its own.
    assert finite._frames_fit(finite_plan, 117) is True
    huge_plan = dict(finite_plan, segment_plans=[{"width": 3840, "height": 2160}])
    assert finite._frames_fit(huge_plan, 400_000) is False

    for steps in (8, 20):
        drift_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
            model=object(), clip=object(), vae=object(), audio_vae=object(),
            finite_plan=finite_plan, sampler=object(),
            sigmas=torch.linspace(1.0, 0.0, steps + 1),
            seed=100, continue_audio_latent=True, ref_image_size="match", output_mode="frames",
        )
        drift_continuations = [
            node["inputs"] for node in drift_output.expand.values()
            if node["class_type"] == "MiniMaxH3FiniteLatentContinuation"
        ]
        assert len(drift_continuations) == 3
        assert all("continuation_mode" not in item for item in drift_continuations)
        drift_collectors = [
            node["inputs"] for node in drift_output.expand.values()
            if node["class_type"] == "MiniMaxH3FiniteSegmentCollect"
        ]
        assert len(drift_collectors) == 3
        assert all(item["trim_audio_head"] is False for item in drift_collectors)
        assert sum(
            node["class_type"] == "MiniMaxH3FiniteAudioTrimTail"
            for node in drift_output.expand.values()
        ) == 2
        assert f"adapted to {steps} sampling steps" in drift_output[3]
        assert "Soft AV half-cosine release" in drift_output[3]

    short_planned = finite.MiniMaxH3FiniteSegmentExpansion.execute(
        plan=_plan(), segment_prompts=prompts, segment_count=3,
        overlap_frames=24, inject_continuity_instruction=True,
    )
    assert short_planned[1] == 22
    short_output = finite.MiniMaxH3FiniteSegmentSampler.execute(
        model=object(), clip=object(), vae=object(), audio_vae=object(),
        finite_plan=short_planned[0], sampler=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), seed=100,
        continue_audio_latent=True, ref_image_size="match", output_mode="frames",
    )
    assert "Drift-Control AV 22-frame" in short_output[3]
    assert all(
        node["inputs"]["overlap_frames"] == 22
        for node in short_output.expand.values()
        if node["class_type"] in {
            "MiniMaxH3FiniteLatentContinuation",
            "MiniMaxH3FiniteSegmentCollect",
            "MiniMaxH3FiniteAudioTrimTail",
        }
    )

    sample_rate = 16000
    accumulated = {
        "waveform": torch.arange(sample_rate * 4, dtype=torch.float32).reshape(1, 1, -1),
        "sample_rate": sample_rate,
    }
    tail_trimmed = finite.MiniMaxH3FiniteAudioTrimTail.execute(
        accumulated, overlap_frames=48,
    )[0]
    assert tail_trimmed["waveform"].shape[-1] == sample_rate * 4 - round(39 / 24 * sample_rate)

    # Segments are stored one at a time and assembled once. The opening overlap
    # of every segment after the first is dropped, and the previous segment owns
    # the shared frames, so nothing is duplicated in the finished timeline.
    class _FakeVae:
        def __init__(self, frames):
            self.frames = frames

        def decode(self, latent):
            return self.frames

    store_key = finite.segment_store.create()
    first_stored = finite.MiniMaxH3FiniteSegmentCollect.execute(
        sampled_latent={"samples": torch.zeros(1)}, vae=_FakeVae(torch.ones((12, 2, 2, 3))),
        store_key=store_key, iteration=0, overlap_frames=5, trim_audio_head=False,
        frame_budget=0,
    )
    second_stored = finite.MiniMaxH3FiniteSegmentCollect.execute(
        sampled_latent={"samples": torch.zeros(1)}, vae=_FakeVae(torch.full((12, 2, 2, 3), 2.0)),
        store_key=store_key, iteration=1, overlap_frames=5, trim_audio_head=False,
        frame_budget=0,
    )
    assert first_stored[0] == 12 and second_stored[0] == 7
    assert second_stored[1].shape[0] == 1  # single-frame guide for the next window
    assert finite.segment_store.frames(store_key) == 19
    joined = finite.MiniMaxH3FiniteSegmentCombine.execute(
        store_key=store_key, last_frame=second_stored[1], audio=accumulated, frame_count=0,
    )[0]
    assert joined.shape[0] == 19
    assert torch.all(joined[:12] == 1) and torch.all(joined[12:] == 2)

    images = torch.arange(1467, dtype=torch.float32).reshape(1467, 1, 1, 1)
    long_audio = {
        "waveform": torch.zeros((1, 2, sample_rate * 63)),
        "sample_rate": sample_rate,
    }
    exact_images, exact_audio = finite.MiniMaxH3FiniteOutputTrim.execute(
        images, long_audio, output_frames=1440,
    )[:2]
    assert exact_images.shape[0] == 1440
    assert exact_images[-1].item() == 1439
    assert exact_audio["waveform"].shape[-1] == sample_rate * 60

    # Native Start/End Loop integration exposes one segment at a time and
    # carries only the state required by the following iteration.
    loop_classes = {
        "MiniMaxH3FiniteLoopInitialize",
        "MiniMaxH3FiniteLoopSegment",
        "MiniMaxH3FiniteLoopPrepare",
        "MiniMaxH3FiniteLoopAccumulate",
        "MiniMaxH3FiniteLoopOutput",
    }
    assert loop_classes.issubset(sys.modules["minimax_h3_finite_smoke"].NODE_CLASS_MAPPINGS)
    loop_state, loop_count = finite.MiniMaxH3FiniteLoopInitialize.execute(finite_plan)
    assert loop_count == 3 and loop_state["next_iteration"] == 0
    selected = finite.MiniMaxH3FiniteLoopSegment.execute(finite_plan, 1)
    assert selected[1] == finite_plan["prompts"][1]
    assert selected[2] == 39

    prepared = finite.MiniMaxH3FiniteLoopPrepare.execute(
        finite_plan=finite_plan, loop_state=loop_state,
        segment_plan=finite._finite_plan_for_segment(finite_plan, 1),
        positive=object(), target_latent=object(), model=object(),
        sigmas=torch.linspace(1.0, 0.0, 5), vae=object(), audio_vae=object(),
        iteration_index=0, continue_audio_latent=True,
    )
    assert any(
        node["class_type"] == "MiniMaxH3FiniteLatentContinuation"
        for node in prepared.expand.values()
    )

    segment_images = torch.ones((60, 1, 1, 1), dtype=torch.float32)
    segment_audio = {
        "waveform": torch.zeros((1, 2, sample_rate * 3)),
        "sample_rate": sample_rate,
    }
    for index in range(3):
        loop_state, merged_loop_images, merged_loop_audio = finite.MiniMaxH3FiniteLoopAccumulate.execute(
            finite_plan=finite_plan, loop_state=loop_state,
            sampled_latent={"samples": torch.tensor(float(index))},
            images=segment_images * (index + 1), audio=segment_audio,
            iteration_index=index, continue_audio_latent=True,
        )
    assert loop_state["next_iteration"] == 3
    # The accumulator now reports the frames of its own iteration only; the
    # timeline is assembled once when the loop finishes.
    assert merged_loop_images.shape[0] == 60 - 39
    assert merged_loop_audio["waveform"].shape[-1] > 0
    assert finite.segment_store.frames(loop_state["store_key"]) == 60 + 2 * (60 - 39)
    final_loop = finite.MiniMaxH3FiniteLoopOutput.execute(loop_state)
    assert final_loop[1].shape[0] == 60 + 2 * (60 - 39)
    assert "Native ComfyUI Loop completed 3" in final_loop[3]

    # Two-stage sampling is a plain low-res pass -> latent lift -> refinement
    # pass, so the configuration checks must reject impossible schedules before
    # any checkpoint is touched. A refinement count at or above the schedule's
    # step count is clamped instead of rejected: the planner cannot see what the
    # Basic Scheduler emits, and failing the whole run would be worse.
    MODEL_NAME = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
    try:
        finite._two_stage_settings(8, MODEL_NAME, 0)
    except ValueError as error:
        assert "at least 1" in str(error), error
    else:
        raise AssertionError("Zero refinement steps accepted")

    for oversized in (8, 9, 40):
        try:
            resolved = finite._two_stage_settings(8, MODEL_NAME, oversized)
        except ValueError as error:
            # No compatible checkpoint on this machine; the clamp already ran.
            assert "upscaler" in str(error).lower(), error
        else:
            assert resolved["high_steps"] == 7, resolved
            assert resolved["refine_denoise"] < 1.0, resolved

    # An absent count defaults to 75% denoise: below roughly 0.67 the second pass
    # leaves the upscaler's brightness flattening uncorrected and the clip
    # flickers frame to frame.
    try:
        default_two_stage = finite._two_stage_settings(8, MODEL_NAME)
    except ValueError as error:
        assert "upscaler" in str(error).lower(), error
    else:
        assert default_two_stage["high_steps"] == 6, default_two_stage
        assert abs(default_two_stage["refine_denoise"] - 0.75) < 1e-9, default_two_stage

    for invalid_tier in (0, 7):
        try:
            finite._two_stage_settings(8, MODEL_NAME, 4, invalid_tier)
        except ValueError as error:
            assert "between 1 and 6" in str(error), error
        else:
            raise AssertionError(f"Invalid sharpness tier accepted: {invalid_tier}")

    # The planner payload is copied verbatim into the finite plan, and the
    # low-resolution helper only rescales the generation canvas.
    fields = finite._two_stage_fields({
        "secondPass": True,
        "secondPassModel": "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        "secondPassHighSteps": 4, "secondPassTier": 3,
    })
    assert fields == {
        "second_pass": True,
        "second_pass_model": "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors",
        "second_pass_high_steps": 4, "second_pass_tier": 3,
    }
    assert finite._two_stage_fields({}) == {
        "second_pass": False, "second_pass_model": "",
        "second_pass_high_steps": None, "second_pass_tier": None,
    }
    # The progress table is keyed by the id ComfyUI reports while a node runs.
    # V3 nodes receive it as `cls.hidden.unique_id` on the per-execution class
    # clone, so an `execute(..., unique_id=None)` default stays None under
    # ComfyUI even though the schema requests it.
    class _Reporting:
        class hidden:
            unique_id = "collect_2"

    finite.segment_progress.register("collect_2", 2, 3)
    assert finite.segment_progress.node_id(_Reporting) == "collect_2"
    assert finite.segment_progress.node_id(_Reporting, "explicit") == "explicit"
    assert finite.segment_progress.node_id(type("Bare", (), {"hidden": None})) is None
    finite.segment_progress.forget()

    low_plan = finite.MiniMaxH3FiniteLowResPlan.execute(
        plan={"type": "MINIMAX_H3_TIMELINE_PLAN", "width": 1344, "height": 768,
              "length": 120, "timeline": {"segmentConfig": {"count": 0, "segments": []}}},
        scale=0.5,
    )[0]
    assert (low_plan["width"], low_plan["height"]) == (672, 384)
    assert low_plan["length"] == 120
    print("finite planning/sampling smoke test: PASS")


if __name__ == "__main__":
    main()
