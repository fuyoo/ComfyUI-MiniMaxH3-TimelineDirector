"""Static localization smoke checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NODES = {
    "MiniMaxH3TimelineDirector", "MiniMaxH3TimelinePlanner",
    "MiniMaxH3TimelineEncoder", "MiniMaxH3OmniPromptBridge",
    "MiniMaxH3AddLatentGuide", "MiniMaxH3VisualDifferenceMetrics",
    "MiniMaxH3FiniteSegmentExpansion", "MiniMaxH3FiniteSegmentSampler",
    "MiniMaxH3FiniteLatentContinuation", "MiniMaxH3FiniteSegmentCollect",
    "MiniMaxH3FiniteSegmentCombine",
    "MiniMaxH3FiniteAudioTrimTail", "MiniMaxH3FiniteOutputTrim",
    "MiniMaxH3FiniteLoopInitialize", "MiniMaxH3FiniteLoopSegment",
    "MiniMaxH3FiniteLoopPrepare", "MiniMaxH3FiniteLoopAccumulate",
    "MiniMaxH3FiniteLoopOutput",
    "MiniMaxH3PresetLoader", "MiniMaxH3PresetExporter",
    "MiniMaxH3FiniteSegmentVideoSampler", "MiniMaxH3SegmentVideoInitialize",
    "MiniMaxH3SegmentVideoArchive", "MiniMaxH3SegmentVideoOutput",
    "MiniMaxH3LockedAudioSlice", "MiniMaxH3SilentAudioSlice",
    "MiniMaxH3LockAudioLatent", "MiniMaxH3LockedAudioMaster",
    "MiniMaxH3SilentAudioMaster",
    "MiniMaxH3FiniteLowResPlan", "MiniMaxH3LatentLift",
}


def load(language: str, filename: str) -> dict:
    return json.loads((ROOT / "locales" / language / filename).read_text(encoding="utf-8"))


def main() -> None:
    en_main, zh_main = load("en", "main.json"), load("zh", "main.json")
    en_nodes, zh_nodes = load("en", "nodeDefs.json"), load("zh", "nodeDefs.json")
    en_timeline = en_main["MiniMaxH3TimelineDirector"]["timeline"]
    zh_timeline = zh_main["MiniMaxH3TimelineDirector"]["timeline"]
    assert set(en_timeline) == set(zh_timeline)
    assert set(en_nodes) == EXPECTED_NODES == set(zh_nodes)

    # Every node the plugin registers must be translated, and the English locale
    # must not drift away from the display names declared in code.
    init_source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    mappings = re.search(r"NODE_CLASS_MAPPINGS = \{(.*?)\n\}", init_source, re.S)
    display = re.search(r"NODE_DISPLAY_NAME_MAPPINGS = \{(.*?)\n\}", init_source, re.S)
    assert mappings and display, "NODE_CLASS_MAPPINGS / NODE_DISPLAY_NAME_MAPPINGS not found"
    registered = set(re.findall(r'"([A-Za-z0-9]+)":', mappings.group(1)))
    english_names = dict(re.findall(r'"([A-Za-z0-9]+)": "([^"]+)"', display.group(1)))
    assert registered and english_names, "Node registration could not be parsed from __init__.py"
    assert registered == set(english_names), "Some registered nodes have no display name"
    uncovered = registered - set(en_nodes)
    assert not uncovered, f"Registered nodes are missing an English translation: {sorted(uncovered)}"
    drifted = {
        node: (english_names.get(node), en_nodes[node]["display_name"])
        for node in sorted(registered)
        if en_nodes[node]["display_name"] != english_names.get(node)
    }
    assert not drifted, f"nodeDefs display names drifted from code: {drifted}"
    ports = {
        node: sorted(set(en_nodes[node].get("inputs", {})) ^ set(zh_nodes[node].get("inputs", {})))
        + sorted(set(en_nodes[node].get("outputs", {})) ^ set(zh_nodes[node].get("outputs", {})))
        for node in en_nodes
    }
    assert not any(ports.values()), f"en/zh port keys differ: { {k: v for k, v in ports.items() if v} }"

    javascript = (ROOT / "js/minimax_h3_timeline_director.js").read_text(encoding="utf-8")
    used_keys = set(re.findall(r'\btr\("([A-Za-z0-9_]+)"', javascript))
    missing = used_keys - set(en_timeline)
    assert not missing, f"Timeline translation keys are missing: {sorted(missing)}"
    assert 'widgetHost.style.setProperty("width", `${hostWidth}px`, "important")' in javascript
    assert 'widgetHost.style.setProperty("min-width", `${hostWidth}px`, "important")' in javascript

    for relative in (
        "__init__.py", "minimax_h3_timeline_director.py",
        "minimax_h3_finite_segments.py", "experimental_latent_guide.py",
        "drift_control_av.py",
        "preset_nodes.py",
        "segment_video_sampler.py",
        "segment_store.py",
        "js/minimax_h3_timeline_director.js",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert not re.search(r"[\u3400-\u9fff]", source), f"Hard-coded CJK remains in {relative}"
    print("localization smoke test: PASS")


if __name__ == "__main__":
    main()
