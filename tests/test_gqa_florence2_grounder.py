"""Unit tests for Florence-2 OVD output parsing."""

from __future__ import annotations

from florence_forge.evaluation.gqa.florence2_grounder import parse_florence2_ovd_result
from florence_forge.evaluation.gqa.rex_omni_grounder import GroundedBox


def test_parse_florence2_ovd_result():
    parsed = {
        "<OPEN_VOCABULARY_DETECTION>": {
            "bboxes": [[10.2, 20.6, 100.4, 200.8], [-5.0, 0.0, 5000.0, 300.0]],
            "bboxes_labels": ["Dog", "  cat  "],
        }
    }
    boxes = parse_florence2_ovd_result(
        parsed, "<OPEN_VOCABULARY_DETECTION>", width=640, height=480
    )
    assert boxes == [
        GroundedBox("dog", 10, 21, 100, 201),
        GroundedBox("cat", 0, 0, 640, 300),
    ]
