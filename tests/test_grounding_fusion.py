"""Tests for the image-level gate and same-class overlap handling."""

import pytest

from florence_forge.deployment.grounding_fusion import gated_box_fusion, rescue_box_fusion


def test_gate_suppresses_all_base_boxes_when_empty():
    assert gated_box_fusion([{"label": "cup", "bbox": [10, 10, 50, 50]}], []) == []


def test_gate_keeps_its_box_and_recovers_distinct_base_box():
    gate = [{"label": "cup", "bbox": [10, 10, 50, 50]}]
    base = [{"label": "cup", "bbox": [11, 11, 51, 51]},
            {"label": "cup", "bbox": [100, 100, 150, 150]}]
    assert gated_box_fusion(base, gate) == [gate[0], base[1]]
    assert len(gate) == 1 and len(base) == 2


@pytest.mark.parametrize("bad", [None, [1, 2, 3], [1, 2, 3, 1000], [1, 2, 3, float('nan')]])
def test_rejects_invalid_boxes(bad):
    with pytest.raises(ValueError):
        gated_box_fusion([{"label": "cup", "bbox": bad}], [])


def test_rescue_requires_fixed_count_when_gate_empty():
    base = [{"label": "cup", "bbox": [10, 10, 50, 50]},
            {"label": "cup", "bbox": [100, 100, 150, 150]}]
    assert rescue_box_fusion(base[:1], [], minimum_base_boxes=2) == []
    result = rescue_box_fusion(base, [], minimum_base_boxes=2)
    assert result == base and result[0] is not base[0]


def test_rescue_preserves_existing_gated_behavior():
    base = [{"label": "cup", "bbox": [100, 100, 150, 150]}]
    gate = [{"label": "cup", "bbox": [10, 10, 50, 50]}]
    assert rescue_box_fusion(base, gate, minimum_base_boxes=4) == gated_box_fusion(base, gate)


@pytest.mark.parametrize("minimum", [0, -1, 1.5, True])
def test_rescue_rejects_invalid_threshold(minimum):
    with pytest.raises(ValueError):
        rescue_box_fusion([], [], minimum_base_boxes=minimum)


def test_selective_fusion_calls_base_only_for_small_nonempty_gate():
    from florence_forge.deployment.grounding_fusion import selective_box_fusion
    gate = [{"label": "cup", "bbox": [10, 10, 50, 50]}]
    other = {"label": "cup", "bbox": [100, 100, 150, 150]}
    calls = []
    def acquire():
        calls.append(1)
        return [gate[0], other]
    assert selective_box_fusion([], acquire, maximum_gate_boxes=1) == ([], False)
    assert selective_box_fusion(gate + [other], acquire, maximum_gate_boxes=1) == (gate + [other], False)
    assert not calls
    assert selective_box_fusion(gate, acquire, maximum_gate_boxes=1) == (gate + [other], True)
    assert len(calls) == 1


def test_selective_fusion_validates_and_propagates_failures():
    from florence_forge.deployment.grounding_fusion import selective_box_fusion
    with pytest.raises(ValueError):
        selective_box_fusion([], lambda: [], maximum_gate_boxes=-1)
    with pytest.raises(ValueError):
        selective_box_fusion([{"label":"cup", "bbox":[0,0,2000,2]}], lambda: [], maximum_gate_boxes=0)
    def fail():
        raise RuntimeError("model unavailable")
    with pytest.raises(RuntimeError, match="model unavailable"):
        selective_box_fusion([{"label":"cup", "bbox":[1,1,2,2]}], fail, maximum_gate_boxes=1)
