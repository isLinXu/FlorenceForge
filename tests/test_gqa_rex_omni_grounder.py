"""Unit tests for Rex-Omni grounding parser, geometric state builder, and zoom-in cropper."""

from __future__ import annotations

from PIL import Image

from florence_forge.evaluation.gqa.rex_omni_grounder import (
    GroundedBox,
    build_rex_omni_detection_prompt,
    build_semantic_state_from_boxes,
    crop_box_with_context,
    extract_program_target_categories,
    parse_rex_omni_output,
)
from florence_forge.evaluation.gqa.semantic_state import execute_semantic_program


def test_parse_rex_omni_output_angle_tokens_and_multi_boxes():
    raw = (
        "<|object_ref_start|> dog <|object_ref_end|> "
        "<|box_start|> <100> <200> <400> <600> <|box_end|>, "
        "<|object_ref_start|> cat <|object_ref_end|> "
        "<|box_start|> <600> <200> <900> <600> <|box_end|><|im_end|>"
    )
    boxes = parse_rex_omni_output(raw, width=1000, height=500)
    assert len(boxes) == 2
    assert boxes[0] == GroundedBox(label="dog", x0=100, y0=100, x1=400, y1=300)
    assert boxes[1] == GroundedBox(label="cat", x0=600, y0=100, x1=900, y1=300)


def test_geometric_semantic_state_executes_hposition_and_spatial_relate():
    boxes = [
        GroundedBox(label="dog", x0=50, y0=100, x1=250, y1=300),
        GroundedBox(label="cat", x0=650, y0=100, x1=850, y1=300),
    ]
    state = build_semantic_state_from_boxes(boxes, width=1000, height=500, closed_world=False)

    # hposition query on dog -> left
    prog_pos = [
        {"operation": "select", "dependencies": [], "argument": "dog"},
        {"operation": "query", "dependencies": [0], "argument": "hposition"},
    ]
    res_pos = execute_semantic_program(state, prog_pos)
    assert res_pos.status == "executed"
    assert res_pos.answer == "left"

    # Spatial relation: dog --[to the left of]--> cat (direction 'o' returns target object cat)
    prog_rel = [
        {"operation": "select", "dependencies": [], "argument": "dog"},
        {"operation": "relate", "dependencies": [0], "argument": "cat,to the left of,o"},
        {"operation": "exist", "dependencies": [1], "argument": ""},
    ]
    res_rel = execute_semantic_program(state, prog_rel)
    assert res_rel.status == "executed"
    assert res_rel.answer == "yes"

    # Open-world missing object -> insufficient_evidence (U), NOT false "no"
    prog_missing = [
        {"operation": "select", "dependencies": [], "argument": "elephant"},
        {"operation": "exist", "dependencies": [0], "argument": ""},
    ]
    res_missing = execute_semantic_program(state, prog_missing)
    assert res_missing.status == "insufficient_evidence"


def test_extract_program_target_categories_and_crop():
    prog = [
        {"operation": "select", "dependencies": [], "argument": "table (123)"},
        {"operation": "relate", "dependencies": [0], "argument": "cup,on,o"},
        {"operation": "select", "dependencies": [], "argument": "scene"},
    ]
    cats = extract_program_target_categories(prog)
    assert cats == ["table", "cup"]
    assert "table, cup" in build_rex_omni_detection_prompt(cats)

    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    crop = crop_box_with_context(img, GroundedBox("cup", 180, 130, 220, 170), pad_ratio=0.25)
    assert crop.size[0] >= 60 and crop.size[1] >= 60
