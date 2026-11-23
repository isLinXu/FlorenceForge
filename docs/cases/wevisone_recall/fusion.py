"""Apply a fixed, gated merge of two WeVisOne detection outputs."""
import json
from florence_forge.deployment.grounding_fusion import gated_box_fusion
from docs.cases.wevisone.evaluate import parse


def fuse(base_raw, gate_raw):
    """Keep all gate boxes, then add non-overlapping base boxes for that image."""
    return gated_box_fusion(json.loads(parse(base_raw)), json.loads(parse(gate_raw)))
