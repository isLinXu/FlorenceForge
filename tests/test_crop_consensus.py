from docs.cases.crop_consensus.evaluate import consensus


def test_consensus_requires_independent_crop_and_preserves_primary():
    primary = [{"label": "traffic light", "bbox": [10, 10, 30, 30]}]
    first = {"label": "traffic light", "bbox": [100, 100, 200, 200]}
    close = {"label": "traffic light", "bbox": [105, 105, 205, 205]}
    assert consensus(primary, [(0, first), (0, close)], 0.5) == primary
    assert consensus(primary, [(0, first), (1, close)], 0.5) == primary + [first]
