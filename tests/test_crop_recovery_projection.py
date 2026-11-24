from docs.cases.agentic_crop_recovery.score import reproject


def test_crop_boxes_reproject_to_their_full_image_positions():
    assert reproject([0, 0, 999, 999], [40, 20, 100, 80], [100, 100]) == [400, 200, 999, 799]
    assert reproject([0, 0, 999, 999], [0, 0, 60, 60], [100, 100]) == [0, 0, 599, 599]
