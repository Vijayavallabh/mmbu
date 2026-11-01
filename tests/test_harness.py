

def test_size_line_wording_is_fixed():
    from eval.harness_replica.prompts import size_line
    assert size_line(500, 375) == "Original image size: width=500 pixels, height=375 pixels."
    assert size_line(500.0, 375.9) == "Original image size: width=500 pixels, height=375 pixels."
