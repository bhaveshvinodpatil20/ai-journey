"""Fast checks of the baseline with random weights."""

import numpy as np
import torch
from torchvision.models.detection.image_list import ImageList

from src.ssdlite import SCALES, SIDE, anchor_boxes, build


def targets(*counts):
    made = []
    for count in counts:
        corner = torch.rand(count, 2) * 200
        made.append(
            {
                "boxes": torch.cat([corner, corner + 60], 1).reshape(-1, 4),
                "labels": torch.randint(1, 5, (count,)),
            }
        )
    return made


def test_shapes_and_losses():
    torch.manual_seed(0)
    model = build().train()
    losses = model(list(torch.rand(3, 3, SIDE, SIDE)), targets(2, 0, 4))
    assert set(losses) == {"boxes", "classes"}
    assert all(torch.isfinite(loss) and loss > 0 for loss in losses.values())
    model.eval()
    with torch.inference_mode():
        found = model(list(torch.rand(2, 3, SIDE, SIDE)))
    assert len(found) == 2 and set(found[0]) == {"boxes", "scores", "labels"}
    assert len(found[0]["boxes"]) <= 100


def test_a_clean_road_teaches_something():
    """torchvision's own loss would be exactly zero here."""
    torch.manual_seed(0)
    model = build().train()
    losses = model(list(torch.rand(2, 3, SIDE, SIDE)), targets(0, 0))
    assert losses["boxes"] == 0 and losses["classes"] > 1


def test_our_loss_equals_the_original_when_every_photo_has_damage():
    torch.manual_seed(0)
    model = build().train()
    model.eval()  # fixed batch norm, so that both calls see the same numbers
    x, t = torch.rand(2, 3, SIDE, SIDE), targets(5, 6)
    features = list(model.backbone(x).values())
    outputs = model.head(features)
    anchors = model.anchor_generator(ImageList(x, [(SIDE, SIDE)] * 2), features)
    from torchvision.ops import box_iou

    matched = [
        model.proposal_matcher(box_iou(one["boxes"], a)) for one, a in zip(t, anchors, strict=True)
    ]
    ours = model.compute_loss(t, outputs, anchors, matched)
    original = super(type(model), model).compute_loss(t, outputs, anchors, matched)
    torch.testing.assert_close(ours["boxes"], original["bbox_regression"])
    torch.testing.assert_close(ours["classes"], original["classification"])


def test_anchors():
    boxes = anchor_boxes()
    assert boxes.shape == (3234, 4) and len(SCALES) == 7
    model = build().eval()
    x = torch.rand(1, 3, SIDE, SIDE)
    features = list(model.backbone(x).values())
    real = model.anchor_generator(ImageList(x, [(SIDE, SIDE)]), features)[0]
    np.testing.assert_allclose(boxes, real.numpy() / SIDE, atol=1e-5)
