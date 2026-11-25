import json

from coco_export import export_coco
from detection.person_detector import Detection


def test_export_coco_uses_person_category_and_clipped_bboxes(tmp_path) -> None:
    output_path = tmp_path / "annotations.json"
    detections = [
        Detection(-5, 10, 35, 70, 0.90),
        Detection(20, 20, 200, 300, 0.80),
    ]

    count = export_coco(
        output_path,
        [(tmp_path / "image.jpg", 100, 200, detections)],
    )

    coco = json.loads(output_path.read_text(encoding="utf-8"))

    assert coco["categories"] == [{"id": 1, "name": "person"}]
    assert coco["images"] == [
        {
            "id": 1,
            "file_name": "image.jpg",
            "width": 100,
            "height": 200,
        }
    ]
    assert count == 2
    assert coco["annotations"][0]["category_id"] == 1
    assert coco["annotations"][0]["bbox"] == [0, 10, 35, 60]
    assert coco["annotations"][1]["bbox"] == [20, 20, 80, 180]
