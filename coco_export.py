import json
from pathlib import Path
from typing import Iterable

from detection.person_detector import Detection


def export_coco(
    output_path: Path,
    image_detections: Iterable[tuple[Path, int, int, list[Detection]]],
) -> int:
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []

    for image_id, (file_path, width, height, detections) in enumerate(
        image_detections,
        start=1,
    ):
        images.append(
            {
                "id": image_id,
                "file_name": file_path.name,
                "width": width,
                "height": height,
            }
        )

        for detection in detections:
            x1 = max(0, min(detection.x1, width))
            y1 = max(0, min(detection.y1, height))
            x2 = max(0, min(detection.x2, width))
            y2 = max(0, min(detection.y2, height))
            box_width = max(0, x2 - x1)
            box_height = max(0, y2 - y1)
            if box_width == 0 or box_height == 0:
                continue

            annotations.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, box_width, box_height],
                }
            )

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person"}],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(coco, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(annotations)
