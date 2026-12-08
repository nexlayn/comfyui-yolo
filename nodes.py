import json

import torch
from typing_extensions import override

import comfy.model_management
import comfy.model_patcher
import comfy.storage
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .yolo import build_model, letterbox, non_max_suppression, read_checkpoint, scale_boxes


def _models_in_detection_folder():
    return sorted(
        f for f in folder_paths.get_filename_list("detection")
        if f.lower().endswith((".safetensors", ".sft", ".pt"))
    )


def _detect(patcher, images, threshold, iou_threshold, max_detections, imgsz):
    comfy.model_management.load_model_gpu(patcher)
    model = patcher.model
    model.eval()
    device = next(model.parameters()).device

    imgsz = max(int(imgsz) if imgsz > 0 else model.imgsz, 32)
    batch_size = images.shape[0]
    progress = comfy.utils.ProgressBar(batch_size)
    results = []

    for start in range(0, batch_size, 8):
        end = min(start + 8, batch_size)
        batch, ratios, pads = [], [], []
        for i in range(start, end):
            image = images[i].movedim(-1, 0).float()
            padded, ratio, pad = letterbox(image, imgsz)
            batch.append(padded)
            ratios.append(ratio)
            pads.append(pad)

        preds = model(torch.stack(batch).to(device))
        detections = non_max_suppression(preds, threshold, iou_threshold, max_detections)

        for j, det in enumerate(detections):
            image = images[start + j]
            boxes = scale_boxes(det[:, :4], ratios[j], pads[j], image.shape[:2]).tolist()
            scores = det[:, 4].tolist()
            classes = det[:, 5].to(torch.int64).tolist()
            frame = []
            for box, score, cls in zip(boxes, scores, classes):
                x1, y1, x2, y2 = box
                frame.append({
                    "x": float(x1),
                    "y": float(y1),
                    "width": float(x2 - x1),
                    "height": float(y2 - y1),
                    "label": model.names.get(cls, "object"),
                    "score": float(score),
                })
            results.append(frame)
        progress.update_absolute(end)

    return results


class YOLOModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="YOLOModelLoader",
            display_name="Load YOLO Model",
            category="model/loaders",
            search_aliases=["yolo", "yolo8", "yolov8", "yolo11", "yolov11", "yolo loader", "yolo model", "face", "detection", "bbox"],
            description="Load a YOLO detection model from models/detection. Accepts .pt checkpoints and converted .safetensors.",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=_models_in_detection_folder(),
                    tooltip="Pick a .pt checkpoint or a .safetensors model converted with yolov11_converter/convert.py.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        path = folder_paths.get_full_path_or_raise("detection", model_name)

        if path.lower().endswith((".safetensors", ".sft")):
            state_dict, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
            if not metadata or not str(metadata.get("format", "")).startswith("yolo"):
                raise ValueError(
                    f"{model_name} is not a converted YOLO model. "
                    "Use a YOLO .pt checkpoint or convert it with yolov11_converter/convert.py."
                )

            cfg = json.loads(metadata["yaml"])
            cfg["nc"] = int(metadata.get("nc", cfg.get("nc", 1)))
            cfg["stride"] = json.loads(metadata.get("stride", "[8, 16, 32]"))
            cfg["legacy"] = metadata.get("legacy", "0") == "1"
            names = {int(k): v for k, v in json.loads(metadata.get("names", '{"0": "object"}')).items()}
            imgsz = int(metadata.get("imgsz", 640))
        else:
            try:
                state_dict, cfg, names, imgsz = read_checkpoint(path)
            except ValueError as error:
                raise ValueError(f"{model_name}: {error}")
            names = {int(k): v for k, v in names.items()}

        model = build_model(cfg)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        model.names = names
        model.imgsz = imgsz

        patcher = comfy.model_patcher.CoreModelPatcher(
            model,
            load_device=comfy.model_management.text_encoder_device(),
            offload_device=comfy.model_management.text_encoder_offload_device(),
            size=comfy.model_management.module_size(model),
            fast_disk=comfy.storage.state_dict_fast_disk(state_dict),
        )
        return io.NodeOutput(patcher)


class YOLODetector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="YOLODetector",
            display_name="YOLO Detector",
            category="image/detection",
            search_aliases=["yolo", "yolo8", "yolov8", "yolo11", "yolov11", "face", "detection", "bbox", "bounding box"],
            description="Run a YOLO detector. Outputs BBOX data compatible with DrawBBoxes, ImageCrop and BBox to Mask.",
            inputs=[
                io.Model.Input("model"),
                io.Image.Input("image"),
                io.Float.Input("threshold", default=0.25, min=0.0, max=1.0, step=0.01,
                               tooltip="Minimum class confidence."),
                io.Float.Input("iou_threshold", default=0.45, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Non-max suppression IoU threshold."),
                io.Int.Input("max_detections", default=300, min=1, max=30000, step=1, advanced=True),
                io.Int.Input("imgsz", default=640, min=0, max=4096, step=32, advanced=True,
                             tooltip="Inference resolution. 0 uses the size stored in the model."),
            ],
            outputs=[io.BoundingBox.Output("bboxes")],
        )

    @classmethod
    def execute(cls, model, image, threshold, iou_threshold, max_detections, imgsz) -> io.NodeOutput:
        return io.NodeOutput(_detect(model, image, threshold, iou_threshold, max_detections, imgsz))


def _bbox_frames(bboxes, batch_size):
    # a dict or flat list applies to every image, a shorter per-image list is padded with empty frames
    if isinstance(bboxes, dict):
        frames = [[bboxes]]
    elif not isinstance(bboxes, list) or not bboxes:
        frames = [[]]
    elif isinstance(bboxes[0], dict):
        frames = [bboxes]
    else:
        frames = bboxes
    if len(frames) == 1:
        frames = frames * batch_size
    return (frames + [[]] * batch_size)[:batch_size]


class BBoxToMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BBoxToMask",
            display_name="BBox to Mask",
            category="image/detection",
            search_aliases=["bbox", "bounding box", "mask", "rasterize boxes"],
            description="Rasterize bounding boxes into one filled mask per image.",
            inputs=[
                io.BoundingBox.Input("bboxes", force_input=True),
                io.Image.Input("image", tooltip="Provides the mask size and batch count."),
                io.Int.Input("grow", default=0, min=-256, max=256, step=1,
                             tooltip="Expand (positive) or shrink (negative) each box in pixels."),
            ],
            outputs=[io.Mask.Output("mask")],
        )

    @classmethod
    def execute(cls, bboxes, image, grow) -> io.NodeOutput:
        batch, height, width = image.shape[0], image.shape[1], image.shape[2]
        masks = torch.zeros((batch, height, width), dtype=torch.float32,
                            device=comfy.model_management.intermediate_device())
        for i, frame in enumerate(_bbox_frames(bboxes, batch)):
            for box in frame:
                x1 = max(int(round(box["x"])) - grow, 0)
                y1 = max(int(round(box["y"])) - grow, 0)
                x2 = min(int(round(box["x"] + box["width"])) + grow, width)
                y2 = min(int(round(box["y"] + box["height"])) + grow, height)
                if x2 > x1 and y2 > y1:
                    masks[i, y1:y2, x1:x2] = 1.0
        return io.NodeOutput(masks)


class YOLOExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [YOLOModelLoader, YOLODetector, BBoxToMask]


async def comfy_entrypoint() -> YOLOExtension:
    return YOLOExtension()
