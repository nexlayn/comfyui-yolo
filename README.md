# YOLO Detection (pure PyTorch)

ComfyUI nodes for YOLOv8 and YOLOv11 detection without the `ultralytics`
package. The model architecture, letterboxing, DFL decoding and NMS are
implemented with `torch` only.

## Usage

Put an ultralytics YOLOv8/YOLOv11 `.pt` checkpoint in `ComfyUI/models/detection/`
and pick it directly in `Load YOLO Model`, or convert it to safetensors first:

```bash
python yolov11_converter/convert.py models/detection/best.pt
```

This writes `best.safetensors` next to the checkpoint. Move it to
`ComfyUI/models/detection/` if needed.

Restart or refresh ComfyUI, add `Load YOLO Model`, pick the `.pt` or
`.safetensors` file, then connect its `MODEL` output to `YOLO Detector`.

The detector outputs the core `BOUNDING_BOX` type, so it works directly with
`Draw BBoxes` and `Crop Image`. Use `BBox to Mask` to rasterize the boxes into a
filled `MASK` (one mask per image, `grow` expands or shrinks the rectangles).

## Notes

- The loader lists `.pt`, `.safetensors` and `.sft` files from `models/detection/`.
- Detection checkpoints from both YOLOv8 and YOLOv11 are supported.
- `.pt` files are read in place; converted safetensors carry the architecture in
  their metadata, so both paths rebuild the same network.
- This port is inference-only. End-to-end YOLO checkpoints are not supported.
