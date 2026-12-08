"""Inference-only YOLOv8/YOLOv11 port using only PyTorch.

This mirrors the ultralytics v8.3.x YOLO modules and inference math:
Conv/BN/SiLU, C2f, C3k2 (Bottleneck or C3k), SPPF, C2PSA, DFL and the Detect
head. It deliberately has no ultralytics, numpy, OpenCV or torchvision
dependency so a model can be loaded from safetensors or a .pt checkpoint with
plain torch.
"""

import ast
import math
import pickle
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_divisible(x, divisor):
    return int(math.ceil(x / divisor) * divisor)


def autopad(k, p=None, d=1):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    if d > 1:
        p = d * (p - 1) // 2 if isinstance(p, int) else [d * (x - 1) // 2 for x in p]
    return p


class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3k(C3):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3k2(C2f):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * num_heads
        self.qkv = Conv(dim, dim + nh_kd * 2, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(x)


class PSABlock(nn.Module):
    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True):
        super().__init__()
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5):
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False)
        self.c1 = c1

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Concat(nn.Module):
    def __init__(self, dimension=1):
        super().__init__()
        self.d = dimension

    def forward(self, x):
        return torch.cat(x, self.d)


def make_anchors(feats, strides, grid_cell_offset=0.5):
    anchor_points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for i, stride in enumerate(strides):
        h, w = feats[i].shape[2:]
        sx = torch.arange(w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, dim=-1):
    lt, rb = distance.chunk(2, dim)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    return torch.cat(((x1y1 + x2y2) / 2, x2y2 - x1y1), dim)


class Detect(nn.Module):
    def __init__(self, nc=80, ch=(), legacy=False):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.legacy = legacy
        self.stride = torch.zeros(self.nl)

        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        if legacy:
            self.cv3 = nn.ModuleList(
                nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
            )
        else:
            self.cv3 = nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        self.dfl = DFL(self.reg_max)

    def forward(self, x):
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)

        shape = x[0].shape
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        strides = self.stride.to(device=x_cat.device, dtype=x_cat.dtype)
        anchors, stride_tensor = make_anchors(x, strides, 0.5)
        anchors = anchors.transpose(0, 1).unsqueeze(0)
        stride_tensor = stride_tensor.transpose(0, 1)

        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), anchors, dim=1) * stride_tensor
        return torch.cat((dbox, cls.sigmoid()), 1)


_MODULES = {
    "Conv": Conv,
    "C2f": C2f,
    "C3k2": C3k2,
    "SPPF": SPPF,
    "C2PSA": C2PSA,
    "Detect": Detect,
}


class YOLO(nn.Module):
    def __init__(self, layers, save):
        super().__init__()
        self.model = nn.Sequential(*layers)
        self.save = save
        self.names = {}
        self.imgsz = 640

    def forward(self, x):
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x


def _literal(value):
    if isinstance(value, str):
        if value == "None":
            return None
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value
    return value


def build_model(cfg):
    """Build a YOLOv8/YOLOv11 detector from a checkpoint config."""
    scales = cfg.get("scales") or {}
    scale = cfg.get("scale")
    if scale in scales:
        depth, width, max_channels = scales[scale]
    else:
        depth = float(cfg.get("depth_multiple", 1.0))
        width = float(cfg.get("width_multiple", 1.0))
        max_channels = float(cfg.get("max_channels", 1024.0))
    nc = int(cfg.get("nc", 1))
    legacy = bool(cfg.get("legacy", False))
    stride = cfg.get("stride", [8, 16, 32])

    ch = [3]
    layers = []
    save = []
    for i, (f, n, name, args) in enumerate(cfg["backbone"] + cfg["head"]):
        args = [_literal(a) for a in args]
        if name == "Detect":
            args = [nc]
        n = max(round(n * depth), 1) if n > 1 else n

        if name == "Concat":
            m = Concat
            f = f if isinstance(f, list) else [f]
            c2 = sum(ch[x] for x in f)
        elif name == "nn.Upsample":
            m = nn.Upsample
            c1 = ch[f]
            c2 = c1
        else:
            m = _MODULES[name]
            if m is Detect:
                args.append([ch[x] for x in f])
                args.append(legacy)
                c2 = nc
            else:
                c1, c2 = ch[f], args[0]
                if c2 != nc:
                    c2 = make_divisible(min(c2, max_channels) * width, 8)
                args = [c1, c2, *args[1:]]
                if m in (C2f, C3k2, C2PSA):
                    args.insert(2, n)
                    n = 1
                    if m is C3k2 and scale in ("m", "l", "x"):
                        args[3] = True

        module = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        module.i = i
        module.f = f
        module.type = name
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(module)
        if i == 0:
            ch = []
        ch.append(c2)

    head = layers[-1]
    if isinstance(head, Detect):
        head.stride = torch.tensor(stride, dtype=torch.float32)

    bn_eps = float(cfg.get("bn_eps", 1e-5))
    bn_momentum = float(cfg.get("bn_momentum", 0.1))
    for module in layers:
        for submodule in module.modules():
            if isinstance(submodule, nn.BatchNorm2d):
                submodule.eps = bn_eps
                submodule.momentum = bn_momentum

    return YOLO(layers, sorted(save))


# ---------------------------------------------------------------------------
# Ultralytics checkpoint reading (pure torch, no ultralytics import)
# ---------------------------------------------------------------------------

class _CheckpointStub(nn.Module):
    """Permissive stand-in for ultralytics classes while unpickling a .pt."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_value"] = state


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "ultralytics" or module.startswith("ultralytics."):
            return _CheckpointStub
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _CheckpointStub


def load_checkpoint(path):
    """torch.load a full ultralytics checkpoint without importing ultralytics."""
    module = types.ModuleType("yolo_pickle")
    module.Unpickler = _CheckpointUnpickler
    module.load = pickle.load
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=module)


def _checkpoint_model(obj):
    if isinstance(obj, nn.Module):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("model"), nn.Module):
        return obj["model"]
    raise ValueError("No YOLO model found in the checkpoint. Use a full ultralytics YOLOv8/YOLOv11 .pt file.")


def _detect_legacy(sd, head_index):
    return f"model.{head_index}.cv3.0.0.0.conv.weight" not in sd


def _resolve_scale(cfg, sd, head_index):
    """Recover depth/width/max_channels for checkpoints that only store multipliers."""
    if cfg.get("scale") in (cfg.get("scales") or {}):
        return
    depth = float(cfg.get("depth_multiple", 1.0))
    width = float(cfg.get("width_multiple", 1.0))
    cfg["depth_multiple"] = depth
    cfg["width_multiple"] = width
    widest = max(
        v.shape[0] for k, v in sd.items()
        if v.ndim == 4 and not k.startswith(f"model.{head_index}.")
    )
    cfg["max_channels"] = int(round(widest / width))
    cfg["scale"] = {
        (0.33, 0.25): "n", (0.33, 0.50): "s", (0.67, 0.75): "m",
        (1.00, 1.00): "l", (1.00, 1.25): "x",
        (0.50, 0.25): "n", (0.50, 0.50): "s", (0.50, 0.75): "m",
        (0.50, 1.00): "l",
    }.get((round(depth, 2), round(width, 2)))


def read_checkpoint(path):
    """Read a full ultralytics .pt and return (state_dict, cfg, names, imgsz).

    cfg uses the same layout build_model() consumes, so a checkpoint can be
    loaded without converting it to safetensors first.
    """
    obj = load_checkpoint(path)
    model = _checkpoint_model(obj)
    yaml = getattr(model, "yaml", None)
    if not isinstance(yaml, dict) or not yaml.get("backbone") or not yaml.get("head"):
        raise ValueError("The checkpoint has no YOLO architecture metadata (model.yaml).")

    sd = model.state_dict()
    head_index = len(model.model) - 1
    if any(k.startswith(f"model.{head_index}.one2one_") for k in sd):
        raise ValueError("End-to-end YOLO checkpoints are not supported.")

    cfg = {k: yaml.get(k) for k in ("nc", "scales", "scale", "depth_multiple", "width_multiple", "backbone", "head")}
    cfg["nc"] = int(getattr(model, "nc", cfg.get("nc", 1)))
    cfg["stride"] = [float(x) for x in getattr(model, "stride", torch.tensor([8.0, 16.0, 32.0])).tolist()]
    cfg["legacy"] = _detect_legacy(sd, head_index)
    _resolve_scale(cfg, sd, head_index)

    head_type = str(cfg["head"][-1][2])
    if head_type != "Detect":
        raise ValueError(f"Only YOLO detection checkpoints are supported (found a {head_type} head).")

    batch_norm = next((m for m in model.modules() if isinstance(m, nn.BatchNorm2d)), None)
    cfg["bn_eps"] = float(batch_norm.eps) if batch_norm is not None else 1e-5
    cfg["bn_momentum"] = float(batch_norm.momentum) if batch_norm is not None else 0.1

    names = getattr(model, "names", None) or {0: "object"}
    train_args = obj.get("train_args", {}) if isinstance(obj, dict) else {}
    imgsz = train_args.get("imgsz", 640) if isinstance(train_args, dict) else 640
    if isinstance(imgsz, (list, tuple)):
        imgsz = imgsz[0]
    return sd, cfg, names, int(imgsz)


# ---------------------------------------------------------------------------
# Inference post-processing (pure torch)
# ---------------------------------------------------------------------------

def xywh2xyxy(x):
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def box_iou(box1, box2):
    lt = torch.max(box1[:, None, :2], box2[None, :, :2])
    rb = torch.min(box1[:, None, 2:], box2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-7)


def nms(boxes, scores, iou_thres):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        iou = box_iou(boxes[i].unsqueeze(0), boxes[order[1:]])[0]
        order = order[1:][iou <= iou_thres]
    return torch.stack(keep)


def non_max_suppression(preds, conf_thres=0.25, iou_thres=0.45, max_det=300, max_nms=30000):
    """preds: [B, 4 + nc, anchors] -> list of [N, 6] (x1, y1, x2, y2, conf, cls)."""
    outputs = []
    for pred in preds:
        pred = pred.transpose(0, 1)
        scores, cls = pred[:, 4:].max(1)
        keep = scores > conf_thres
        boxes = xywh2xyxy(pred[keep, :4])
        scores = scores[keep]
        cls = cls[keep]
        if boxes.numel() == 0:
            outputs.append(boxes.new_zeros((0, 6)))
            continue
        if boxes.shape[0] > max_nms:
            idx = scores.argsort(descending=True)[:max_nms]
            boxes, scores, cls = boxes[idx], scores[idx], cls[idx]
        idx = nms(boxes + cls[:, None] * 7680, scores, iou_thres)[:max_det]
        outputs.append(torch.cat((boxes[idx], scores[idx, None], cls[idx, None].float()), 1))
    return outputs


def letterbox(image, imgsz, color=114.0 / 255.0):
    """image: [C, H, W] float in [0, 1] -> [C, imgsz, imgsz] + (ratio, (pad_x, pad_y))."""
    h, w = image.shape[-2:]
    new_h, new_w = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
    ratio = min(new_h / h, new_w / w)
    nw, nh = int(round(w * ratio)), int(round(h * ratio))
    if (nw, nh) != (w, h):
        image = F.interpolate(image.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False)[0]
    dw, dh = (new_w - nw) / 2, (new_h - nh) / 2
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    image = F.pad(image, (left, right, top, bottom), value=color)
    return image, ratio, (left, top)


def scale_boxes(boxes, ratio, pad, shape):
    boxes = boxes.clone()
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio
    boxes[:, [0, 2]].clamp_(0, shape[1])
    boxes[:, [1, 3]].clamp_(0, shape[0])
    return boxes
