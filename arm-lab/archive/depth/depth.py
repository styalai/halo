"""The depth map the model sees beside its picture, from Depth Pro 2 (S).

One camera, two images: the frame the hand sees, and a depth map of that same frame. The
map is drawn with a **fixed** legend rather than one scaled to each frame — a colour has to
mean the same distance on every turn, or the model is reading a different language each
time it looks.

The legend is in the units Depth Pro reports, not the units the scene has. On these
renders the model places things about four times too far (0.82 m for a cube at 0.195 m),
so a metric legend would put the whole scene in the far band and show nothing. What is
true is the *order*: the hand is nearest, the table next, the room last. So the palette
runs 0.40 m to 1.60 m, which is where this model's wrist-frame output actually lives, and
the prompt says only "red near, blue far".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

NEAR = 0.40          # metres, in Depth Pro's own scale
FAR = 1.60
WEIGHTS = Path(__file__).resolve().parents[1] / "depthpro2-s"


def colour(depth: np.ndarray, near: float = NEAR, far: float = FAR):
    """A fixed-legend palette: near red through yellow and green to blue, clipped."""
    value = np.clip((np.nan_to_num(depth, nan=far) - near) / max(far - near, 1e-6), 0.0, 1.0)
    red = np.clip(1.5 - 3.0 * value, 0.0, 1.0)
    green = np.clip(1.5 - 3.0 * np.abs(value - 0.5), 0.0, 1.0)
    blue = np.clip(3.0 * value - 1.5, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def strip(frame, depth_picture):
    """The frame and its depth as one picture, side by side.

    Some templates handle several images per turn badly or not at all, and one wide
    picture is then the same information through a path that already works. The model is
    told which half is which in the prompt, because nothing in the pixels says so.
    """
    from PIL import Image

    width, height = frame.size
    joined = Image.new("RGB", (width * 2 + 4, height), (18, 20, 26))
    joined.paste(frame.convert("RGB"), (0, 0))
    joined.paste(depth_picture.convert("RGB").resize((width, height), Image.BILINEAR),
                 (width + 4, 0))
    return joined


class DepthSense:
    """Depth Pro 2 (S), loaded once, answering in the frame it is given."""

    def __init__(self, weights: Path = WEIGHTS, device: str | None = None) -> None:
        import torch
        from depth_pro_2.model import DepthPro2

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = DepthPro2.from_pretrained(str(weights),
                                               precision=torch.float32).to(self.device).eval()
        self.focal = 271.0          # replaced by the caller's focal length, in pixels

    def predict(self, image, focal: float | None = None) -> np.ndarray:
        """Depth in the model's metres, shape (H, W), from an RGB PIL image."""
        from depth_pro_2.model import to_normalized_tensor

        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with self.torch.no_grad():
            depth = self.model.infer(to_normalized_tensor(array, self.device),
                                     f_px=float(focal or self.focal))["depth"]
        return depth.detach().float().cpu().numpy()

    def picture(self, image, focal: float | None = None):
        """The depth as a picture to put beside the frame, same size as the frame."""
        from PIL import Image

        depth = self.predict(image, focal)
        return Image.fromarray(colour(depth)).resize(image.size, Image.BILINEAR), depth
