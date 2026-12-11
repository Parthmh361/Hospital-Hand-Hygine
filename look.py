"""What each person's upper body looks like to a pretrained image model (SigLIP 2 base, Apache 2.0), as 768 numbers."""
from paths import WEIGHTS  # first: sets cache folders

import cv2
import numpy as np
import torch


def view_of(frame, person):
    """Square picture centred between the chest and the hands, wide enough to show what the hands reach."""
    kp, w = person["kp"], frame.shape[1]
    hands = [kp[i][:2] for i in (9, 10) if kp[i][2] >= .5]
    if not hands:
        return None
    chest, hips = np.mean([kp[5][:2], kp[6][:2]], 0), np.mean([kp[11][:2], kp[12][:2]], 0)
    size = max(np.hypot(*np.subtract(kp[5][:2], kp[6][:2])), .7 * np.hypot(*(chest - hips)), .03) * w
    (cx, cy), r = (np.mean(hands, 0) + chest) / 2 * w, 2.2 * size
    h, x1, y1, x2, y2 = frame.shape[0], int(cx - r), int(cy - r), int(cx + r), int(cy + r)
    part = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if not part.size:
        return None
    part = cv2.copyMakeBorder(part, max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w), cv2.BORDER_CONSTANT, value=(127,) * 3)
    return cv2.cvtColor(cv2.resize(part, (224, 224)), cv2.COLOR_BGR2RGB)


class Look:
    def __init__(self):
        from transformers import AutoModel
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(WEIGHTS / "siglip", dtype=torch.float16 if self.device == "cuda" else torch.float32)
        self.model = model.vision_model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, views):
        x = torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).to(self.device, self.model.dtype) / 127.5 - 1
        return torch.nn.functional.normalize(self.model(pixel_values=x).pooler_output.float(), dim=-1).cpu().numpy()
