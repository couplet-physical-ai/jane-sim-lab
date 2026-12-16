"""Per-episode eval video: hero view (1920x1080) + the policy's own camera as an inset, captions, sim clock.

H.264 yuv420p +faststart (checked by lab_autonomy.run_transfer.check_mp4 on close). No coloured borders or boxes:
the inset sits on the frame with a 1 px neutral grey hairline; text is white with a soft dark shadow."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SIZE, FPS = (1920, 1080), 30
CAM_LABEL = {"top": "robot view: pole camera", "wrist_l": "robot view: left wrist camera", "wrist_r": "robot view: right wrist camera",
             "praxis_top": "Praxis view: exterior camera", "praxis_wrist_l": "Praxis view: left wrist camera",
             "praxis_wrist_r": "Praxis view: right wrist camera"}


def _fonts():
    from PIL import ImageFont

    home = Path.home() / ".local/share/fonts"
    med = [home / "Inter-Medium.ttf", home / "nimbus/Inter-Medium.ttf", Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
           Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")]
    fp = next((str(f) for f in med if f.exists()), None)
    fs = next((str(f) for f in [home / "Inter-Regular.ttf", home / "nimbus/Inter-Regular.ttf"] if f.exists()), fp)
    big = ImageFont.truetype(fp, 30) if fp else ImageFont.load_default()
    small = ImageFont.truetype(fs, 22) if fs else ImageFont.load_default()
    return big, small


class EpisodeVideo:
    def __init__(self, path: Path, title: str, subtitle: str):
        self.path, self.title, self.subtitle = Path(path), title, subtitle
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
                                      "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                                      "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        self.big, self.small = _fonts()
        self.n = 0

    @staticmethod
    def _text(d, xy, s, font):
        x, y = xy
        for dx, dy in ((2, 2), (1, 1)):
            d.text((x + dx, y + dy), s, font=font, fill=(0, 0, 0))
        d.text((x, y), s, font=font, fill=(245, 245, 245))

    def frame(self, t: float, hero: np.ndarray, inset: np.ndarray | None, inset_cam: str, caption: str = "", status: str = "") -> None:
        from PIL import Image, ImageDraw

        img = Image.fromarray(np.ascontiguousarray(hero[..., :3])).convert("RGB")
        if img.size != SIZE:
            img = img.resize(SIZE)
        d = ImageDraw.Draw(img)
        if inset is not None:
            ins = Image.fromarray(np.ascontiguousarray(inset[..., :3])).convert("RGB")
            w = 640
            h = int(round(w * ins.size[1] / ins.size[0]))
            ins = ins.resize((w, h))
            x0, y0 = SIZE[0] - w - 40, SIZE[1] - h - 40
            d.rectangle([x0 - 1, y0 - 1, x0 + w, y0 + h], outline=(150, 150, 150), width=1)
            img.paste(ins, (x0, y0))
            self._text(d, (x0, y0 - 34), CAM_LABEL.get(inset_cam, inset_cam), self.small)
        self._text(d, (40, 36), self.title, self.big)
        self._text(d, (40, 78), self.subtitle, self.small)
        if status:
            self._text(d, (40, 110), status, self.small)
        if caption:
            self._text(d, (40, SIZE[1] - 80), caption[:110], self.big)
        self._text(d, (40, SIZE[1] - 120), f"t = {t:.2f} s (sim)", self.small)
        self.proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self) -> dict:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=900)
        if self.n == 0:
            return {"video": None}
        from lab_autonomy.run_transfer import check_mp4

        check_mp4(self.path)
        return {"video": str(self.path), "video_frames": self.n}
