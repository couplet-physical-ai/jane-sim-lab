"""Box-side check: the jev modules import under the Isaac python, and a live Jev call with 3 camera-sized images works
(latency from this box). Run by jev_box.sh check; the key comes from the environment."""
import numpy as np

from learning.vla.jev import client as JC
from learning.vla.jev import supervisor as S


def main():
    for m in ("mainline_t1t2", "mainline_t3"):
        try:
            __import__(f"learning.vla.jev.{m}")
            print("import ok:", m)
        except Exception as e:  # noqa: BLE001
            print("import FAILED:", m, repr(e))
    j = JC.Jev()
    lat = []
    for i in range(12):
        rgb = (np.random.default_rng(i).random((260, 416, 3)) * 255).astype(np.uint8)
        a, refs = {}, {}
        for c in ("top", "wrist_l", "wrist_r"):
            r = JC.new_ref(c)
            a[r], refs[c] = JC.jpeg_asset(rgb), r
        res = j.ask({"task": "t", "stage": "s", "sensors": {}, "cameras": refs}, S.MONITOR_Q, a)
        if res["ok"]:
            lat.append(res["latency_ms"])
        else:
            print("ERR", str(res.get("error"))[:200])
    lat.sort()
    print("jev from box: n", len(lat), ("p50 %.0f p95 %.0f ms" % (lat[len(lat) // 2], lat[int(0.95 * (len(lat) - 1))])) if lat else "no ok calls")


if __name__ == "__main__":
    main()
