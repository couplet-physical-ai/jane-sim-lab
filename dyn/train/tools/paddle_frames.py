"""Look at frames (prereg Amendment 16): contact sheets of recorded paddle attempts (tools/paddle_record.py output), side
and close views at 4 instants: release, the hit, the paddle's lowest point after the hit, the judged end.

  MUJOCO_GL=egl python tools/paddle_frames.py REC_DIR --attempts 0,1,2,5,9 --out sheet.png
"""
import argparse, json, os
import numpy as np
import mujoco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--attempts", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(os.path.join(a.rec, "world.xml"))
    cam = m.cam("side").id
    m.cam_pos[cam] = [0.9, -1.9, 0.35]
    d = mujoco.MjData(m)
    R = mujoco.Renderer(m, 300, 420)
    man = json.load(open(os.path.join(a.rec, "manifest.json")))
    ids = [int(x) for x in a.attempts.split(",")] if a.attempts else list(range(5))
    rows, notes = [], []
    for i in ids:
        z = np.load(os.path.join(a.rec, f"attempt{i:03d}.npz"))
        A = z["t_ball_paddle_quat_hits_stage"]
        tgt = z["target_xy"]
        hit = int(np.argmax(A[:, 11] > 0)) if (A[:, 11] > 0).any() else len(A) // 2
        low = hit + int(np.argmin(A[hit:, 6])) if hit < len(A) else len(A) - 1
        moving = np.nonzero(np.linalg.norm(np.diff(A[:, 1:4], axis=0), axis=1) > 1e-6)[0]
        rel = int(moving[0]) if len(moving) else 0
        frames = []
        for k in (rel, hit, low, len(A) - 1):
            d.mocap_pos[0] = A[k, 1:4]
            d.mocap_pos[1] = A[k, 4:7]
            d.mocap_quat[1] = A[k, 7:11]
            d.mocap_pos[2] = [tgt[0], tgt[1], -0.749]
            mujoco.mj_forward(m, d)
            R.update_scene(d, "side")
            frames.append(R.render())
        rows.append(np.concatenate(frames, 1))
        notes.append(dict(attempt=i, credit=float(z["credit"]), paddle_table_touch=bool(z["paddle_table_touch"]),
                          paddle_centre_min_z_after_hit=round(float(A[hit:, 6].min()), 3),
                          ball_last_z=round(float(A[-1, 3]), 4), frames=[rel, hit, low, len(A) - 1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(a.out, np.concatenate(rows, 0))
    json.dump(dict(rec=a.rec, who=man.get("who"), notes=notes), open(a.out.replace(".png", ".json"), "w"), indent=1)
    print(json.dumps(notes))


if __name__ == "__main__":
    main()
