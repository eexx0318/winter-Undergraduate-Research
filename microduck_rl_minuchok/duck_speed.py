"""오리들의 걷는 속도를 화면 없이 재서 비교한다.
쓰는 법: uv run python duck_speed.py 오리1.onnx 오리2.onnx"""
import contextlib, io, math, sys, time
from types import SimpleNamespace
import mujoco
import mujoco.viewer
import numpy as np
sys.path.insert(0, "scripts")
import infer_policy

SCENE = "src/mjlab_microduck/robot/microduck/scene_walk.xml"
TESTS = [("앞 0.1", 0.1, 0, 0), ("앞 0.2", 0.2, 0, 0), ("앞 0.3", 0.3, 0, 0), ("앞 0.4", 0.4, 0, 0),
         ("뒤 0.1", -0.1, 0, 0), ("뒤 0.3", -0.3, 0, 0), ("왼쪽 옆 0.2", 0, 0.2, 0), ("오른쪽 옆 0.2", 0, -0.2, 0),
         ("왼쪽 회전 1.0", 0, 0, 1.0), ("오른쪽 회전 1.0", 0, 0, -1.0)]
WARMUP, STEPS = 100, 600          # 50번 = 1초. 처음 2초는 빼고 10초를 잰다


class FakeViewer:                 # 진짜 창 대신 속도만 기록한다
    def __init__(self, model, data):
        self.m, self.d, self.n, self.log, self.fell = model, data, 0, [], False
        self.cam, self.user_scn = SimpleNamespace(), None
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def is_running(self): return self.n <= STEPS and not self.fell
    def sync(self):
        self.n += 1
        R = np.zeros(9); mujoco.mju_quat2Mat(R, self.d.qpos[3:7]); R = R.reshape(3, 3)
        if self.n > 10 and R[2, 2] < 0.5: self.fell = True      # 60도 넘게 기울면 넘어짐
        if self.n > WARMUP: self.log.append([*(R.T @ self.d.qvel[:3])[:2], self.d.qvel[5]])


class NoKeys:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def get_keys(self): return []


def run(onnx, vx, vy, wz):
    box = []
    def launch(model, data, **kw):
        box.append(FakeViewer(model, data)); return box[0]
    mujoco.viewer.launch_passive = launch
    infer_policy.TerminalInput = NoKeys
    infer_policy.time = SimpleNamespace(time=time.time, sleep=lambda s: None)
    sys.argv = ["x", "--walking", onnx, "--new-cmd-obs", "--scene", SCENE, *EXTRA,
                f"--lin-vel-x={vx}", f"--lin-vel-y={vy}", f"--ang-vel-z={wz}"]
    np.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):
        infer_policy.main()
    v = box[0]
    if v.fell: return "넘어짐"
    return f"{np.mean(v.log, axis=0)[0 if vx else 1 if vy else 2]:+.2f}"


EXTRA = [a for a in sys.argv[1:] if a.startswith("--")]
ducks = [a for a in sys.argv[1:] if not a.startswith("--")]
if not ducks: sys.exit("쓰는 법: uv run python duck_speed.py 오리1.onnx 오리2.onnx")
print("\n| 시킨 것 | " + " | ".join(ducks) + " |\n|---" * 1 + "|---" * len(ducks) + "|")
for name, *cmd in TESTS:
    print(f"| {name} | " + " | ".join(run(d, *cmd) for d in ducks) + " |", flush=True)
