"""Start one detached pipeline on the selected physical GPU, or show its PID."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from data import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="1")
    args = p.parse_args()
    run = ROOT / "artifacts" / "automatic_v1"
    run.mkdir(parents=True, exist_ok=True)
    with (run / "launch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The worker holds this lock throughout training. Do not launch twice.
        with (run / "pipeline.lock").open("a") as worker_lock:
            try:
                fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Pipeline already active: " + str(run / "status.json"))
                return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONUNBUFFERED="1")
        with (run / "pipeline.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / "automatic.py")],
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, cwd=ROOT.parents[1], start_new_session=True)
        (run / "pid").write_text(str(proc.pid) + "\n")
        print(json.dumps(dict(pid=proc.pid, physical_gpu=args.gpu, log=str(run / "pipeline.log"))))


if __name__ == "__main__":
    main()
