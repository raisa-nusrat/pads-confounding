import os
import numpy as np

PADS_ROOT = os.environ.get("PADS_ROOT", r"D:\pads")
DATA_DIR = os.path.join(PADS_ROOT, "movement", "timeseries")

FS = 100
TRIM_SEC = 0.5

TASKS = ["Relaxed", "RelaxedTask", "StretchHold", "LiftHold", "HoldWeight",
         "PointFinger", "DrinkGlas", "CrossArms", "TouchIndex", "TouchNose",
         "Entrainment"]
LONG_TASKS = {"Relaxed", "RelaxedTask", "Entrainment"}

N_SHORT = 960
N_LONG = 1950

CHANNELS = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ"]

def file_path(subject, task, wrist):
    return os.path.join(DATA_DIR, f"{subject:03d}_{task}_{wrist}Wrist.txt")

def load_recording(subject, task, wrist):

    raw = np.loadtxt(file_path(subject, task, wrist), delimiter=",")
    time = raw[:, 0]
    signals = raw[:, 1:]

    n = N_LONG if task in LONG_TASKS else N_SHORT
    grid = TRIM_SEC + np.arange(n) / FS

    clean = np.zeros((n, 6))
    for ch in range(6):
        clean[:, ch] = np.interp(grid, time, signals[:, ch])

    return clean

def load_subject(subject):
    data = {}
    for task in TASKS:
        data[task] = {}
        for wrist in ["Left", "Right"]:
            data[task][wrist] = load_recording(subject, task, wrist)
    return data

if __name__ == "__main__":

    d = load_subject(1)
    print("Subject 001 loaded")
    for task in TASKS:
        print(f"  {task:12s} left {d[task]['Left'].shape}  right {d[task]['Right'].shape}")

    raw = np.loadtxt(file_path(1, "Relaxed", "Right"), delimiter=",")
    print("\nRaw right-wrist sampling rate: %.2f Hz" % (1 / np.diff(raw[:, 0]).mean()))
    print("After resampling: exactly %d Hz on both wrists" % FS)

    print("\nChecking all 469 subjects...")
    problems = []
    for s in range(1, 470):
        try:
            load_subject(s)
        except Exception as e:
            problems.append((s, str(e)))
    print("Problems:", problems if problems else "none")
