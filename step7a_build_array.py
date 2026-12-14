import numpy as np
from step1_load import load_subject, TASKS, LONG_TASKS, N_SHORT

OUT_FILE = "data/signals.npy"

SEGMENTS = []
for task in TASKS:
    if task in LONG_TASKS:
        SEGMENTS += [task + "1", task + "2"]
    else:
        SEGMENTS.append(task)

def subject_array(subject):
    data = load_subject(subject)
    out = []
    for task in TASKS:
        left, right = data[task]["Left"], data[task]["Right"]
        if task in LONG_TASKS:
            pieces = [(left[:N_SHORT], right[:N_SHORT]),
                      (left[N_SHORT:2 * N_SHORT], right[N_SHORT:2 * N_SHORT])]
        else:
            pieces = [(left, right)]
        for l, r in pieces:
            both = np.stack([l, r])
            out.append(both.transpose(0, 2, 1))
    return np.stack(out)

if __name__ == "__main__":
    print("Segments:", SEGMENTS)
    signals = np.zeros((469, len(SEGMENTS), 2, 6, N_SHORT), dtype=np.float32)
    for s in range(1, 470):
        if s % 50 == 0:
            print(f"  ...subject {s}")
        signals[s - 1] = subject_array(s)
    np.save(OUT_FILE, signals)
    print(f"Saved {OUT_FILE} with shape {signals.shape}")
