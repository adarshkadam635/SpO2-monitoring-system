"""Package the supported recordings losslessly for hosted recording replay."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ecg import ROOT, DATA, PACED, annotations, signal


def main():
    output = ROOT / "recordings"
    output.mkdir(exist_ok=True)
    for path in sorted(DATA.glob("[0-9][0-9][0-9].csv")):
        record = path.stem
        if record in PACED:
            continue
        samples = signal(record)
        # ADC values are integers. Check before using int16 so no precision is lost.
        if (samples.min() >= -32768 and samples.max() <= 32767
                and np.array_equal(samples, samples.astype(np.int16))):
            samples = samples.astype(np.int16)
        anns = annotations(record)
        np.savez_compressed(output / f"{record}.npz", samples=samples,
                            positions=np.asarray([pos for pos, _ in anns], dtype=np.int32),
                            symbols=np.asarray([symbol for _, symbol in anns], dtype='U1'))
    files = list(output.glob('*.npz'))
    print(f'Packaged {len(files)} recordings; {sum(p.stat().st_size for p in files)/1024**2:.1f} MB')


if __name__ == '__main__':
    main()
