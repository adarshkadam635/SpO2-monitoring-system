"""Regenerate the notebook entry point from the shared local pipeline."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'SpO2.ipynb'
notebook = json.loads(path.read_text(encoding='utf-8'))
notebook['metadata'].pop('colab', None)


def markdown(source):
    return dict(cell_type='markdown', metadata={}, source=source.splitlines(True))


def code(source):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=source.splitlines(True))


notebook['cells'] = [
    markdown('# Pulse: local ECG research pipeline\n\n'
             'MIT-BIH contains ECG, not SpO2. Select the project `.venv` interpreter. '
             'This notebook uses the same training and preprocessing as the dashboard.'),
    code('''from pathlib import Path
import sys
import json
import subprocess
import os

root = Path.cwd()
assert (root / "train.py").exists(), "Open the notebook from the project root"
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
print("Python:", sys.executable)
'''),
    markdown('## Train locally\n\nFive epochs, up to 600 beats per non-paced record. '
             'Records are split before training; records 201 and 202 stay together. '
             'Increase epochs or the sample cap for a longer experiment.'),
    code('''subprocess.run([sys.executable, "train.py", "--epochs", "5",
                "--max-per-record", "600"], check=True)
'''),
    markdown('## Inspect held-out evaluation'),
    code('''report = json.loads((root / "artifacts" / "metrics.json").read_text())
print(json.dumps(report["metrics"], indent=2))
print(json.dumps(report["partitions"], indent=2))
'''),
    code('''import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for key in ["loss", "val_loss"]:
    axes[0].plot(report["history"][key], label=key)
axes[0].set(title="Training and validation loss", xlabel="Epoch (zero based)")
axes[0].legend()
cm = report["metrics"]["confusion_matrix"]
axes[1].imshow(cm, cmap="Blues")
axes[1].set_xticks([0, 1], ["Normal", "Abnormal"])
axes[1].set_yticks([0, 1], ["Normal", "Abnormal"])
axes[1].set(xlabel="Predicted", ylabel="Reference", title="Held-out confusion matrix")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, str(cm[i][j]), ha="center", va="center",
                     color="white" if cm[i][j] > max(map(max, cm))/2 else "black")
plt.tight_layout()
plt.show()
'''),
    markdown('## Analyze a local ECG window\n\nThe score describes the selected center beat. '
             'It is not a diagnosis or an oxygen-saturation measurement.'),
    code('''from ecg import window, FS
from app import predict

samples, center, symbol = window("100", 1)
print("Annotation:", symbol)
print(predict(samples))
plt.figure(figsize=(12, 3))
plt.plot([i / FS for i in range(len(samples))], samples)
plt.xlabel("Seconds")
plt.ylabel("Digital amplitude")
plt.title("Recorded ECG window (lead 1)")
plt.show()
'''),
    markdown('## Open the interface\n\nRun `.venv\\Scripts\\python.exe app.py` in a terminal '
             'and open http://127.0.0.1:5000. Restart after retraining. '
             'See README.md for setup, upload format, limitations, and verification.')
]
notebook['metadata']['kernelspec'] = dict(
    display_name='Python 3 (project .venv)', language='python', name='python3')
path.write_text(json.dumps(notebook, indent=1, ensure_ascii=True) + '\n', encoding='utf-8')
print('Updated notebook')
