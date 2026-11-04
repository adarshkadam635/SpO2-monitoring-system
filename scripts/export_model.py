"""Export an existing Keras model for lightweight web deployment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg import ROOT
from inference import export_model


if __name__ == '__main__':
    import tensorflow as tf
    model = tf.keras.models.load_model(ROOT / 'artifacts/ecg_model.keras', compile=False)
    output = ROOT / 'model'
    output.mkdir(exist_ok=True)
    export_model(model, output / 'ecg_weights.npz')
    (output / 'metrics.json').write_bytes((ROOT / 'artifacts/metrics.json').read_bytes())
    print('Exported deployment model to', output)
