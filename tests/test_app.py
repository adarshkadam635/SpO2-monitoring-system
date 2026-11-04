import unittest
import json
import threading
import re
from io import BytesIO
from unittest.mock import patch
from PIL import Image, ImageDraw
from urllib.request import urlopen
from werkzeug.serving import make_server
import numpy as np
from app import app
from ecg import ROOT, PACED, annotations, signal, preprocess, records, window
from ecg_image import image_samples
from inference import ECGModel


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_dashboard_and_assets(self):
        for path in ['/', '/static/app.js', '/static/style.css']:
            with self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers['Cache-Control'], 'no-store')

    def test_dashboard_contains_script_controls(self):
        html = self.client.get('/').get_data(as_text=True)
        script = (ROOT / 'static/app.js').read_text(encoding='utf-8')
        identifiers = set(re.findall(r'''id="([^"]+)"''', html))
        controls = set(re.findall(r"\$\('([^']+)'\)", script))
        self.assertFalse(controls - identifiers, f'Missing controls: {controls - identifiers}')

    def test_live_http_server(self):
        server = make_server('127.0.0.1', 0, app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{server.server_port}'
            with urlopen(base, timeout=10) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b'Health observatory', response.read())
            with urlopen(base + '/api/status', timeout=10) as response:
                self.assertEqual(len(json.load(response)['records']), 48)
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

    def test_preprocessing_rejects_invalid_windows(self):
        for values in ([1]*720, [1, 2], [float('nan')]*720):
            with self.assertRaises(ValueError):
                preprocess(values)

    def test_preprocessing_is_offset_and_scale_invariant(self):
        raw, _, _ = window('100', 1)
        self.assertTrue(np.allclose(preprocess(raw), preprocess(raw * 2 + 100), atol=1e-5))
        self.assertEqual(preprocess(raw).shape, (180,))

    def test_invalid_uploads(self):
        for body in ({}, {'samples':[1]*720,'sample_rate':360},
                     {'samples':[1,2],'sample_rate':360},
                     {'samples':['bad']*720,'sample_rate':360},
                     {'samples':[True]*720,'sample_rate':360},
                     {'samples':[1]*720,'sample_rate':250}):
            response = self.client.post('/api/analyze', json=body)
            self.assertEqual(response.status_code, 400)
            self.assertIn('error', response.json)

    def test_record_validation(self):
        self.assertEqual(self.client.get('/api/record/999').status_code, 400)
        self.assertEqual(self.client.get('/api/record/100/beat/99999').status_code, 400)
        self.assertEqual(self.client.get('/api/record/102/beat/1').status_code, 400)

    def waveform_image(self, format='PNG'):
        image = Image.new('RGB', (900, 300), 'white')
        raw, _, _ = window('100', 1)
        ys = 260 - (raw - raw.min()) / np.ptp(raw) * 220
        points = [(20 + i * 860 / 719, float(y)) for i, y in enumerate(ys)]
        ImageDraw.Draw(image).line(points, fill='black', width=2)
        stream = BytesIO()
        image.save(stream, format=format)
        stream.seek(0)
        return stream

    def test_image_digitization_tracks_signal(self):
        raw, _, _ = window('100', 1)
        for format in ('PNG', 'JPEG', 'WEBP'):
            samples = image_samples(self.waveform_image(format))
            self.assertEqual(len(samples), 720)
            self.assertGreater(np.corrcoef(raw, samples)[0, 1], .98)

    def test_image_upload_runs_inference(self):
        with patch('app.predict', return_value={
                'prediction': 'Normal', 'abnormal_probability': .2, 'threshold': .5}) as prediction:
            response = self.client.post('/api/analyze-image', data={
                'image': (self.waveform_image(), 'ecg.png'), 'duration_seconds': '2'})
        self.assertEqual(response.status_code, 200)
        prediction.assert_called_once()
        self.assertEqual(response.json['input_type'], 'image')
        self.assertEqual(len(response.json['samples']), 720)
        self.assertIn('not been evaluated', response.json['warning'])

    def test_invalid_images(self):
        blank = BytesIO()
        Image.new('RGB', (900, 300), 'white').save(blank, format='PNG')
        for data in ({}, {'image': (self.waveform_image(), 'ecg.png')},
                     {'image': (BytesIO(b'bad image'), 'ecg.png'), 'duration_seconds': '2'},
                     {'image': (BytesIO(blank.getvalue()), 'blank.png'), 'duration_seconds': '2'},
                     {'image': (BytesIO(b'x' * (8 * 1024 * 1024 + 1)), 'large.png'),
                      'duration_seconds': '2'}):
            response = self.client.post('/api/analyze-image', data=data)
            self.assertEqual(response.status_code, 400)
            self.assertIn('error', response.json)

    def test_record_metadata(self):
        response = self.client.get('/api/record/100')
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json['beats'], 100)

    def test_bundled_recordings_preserve_original_data(self):
        for path in sorted((ROOT/'recordings').glob('*.npz')):
            with self.subTest(record=path.stem), np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['samples'], signal(path.stem))
                self.assertEqual(list(zip(data['positions'].tolist(), data['symbols'].tolist())),
                                 annotations(path.stem))

    def test_hosted_recording_selection_and_replay(self):
        signal.cache_clear()
        annotations.cache_clear()
        try:
            with patch('ecg.DATA', ROOT/'.cache/no-recording-archive'):
                hosted = self.client.get('/api/status').json['records']
                self.assertEqual(len(hosted), 44)
                self.assertFalse(set(hosted) & PACED)
                for record in hosted:
                    with self.subTest(record=record):
                        metadata = self.client.get(f'/api/record/{record}').json
                        self.assertGreater(metadata['eligible_beats'], 0)
                        for beat in (metadata['first_beat'], metadata['last_beat']):
                            response = self.client.get(f'/api/record/{record}/beat/{beat}')
                            self.assertEqual(response.status_code, 200)
                            self.assertEqual(len(response.json['samples']), 720)
                first = self.client.get('/api/record/100').json['first_beat']
                positions = [self.client.get(f'/api/record/100/beat/{beat}').json['sample']
                             for beat in range(first, first + 3)]
                self.assertEqual(positions, sorted(set(positions)))
        finally:
            signal.cache_clear()
            annotations.cache_clear()

    def test_deployment_without_recording_archive(self):
        with patch('app.records', return_value=[]), patch.dict('os.environ', {'VERCEL': '1'}):
            status = self.client.get('/api/status').json
            self.assertTrue(status['model_ready'])
            self.assertEqual(status['records'], [])
            self.assertEqual(status['image_max_bytes'], 4 * 1024 * 1024)
            response = self.client.post('/api/analyze-image', data={
                'image': (self.waveform_image('JPEG'), 'ecg.jpg'), 'duration_seconds': '2'})
            self.assertEqual(response.status_code, 200)

    @unittest.skipUnless((ROOT/'artifacts/ecg_model.keras').exists(), 'Local Keras model required')
    def test_numpy_inference_matches_tensorflow(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest('TensorFlow is a training-only dependency')
        reference = tf.keras.models.load_model(ROOT/'artifacts/ecg_model.keras', compile=False)
        model = ECGModel(ROOT/'model/ecg_weights.npz')
        inputs = [preprocess(window(rec, beat)[0])
                  for rec in ('100', '101', '105', '108', '119', '200') for beat in (1, 10, 50)]
        expected = reference(np.asarray(inputs)[:, :, None], training=False).numpy().ravel()
        actual = np.asarray([model.predict(x) for x in inputs])
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless((ROOT/'artifacts/ecg_model.keras').exists(), 'Train model first')
    def test_real_model_and_upload_agree(self):
        result = self.client.get('/api/record/100/beat/1')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json['samples']),720)
        uploaded = self.client.post('/api/analyze', json={
            'samples':result.json['samples'],'sample_rate':360})
        self.assertEqual(uploaded.status_code,200)
        self.assertAlmostEqual(result.json['abnormal_probability'],
                               uploaded.json['abnormal_probability'],places=6)
        self.assertGreaterEqual(result.json['abnormal_probability'],0)
        self.assertLessEqual(result.json['abnormal_probability'],1)
        image_result = self.client.post('/api/analyze-image', data={
            'image': (self.waveform_image(), 'ecg.png'), 'duration_seconds': '2'})
        self.assertEqual(image_result.status_code, 200)
        self.assertIn(image_result.json['prediction'], ('Normal', 'Abnormal'))
        self.assertGreaterEqual(image_result.json['abnormal_probability'], 0)
        self.assertLessEqual(image_result.json['abnormal_probability'], 1)

    @unittest.skipUnless((ROOT/'artifacts/metrics.json').exists(), 'Train model first')
    def test_evaluation_has_disjoint_patient_groups(self):
        report = self.client.get('/api/status').json['report']
        partitions = [set(part['records']) for part in report['partitions'].values()]
        for i, left in enumerate(partitions):
            for right in partitions[i+1:]:
                self.assertFalse(left & right)
                self.assertFalse('201' in left and '202' in right)
                self.assertFalse('202' in left and '201' in right)
        self.assertEqual(sum(map(sum, report['metrics']['confusion_matrix'])),
                         report['partitions']['test']['windows'])


if __name__ == '__main__':
    unittest.main()
