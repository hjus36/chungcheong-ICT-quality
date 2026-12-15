"""Public deployment boundaries and end-to-end prediction with an isolated database."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import json
import os
import sys
import tempfile
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '준비패키지'))
from fastapi.testclient import TestClient
from app import app
import quality_service as service


class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ict-public-test-')
        self.env = patch.dict(os.environ, {'ICT_PUBLIC_DEMO': '1', 'ICT_DB_PATH': str(Path(self.temp.name) / 'history.sqlite3')})
        self.env.start()
        service.model_info.cache_clear()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.env.stop()
        service.model_info.cache_clear()
        self.temp.cleanup()

    def test_public_metadata_and_sample_do_not_use_local_private_files(self):
        schema = self.client.get('/schema').json()
        self.assertTrue(schema['public_demo'])
        self.assertFalse(schema['sample_availability']['real'])
        self.assertEqual((schema['max_rows'], schema['history_limit']), (500, 20))
        self.assertEqual(self.client.get('/sample?kind=real').status_code, 404)
        self.assertEqual(self.client.get('/model').json(), json.loads((service.RELEASE / 'benchmark_public.json').read_text(encoding='utf-8')))
        self.assertEqual(self.client.get('/sample?kind=synthetic').content, (service.SHARE / 'synthetic_demo.csv').read_bytes())

    def test_public_example_prediction_and_export(self):
        self.assertEqual(self.client.get('/runs').json()['total'], 0)
        raw = self.client.get('/sample?kind=synthetic').content
        response = self.client.post('/predict', files={'file': ('synthetic_demo.csv', raw)})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result['predicted_rows'], 120)
        self.assertEqual(result['data_scope'], 'synthetic_im')
        self.assertEqual(self.client.get('/runs/' + result['run_id']).json(), result)
        exported = self.client.get('/runs/' + result['run_id'] + '/export')
        self.assertEqual(len(pd.read_csv(BytesIO(exported.content))), 120)

    def test_lot_demo_matches_baseline_and_preserves_units_through_export(self):
        self.assertTrue(self.client.get('/schema').json()['sample_availability']['lot'])
        raw = self.client.get('/sample?kind=lot').content
        self.assertEqual(raw, (service.SHARE / 'lot_demo.csv').read_bytes())
        pressure, stroke = 'DXP_HoldingPressure1', 'CALC_InjectionStroke'
        units = {pressure: 'MPa', stroke: 'cm'}
        request = {'files': {'file': ('lot_demo.csv', raw)}, 'data': {'units': json.dumps(units)}}
        preview = self.client.post('/validate', **request).json()
        self.assertEqual([preview[k] for k in ('input_rows', 'valid_rows', 'error_rows', 'lot_count')], [25, 19, 6, 4])
        result = self.client.post('/predict', **request).json()
        baseline = self.client.post('/predict', files={'file': ('test_upload.csv', self.client.get('/sample?kind=test').content)}).json()
        self.assertEqual(result['summary'], baseline['summary'])
        for key in ('part_id', 'risk_score', 'review_priority', 'imputed_columns', 'outside_training_reference'):
            self.assertEqual([r[key] for r in result['results']], [r[key] for r in baseline['results']])
        self.assertEqual(result['input_units'], units)
        self.assertEqual(result['units'], {pressure: 'bar', stroke: 'mm'})
        self.assertEqual(result['lot_count'], 4)
        self.assertEqual(result['data_scope'], 'synthetic_im')
        url = '/runs/' + result['run_id']
        self.assertEqual(self.client.get(url).json(), result)
        selected = self.client.get(url + '/export', params={'lot_id': 'LOT-ABS-01'})
        rows = pd.read_csv(BytesIO(selected.content))
        self.assertEqual(set(rows['LOT_ID']), {'LOT-ABS-01'})
        self.assertEqual(len(rows), 4)
        row = rows.loc[rows['부품_ID'] == 'UPL-0127'].iloc[0]
        self.assertEqual([row[f'{pressure}_{k}'] for k in ('원본값', '원본단위', '모델입력값', '모델단위')],
                         [1.16093, 'MPa', 11.6093, 'bar'])
        self.assertTrue(pd.isna(row[f'{stroke}_원본값']))
        self.assertTrue(pd.isna(row[f'{stroke}_모델입력값']))
        self.assertIn(stroke, row['결측대체'])
        errors = self.client.get(url + '/export', params={'kind': 'errors', 'lot_id': 'LOT-PP-03'})
        self.assertEqual(pd.read_csv(BytesIO(errors.content))['LOT_ID'].tolist(), ['LOT-PP-03'] * 3)

    def test_free_tier_row_limit_for_csv_and_xlsx(self):
        df = pd.DataFrame({'example': range(501)})
        for name in ('too_many.csv', 'too_many.xlsx'):
            if name.endswith('csv'): raw = df.to_csv(index=False).encode()
            else:
                buffer = BytesIO(); df.to_excel(buffer, index=False); raw = buffer.getvalue()
            response = self.client.post('/preview', files={'file': (name, raw)})
            self.assertEqual(response.status_code, 422)
            self.assertIn('500', response.json()['detail'])

    def test_history_keeps_latest_twenty_only(self):
        for i in range(22):
            service.save_run({'run_id': str(i), 'created_at': f'2026-11-16T00:00:{i:02d}+00:00',
                              'filename': 'synthetic.csv', 'data_scope': 'synthetic_im', 'model_version': 'test', 'predicted_rows': 1})
        history = self.client.get('/runs').json()
        self.assertEqual(history['total'], 20)
        self.assertEqual(history['items'][0]['run_id'], '21')
        self.assertEqual(self.client.get('/runs/0').status_code, 404)
        self.assertEqual(self.client.get('/runs/2').status_code, 200)


if __name__ == '__main__': unittest.main()
