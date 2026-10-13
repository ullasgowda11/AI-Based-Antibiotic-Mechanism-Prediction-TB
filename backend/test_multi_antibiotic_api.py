"""
Integration Test Suite for Phase 3 Multi-Antibiotic API
======================================================
Tests the Flask endpoint POST /api/antibiotics/predict and existing endpoints
across all 15 required verification criteria.
"""

import os
import io
import sys
import json
import time
import hashlib
import unittest
from unittest.mock import patch

# Ensure backend directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import app
from utils.multi_antibiotic_engine import GENOMIC_FEATURES_36
from PIL import Image


class TestMultiAntibioticAPI(unittest.TestCase):
    """Test suite for the Multi-Antibiotic Prediction Flask API."""

    @classmethod
    def setUpClass(cls):
        """Prepare sample inputs and Flask test client."""
        app.config['TESTING'] = True
        cls.client = app.test_client()

        # Create valid synthetic CXR image
        img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        cls.valid_image_bytes = buf.getvalue()

        # Create valid synthetic genomic CSV
        row = {col: 0.0 for col in GENOMIC_FEATURES_36}
        row['age_of_onset'] = 42.0
        row['n_genomic_specimens'] = 1.0
        row['n_sequencing_runs'] = 1.0
        row['mut_gene_katg'] = 1.0
        row['mut_gene_rpob'] = 1.0
        cls.valid_genomic_dict = row

        import pandas as pd
        df = pd.DataFrame([row])
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        cls.valid_genomic_csv_bytes = csv_buf.getvalue().encode('utf-8')

    def test_01_successful_five_antibiotic_request(self):
        """1. Verify successful prediction request returning HTTP 200 and success status."""
        t0 = time.time()
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': (io.BytesIO(self.valid_genomic_csv_bytes), 'genomics.csv'),
                'patient_id': 'TEST-PATIENT-001',
                'condition_id': 'TEST-COND-001'
            },
            content_type='multipart/form-data'
        )
        elapsed_ms = (time.time() - t0) * 1000
        print(f"\n[Test 1] Successful Request Execution Time: {elapsed_ms:.2f} ms")

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'success')
        self.assertEqual(data.get('patient_id'), 'TEST-PATIENT-001')
        self.assertEqual(data.get('condition_id'), 'TEST-COND-001')
        self.assertEqual(data.get('threshold'), 0.50)
        self.assertIn('Provisional Research Threshold', data.get('threshold_type', ''))
        self.assertIn('predictions', data)
        self.assertIn('highest_predicted_resistance', data)
        self.assertIn('disclaimer', data)

    def test_02_missing_image_returns_400(self):
        """2. Verify missing image file returns HTTP 400."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'genomics': (io.BytesIO(self.valid_genomic_csv_bytes), 'genomics.csv')
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('image file is required', data.get('error', '').lower())

    def test_03_missing_genomics_returns_400(self):
        """3. Verify missing genomics input returns HTTP 400."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png')
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('genomic data input is required', data.get('error', '').lower())

    def test_04_invalid_image_returns_400(self):
        """4. Verify corrupted image file returns HTTP 400 without crashing."""
        corrupted_bytes = b'NOT_A_VALID_IMAGE_DATA_CORRUPTED'
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(corrupted_bytes), 'bad_image.png'),
                'genomics': (io.BytesIO(self.valid_genomic_csv_bytes), 'genomics.csv')
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'error')
        self.assertIn('failed to decode', data.get('error', '').lower())

    def test_05_invalid_genomic_input_returns_400(self):
        """5. Verify empty/invalid genomic input returns HTTP 400."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': ''
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertEqual(data.get('status'), 'error')

    def test_06_response_contains_exact_five_antibiotics(self):
        """6. Verify response contains exactly RIF, INH, EMB, STR, PZA."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        expected_drugs = {'RIF', 'INH', 'EMB', 'STR', 'PZA'}
        self.assertEqual(set(data['predictions'].keys()), expected_drugs)

    def test_07_every_probability_in_bounds(self):
        """7. Verify every probability is strictly within [0.0, 1.0]."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()

        for drug, pred in data['predictions'].items():
            prob = pred['probability']
            self.assertTrue(0.0 <= prob <= 1.0, f"Probability out of bounds for {drug}: {prob}")
            bd = pred['model_breakdown']
            self.assertTrue(0.0 <= bd['cxr_probability'] <= 1.0)
            self.assertTrue(0.0 <= bd['genomic_probability'] <= 1.0)
            self.assertTrue(0.0 <= bd['fusion_probability'] <= 1.0)

    def test_08_percentage_equals_probability_times_100(self):
        """8. Verify percentage equals probability * 100 within rounding precision."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        )
        data = response.get_json()
        for drug, pred in data['predictions'].items():
            expected_pct = round(pred['probability'] * 100.0, 1)
            self.assertAlmostEqual(pred['percentage'], expected_pct, delta=0.5)

    def test_09_probabilities_are_independent_not_sum_to_one(self):
        """9. Verify the five probabilities are independent and do not sum to 1."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        )
        data = response.get_json()
        probs = [pred['probability'] for pred in data['predictions'].values()]
        total_prob = sum(probs)
        # Independent marginal probabilities almost never sum to exactly 1.0
        self.assertNotEqual(round(total_prob, 4), 1.0000, "Probabilities were unexpectedly normalized to sum to 1.0!")

    def test_10_highest_resistance_equals_numerical_maximum(self):
        """10. Verify highest_predicted_resistance equals numerical max of five probabilities."""
        response = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        )
        data = response.get_json()
        predictions = data['predictions']
        max_drug = max(predictions.keys(), key=lambda d: predictions[d]['probability'])
        max_prob = predictions[max_drug]['probability']

        hr = data['highest_predicted_resistance']
        self.assertEqual(hr['antibiotic'], max_drug)
        self.assertEqual(hr['probability'], max_prob)

    def test_11_no_softmax_used(self):
        """11. Verify no Softmax activation is used in app.py or multi_antibiotic_engine.py."""
        app_path = os.path.join(BASE_DIR, 'app.py')
        engine_path = os.path.join(BASE_DIR, 'utils', 'multi_antibiotic_engine.py')

        for path in [app_path, engine_path]:
            with open(path, 'r', encoding='utf-8') as f:
                code = f.read()
            self.assertNotIn('nn.softmax', code.lower())
            self.assertNotIn('torch.softmax', code.lower())
            self.assertNotIn('scipy.special.softmax', code.lower())

    def test_12_deterministic_repeated_inference(self):
        """12. Verify same input produces deterministic outputs across repeated requests."""
        res1 = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        ).get_json()

        res2 = self.client.post(
            '/api/antibiotics/predict',
            data={
                'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                'genomics': json.dumps(self.valid_genomic_dict)
            },
            content_type='multipart/form-data'
        ).get_json()

        for drug in ['RIF', 'INH', 'EMB', 'STR', 'PZA']:
            p1 = res1['predictions'][drug]['probability']
            p2 = res2['predictions'][drug]['probability']
            self.assertEqual(p1, p2, f"Nondeterministic prediction for {drug}: {p1} vs {p2}")

    def test_13_existing_api_routes_functional(self):
        """13. Verify existing API endpoints remain functional and health endpoint reports engine."""
        health_res = self.client.get('/health')
        self.assertEqual(health_res.status_code, 200)
        health_data = health_res.get_json()
        self.assertEqual(health_data.get('status'), 'API is running')
        self.assertEqual(health_data.get('multi_antibiotic_engine'), 'ready')

    def test_14_clinical_guidance_engine_not_invoked(self):
        """14. Verify clinical guidance engine is not invoked during multi-antibiotic prediction."""
        with patch('utils.clinical_guidance_engine.ClinicalGuidanceEngine.generate_guidance') as mock_guidance:
            response = self.client.post(
                '/api/antibiotics/predict',
                data={
                    'image': (io.BytesIO(self.valid_image_bytes), 'sample_cxr.png'),
                    'genomics': json.dumps(self.valid_genomic_dict)
                },
                content_type='multipart/form-data'
            )
            self.assertEqual(response.status_code, 200)
            mock_guidance.assert_not_called()

    def test_15_frozen_model_artifacts_unchanged(self):
        """15. Verify all 20 protected model artifacts remain 100% cryptographically unchanged."""
        root_dir = os.path.dirname(BASE_DIR)
        ledger_path = os.path.join(root_dir, 'datasets', 'processed', 'pre_phase2_hashes.json')
        self.assertTrue(os.path.exists(ledger_path), f"Missing hash ledger: {ledger_path}")

        with open(ledger_path, 'r', encoding='utf-8') as f:
            expected_hashes = json.load(f)

        for rel_path, exp_hash in expected_hashes.items():
            full_path = os.path.join(root_dir, rel_path)
            self.assertTrue(os.path.exists(full_path), f"Protected artifact missing: {full_path}")
            with open(full_path, 'rb') as f:
                curr_hash = hashlib.md5(f.read()).hexdigest()
            self.assertEqual(curr_hash, exp_hash, f"Artifact mutated: {full_path}")


if __name__ == '__main__':
    unittest.main()
