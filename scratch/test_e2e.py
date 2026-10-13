import io
import sys
import os

# Add backend directory to sys.path
backend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend')
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from PIL import Image
from app import app

def run_tests():
    client = app.test_client()

    # 1. Create a synthetic test CXR image
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_bytes = img_byte_arr.getvalue()

    # 2. Create 36 genomic features in CSV format
    features = [f'feat_{i}' for i in range(36)]
    header = ','.join(features)
    row_vals = ','.join(['0.5'] * 36)
    genomic_csv = f'{header}\n{row_vals}'

    url = '/api/antibiotics/predict'

    # 3. Call POST /api/antibiotics/predict (Call 1)
    data1 = {
        'image': (io.BytesIO(img_bytes), 'test_cxr.jpg', 'image/jpeg'),
        'genomics': (io.BytesIO(genomic_csv.encode('utf-8')), 'genomics.csv', 'text/csv'),
        'patient_id': 'TEST-E2E-P1',
        'condition_id': 'TEST-E2E-C1'
    }
    r1 = client.post(url, data=data1, content_type='multipart/form-data')
    print(f'E2E Call 1 Status: {r1.status_code}')
    assert r1.status_code == 200, f'Expected 200, got {r1.status_code}'
    res1 = r1.get_json()

    # Call 2: Determinism test with identical input
    data2 = {
        'image': (io.BytesIO(img_bytes), 'test_cxr.jpg', 'image/jpeg'),
        'genomics': (io.BytesIO(genomic_csv.encode('utf-8')), 'genomics.csv', 'text/csv'),
        'patient_id': 'TEST-E2E-P1',
        'condition_id': 'TEST-E2E-C1'
    }
    r2 = client.post(url, data=data2, content_type='multipart/form-data')
    print(f'E2E Call 2 Status: {r2.status_code}')
    assert r2.status_code == 200
    res2 = r2.get_json()

    # Verify all 5 drugs
    drugs = ['RIF', 'INH', 'EMB', 'STR', 'PZA']
    assert set(res1['predictions'].keys()) == set(drugs), 'Predictions keys do not match 5 drugs'

    deterministic = True
    for d in drugs:
        p1 = res1['predictions'][d]['probability']
        p2 = res2['predictions'][d]['probability']
        perc = res1['predictions'][d]['percentage']
        pred = res1['predictions'][d]['prediction']
        cxr_p = res1['predictions'][d]['model_breakdown']['cxr_probability']
        gen_p = res1['predictions'][d]['model_breakdown']['genomic_probability']
        fus_p = res1['predictions'][d]['model_breakdown']['fusion_probability']
        print(f'  {d}: Prob={p1:.4f} ({perc:.2f}%) -> {pred} | CXR={cxr_p:.4f}, Gen={gen_p:.4f}, Fusion={fus_p:.4f}')
        if p1 != p2:
            deterministic = False

    print(f'Determinism Check: {"PASSED (Identical outputs)" if deterministic else "FAILED"}')
    assert deterministic, 'Determinism check failed'

    # Check highest predicted resistance
    highest = res1['highest_predicted_resistance']
    print(f'Highest Predicted Resistance: {highest["antibiotic"]} ({highest["antibiotic_name"]}) = {highest["percentage"]:.2f}%')

    # Check disclaimer
    print(f'Disclaimer: {res1["disclaimer"][:60]}...')

    # Error 1: Missing image
    r_no_img = client.post(url, data={'genomics': (io.BytesIO(genomic_csv.encode('utf-8')), 'genomics.csv', 'text/csv')}, content_type='multipart/form-data')
    print(f'Missing Image -> HTTP {r_no_img.status_code}: {r_no_img.get_json().get("error")}')
    assert r_no_img.status_code == 400

    # Error 2: Missing genomics
    r_no_gen = client.post(url, data={'image': (io.BytesIO(img_bytes), 'test_cxr.jpg', 'image/jpeg')}, content_type='multipart/form-data')
    print(f'Missing Genomics -> HTTP {r_no_gen.status_code}: {r_no_gen.get_json().get("error")}')
    assert r_no_gen.status_code == 400

    # Error 3: Invalid image format (txt)
    r_inv_img = client.post(url, data={'image': (io.BytesIO(b'not an image'), 'test.txt', 'text/plain'), 'genomics': (io.BytesIO(genomic_csv.encode('utf-8')), 'genomics.csv', 'text/csv')}, content_type='multipart/form-data')
    print(f'Invalid Image Format -> HTTP {r_inv_img.status_code}: {r_inv_img.get_json().get("error")}')
    assert r_inv_img.status_code == 400

    # Error 4: Empty genomic input
    r_inv_gen = client.post(url, data={'image': (io.BytesIO(img_bytes), 'test_cxr.jpg', 'image/jpeg'), 'genomics': ''}, content_type='multipart/form-data')
    print(f'Empty Genomic Format -> HTTP {r_inv_gen.status_code}: {r_inv_gen.get_json().get("error")}')
    assert r_inv_gen.status_code == 400

    print('\n======================================================')
    print('ALL MANUAL E2E, DETERMINISM & ERROR CHECKS PASSED!')
    print('======================================================')

if __name__ == '__main__':
    run_tests()
