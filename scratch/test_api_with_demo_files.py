import os
import sys

backend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backend')
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app import app

def test_api():
    client = app.test_client()

    cxr_path = os.path.join('datasets', 'processed', 'demo_inputs', 'cxr', 'demo_chest_xray_test.png')
    csv_path = os.path.join('datasets', 'processed', 'demo_inputs', 'genomics', 'demo_genomic_input.csv')

    with open(cxr_path, 'rb') as f_img, open(csv_path, 'rb') as f_gen:
        data = {
            'image': (f_img, 'demo_chest_xray_test.png', 'image/png'),
            'genomics': (f_gen, 'demo_genomic_input.csv', 'text/csv'),
            'patient_id': 'e6768c04-7852-4263-8970-788c8133938b',
            'condition_id': '28634524-0dab-490c-b9d8-2f566539d954'
        }
        res = client.post('/api/antibiotics/predict', data=data, content_type='multipart/form-data')

    print(f"HTTP Status: {res.status_code}")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    
    payload = res.get_json()
    print("=== API RESPONSE FOR DEMO INPUT FILES ===")
    print(f"Status: {payload['status']}")
    print(f"Patient ID: {payload.get('patient_id')}")
    print(f"Condition ID: {payload.get('condition_id')}")
    print(f"Threshold: {payload['threshold']} ({payload['threshold_type']})")
    print(f"Disclaimer: {payload['disclaimer']}")

    print("\n--- Predictions ---")
    for drug in ['RIF', 'INH', 'EMB', 'STR', 'PZA']:
        item = payload['predictions'][drug]
        b = item['model_breakdown']
        print(f"{drug} ({item['antibiotic_name']}):")
        print(f"  Probability: {item['probability']:.4f}")
        print(f"  Percentage: {item['percentage']:.2f}%")
        print(f"  Prediction: {item['prediction']}")
        print(f"  Model Breakdown -> CXR: {b['cxr_probability']:.4f}, Genomic: {b['genomic_probability']:.4f}, Fusion: {b['fusion_probability']:.4f}")

    h = payload['highest_predicted_resistance']
    print(f"\nHighest Predicted Resistance: {h['antibiotic']} ({h['antibiotic_name']}) with {h['probability']:.4f} ({h['percentage']:.2f}%)")

if __name__ == '__main__':
    test_api()
