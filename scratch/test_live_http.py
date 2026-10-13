import requests
import os

url = 'http://127.0.0.1:5000/api/antibiotics/predict'
cxr_path = os.path.join('datasets', 'processed', 'demo_inputs', 'cxr', 'demo_chest_xray_test.png')
csv_path = os.path.join('datasets', 'processed', 'demo_inputs', 'genomics', 'demo_genomic_input.csv')

with open(cxr_path, 'rb') as f_img, open(csv_path, 'rb') as f_gen:
    files = {
        'image': ('demo_chest_xray_test.png', f_img, 'image/png'),
        'genomics': ('demo_genomic_input.csv', f_gen, 'text/csv')
    }
    data = {'patient_id': 'PT-DEMO', 'condition_id': 'COND-DEMO'}
    r = requests.post(url, files=files, data=data)

print(f"HTTP Status: {r.status_code}")
res = r.json()
print(f"Status: {res.get('status')}")
print(f"Highest: {res.get('highest_predicted_resistance')}")
for drug, val in res.get('predictions', {}).items():
    print(f"{drug}: {val['percentage']:.2f}% -> {val['prediction']}")
