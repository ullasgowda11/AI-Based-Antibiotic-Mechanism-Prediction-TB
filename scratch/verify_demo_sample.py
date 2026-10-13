import sys
import os
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.abspath('backend'))
from utils.multi_antibiotic_engine import MultiAntibioticEngine, GENOMIC_FEATURES_36

def test_demo_sample():
    engine = MultiAntibioticEngine(device='cpu')

    cid = '28634524-0dab-490c-b9d8-2f566539d954'
    pid = 'e6768c04-7852-4263-8970-788c8133938b'
    cxr_path = os.path.join('datasets', 'processed', 'cxr', f'{cid}.png')
    img = Image.open(cxr_path)

    df_gen = pd.read_csv('datasets/processed/genomic_features.csv')
    row = df_gen[df_gen['condition_id'] == cid]
    row_36 = row[GENOMIC_FEATURES_36]

    res = engine.predict(image=img, genomic_data=row_36, patient_id=pid, condition_id=cid)

    print('=== PREDICTION RESULTS FOR TEST SAMPLE ===')
    print('Status:', res['status'])
    print('Patient:', res['patient_id'])
    print('Condition:', res['condition_id'])
    print('Threshold:', res['threshold'], f"({res['threshold_type']})")
    for k, v in res['predictions'].items():
        prob = v['probability']
        pct = v['percentage']
        pred = v['prediction']
        name = v['antibiotic_name']
        b = v['model_breakdown']
        cxr = b['cxr_probability']
        gen = b['genomic_probability']
        fus = b['fusion_probability']
        print(f"{k} ({name}): Prob={prob:.4f} ({pct:.2f}%) -> {pred}")
        print(f"   Breakdown: CXR={cxr:.4f}, Gen={gen:.4f}, Fusion={fus:.4f}")

    h = res['highest_predicted_resistance']
    print(f"Highest Predicted Resistance: {h['antibiotic']} ({h['antibiotic_name']}) = {h['percentage']:.2f}%")

if __name__ == '__main__':
    test_demo_sample()
