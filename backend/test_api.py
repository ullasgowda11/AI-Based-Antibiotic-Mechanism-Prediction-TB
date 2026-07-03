#!/usr/bin/env python3
"""
Test script for the Multimodal TB Detection API
"""

import requests
import json
import os
import io
from PIL import Image

def test_health():
    """Test the health endpoint"""
    try:
        response = requests.get('http://127.0.0.1:5000/health')
        print("Health Check:")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        print()
        return response.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False

def test_prediction():
    """Test the prediction endpoint with sample files"""
    try:
        # Create sample metabolomics CSV data
        csv_data = "glucose,lactate,creatinine,alanine,citrate\n5.6,1.8,0.9,350,55"

        # Create a simple test image (1x1 pixel)
        from PIL import Image
        import io

        # Create a small test image
        img = Image.new('RGB', (100, 100), color='gray')
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='JPEG')
        img_buffer.seek(0)

        # Prepare files for multipart upload
        files = {
            'image': ('test_image.jpg', img_buffer, 'image/jpeg'),
            'metabolomics': ('test_metabolomics.csv', io.StringIO(csv_data), 'text/csv')
        }

        # Make prediction request
        response = requests.post('http://127.0.0.1:5000/predict', files=files)

        print("Prediction Test:")
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
            print(f"Prediction: {result.get('prediction')}")
            print(f"Confidence: {result.get('confidence')}")
        else:
            print(f"Error: {response.text}")
        print()

        return response.status_code == 200

    except Exception as e:
        print(f"Prediction test failed: {e}")
        return False

def test_error_cases():
    """Test error handling"""
    print("Error Handling Tests:")

    # Test missing image
    try:
        files = {'metabolomics': ('test.csv', io.StringIO("glucose,lactate\n5.6,1.8"), 'text/csv')}
        response = requests.post('http://127.0.0.1:5000/predict', files=files)
        print(f"Missing image - Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Missing image test failed: {e}")

    # Test missing metabolomics
    try:
        from PIL import Image
        img = Image.new('RGB', (10, 10), color='red')
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='PNG')
        img_buffer.seek(0)

        files = {'image': ('test.png', img_buffer, 'image/png')}
        response = requests.post('http://127.0.0.1:5000/predict', files=files)
        print(f"Missing metabolomics - Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Missing metabolomics test failed: {e}")

    print()

if __name__ == '__main__':
    print("Testing Multimodal TB Detection API")
    print("=" * 50)

    # Test health endpoint
    health_ok = test_health()

    if health_ok:
        # Test prediction endpoint
        prediction_ok = test_prediction()

        # Test error cases
        test_error_cases()

        print("Test Summary:")
        print(f"Health Check: {'PASS' if health_ok else 'FAIL'}")
        print(f"Prediction: {'PASS' if prediction_ok else 'FAIL'}")
    else:
        print("API is not running. Please start the server first.")