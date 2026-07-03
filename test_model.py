"""
Test script for the trained metabolomics model
"""

import requests
import os

# Test the health endpoint
print("Testing health endpoint...")
response = requests.get("http://127.0.0.1:5000/health")
print(f"Health status: {response.status_code}")
print(f"Response: {response.json()}")

# Test prediction with sample data
print("\nTesting prediction endpoint...")
sample_data = """glucose,lactate,creatinine,alanine,citrate
5.6,1.8,0.9,350,55"""

# Save sample data to a temporary file
with open("test_metabolomics.csv", "w") as f:
    f.write(sample_data)

# Create a dummy image file (since we need both image and metabolomics)
from PIL import Image
import numpy as np

# Create a simple test image
img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
img = Image.fromarray(img_array)
img.save("test_image.jpg")

# Make prediction request
with open("test_metabolomics.csv", "rb") as metab_file, open("test_image.jpg", "rb") as img_file:
    files = {
        'metabolomics': ('metabolomics.csv', metab_file, 'text/csv'),
        'image': ('image.jpg', img_file, 'image/jpeg')
    }
    response = requests.post("http://127.0.0.1:5000/predict", files=files)

print(f"Prediction status: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"Prediction result: {result}")
else:
    print(f"Error: {response.text}")

# Clean up test files
os.remove("test_metabolomics.csv")
os.remove("test_image.jpg")