/**
 * TB-OS V2.0 — Five-Antibiotic Resistance Prediction API Service
 * =============================================================
 * Consumes the frozen multi-antibiotic inference backend:
 *   POST /api/antibiotics/predict
 *
 * Rules:
 * - Single source of truth is the Flask backend MultiAntibioticEngine.
 * - Zero client-side ML calculation or normalization.
 * - Validates response schema and preserves raw probability values.
 */

const API_BASE = (typeof import.meta !== 'undefined' && import.meta.env && import.meta.env.VITE_API_URL) 
  ? import.meta.env.VITE_API_URL 
  : "http://127.0.0.1:5000";

export const REQUIRED_ANTIBIOTICS = ['RIF', 'INH', 'EMB', 'STR', 'PZA'];

/**
 * Validates that the returned API payload strictly conforms to the expected 5-drug schema.
 * @param {object} data - Parsed JSON from backend
 * @throws {Error} If response is missing required fields or drugs
 */
export function validateAntibioticResponse(data) {
  if (!data || typeof data !== 'object') {
    throw new Error("Prediction response was incomplete or invalid.");
  }

  if (data.status !== 'success') {
    throw new Error(data.error || "Prediction request did not succeed.");
  }

  if (!data.predictions || typeof data.predictions !== 'object') {
    throw new Error("Prediction response was incomplete or invalid: missing predictions.");
  }

  for (const ab of REQUIRED_ANTIBIOTICS) {
    const item = data.predictions[ab];
    if (!item) {
      throw new Error(`Prediction response was incomplete: missing ${ab} output.`);
    }

    if (
      typeof item.probability !== 'number' ||
      typeof item.percentage !== 'number' ||
      !item.prediction ||
      !item.model_breakdown
    ) {
      throw new Error(`Prediction response was malformed for ${ab}.`);
    }

    const { model_breakdown } = item;
    if (
      typeof model_breakdown.cxr_probability !== 'number' ||
      typeof model_breakdown.genomic_probability !== 'number' ||
      typeof model_breakdown.fusion_probability !== 'number'
    ) {
      throw new Error(`Prediction model breakdown was malformed for ${ab}.`);
    }
  }

  if (!data.highest_predicted_resistance || typeof data.highest_predicted_resistance !== 'object') {
    throw new Error("Prediction response was incomplete: missing highest predicted resistance summary.");
  }

  return true;
}

/**
 * Sends a multimodal prediction request (CXR + Genomics) to the backend.
 *
 * @param {FormData} formData - Multipart form data containing:
 *   - image (File): CXR image (PNG, JPG, JPEG)
 *   - genomics (File|string): Genomic CSV/JSON file or text
 *   - patient_id (optional string)
 *   - condition_id (optional string)
 * @returns {Promise<object>} The validated API response
 */
export async function predictAntibioticResistance(formData) {
  const endpoint = `${API_BASE}/api/antibiotics/predict`;

  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      body: formData,
      // Do not set Content-Type header manually; browser automatically sets multipart/form-data boundary
    });
  } catch (networkErr) {
    console.error("Network error calling /api/antibiotics/predict:", networkErr);
    throw new Error(
      "Unable to connect to the prediction server. Please verify that the backend is running and try again."
    );
  }

  if (!response.ok) {
    let errorMsg = `Server error (${response.status})`;
    try {
      const errorJson = await response.json();
      if (errorJson && errorJson.error) {
        errorMsg = errorJson.error;
      }
    } catch {
      // Non-JSON response
      if (response.status === 400) {
        errorMsg = "Invalid request data. Please check your uploaded CXR image and genomic files.";
      } else if (response.status === 500) {
        errorMsg = "Prediction service encountered an internal error. Please try again.";
      }
    }

    // Format human-friendly messages for known error conditions
    if (errorMsg.includes("CXR image file is required")) {
      errorMsg = "CXR image file is required.";
    } else if (errorMsg.includes("must be in JPG or PNG format")) {
      errorMsg = "Please upload a valid PNG or JPG chest X-ray.";
    } else if (errorMsg.includes("Genomic data input is required")) {
      errorMsg = "Genomic data input is required.";
    } else if (errorMsg.includes("Invalid genomic data") || errorMsg.includes("Failed to decode")) {
      errorMsg = "Invalid genomic data. Please check the uploaded file.";
    }

    const err = new Error(errorMsg);
    err.status = response.status;
    throw err;
  }

  let data;
  try {
    data = await response.json();
  } catch (parseErr) {
    console.error("JSON parse error:", parseErr);
    throw new Error("Prediction response was incomplete or invalid.");
  }

  // Validate response contract
  validateAntibioticResponse(data);

  return data;
}

export default {
  predictAntibioticResistance,
  validateAntibioticResponse,
  API_BASE,
  REQUIRED_ANTIBIOTICS,
};
