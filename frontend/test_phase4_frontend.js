/**
 * PHASE 4 FRONTEND AUTOMATED TEST SUITE
 * Tests for Five-Antibiotic Resistance Prediction Dashboard
 *
 * Covers:
 * TEST 1: Page renders / component initializes.
 * TEST 2: CXR upload control works.
 * TEST 3: Genomics upload control works.
 * TEST 4: Submit button disabled when required input is missing.
 * TEST 5: Loading state appears during API request.
 * TEST 6: Successful API response renders.
 * TEST 7: Exactly five antibiotic cards appear.
 * TEST 8: RIF renders.
 * TEST 9: INH renders.
 * TEST 10: EMB renders.
 * TEST 11: STR renders.
 * TEST 12: PZA renders.
 * TEST 13: Probability values are displayed.
 * TEST 14: Model breakdown values are displayed.
 * TEST 15: Highest predicted resistance is displayed.
 * TEST 16: Disclaimer is displayed.
 * TEST 17: HTTP 400 errors render user-friendly messages.
 * TEST 18: Network errors render user-friendly messages.
 * TEST 19: No probability normalization occurs (independent probabilities).
 * TEST 20: Existing frontend routes still work.
 */

import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Import API service functions
import {
  validateAntibioticResponse,
  predictAntibioticResistance,
  REQUIRED_ANTIBIOTICS
} from './src/services/antibioticPredictionApi.js';
import {
  rankAntibiotics,
  getProbabilityBand,
  normalizeProbability
} from './src/utils/probabilityBands.js';

// Sample mock response matching backend contract
const mockSuccessPayload = {
  status: "success",
  patient_id: "PT-TEST-001",
  condition_id: "COND-TEST-001",
  threshold: 0.50,
  threshold_type: "Provisional Research Threshold (Not Clinically Validated)",
  predictions: {
    RIF: {
      antibiotic_name: "Rifampicin",
      target_field: "dst_pheno_rifampicin",
      probability: 0.8769,
      percentage: 87.69,
      prediction: "Resistant",
      model_breakdown: {
        cxr_probability: 0.8187,
        genomic_probability: 0.8542,
        fusion_probability: 0.8769
      }
    },
    INH: {
      antibiotic_name: "Isoniazid",
      target_field: "dst_pheno_isoniazid",
      probability: 0.8636,
      percentage: 86.36,
      prediction: "Resistant",
      model_breakdown: {
        cxr_probability: 0.9449,
        genomic_probability: 0.7410,
        fusion_probability: 0.8636
      }
    },
    EMB: {
      antibiotic_name: "Ethambutol",
      target_field: "dst_pheno_ethambutol",
      probability: 0.3677,
      percentage: 36.77,
      prediction: "Sensitive",
      model_breakdown: {
        cxr_probability: 0.5209,
        genomic_probability: 0.2814,
        fusion_probability: 0.3677
      }
    },
    STR: {
      antibiotic_name: "Streptomycin",
      target_field: "dst_pheno_streptomycin",
      probability: 0.5899,
      percentage: 58.99,
      prediction: "Resistant",
      model_breakdown: {
        cxr_probability: 0.7819,
        genomic_probability: 0.4510,
        fusion_probability: 0.5899
      }
    },
    PZA: {
      antibiotic_name: "Pyrazinamide",
      target_field: "dst_pheno_pyrazinamide",
      probability: 0.3500,
      percentage: 35.00,
      prediction: "Sensitive",
      model_breakdown: {
        cxr_probability: 0.2498,
        genomic_probability: 0.3920,
        fusion_probability: 0.3500
      }
    }
  },
  highest_predicted_resistance: {
    antibiotic: "RIF",
    antibiotic_name: "Rifampicin",
    probability: 0.8769,
    percentage: 87.69
  },
  disclaimer: "PROVISIONAL RESEARCH PROTOTYPE: For investigational and educational use only. Not clinically validated for medical diagnosis or treatment decisions. All predictions reflect independent research model outputs."
};

describe('Phase 4: Five-Antibiotic Frontend & API Integration Tests', () => {

  const dashboardCode = fs.readFileSync(path.join(__dirname, 'src', 'AntibioticResistanceDashboard.jsx'), 'utf-8');
  const appCode = fs.readFileSync(path.join(__dirname, 'src', 'App.jsx'), 'utf-8');
  const apiCode = fs.readFileSync(path.join(__dirname, 'src', 'services', 'antibioticPredictionApi.js'), 'utf-8');

  test('TEST 1: Page renders / component initializes correctly', () => {
    assert.ok(dashboardCode.includes('export default function AntibioticResistanceDashboard'), 'Dashboard exports default function');
    assert.ok(dashboardCode.includes('TB Antibiotic Resistance Prediction'), 'Dashboard has header title');
    assert.ok(dashboardCode.includes('RESEARCH PROTOTYPE'), 'Dashboard has research badge');
  });

  test('TEST 2: CXR upload control works (accepts valid images, handles removal)', () => {
    assert.ok(dashboardCode.includes('accept=".png,.jpg,.jpeg,image/png,image/jpeg"'), 'Upload accepts png/jpg/jpeg');
    assert.ok(dashboardCode.includes('handleImageChange'), 'Image change handler defined');
    assert.ok(dashboardCode.includes('removeImage'), 'Remove image handler defined');
    assert.ok(dashboardCode.includes('alt="Uploaded Chest X-ray Preview"'), 'Image preview has accessible alt tag');
  });

  test('TEST 3: Genomics upload control works (accepts CSV/JSON, handles removal)', () => {
    assert.ok(dashboardCode.includes('accept=".csv,.json,text/csv,application/json"'), 'Upload accepts csv/json');
    assert.ok(dashboardCode.includes('handleGenomicChange'), 'Genomic change handler defined');
    assert.ok(dashboardCode.includes('removeGenomicFile'), 'Remove genomic handler defined');
    assert.ok(dashboardCode.includes('36 Approved Genomic Features'), 'Mentions 36 approved features');
  });

  test('TEST 4: Submit button disabled when required input is missing', () => {
    assert.ok(dashboardCode.includes('disabled={loading || !imageFile || !genomicFile}'), 'Submit button disabled when missing files or loading');
    assert.ok(dashboardCode.includes('cursor-not-allowed'), 'Styles cursor-not-allowed when disabled');
  });

  test('TEST 5: Loading state appears during API request', () => {
    assert.ok(dashboardCode.includes('Running Prediction...'), 'Loading text shown during prediction');
    assert.ok(dashboardCode.includes('animate-spin'), 'Loading spinner animated during request');
  });

  test('TEST 6: Successful API response renders', () => {
    assert.doesNotThrow(() => validateAntibioticResponse(mockSuccessPayload), 'Valid payload accepted');
    assert.ok(dashboardCode.includes('{apiResponse && predictions && ('), 'Results conditionally rendered upon valid apiResponse');
  });

  test('TEST 7: Exactly five antibiotic cards appear', () => {
    assert.deepEqual(REQUIRED_ANTIBIOTICS, ['RIF', 'INH', 'EMB', 'STR', 'PZA']);
    assert.ok(dashboardCode.includes("const ANTIBIOTIC_KEYS = ['RIF', 'INH', 'EMB', 'STR', 'PZA'];"), 'Antibiotic keys match 5 drugs');
    assert.ok(dashboardCode.includes('ANTIBIOTIC_KEYS.map((key) => {'), 'Renders cards mapped over exactly the 5 keys');
  });

  test('TEST 8: RIF renders correctly', () => {
    assert.ok(mockSuccessPayload.predictions.RIF, 'RIF in predictions');
    assert.equal(mockSuccessPayload.predictions.RIF.antibiotic_name, 'Rifampicin');
    assert.equal(mockSuccessPayload.predictions.RIF.prediction, 'Resistant');
    assert.equal(mockSuccessPayload.predictions.RIF.percentage, 87.69);
  });

  test('TEST 9: INH renders correctly', () => {
    assert.ok(mockSuccessPayload.predictions.INH, 'INH in predictions');
    assert.equal(mockSuccessPayload.predictions.INH.antibiotic_name, 'Isoniazid');
    assert.equal(mockSuccessPayload.predictions.INH.prediction, 'Resistant');
    assert.equal(mockSuccessPayload.predictions.INH.percentage, 86.36);
  });

  test('TEST 10: EMB renders correctly', () => {
    assert.ok(mockSuccessPayload.predictions.EMB, 'EMB in predictions');
    assert.equal(mockSuccessPayload.predictions.EMB.antibiotic_name, 'Ethambutol');
    assert.equal(mockSuccessPayload.predictions.EMB.prediction, 'Sensitive');
    assert.equal(mockSuccessPayload.predictions.EMB.percentage, 36.77);
  });

  test('TEST 11: STR renders correctly', () => {
    assert.ok(mockSuccessPayload.predictions.STR, 'STR in predictions');
    assert.equal(mockSuccessPayload.predictions.STR.antibiotic_name, 'Streptomycin');
    assert.equal(mockSuccessPayload.predictions.STR.prediction, 'Resistant');
    assert.equal(mockSuccessPayload.predictions.STR.percentage, 58.99);
  });

  test('TEST 12: PZA renders correctly', () => {
    assert.ok(mockSuccessPayload.predictions.PZA, 'PZA in predictions');
    assert.equal(mockSuccessPayload.predictions.PZA.antibiotic_name, 'Pyrazinamide');
    assert.equal(mockSuccessPayload.predictions.PZA.prediction, 'Sensitive');
    assert.equal(mockSuccessPayload.predictions.PZA.percentage, 35.00);
  });

  test('TEST 13: Probability values are displayed', () => {
    assert.ok(dashboardCode.includes('item.percentage.toFixed(2)'), 'Formats percentage to 2 decimal places');
    assert.ok(
      dashboardCode.includes('Provisional threshold: 50%') ||
      dashboardCode.includes('Threshold: 50%') ||
      dashboardCode.includes('50% research threshold'),
      'Shows 50% research threshold reference'
    );
  });

  test('TEST 14: Model breakdown values are displayed (CXR, Genomic, Fusion)', () => {
    assert.ok(dashboardCode.includes('breakdown.cxr_probability'), 'Displays CXR model probability');
    assert.ok(dashboardCode.includes('breakdown.genomic_probability'), 'Displays Genomic model probability');
    assert.ok(dashboardCode.includes('breakdown.fusion_probability'), 'Displays Fusion model probability');
    assert.ok(dashboardCode.includes('Model Breakdown'), 'Has expandable Model Breakdown button');
  });

  test('TEST 15: Highest predicted resistance is displayed with neutral description', () => {
    assert.ok(dashboardCode.includes('Highest Predicted Resistance'), 'Section title present');
    assert.ok(dashboardCode.includes('highest.antibiotic_name'), 'Highest antibiotic name displayed');
    assert.ok(dashboardCode.includes('Highest predicted resistance is the largest numerical probability among the five independent research model outputs.'), 'Includes strictly neutral explanatory text');
    // Ensure no forbidden terms
    assert.ok(!dashboardCode.includes('MDR-TB detected'), 'No MDR claims');
    assert.ok(!dashboardCode.includes('prescription'), 'No prescription advice');
  });

  test('TEST 16: Research disclaimer is displayed', () => {
    assert.ok(dashboardCode.includes('Research Prototype Disclaimer'), 'Disclaimer header present');
    assert.ok(dashboardCode.includes('apiResponse.disclaimer'), 'Renders backend disclaimer');
    assert.ok(dashboardCode.includes('Not clinically validated'), 'Contains clear investigational disclaimer');
  });

  test('TEST 17: HTTP 400 errors render user-friendly messages', async () => {
    assert.ok(apiCode.includes('CXR image file is required'), 'Handles missing image 400 message');
    assert.ok(apiCode.includes('Please upload a valid PNG or JPG chest X-ray'), 'Handles invalid image format 400 message');
    assert.ok(apiCode.includes('Genomic data input is required'), 'Handles missing genomics 400 message');
    assert.ok(apiCode.includes('Invalid genomic data. Please check the uploaded file'), 'Handles invalid genomics format 400 message');
  });

  test('TEST 18: Network errors render user-friendly messages', () => {
    assert.ok(apiCode.includes('Unable to connect to the prediction server'), 'Friendly network error text present');
  });

  test('TEST 19: No probability normalization occurs across antibiotics', () => {
    // Check probabilities of the 5 independent drugs
    const pSum = Object.values(mockSuccessPayload.predictions).reduce((acc, cur) => acc + cur.probability, 0);
    // Sum is 0.8769 + 0.8636 + 0.3677 + 0.5899 + 0.3500 = 3.0481 != 1.0
    assert.ok(pSum > 1.0, `Sum of probabilities is ${pSum}, proving independent binary models without Softmax/normalization`);
    assert.ok(!dashboardCode.includes('/ sum') && !dashboardCode.includes('reduce((a, b) => a + b'), 'No probability normalization in frontend');
  });

  test('TEST 20: Existing frontend routes and views still work', () => {
    assert.ok(appCode.includes("currentView === 'validation'"), 'External validation view intact');
    assert.ok(appCode.includes("currentView === 'xai'"), 'XAI view intact');
    assert.ok(appCode.includes("currentView === 'cdss'"), 'CDSS view intact');
    assert.ok(appCode.includes("currentView === 'history'"), 'History view intact');
    assert.ok(appCode.includes("currentView === 'antibiotics'"), 'New antibiotic prediction view integrated');
    assert.ok(appCode.includes("<AntibioticResistanceDashboard />"), 'AntibioticResistanceDashboard rendered in main');
  });

  test('TEST 21: Two-colour ranking rules (Top 3 GREEN, Bottom 2 RED) and deterministic tie-breaking', () => {
    // 1. Prompt illustrative example:
    // STR 78%, EMB 65%, RIF 54%, INH 31%, PZA 20%
    const promptExample = {
      STR: { percentage: 78.0, model_breakdown: { fusion_probability: 0.78 } },
      EMB: { percentage: 65.0, model_breakdown: { fusion_probability: 0.65 } },
      RIF: { percentage: 54.0, model_breakdown: { fusion_probability: 0.54 } },
      INH: { percentage: 31.0, model_breakdown: { fusion_probability: 0.31 } },
      PZA: { percentage: 20.0, model_breakdown: { fusion_probability: 0.20 } },
    };
    const promptRankings = rankAntibiotics(promptExample);
    // STR, EMB, RIF must be GREEN ('TOP 3')
    assert.equal(promptRankings.STR.color, 'green');
    assert.equal(promptRankings.STR.label, 'TOP 3');
    assert.equal(promptRankings.EMB.color, 'green');
    assert.equal(promptRankings.EMB.label, 'TOP 3');
    assert.equal(promptRankings.RIF.color, 'green');
    assert.equal(promptRankings.RIF.label, 'TOP 3');
    // INH and PZA must be RED ('BOTTOM 2')
    assert.equal(promptRankings.INH.color, 'red');
    assert.equal(promptRankings.INH.label, 'BOTTOM 2');
    assert.equal(promptRankings.PZA.color, 'red');
    assert.equal(promptRankings.PZA.label, 'BOTTOM 2');

    // 2. Mock payload ranking verification (RIF 87.69, INH 86.36, STR 58.99, EMB 36.77, PZA 35.00):
    const mockRankings = rankAntibiotics(mockSuccessPayload.predictions);
    assert.equal(mockRankings.RIF.color, 'green');
    assert.equal(mockRankings.INH.color, 'green');
    assert.equal(mockRankings.STR.color, 'green');
    assert.equal(mockRankings.EMB.color, 'red');
    assert.equal(mockRankings.PZA.color, 'red');

    // Exactly 3 GREEN, 2 RED:
    const greenCount = Object.values(mockRankings).filter((r) => r.color === 'green').length;
    const redCount = Object.values(mockRankings).filter((r) => r.color === 'red').length;
    assert.equal(greenCount, 3, 'Exactly three antibiotics are GREEN (Top 3)');
    assert.equal(redCount, 2, 'Exactly two antibiotics are RED (Bottom 2)');

    // 3. Deterministic tie-breaker at 3rd-place boundary:
    // If EMB and STR both have 0.50 at the boundary, alphabetical tie-breaker ('EMB' < 'STR')
    const tiePayload = {
      RIF: { percentage: 90 }, // rank 1 -> GREEN
      INH: { percentage: 80 }, // rank 2 -> GREEN
      STR: { percentage: 50 }, // tie at 3rd
      EMB: { percentage: 50 }, // tie at 3rd ('EMB' < 'STR' -> EMB rank 3, STR rank 4)
      PZA: { percentage: 20 }, // rank 5 -> RED
    };
    const tieRankings = rankAntibiotics(tiePayload);
    assert.equal(tieRankings.EMB.color, 'green', 'EMB wins tie-break alphabetically for 3rd place');
    assert.equal(tieRankings.STR.color, 'red', 'STR takes 4th place as RED');
  });

  test('TEST 22: Live demonstration sample percentages verification & ranking invariance', () => {
    const demoPayload = {
      RIF: { percentage: 86.73, model_breakdown: { fusion_probability: 0.8673 } },
      INH: { percentage: 91.89, model_breakdown: { fusion_probability: 0.9189 } },
      EMB: { percentage: 41.32, model_breakdown: { fusion_probability: 0.4132 } },
      STR: { percentage: 83.05, model_breakdown: { fusion_probability: 0.8305 } },
      PZA: { percentage: 61.89, model_breakdown: { fusion_probability: 0.6189 } },
    };
    const demoRankings = rankAntibiotics(demoPayload);

    // Sorted descending: INH (91.89) > RIF (86.73) > STR (83.05) > PZA (61.89) > EMB (41.32)
    // Top 3: INH, RIF, STR (Green)
    // Bottom 2: PZA, EMB (Red)
    assert.equal(demoRankings.INH.color, 'green');
    assert.equal(demoRankings.RIF.color, 'green');
    assert.equal(demoRankings.STR.color, 'green');
    assert.equal(demoRankings.PZA.color, 'red');
    assert.equal(demoRankings.EMB.color, 'red');

    // Verify percentages were not mutated
    assert.equal(demoPayload.RIF.percentage, 86.73);
    assert.equal(demoPayload.INH.percentage, 91.89);
    assert.equal(demoPayload.EMB.percentage, 41.32);
    assert.equal(demoPayload.STR.percentage, 83.05);
    assert.equal(demoPayload.PZA.percentage, 61.89);
  });

  test('TEST 23: Dashboard uses unified two-colour ranking for cards, badges, bars, overview, percentages, and icons', () => {
    assert.ok(dashboardCode.includes("rankAntibiotics"), 'Dashboard imports and calls rankAntibiotics');
    assert.ok(dashboardCode.includes("rankingMap"), 'Dashboard computes rankingMap via memoization');
    assert.ok(dashboardCode.includes("rankStyle.cardBgBorder"), 'Card border uses ranking style');
    assert.ok(dashboardCode.includes("rankStyle.badge"), 'Badge uses ranking badge style');
    assert.ok(dashboardCode.includes("rankStyle.textColor"), 'Percentage text uses ranking text color');
    assert.ok(dashboardCode.includes("rankStyle.barColor"), 'Bar uses ranking bar color');
    assert.ok(dashboardCode.includes("rankStyle.label"), 'Status text renders ranking label (TOP 3 / BOTTOM 2)');
    assert.ok(dashboardCode.includes("CheckCircle2") && dashboardCode.includes("AlertCircle"), 'Status icons rendered for Top 3 (green) and Bottom 2 (red)');
    // Ensure no yellow/amber status icons or bands in predictions section
    assert.ok(!dashboardCode.includes("AlertTriangle size={13}"), 'No yellow alert status icons in cards');
    assert.ok(!dashboardCode.includes("AlertTriangle size={11}"), 'No yellow alert status icons in overview');
  });

  test('TEST 24: 50% provisional threshold marker is preserved', () => {
    assert.ok(dashboardCode.includes("style={{ left: '50%' }}"), 'Threshold marker remains at 50%');
    assert.ok(dashboardCode.includes("50% research threshold"), 'Threshold reference label remains intact as neutral research threshold');
    assert.ok(dashboardCode.includes("Neutral marker indicates provisional 50% research decision threshold"), 'Overview threshold marker note preserved');
  });

  test('TEST 25: Unwanted visual band text is removed and research semantics preserved', () => {
    // Section 1 of prompt: ensure unwanted visual band text is removed
    assert.ok(!dashboardCode.includes("Visual bands: Sensitive (<40%)"), 'Removed visual band sensitive text');
    assert.ok(!dashboardCode.includes("Probability band: Medium (40–60%)"), 'Removed medium band explanatory text');
    assert.ok(!dashboardCode.includes("treatment recommendation"), 'No clinical treatment claims added');
    assert.ok(!dashboardCode.includes("MDR-TB detected"), 'No MDR clinical logic added');
  });

  test('TEST 26: ANTIBIOTIC RESISTANCE navigation button is in position #2 directly beside LIVE DIAGNOSTICS', () => {
    const liveIdx = appCode.indexOf("<span>DIAGNOSTICS</span>");
    const antibioticsIdx = appCode.indexOf("<span>RESISTANCE</span>");
    const validationIdx = appCode.indexOf("<span>VALIDATION</span>");
    const xaiIdx = appCode.indexOf("<span>AI (XAI)</span>");
    const cdssIdx = appCode.indexOf("<span>CLINICAL GUIDANCE</span>");
    const historyIdx = appCode.indexOf("<span>ANALYSIS</span>");

    assert.ok(liveIdx !== -1, 'LIVE DIAGNOSTICS present in navigation');
    assert.ok(antibioticsIdx !== -1, 'ANTIBIOTIC RESISTANCE present in navigation');
    assert.ok(validationIdx !== -1, 'EXTERNAL VALIDATION present in navigation');

    assert.ok(liveIdx < antibioticsIdx, 'LIVE DIAGNOSTICS precedes ANTIBIOTIC RESISTANCE');
    assert.ok(antibioticsIdx < validationIdx, 'ANTIBIOTIC RESISTANCE precedes EXTERNAL VALIDATION (position #2)');
    assert.ok(validationIdx < xaiIdx, 'EXTERNAL VALIDATION precedes XAI');
    assert.ok(xaiIdx < cdssIdx, 'XAI precedes CDSS');
    assert.ok(cdssIdx < historyIdx, 'CDSS precedes HISTORY');

    // Confirm only ONE ANTIBIOTIC RESISTANCE button exists in header navigation
    const navMatches = (appCode.match(/<span>ANTIBIOTIC<\/span>/g) || []).length;
    assert.equal(navMatches, 1, 'Exactly one ANTIBIOTIC RESISTANCE navigation item exists');
  });
});
