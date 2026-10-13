import React, { useState, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FlaskConical, Dna, UploadCloud, AlertTriangle, CheckCircle2,
  Info, ShieldAlert, Layers, ChevronDown, ChevronUp,
  RefreshCw, X, Activity, FileSpreadsheet, Cpu, Image as ImageIcon,
  AlertCircle
} from 'lucide-react';
import { predictAntibioticResistance } from './services/antibioticPredictionApi';
import { rankAntibiotics, getProbabilityBand } from './utils/probabilityBands';

export { rankAntibiotics, getProbabilityBand } from './utils/probabilityBands';

// Canonical antibiotic ordering mandated by research protocol:
// 1. RIF, 2. INH, 3. EMB, 4. STR, 5. PZA
const ANTIBIOTIC_KEYS = ['RIF', 'INH', 'EMB', 'STR', 'PZA'];

export default function AntibioticResistanceDashboard() {
  // Input states
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [genomicFile, setGenomicFile] = useState(null);
  const [patientId, setPatientId] = useState('');
  const [conditionId, setConditionId] = useState('');

  // UI / Execution states
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);
  const [apiResponse, setApiResponse] = useState(null);
  const [expandedBreakdowns, setExpandedBreakdowns] = useState({
    RIF: true,
    INH: true,
    EMB: true,
    STR: true,
    PZA: true,
  });

  const imageInputRef = useRef(null);
  const genomicInputRef = useRef(null);

  // ── File Handlers ────────────────────────────────────────────────────────
  const handleImageChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    const validExts = ['.png', '.jpg', '.jpeg'];
    const hasValidExt = validExts.some(ext => file.name.toLowerCase().endsWith(ext));

    if (!validTypes.includes(file.type) && !hasValidExt) {
      setErrorMessage("Please upload a valid PNG or JPG chest X-ray image.");
      return;
    }

    setErrorMessage(null);
    setImageFile(file);
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }
    setImagePreview(URL.createObjectURL(file));
  };

  const removeImage = () => {
    if (imagePreview) {
      URL.revokeObjectURL(imagePreview);
    }
    setImageFile(null);
    setImagePreview(null);
    if (imageInputRef.current) {
      imageInputRef.current.value = '';
    }
  };

  const handleGenomicChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const validExts = ['.csv', '.json'];
    const hasValidExt = validExts.some(ext => file.name.toLowerCase().endsWith(ext));

    if (!hasValidExt) {
      setErrorMessage("Genomic data must be a CSV or JSON file.");
      return;
    }

    setErrorMessage(null);
    setGenomicFile(file);
  };

  const removeGenomicFile = () => {
    setGenomicFile(null);
    if (genomicInputRef.current) {
      genomicInputRef.current.value = '';
    }
  };

  const toggleBreakdown = (drugKey) => {
    setExpandedBreakdowns(prev => ({
      ...prev,
      [drugKey]: !prev[drugKey]
    }));
  };

  const formatFileSize = (bytes) => {
    if (!bytes && bytes !== 0) return '';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  // ── Form Submission ───────────────────────────────────────────────────────
  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!imageFile) {
      setErrorMessage("CXR image file is required.");
      return;
    }

    if (!genomicFile) {
      setErrorMessage("Genomic data input is required.");
      return;
    }

    setLoading(true);
    setErrorMessage(null);

    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('genomics', genomicFile);
    if (patientId.trim()) {
      formData.append('patient_id', patientId.trim());
    }
    if (conditionId.trim()) {
      formData.append('condition_id', conditionId.trim());
    }

    try {
      const data = await predictAntibioticResistance(formData);
      setApiResponse(data);
    } catch (err) {
      console.error("Antibiotic prediction failed:", err);
      setErrorMessage(err.message || "Prediction request failed. Please check the inputs.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    removeImage();
    removeGenomicFile();
    setPatientId('');
    setConditionId('');
    setErrorMessage(null);
    setApiResponse(null);
  };

  const highest = apiResponse?.highest_predicted_resistance;
  const predictions = apiResponse?.predictions;
  const threshold = apiResponse?.threshold ?? 0.50;

  // Dynamic Two-Colour Ranking:
  // 1. Sort the five antibiotics by final Fusion resistance probability descending.
  // 2. Deterministic tie-breaker at 3rd boundary: alphabetical order of antibiotic key.
  // 3. Assign GREEN to the top 3 highest probabilities ('TOP 3').
  // 4. Assign RED to the bottom 2 lowest probabilities ('BOTTOM 2').
  const rankingMap = React.useMemo(() => {
    if (!predictions) return {};
    return rankAntibiotics(predictions);
  }, [predictions]);

  return (
    <div className="w-full text-slate-200 font-['Outfit'] space-y-10 pb-16">
      {/* ── HEADER ────────────────────────────────────────────────────────── */}
      <div className="flex flex-wrap justify-between items-center bg-black/50 border border-cyan-500/20 p-6 sm:p-8 rounded-3xl backdrop-blur-2xl shadow-[0_0_50px_rgba(34,211,238,0.05)] gap-4">
        <div className="flex items-center gap-5 sm:gap-6">
          <div className="w-14 h-14 sm:w-16 sm:h-16 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center shadow-[0_0_30px_rgba(34,211,238,0.2)] flex-shrink-0">
            <FlaskConical size={34} className="text-cyan-400" />
          </div>
          <div>
            <div className="flex items-center gap-3 sm:gap-4 flex-wrap">
              <h1 className="text-2xl sm:text-3xl lg:text-4xl font-black text-white italic tracking-tight uppercase">
                TB Antibiotic Resistance Prediction
              </h1>
              <span className="px-3.5 py-1.5 bg-cyan-500/10 border border-cyan-500/30 rounded-full text-xs sm:text-sm font-black text-cyan-400 uppercase tracking-wider">
                RESEARCH PROTOTYPE
              </span>
            </div>
            <p className="text-sm sm:text-base text-slate-300 mt-1.5 font-medium">
              CXR + Genomics Multimodal Research Prediction · 15 Frozen Models · 5 Independent Targets
            </p>
          </div>
        </div>

        {apiResponse && (
          <button
            onClick={handleReset}
            className="flex items-center gap-2 px-5 py-2.5 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 hover:text-white rounded-2xl text-xs sm:text-sm font-black uppercase tracking-wider transition-all"
          >
            <RefreshCw size={15} />
            New Prediction
          </button>
        )}
      </div>

      {/* ── INPUT SECTION ─────────────────────────────────────────────────── */}
      <div className="bg-black/40 border border-white/10 rounded-3xl p-6 sm:p-8 backdrop-blur-xl shadow-2xl">
        <div className="flex flex-wrap items-center justify-between mb-6 pb-4 border-b border-white/5 gap-3">
          <div className="flex items-center gap-3 sm:gap-3.5">
            <div className="p-2.5 bg-cyan-500/10 border border-cyan-500/20 rounded-xl text-cyan-400">
              <Layers size={22} />
            </div>
            <div>
              <h2 className="text-xl sm:text-2xl font-black text-white tracking-tight uppercase">Input Data</h2>
              <p className="text-sm sm:text-base text-slate-300 mt-0.5">
                Provide chest radiograph image and whole-genome feature profile for multimodal inference
              </p>
            </div>
          </div>
          <div className="text-xs sm:text-sm font-bold text-cyan-400/90 uppercase tracking-wider">
            Required: CXR + Genomics
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* A. CXR Upload */}
            <div className="flex flex-col gap-2.5">
              <label className="text-sm sm:text-base font-bold text-slate-200 tracking-wide uppercase flex items-center gap-2">
                <ImageIcon size={18} className="text-cyan-400" />
                Chest X-ray Image (CXR) <span className="text-rose-400">*</span>
              </label>

              <div
                className={`relative flex flex-col items-center justify-center p-6 border-2 border-dashed rounded-2xl transition-all min-h-[220px] ${
                  imageFile
                    ? 'border-cyan-500/50 bg-cyan-500/5'
                    : 'border-white/10 hover:border-cyan-500/30 bg-white/[0.02]'
                }`}
              >
                {imagePreview ? (
                  <div className="flex flex-col items-center w-full">
                    <div className="relative group max-h-[160px] overflow-hidden rounded-xl border border-white/10 shadow-lg">
                      <img
                        src={imagePreview}
                        alt="Uploaded Chest X-ray Preview"
                        className="object-contain max-h-[150px] w-auto"
                      />
                      <button
                        type="button"
                        onClick={removeImage}
                        aria-label="Remove Chest X-ray image"
                        className="absolute top-2 right-2 p-1.5 bg-black/80 hover:bg-rose-600 text-white rounded-lg transition-colors shadow"
                      >
                        <X size={16} />
                      </button>
                    </div>
                    <div className="mt-3 text-center px-2">
                      <div className="text-sm sm:text-base font-bold text-white truncate max-w-[320px]">
                        {imageFile.name}
                      </div>
                      <div className="text-xs sm:text-sm text-slate-300 font-mono mt-1">
                        {formatFileSize(imageFile.size)} · Valid CXR Format
                      </div>
                    </div>
                  </div>
                ) : (
                  <label
                    htmlFor="cxr-upload-input"
                    className="flex flex-col items-center cursor-pointer text-center p-4 w-full"
                  >
                    <div className="w-12 h-12 rounded-xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center text-cyan-400 mb-3 group-hover:scale-110 transition-transform">
                      <UploadCloud size={24} />
                    </div>
                    <span className="text-base sm:text-lg font-bold text-white tracking-wide">
                      Select or drop Chest X-ray
                    </span>
                    <span className="text-sm text-slate-300 mt-1">
                      Supports PNG, JPG, or JPEG
                    </span>
                    <input
                      id="cxr-upload-input"
                      ref={imageInputRef}
                      type="file"
                      accept=".png,.jpg,.jpeg,image/png,image/jpeg"
                      onChange={handleImageChange}
                      className="sr-only"
                    />
                  </label>
                )}
              </div>
            </div>

            {/* B. Genomic Data Upload */}
            <div className="flex flex-col gap-2.5">
              <label className="text-sm sm:text-base font-bold text-slate-200 tracking-wide uppercase flex items-center gap-2">
                <Dna size={18} className="text-indigo-400" />
                Genomic Data (CSV / JSON) <span className="text-rose-400">*</span>
              </label>

              <div
                className={`relative flex flex-col items-center justify-center p-6 border-2 border-dashed rounded-2xl transition-all min-h-[220px] ${
                  genomicFile
                    ? 'border-indigo-500/50 bg-indigo-500/5'
                    : 'border-white/10 hover:border-indigo-500/30 bg-white/[0.02]'
                }`}
              >
                {genomicFile ? (
                  <div className="flex flex-col items-center w-full text-center px-2">
                    <div className="w-14 h-14 rounded-2xl bg-indigo-500/10 border border-indigo-500/30 flex items-center justify-center text-indigo-400 mb-3 shadow-[0_0_20px_rgba(99,102,241,0.2)]">
                      <FileSpreadsheet size={28} />
                    </div>
                    <div className="text-sm sm:text-base font-bold text-white truncate max-w-[320px]">
                      {genomicFile.name}
                    </div>
                    <div className="text-xs sm:text-sm text-slate-300 font-mono mt-1">
                      {formatFileSize(genomicFile.size)} · 36 Approved Genomic Features
                    </div>
                    <button
                      type="button"
                      onClick={removeGenomicFile}
                      className="mt-3 px-3.5 py-1.5 bg-white/5 hover:bg-rose-500/20 text-rose-300 hover:text-rose-200 border border-white/10 hover:border-rose-500/30 rounded-lg text-xs sm:text-sm font-semibold flex items-center gap-1.5 transition-colors"
                    >
                      <X size={14} /> Remove File
                    </button>
                  </div>
                ) : (
                  <label
                    htmlFor="genomic-upload-input"
                    className="flex flex-col items-center cursor-pointer text-center p-4 w-full"
                  >
                    <div className="w-12 h-12 rounded-xl bg-indigo-500/10 border border-indigo-500/30 flex items-center justify-center text-indigo-400 mb-3 group-hover:scale-110 transition-transform">
                      <FileSpreadsheet size={24} />
                    </div>
                    <span className="text-base sm:text-lg font-bold text-white tracking-wide">
                      Upload Genomic CSV / JSON
                    </span>
                    <span className="text-sm text-slate-300 mt-1">
                      Contains variant/mutation feature columns
                    </span>
                    <input
                      id="genomic-upload-input"
                      ref={genomicInputRef}
                      type="file"
                      accept=".csv,.json,text/csv,application/json"
                      onChange={handleGenomicChange}
                      className="sr-only"
                    />
                  </label>
                )}
              </div>
            </div>
          </div>

          {/* C. Optional Metadata */}
          <div className="p-4 sm:p-5 bg-white/[0.02] border border-white/5 rounded-2xl">
            <div className="text-xs sm:text-sm font-bold text-slate-300 uppercase tracking-wider mb-3 flex items-center gap-2">
              <Info size={15} className="text-cyan-400 flex-shrink-0" />
              <span>Optional Metadata · Tracking only (Does not affect ML model prediction)</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="patient-id-input" className="block text-sm sm:text-base font-semibold text-slate-300 mb-1.5">
                  Patient ID (Optional)
                </label>
                <input
                  id="patient-id-input"
                  type="text"
                  value={patientId}
                  onChange={(e) => setPatientId(e.target.value)}
                  placeholder="e.g., PT-88219"
                  className="w-full px-4 py-3 bg-black/40 border border-white/10 rounded-xl text-white text-sm sm:text-base font-mono focus:outline-none focus:border-cyan-500/50 placeholder:text-slate-500"
                />
              </div>
              <div>
                <label htmlFor="condition-id-input" className="block text-sm sm:text-base font-semibold text-slate-300 mb-1.5">
                  Condition ID (Optional)
                </label>
                <input
                  id="condition-id-input"
                  type="text"
                  value={conditionId}
                  onChange={(e) => setConditionId(e.target.value)}
                  placeholder="e.g., COND-00412"
                  className="w-full px-4 py-3 bg-black/40 border border-white/10 rounded-xl text-white text-sm sm:text-base font-mono focus:outline-none focus:border-cyan-500/50 placeholder:text-slate-500"
                />
              </div>
            </div>
          </div>

          {/* Error Message Banner */}
          {errorMessage && (
            <div
              role="alert"
              className="p-4 sm:p-5 bg-rose-500/10 border border-rose-500/30 rounded-2xl flex items-start gap-3.5 text-rose-200 text-sm font-medium animate-fadeIn"
            >
              <AlertTriangle size={20} className="text-rose-400 flex-shrink-0 mt-0.5" />
              <div>
                <div className="text-sm sm:text-base font-black uppercase tracking-wider text-rose-400 mb-0.5">Input Error</div>
                <div className="text-sm sm:text-base">{errorMessage}</div>
              </div>
            </div>
          )}

          {/* Submit Action */}
          <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
            <div className="text-xs sm:text-sm text-slate-400">
              Backend Single Source of Truth · MultiAntibioticEngine (15 Frozen Models)
            </div>
            <button
              type="submit"
              disabled={loading || !imageFile || !genomicFile}
              className={`flex items-center gap-3 px-8 sm:px-10 py-3.5 sm:py-4 rounded-2xl text-sm sm:text-base font-black uppercase tracking-wider transition-all shadow-lg ${
                loading || !imageFile || !genomicFile
                  ? 'bg-white/5 border border-white/10 text-slate-500 cursor-not-allowed'
                  : 'bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/60 text-cyan-300 shadow-[0_0_25px_rgba(34,211,238,0.25)]'
              }`}
            >
              {loading ? (
                <>
                  <RefreshCw size={18} className="animate-spin text-cyan-400" />
                  <span>Running Prediction...</span>
                </>
              ) : (
                <>
                  <Activity size={18} className="text-cyan-400" />
                  <span>Run Prediction</span>
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* ── RESULTS SECTION (Rendered only on successful response) ──────── */}
      {apiResponse && predictions && (
        <div className="space-y-8 animate-fadeIn">
          {/* Top Banner: Highest Numerical Predicted Resistance */}
          {highest && (
            <div className="p-6 sm:p-7 bg-gradient-to-r from-cyan-950/40 via-black/60 to-purple-950/30 border border-cyan-500/30 rounded-3xl backdrop-blur-xl shadow-[0_0_40px_rgba(34,211,238,0.08)]">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-center gap-4 sm:gap-5">
                  <div className="p-3.5 bg-cyan-500/10 border border-cyan-500/40 rounded-2xl text-cyan-400 flex-shrink-0">
                    <Activity size={26} />
                  </div>
                  <div>
                    <div className="text-xs sm:text-sm font-black text-cyan-400 uppercase tracking-wider">
                      Highest Predicted Resistance
                    </div>
                    <div className="text-2xl sm:text-3xl font-black text-white italic tracking-tight mt-0.5">
                      {highest.antibiotic_name} ({highest.antibiotic}) ·{' '}
                      <span className="text-cyan-300">{highest.percentage.toFixed(2)}%</span>
                    </div>
                    <div className="text-xs sm:text-sm text-slate-300 mt-1 max-w-3xl">
                      Highest predicted resistance is the largest numerical probability among the five independent research model outputs.
                    </div>
                  </div>
                </div>

                <div className="text-right">
                  <div className="text-xs sm:text-sm font-mono text-slate-300 uppercase tracking-wider font-bold">
                    Provisional Threshold: {(threshold * 100).toFixed(0)}%
                  </div>
                  <div className="text-xs text-slate-400 mt-0.5">
                    Independent binary classification per drug
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* 5 Antibiotic Result Cards (RIF, INH, EMB, STR, PZA) */}
          <div>
            <div className="flex items-center justify-between mb-4 px-1 flex-wrap gap-2">
              <div className="text-sm sm:text-base font-black text-slate-300 uppercase tracking-wider">
                Five Independent Target Predictions
              </div>
              <div className="text-xs sm:text-sm text-slate-400 flex items-center gap-2">
                <span>Relative Ranking:</span>
                <span className="inline-flex items-center gap-1 font-bold text-emerald-400">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 inline-block" />
                  Top 3 (Green)
                </span>
                <span>·</span>
                <span className="inline-flex items-center gap-1 font-bold text-rose-400">
                  <span className="w-2 h-2 rounded-full bg-rose-400 inline-block" />
                  Bottom 2 (Red)
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-5">
              {ANTIBIOTIC_KEYS.map((key) => {
                const item = predictions[key];
                if (!item) return null;

                const rankStyle = rankingMap[key] || {
                  color: 'green',
                  label: 'TOP 3',
                  cardBgBorder: 'bg-black/40 border-white/10',
                  badge: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30',
                  textColor: 'text-emerald-400',
                  barColor: 'bg-emerald-500',
                  description: 'Relative ranking indicator',
                };
                const isExpanded = expandedBreakdowns[key];
                const breakdown = item.model_breakdown;

                return (
                  <div
                    key={key}
                    className={`flex flex-col justify-between p-5 sm:p-6 rounded-3xl border transition-all duration-300 backdrop-blur-xl min-w-0 ${rankStyle.cardBgBorder}`}
                  >
                    <div>
                      {/* Drug Header & Status Badge */}
                      <div className="flex items-center justify-between mb-2.5 gap-2">
                        <span className="text-2xl sm:text-3xl font-black text-white italic tracking-tight">
                          {key}
                        </span>
                        <span
                          title={rankStyle.description}
                          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs sm:text-sm font-black uppercase tracking-wider border flex-shrink-0 ${rankStyle.badge}`}
                        >
                          {rankStyle.color === 'green' ? (
                            <CheckCircle2 size={13} className="text-emerald-400" />
                          ) : (
                            <AlertCircle size={13} className="text-rose-400" />
                          )}
                          <span>{rankStyle.label}</span>
                        </span>
                      </div>

                      <div className="text-sm sm:text-base text-slate-300 font-semibold mb-4 truncate">
                        {item.antibiotic_name}
                      </div>

                      {/* Primary Probability */}
                      <div className="mb-4">
                        <div className="flex justify-between items-baseline mb-1.5 gap-1">
                          <span className="text-xs sm:text-sm font-bold text-slate-400 uppercase tracking-wider">
                            Resistance Prob
                          </span>
                          <span
                            className={`text-2xl sm:text-3xl font-black italic tracking-tight ${rankStyle.textColor}`}
                          >
                            {item.percentage.toFixed(2)}%
                          </span>
                        </div>

                        {/* Probability Bar with 50% Research Threshold Marker */}
                        <div className="relative h-3 w-full bg-white/5 rounded-full overflow-hidden border border-white/5 mt-1.5">
                          <div
                            className={`h-full transition-all duration-700 ${rankStyle.barColor}`}
                            style={{ width: `${Math.min(100, Math.max(0, item.percentage))}%` }}
                          />
                          {/* Neutral grey 50% research threshold line */}
                          <div
                            className="absolute top-0 bottom-0 w-0.5 bg-slate-400/60 z-10"
                            style={{ left: '50%' }}
                            title="50% research threshold"
                          />
                        </div>
                        <div className="flex justify-between text-xs text-slate-400 font-mono mt-1.5 font-medium">
                          <span>0%</span>
                          <span className="text-slate-300 font-semibold">50% research threshold</span>
                          <span>100%</span>
                        </div>
                      </div>
                    </div>

                    {/* Model Breakdown Section */}
                    <div className="border-t border-white/10 pt-3.5 mt-2">
                      <button
                        type="button"
                        onClick={() => toggleBreakdown(key)}
                        className="w-full flex items-center justify-between text-xs sm:text-sm font-black text-slate-300 uppercase tracking-wider hover:text-white transition-colors py-1"
                      >
                        <span className="flex items-center gap-1.5">
                          <Cpu size={14} className="text-cyan-400" />
                          <span>Model Breakdown</span>
                        </span>
                        {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                      </button>

                      {isExpanded && breakdown && (
                        <div className="mt-2.5 space-y-2 text-sm font-mono bg-black/50 p-3 rounded-2xl border border-white/10 animate-fadeIn">
                          <div className="flex justify-between items-center text-slate-200">
                            <span className="text-slate-400 text-xs sm:text-sm font-sans">CXR:</span>
                            <span className="font-bold text-cyan-400 text-sm sm:text-base font-mono">
                              {(breakdown.cxr_probability * 100).toFixed(2)}%
                            </span>
                          </div>
                          <div className="flex justify-between items-center text-slate-200">
                            <span className="text-slate-400 text-xs sm:text-sm font-sans">Genomics:</span>
                            <span className="font-bold text-indigo-400 text-sm sm:text-base font-mono">
                              {(breakdown.genomic_probability * 100).toFixed(2)}%
                            </span>
                          </div>
                          <div className="flex justify-between items-center text-slate-100 font-bold pt-1.5 border-t border-white/10">
                            <span className="text-slate-300 text-xs sm:text-sm font-sans">Fusion:</span>
                            <span className={`text-sm sm:text-base font-mono font-black ${rankStyle.textColor}`}>
                              {(breakdown.fusion_probability * 100).toFixed(2)}%
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Overview Horizontal Comparison Visualization */}
          <div className="bg-black/40 border border-white/10 rounded-3xl p-6 sm:p-8 backdrop-blur-xl">
            <div className="flex flex-wrap items-center justify-between mb-5 pb-3.5 border-b border-white/5 gap-2">
              <div className="flex items-center gap-2.5">
                <Activity size={20} className="text-cyan-400" />
                <h3 className="text-lg sm:text-xl font-black text-white uppercase tracking-tight">
                  Five-Antibiotic Probability Overview
                </h3>
              </div>
              <div className="text-xs sm:text-sm text-slate-400">
                Independent probabilities · Scale 0% to 100% · Two-colour ranking
              </div>
            </div>

            <div className="space-y-4">
              {ANTIBIOTIC_KEYS.map((key) => {
                const item = predictions[key];
                if (!item) return null;
                const rankStyle = rankingMap[key] || {
                  color: 'green',
                  label: 'TOP 3',
                  badge: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30',
                  barColor: 'bg-emerald-500',
                  description: 'Relative ranking indicator',
                };

                return (
                  <div key={key} className="grid grid-cols-12 gap-3 sm:gap-4 items-center text-sm">
                    <div className="col-span-4 sm:col-span-3 lg:col-span-2 font-black text-white truncate flex items-center gap-2">
                      <span className="w-12 font-mono text-cyan-400 text-base">{key}</span>
                      <span className="text-slate-300 text-xs sm:text-sm hidden sm:inline truncate">
                        {item.antibiotic_name}
                      </span>
                    </div>

                    <div className="col-span-5 sm:col-span-6 lg:col-span-8">
                      <div className="relative h-3.5 w-full bg-white/5 rounded-full overflow-hidden border border-white/5">
                        <div
                          className={`h-full transition-all duration-500 ${rankStyle.barColor}`}
                          style={{ width: `${Math.min(100, Math.max(0, item.percentage))}%` }}
                        />
                        {/* Neutral grey 50% research threshold line */}
                        <div
                          className="absolute top-0 bottom-0 w-0.5 bg-slate-400/60 z-10"
                          style={{ left: '50%' }}
                          title="50% research threshold"
                        />
                      </div>
                    </div>

                    <div className="col-span-3 text-right flex items-center justify-end gap-2.5 font-mono">
                      <span className="font-bold text-white text-sm sm:text-base">{item.percentage.toFixed(1)}%</span>
                      <span
                        title={rankStyle.description}
                        className={`inline-flex items-center gap-1 text-xs font-black uppercase px-2.5 py-0.5 rounded-full border ${rankStyle.badge}`}
                      >
                        {rankStyle.color === 'green' ? (
                          <CheckCircle2 size={11} className="text-emerald-400" />
                        ) : (
                          <AlertCircle size={11} className="text-rose-400" />
                        )}
                        <span>{rankStyle.label}</span>
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="mt-5 pt-3.5 border-t border-white/5 text-xs sm:text-sm text-slate-400 flex justify-between flex-wrap gap-2">
              <span>Neutral marker indicates provisional 50% research decision threshold</span>
              <span>Relative ranking: Top 3 (Green) · Bottom 2 (Red)</span>
            </div>
          </div>

          {/* Research Disclaimer Banner */}
          <div className="p-6 sm:p-7 bg-amber-500/5 border border-amber-500/20 rounded-3xl flex items-start gap-4 sm:gap-5">
            <ShieldAlert size={28} className="text-amber-400 flex-shrink-0 mt-0.5" />
            <div className="space-y-1.5">
              <div className="text-sm sm:text-base font-black text-amber-400 uppercase tracking-wider">
                Research Prototype Disclaimer
              </div>
              <p className="text-sm sm:text-base text-amber-200/90 leading-relaxed font-sans">
                {apiResponse.disclaimer ||
                  'PROVISIONAL RESEARCH PROTOTYPE: For investigational and educational use only. Not clinically validated for medical diagnosis or treatment decisions. All predictions reflect independent research model outputs.'}
              </p>
              <div className="text-xs sm:text-sm text-amber-300/70 mt-1">
                Threshold: 0.50 Provisional Research Threshold (Not Clinically Validated). No clinical treatment regimens or medication recommendations are generated.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
