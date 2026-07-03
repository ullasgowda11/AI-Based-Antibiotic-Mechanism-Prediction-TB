import React, { useState, useRef, useCallback, useEffect } from "react";

// ── Loader Component ──────────────────────────────────────────────
function Loader() {
  return (
    <div className="flex flex-col items-center justify-center py-10 gap-4">
      <div className="relative w-16 h-16">
        <div className="absolute inset-0 rounded-full border-4 border-blue-100"></div>
        <div className="absolute inset-0 rounded-full border-4 border-transparent border-t-blue-600 animate-spin"></div>
        <div className="absolute inset-2 rounded-full border-4 border-transparent border-t-cyan-400 animate-spin" style={{ animationDirection: "reverse", animationDuration: "0.8s" }}></div>
      </div>
      <div className="text-center">
        <p className="text-blue-700 font-semibold text-sm tracking-wide">Running multimodal analysis</p>
        <p className="text-slate-400 text-xs mt-1">Fusion model combining image and metabolomics features…</p>
      </div>
    </div>
  );
}

// ── Result Component ──────────────────────────────────────────────
function Result({ result }) {
  const isPositive = result.prediction.toLowerCase().includes("tuberculosis detected") &&
    !result.prediction.toLowerCase().includes("no tb");
  const pct = Math.round(result.confidence * 100 * 10) / 10;
  const color = isPositive ? "red" : "green";

  const ringColor = isPositive ? "#ef4444" : "#22c55e";
  const bgGradient = isPositive
    ? "from-red-50 to-rose-50 border-red-200"
    : "from-green-50 to-emerald-50 border-green-200";
  const textColor = isPositive ? "text-red-700" : "text-green-700";
  const badgeBg = isPositive ? "bg-red-100 text-red-800" : "bg-green-100 text-green-800";
  const barColor = isPositive ? "bg-red-500" : "bg-green-500";
  const icon = isPositive ? "⚠" : "✓";

  return (
    <div className={`rounded-2xl border-2 bg-gradient-to-br ${bgGradient} p-6 shadow-lg animate-fadeIn`}>
      <div className="flex items-start gap-4">
        {/* Circular progress */}
        <div className="relative flex-shrink-0 w-20 h-20">
          <svg viewBox="0 0 80 80" className="w-full h-full -rotate-90">
            <circle cx="40" cy="40" r="32" fill="none" stroke="#e2e8f0" strokeWidth="8" />
            <circle
              cx="40" cy="40" r="32" fill="none"
              stroke={ringColor} strokeWidth="8"
              strokeDasharray={`${2 * Math.PI * 32}`}
              strokeDashoffset={`${2 * Math.PI * 32 * (1 - result.confidence)}`}
              strokeLinecap="round"
              style={{ transition: "stroke-dashoffset 1s ease" }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className={`text-lg font-bold ${textColor}`}>{pct}%</span>
          </div>
        </div>

        {/* Labels */}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-1">
            <span className={`text-xl font-bold ${textColor}`}>{icon}</span>
            <span className={`text-xs font-semibold uppercase tracking-widest px-2 py-0.5 rounded-full ${badgeBg}`}>
              {isPositive ? "Positive" : "Negative"}
            </span>
          </div>
          <h3 className={`text-lg font-bold ${textColor} leading-tight`}>{result.prediction}</h3>
          <p className="text-slate-500 text-xs mt-1">Confidence Score: {pct}%</p>

          {/* Bar */}
          <div className="mt-3">
            <div className="h-2 bg-slate-200 rounded-full overflow-hidden">
              <div
                className={`h-full ${barColor} rounded-full transition-all duration-1000`}
                style={{ width: `${pct}%` }}
              ></div>
            </div>
          </div>
        </div>
      </div>

      {/* Advisory */}
      <div className={`mt-4 p-3 rounded-xl ${isPositive ? "bg-red-100/60" : "bg-green-100/60"}`}>
        <p className={`text-xs ${textColor} leading-relaxed`}>
          {isPositive
            ? "⚠ Multimodal analysis indicates a likely tuberculosis signature. Consult a medical professional for confirmatory diagnostics."
            : "✓ Multimodal analysis indicates a low tuberculosis likelihood. Continue monitoring and clinical review as needed."}
        </p>
      </div>
    </div>
  );
}

// ── Upload Component ──────────────────────────────────────────────
function Upload({ onImageSelect, selectedImage, preview }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = useCallback((file) => {
    if (!file) return;
    if (!["image/jpeg", "image/png", "image/jpg"].includes(file.type)) {
      alert("Please upload a JPG or PNG image.");
      return;
    }
    const url = URL.createObjectURL(file);
    onImageSelect(file, url);
  }, [onImageSelect]);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  const onDragOver = (e) => { e.preventDefault(); setDragging(true); };
  const onDragLeave = () => setDragging(false);

  const formatSize = (bytes) => {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  };

  return (
    <div className="space-y-4">
      {/* Drop Zone */}
      <div
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onClick={() => inputRef.current.click()}
        className={`relative cursor-pointer rounded-2xl border-2 border-dashed transition-all duration-200 p-8 flex flex-col items-center justify-center gap-3 group
          ${dragging
            ? "border-blue-500 bg-blue-50 scale-[1.01]"
            : "border-slate-300 bg-slate-50 hover:border-blue-400 hover:bg-blue-50/50"
          }`}
        style={{ minHeight: 180 }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png"
          className="hidden"
          onChange={(e) => handleFile(e.target.files[0])}
        />
        <div className={`w-14 h-14 rounded-full flex items-center justify-center transition-all duration-200
          ${dragging ? "bg-blue-100" : "bg-white shadow-md group-hover:shadow-lg group-hover:bg-blue-50"}`}>
          <svg className="w-7 h-7 text-blue-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
              d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
          </svg>
        </div>
        <div className="text-center">
          <p className="text-slate-600 font-semibold text-sm">
            {dragging ? "Release to upload" : "Drag & drop microscopy image"}
          </p>
          <p className="text-slate-400 text-xs mt-1">or <span className="text-blue-500 underline underline-offset-2">browse files</span></p>
          <p className="text-slate-400 text-xs mt-2">Supports: JPG, PNG</p>
        </div>
      </div>

      {/* Preview */}
      {preview && selectedImage && (
        <div className="rounded-2xl border border-slate-200 bg-white shadow-sm overflow-hidden animate-fadeIn">
          <div className="bg-slate-50 border-b border-slate-100 px-4 py-2 flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-500 uppercase tracking-wide">Preview</span>
            <button
              onClick={() => onImageSelect(null, null)}
              className="text-xs text-red-400 hover:text-red-600 font-medium transition-colors"
            >
              Remove
            </button>
          </div>
          <div className="p-4 flex gap-4 items-center">
            <img
              src={preview}
              alt="Microscopy preview"
              className="w-28 h-28 object-cover rounded-xl border border-slate-200 shadow-sm"
            />
            <div className="flex-1 min-w-0">
              <p className="text-sm font-semibold text-slate-700 truncate">{selectedImage.name}</p>
              <p className="text-xs text-slate-400 mt-1">{formatSize(selectedImage.size)}</p>
              <div className="mt-2 flex items-center gap-1.5">
                <div className="w-2 h-2 rounded-full bg-green-400 animate-pulse"></div>
                <span className="text-xs text-green-600 font-medium">Ready for analysis</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Metabolomics Form ────────────────────────────────────────────
function MetabolomicsForm({ metabolomics, onFieldChange, errors }) {
  const fields = [
    { key: "glucose", label: "Glucose (mmol/L)", placeholder: "e.g. 5.6" },
    { key: "lactate", label: "Lactate (mmol/L)", placeholder: "e.g. 1.8" },
    { key: "creatinine", label: "Creatinine (mg/dL)", placeholder: "e.g. 0.9" },
    { key: "alanine", label: "Alanine (µmol/L)", placeholder: "e.g. 350" },
    { key: "citrate", label: "Citrate (µmol/L)", placeholder: "e.g. 55" },
  ];

  return (
    <div className="bg-white rounded-3xl border border-slate-100 shadow-md p-6">
      <div className="flex items-center gap-2 mb-5">
        <div className="w-7 h-7 rounded-lg bg-emerald-50 flex items-center justify-center">
          <svg className="w-4 h-4 text-emerald-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M12 8c1.657 0 3-1.343 3-3S13.657 2 12 2 9 3.343 9 5s1.343 3 3 3zm0 2c-4 0-8 1.5-8 6v3h16v-3c0-4.5-4-6-8-6z" />
          </svg>
        </div>
        <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider">Metabolomics Profile</h3>
      </div>
      <p className="text-slate-500 text-sm mb-6">Provide a metabolic profile to enable the multimodal machine learning pipeline.</p>
      <div className="grid sm:grid-cols-2 gap-4">
        {fields.map((field) => (
          <label key={field.key} className="block text-sm">
            <span className="text-slate-600 font-medium">{field.label}</span>
            <input
              type="number"
              step="any"
              min="0"
              value={metabolomics[field.key]}
              placeholder={field.placeholder}
              onChange={(e) => onFieldChange(field.key, e.target.value)}
              className={`mt-2 w-full rounded-2xl border px-4 py-3 text-sm text-slate-700 transition-all duration-150 outline-none
                ${errors[field.key] ? "border-red-300 bg-red-50" : "border-slate-200 bg-white focus:border-emerald-400"}`}
            />
            {errors[field.key] && <p className="text-[11px] text-red-600 mt-1">{errors[field.key]}</p>}
          </label>
        ))}
      </div>
    </div>
  );
}

// ── History Component ─────────────────────────────────────────────
function History({ history, onClear }) {
  if (!history.length) return null;

  return (
    <div className="mt-8">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-bold text-slate-600 uppercase tracking-wider flex items-center gap-2">
          <svg className="w-4 h-4 text-blue-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          Prediction History
        </h3>
        <button onClick={onClear} className="text-xs text-slate-400 hover:text-red-500 transition-colors font-medium">
          Clear All
        </button>
      </div>

      {/* Mini bar chart */}
      <div className="bg-white rounded-2xl border border-slate-100 shadow-sm p-4 mb-4">
        <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">Confidence Scores</p>
        <div className="flex items-end gap-2 h-16">
          {history.slice(-10).map((h, i) => {
            const pct = Math.round(h.confidence * 100);
            const isPos = h.prediction.toLowerCase().includes("tuberculosis detected") &&
              !h.prediction.toLowerCase().includes("no tb");
            return (
              <div key={i} className="flex-1 flex flex-col items-center gap-1">
                <div
                  className={`w-full rounded-t-md transition-all duration-500 ${isPos ? "bg-red-400" : "bg-green-400"}`}
                  style={{ height: `${pct}%` }}
                  title={`${pct}%`}
                ></div>
                <span className="text-[9px] text-slate-400">{pct}%</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* History list */}
      <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
        {[...history].reverse().map((h, i) => {
          const isPos = h.prediction.toLowerCase().includes("tuberculosis detected") &&
            !h.prediction.toLowerCase().includes("no tb");
          const pct = Math.round(h.confidence * 100 * 10) / 10;
          return (
            <div key={i} className={`flex items-center gap-3 p-3 rounded-xl border text-sm
              ${isPos ? "bg-red-50 border-red-100" : "bg-green-50 border-green-100"}`}>
              <div className={`w-2.5 h-2.5 rounded-full flex-shrink-0 ${isPos ? "bg-red-500" : "bg-green-500"}`}></div>
              <div className="flex-1 min-w-0">
                <p className={`font-semibold text-xs truncate ${isPos ? "text-red-700" : "text-green-700"}`}>
                  {h.prediction}
                </p>
                <p className="text-slate-400 text-xs">{h.filename} · {h.time}</p>
              </div>
              <span className={`text-xs font-bold ${isPos ? "text-red-600" : "text-green-600"}`}>{pct}%</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── Home Page ─────────────────────────────────────────────────────
function Home() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [metabolomics, setMetabolomics] = useState({
    glucose: "",
    lactate: "",
    creatinine: "",
    alanine: "",
    citrate: "",
  });
  const [metabolomicsErrors, setMetabolomicsErrors] = useState({});
  const [backendStatus, setBackendStatus] = useState(null); // null: unknown, true: online, false: offline

  // Check backend connectivity
  const checkBackendStatus = async () => {
    try {
      const response = await fetch('http://127.0.0.1:5000/health', {
        method: 'GET',
        signal: AbortSignal.timeout(5000) // 5 second timeout
      });
      setBackendStatus(response.ok);
    } catch (err) {
      setBackendStatus(false);
    }
  };

  useEffect(() => {
    checkBackendStatus();
    // Check status every 30 seconds
    const interval = setInterval(checkBackendStatus, 30000);
    return () => clearInterval(interval);
  }, []);

  const handleImageSelect = (file, url) => {
    setSelectedImage(file);
    setPreview(url);
    setResult(null);
    setError(null);
  };

  const handleMetabolomicsChange = (key, value) => {
    setMetabolomics((prev) => ({ ...prev, [key]: value }));
    setMetabolomicsErrors((prev) => ({ ...prev, [key]: undefined }));
    setResult(null);
    setError(null);
  };

  const validateMetabolomics = () => {
    const errors = {};
    Object.entries(metabolomics).forEach(([key, value]) => {
      const numeric = parseFloat(value);
      if (!value || Number.isNaN(numeric) || numeric < 0) {
        errors[key] = "Enter a valid non-negative metabolite value.";
      }
    });
    setMetabolomicsErrors(errors);
    return Object.keys(errors).length === 0;
  };

  const detect = async () => {
    if (!selectedImage) {
      setError("Please upload a microscopy image before running detection.");
      return;
    }
    if (!validateMetabolomics()) {
      setError("Please correct the metabolomics input fields before running the model.");
      return;
    }

    setLoading(true);
    setResult(null);
    setError(null);

    try {
      // Create FormData for multipart upload
      const formData = new FormData();

      // Add image file
      formData.append('image', selectedImage);

      // Create CSV metabolomics data
      const csvData = `glucose,lactate,creatinine,alanine,citrate\n${metabolomics.glucose},${metabolomics.lactate},${metabolomics.creatinine},${metabolomics.alanine},${metabolomics.citrate}`;
      const csvBlob = new Blob([csvData], { type: 'text/csv' });
      formData.append('metabolomics', csvBlob, 'metabolomics.csv');

      // Make API call to backend
      const response = await fetch('http://127.0.0.1:5000/predict', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ error: 'Unknown error' }));
        throw new Error(errorData.error || `HTTP ${response.status}`);
      }

      const data = await response.json();

      // Transform API response to match frontend format
      const transformedResult = {
        prediction: data.prediction,
        confidence: data.confidence,
        details: {
          imageScore: data.image_confidence,
          metabolomicsScore: data.metabolomics_confidence,
          metabolomicsSummary: "Multimodal analysis combining microscopy image features with metabolomics biomarkers for tuberculosis detection.",
        },
      };

      setResult(transformedResult);
      setHistory((prev) => [
        ...prev,
        {
          ...transformedResult,
          filename: selectedImage.name,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } catch (err) {
      console.error('Detection error:', err);
      if (err.message.includes('Failed to fetch') || err.message.includes('NetworkError')) {
        setError("Cannot connect to the analysis server. Please ensure the backend is running on http://127.0.0.1:5000");
      } else {
        setError(`Analysis failed: ${err.message}`);
      }
      // Recheck backend status
      checkBackendStatus();
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-blue-50/30 to-cyan-50/20 font-sans">
      {/* ── Header ── */}
      <header className="bg-white/80 backdrop-blur-md border-b border-slate-100 shadow-sm sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-emerald-600 to-cyan-500 flex items-center justify-center shadow-md">
              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                  d="M9 3H5a2 2 0 00-2 2v4m6-6h10a2 2 0 012 2v4M9 3v18m0 0h10a2 2 0 002-2V9M9 21H5a2 2 0 01-2-2V9m0 0h18" />
              </svg>
            </div>
            <div>
              <h1 className="text-sm font-extrabold text-slate-800 tracking-tight leading-none">Multimodal TB Detection</h1>
              <p className="text-xs text-slate-400 leading-none mt-0.5">AI-powered tuberculosis risk assessment</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full animate-pulse ${
              backendStatus === null ? "bg-yellow-400" :
              backendStatus ? "bg-green-400" : "bg-red-400"
            }`}></div>
            <span className="text-xs text-slate-500 font-medium">
              {backendStatus === null ? "Checking..." :
               backendStatus ? "Backend Online" : "Backend Offline"}
            </span>
          </div>
        </div>
      </header>

      {/* ── Hero ── */}
      <div className="max-w-5xl mx-auto px-6 pt-10 pb-4">
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-2 bg-emerald-50 border border-emerald-100 rounded-full px-4 py-1.5 text-xs text-emerald-600 font-semibold mb-4">
            <svg className="w-3.5 h-3.5" fill="currentColor" viewBox="0 0 20 20">
              <path d="M9.049 2.927c.3-.921 1.603-.921 1.902 0l1.07 3.292a1 1 0 00.95.69h3.462c.969 0 1.371 1.24.588 1.81l-2.8 2.034a1 1 0 00-.364 1.118l1.07 3.292c.3.921-.755 1.688-1.54 1.118l-2.8-2.034a1 1 0 00-1.175 0l-2.8 2.034c-.784.57-1.838-.197-1.539-1.118l1.07-3.292a1 1 0 00-.364-1.118L2.98 8.72c-.783-.57-.38-1.81.588-1.81h3.461a1 1 0 00.951-.69l1.07-3.292z" />
            </svg>
            Multimodal fusion engine
          </div>
          <h2 className="text-3xl sm:text-4xl font-extrabold text-slate-800 tracking-tight leading-tight">
            TB Risk Assessment
            <span className="block text-transparent bg-clip-text bg-gradient-to-r from-emerald-600 to-cyan-500">
              with Image + Metabolomics
            </span>
          </h2>
          <p className="mt-3 text-slate-500 text-sm max-w-lg mx-auto leading-relaxed">
            Advanced AI system combining microscopy image analysis with blood metabolomics data for accurate tuberculosis detection and risk assessment.
          </p>
        </div>

        {/* ── Stats Bar ── */}
        <div className="grid grid-cols-3 gap-4 mb-8">
          {[
            { label: "Model Type", value: "Multimodal", icon: "🧠" },
            { label: "Analyses Today", value: history.length, icon: "🔬" },
            { label: "Avg. Confidence", value: history.length ? `${Math.round(history.reduce((a,h)=>a+h.confidence,0)/history.length*1000)/10}%` : "—", icon: "📈" },
          ].map((s) => (
            <div key={s.label} className="bg-white rounded-2xl border border-slate-100 shadow-sm p-4 text-center">
              <div className="text-2xl mb-1">{s.icon}</div>
              <div className="text-xl font-extrabold text-slate-800">{s.value}</div>
              <div className="text-xs text-slate-400 font-medium mt-0.5">{s.label}</div>
            </div>
          ))}
        </div>

        {/* ── Main Grid ── */}
        <div className="grid lg:grid-cols-2 gap-6">
          {/* Left: Upload */}
          <div className="bg-white rounded-3xl border border-slate-100 shadow-md p-6">
            <div className="flex items-center gap-2 mb-5">
              <div className="w-7 h-7 rounded-lg bg-blue-50 flex items-center justify-center">
                <svg className="w-4 h-4 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
                </svg>
              </div>
              <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider">Upload Image</h3>
            </div>

            <Upload
              onImageSelect={handleImageSelect}
              selectedImage={selectedImage}
              preview={preview}
            />

            <div className="mt-6">
              <MetabolomicsForm
                metabolomics={metabolomics}
                onFieldChange={handleMetabolomicsChange}
                errors={metabolomicsErrors}
              />
            </div>

            {/* Backend Status Warning */}
            {backendStatus === false && (
              <div className="mt-4 flex items-start gap-3 p-3 rounded-xl bg-amber-50 border border-amber-200 animate-fadeIn">
                <div className="w-5 h-5 rounded-full bg-amber-100 flex items-center justify-center flex-shrink-0 mt-0.5">
                  <svg className="w-3 h-3 text-amber-600" fill="currentColor" viewBox="0 0 20 20">
                    <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                  </svg>
                </div>
                <p className="text-xs text-amber-700 leading-relaxed">
                  <strong>Backend server offline:</strong> The analysis server at http://127.0.0.1:5000 is not responding.
                  Please start the backend server to enable tuberculosis detection.
                </p>
              </div>
            )}

            {/* Error */}
            {error && (
              <div className="mt-4 flex items-start gap-3 p-3 rounded-xl bg-red-50 border border-red-200 animate-fadeIn">
                <div className="w-5 h-5 rounded-full bg-red-100 flex items-center justify-center flex-shrink-0 mt-0.5">
                  <svg className="w-3 h-3 text-red-500" fill="currentColor" viewBox="0 0 20 20">
                    <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                  </svg>
                </div>
                <p className="text-xs text-red-600 leading-relaxed">{error}</p>
              </div>
            )}

            {/* Detect Button */}
            <button
              onClick={detect}
              disabled={loading || !selectedImage || backendStatus === false}
              className={`mt-5 w-full py-3.5 px-6 rounded-xl font-bold text-sm tracking-wide transition-all duration-200 flex items-center justify-center gap-2
                ${loading || !selectedImage || backendStatus === false
                  ? "bg-slate-100 text-slate-400 cursor-not-allowed"
                  : "bg-gradient-to-r from-blue-600 to-cyan-500 text-white shadow-lg shadow-blue-200 hover:shadow-xl hover:shadow-blue-300 hover:-translate-y-0.5 active:translate-y-0"
                }`}
            >
              {loading ? (
                <>
                  <svg className="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                  </svg>
                  Analyzing…
                </>
              ) : (
                <>
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                  </svg>
                  Run TB Detection
                </>
              )}
            </button>
          </div>

          {/* Right: Results */}
          <div className="bg-white rounded-3xl border border-slate-100 shadow-md p-6">
            <div className="flex items-center gap-2 mb-5">
              <div className="w-7 h-7 rounded-lg bg-purple-50 flex items-center justify-center">
                <svg className="w-4 h-4 text-purple-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                    d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
              </div>
              <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider">Analysis Results</h3>
            </div>

            {loading && <Loader />}

            {!loading && !result && (
              <div className="flex flex-col items-center justify-center py-10 text-center gap-3">
                <div className="w-20 h-20 rounded-full bg-slate-50 border-2 border-dashed border-slate-200 flex items-center justify-center">
                  <svg className="w-9 h-9 text-slate-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                      d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4" />
                  </svg>
                </div>
                <p className="text-slate-400 text-sm font-medium">No results yet</p>
                <p className="text-slate-300 text-xs">Upload a microscopy image and enter<br/>metabolomics data to begin analysis</p>
              </div>
            )}

            {!loading && result && <Result result={result} />}

            {!loading && result && (
              <div className="mt-6 rounded-2xl border border-slate-100 bg-slate-50 p-4 text-sm text-slate-600">
                <p className="font-semibold text-slate-700 mb-3">Model Confidence Breakdown</p>
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="rounded-xl bg-white p-3 border border-slate-100 shadow-sm">
                    <div className="flex items-center justify-between mb-1">
                      <p className="font-medium text-slate-700">Image Analysis</p>
                      <span className="text-blue-600 font-bold">{Math.round(result.details?.imageScore * 100)}%</span>
                    </div>
                    <div className="w-full bg-slate-200 rounded-full h-2">
                      <div
                        className="bg-blue-500 h-2 rounded-full transition-all duration-1000"
                        style={{ width: `${result.details?.imageScore * 100}%` }}
                      ></div>
                    </div>
                  </div>
                  <div className="rounded-xl bg-white p-3 border border-slate-100 shadow-sm">
                    <div className="flex items-center justify-between mb-1">
                      <p className="font-medium text-slate-700">Metabolomics</p>
                      <span className="text-emerald-600 font-bold">{Math.round(result.details?.metabolomicsScore * 100)}%</span>
                    </div>
                    <div className="w-full bg-slate-200 rounded-full h-2">
                      <div
                        className="bg-emerald-500 h-2 rounded-full transition-all duration-1000"
                        style={{ width: `${result.details?.metabolomicsScore * 100}%` }}
                      ></div>
                    </div>
                  </div>
                </div>
                <p className="mt-3 text-xs leading-relaxed text-slate-500">{result.details?.metabolomicsSummary}</p>
              </div>
            )}
          </div>
        </div>

        {/* ── History ── */}
        <div className="bg-white rounded-3xl border border-slate-100 shadow-md p-6 mt-6">
          <History history={history} onClear={() => setHistory([])} />
          {!history.length && (
            <div className="text-center py-6 text-slate-400 text-sm">
              <p className="font-medium">No predictions yet</p>
              <p className="text-xs mt-1 text-slate-300">Your prediction history will appear here</p>
            </div>
          )}
        </div>

        {/* ── Footer ── */}
        <footer className="mt-8 mb-6 text-center">
          <p className="text-xs text-slate-400">
            AI-Powered Tuberculosis Detection System · For research and clinical decision support ·{" "}
            <span className="text-red-400 font-medium">Not a substitute for professional medical diagnosis</span>
          </p>
        </footer>
      </div>

      <style>{`
        @keyframes fadeIn {
          from { opacity: 0; transform: translateY(8px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .animate-fadeIn { animation: fadeIn 0.4s ease forwards; }
      `}</style>
    </div>
  );
}

// ── App Root ──────────────────────────────────────────────────────
export default function App() {
  return <Home />;
}