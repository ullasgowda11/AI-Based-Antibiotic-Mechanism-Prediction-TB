import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Eye, Microscope, Sliders, Layers, Download, RefreshCcw,
  Sparkles, CheckCircle2, AlertTriangle, Cpu, Activity,
  Info, Maximize2, Grid, BarChart3, HelpCircle
} from 'lucide-react';

const EXPLAIN_API = "http://127.0.0.1:5000/explain";

export default function XAIDashboard() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [xaiData, setXaiData] = useState(null);

  // Interactive controls
  const [colormap, setColormap] = useState('jet');
  const [alpha, setAlpha] = useState(0.5);
  const [viewMode, setViewMode] = useState('overlay'); // 'side-by-side' | 'overlay' | 'attention'
  const [activeTab, setActiveTab] = useState('visuals'); // 'visuals' | 'patches' | 'features'

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      setPreviewUrl(URL.createObjectURL(file));
    }
  };

  const generateExplanation = async () => {
    if (!selectedImage) return;
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('image', selectedImage);
      formData.append('colormap', colormap);
      formData.append('alpha', alpha.toString());

      const res = await fetch(`${EXPLAIN_API}/image`, {
        method: 'POST',
        body: formData,
      });

      if (res.ok) {
        const data = await res.json();
        setXaiData(data);
      } else {
        const err = await res.json().catch(() => ({ error: 'Explanation failed' }));
        alert(`Explanation Error: ${err.error}`);
      }
    } catch (e) {
      console.error("XAI API network error:", e);
      alert("Failed to connect to XAI backend service.");
    }
    setLoading(false);
  };

  // Re-run explain when colormap or alpha changes
  useEffect(() => {
    if (selectedImage && xaiData) {
      generateExplanation();
    }
  }, [colormap, alpha]);

  const handleDownloadImage = (base64Str, filename) => {
    const link = document.createElement('a');
    link.href = base64Str;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="w-full text-slate-200 font-['Outfit'] space-y-8">
      {/* Header Banner */}
      <div className="flex flex-wrap justify-between items-center bg-black/50 border border-cyan-500/20 p-8 rounded-3xl backdrop-blur-2xl shadow-[0_0_50px_rgba(34,211,238,0.05)]">
        <div className="flex items-center gap-6">
          <div className="w-16 h-16 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center shadow-[0_0_30px_rgba(34,211,238,0.2)]">
            <Sparkles size={36} className="text-cyan-400" />
          </div>
          <div>
            <div className="flex items-center gap-4">
              <h2 className="text-3xl font-black text-white italic tracking-tight uppercase">Explainable AI (XAI) Suite</h2>
              <span className="px-4 py-1 bg-cyan-500/10 border border-cyan-500/30 rounded-full text-xs font-black text-cyan-400 uppercase tracking-widest">ViT Attention + Occlusion XAI</span>
            </div>
            <p className="text-sm text-slate-400 mt-1">Interpretable diagnostic heatmaps, patch-attention rollout, and model reasoning drivers.</p>
          </div>
        </div>

        {/* Upload & Controls */}
        <div className="flex items-center gap-4">
          <label className="cursor-pointer px-6 py-3.5 bg-cyan-500/10 border border-cyan-500/40 hover:bg-cyan-500/20 text-cyan-400 rounded-2xl text-xs font-black uppercase tracking-widest transition-all shadow-[0_0_20px_rgba(34,211,238,0.15)] flex items-center gap-3">
            <Microscope size={18} />
            {selectedImage ? "Change Microscopy Image" : "Select Microscopy Image"}
            <input type="file" className="hidden" accept="image/*" onChange={handleImageChange} />
          </label>
          <button
            onClick={generateExplanation}
            disabled={!selectedImage || loading}
            className="px-6 py-3.5 bg-emerald-500/10 border border-emerald-500/30 hover:bg-emerald-500/20 text-emerald-400 rounded-2xl text-xs font-black uppercase tracking-widest transition-all disabled:opacity-40 flex items-center gap-2"
          >
            <RefreshCcw size={16} className={loading ? "animate-spin" : ""} />
            {loading ? "Generating XAI..." : "Compute Explanations"}
          </button>
        </div>
      </div>

      {/* Main Content Layout */}
      {!selectedImage && !xaiData ? (
        <div className="p-16 border border-dashed border-white/10 rounded-3xl bg-black/40 flex flex-col items-center justify-center text-center space-y-6">
          <div className="w-20 h-20 bg-white/5 border border-white/10 rounded-full flex items-center justify-center text-cyan-400">
            <Eye size={40} className="animate-pulse" />
          </div>
          <div>
            <h3 className="text-2xl font-black text-white italic uppercase tracking-tight">No Image Selected for Explanation</h3>
            <p className="text-sm text-slate-500 max-w-md mt-2">Upload a Ziehl-Neelsen sputum smear microscopy image above to compute model attention rollout, perturbation heatmaps, and spatial feature drivers.</p>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Column: Interactive Visual Canvas */}
          <div className="lg:col-span-8 space-y-6">
            {/* Control Bar: View Switcher, Colormap & Opacity */}
            <div className="flex flex-wrap items-center justify-between bg-black/60 border border-white/10 p-4 rounded-2xl gap-4">
              {/* View Switcher */}
              <div className="flex bg-white/5 border border-white/10 rounded-xl p-1 gap-1">
                {[
                  { id: 'overlay', label: 'Blended Overlay' },
                  { id: 'side-by-side', label: 'Side-by-Side' },
                  { id: 'attention', label: 'Patch Attention' },
                ].map(v => (
                  <button
                    key={v.id}
                    onClick={() => setViewMode(v.id)}
                    className={`px-4 py-2 rounded-lg text-xs font-black uppercase tracking-wider transition-all ${viewMode === v.id
                        ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/40 shadow-[0_0_15px_rgba(34,211,238,0.15)]'
                        : 'text-slate-400 hover:text-slate-200'
                      }`}
                  >
                    {v.label}
                  </button>
                ))}
              </div>

              {/* Colormap Selector */}
              <div className="flex items-center gap-3">
                <span className="text-xs font-black text-slate-400 uppercase tracking-wider">Colormap:</span>
                <select
                  value={colormap}
                  onChange={(e) => setColormap(e.target.value)}
                  className="bg-black border border-white/10 rounded-xl px-3 py-1.5 text-xs text-cyan-400 font-bold outline-none focus:border-cyan-400"
                >
                  <option value="jet">Jet (Medical Hot-Spot)</option>
                  <option value="inferno">Inferno (High Contrast)</option>
                  <option value="viridis">Viridis (Perceptual Uniform)</option>
                  <option value="hot">Hot (Red-Thermal)</option>
                </select>
              </div>

              {/* Opacity Alpha Slider */}
              <div className="flex items-center gap-3">
                <Sliders size={14} className="text-slate-400" />
                <span className="text-xs font-black text-slate-400 uppercase tracking-wider">Opacity:</span>
                <input
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={alpha}
                  onChange={(e) => setAlpha(parseFloat(e.target.value))}
                  className="w-24 accent-cyan-400 cursor-pointer"
                />
                <span className="text-xs font-mono text-cyan-400 font-bold w-8">{Math.round(alpha * 100)}%</span>
              </div>
            </div>

            {/* Display Area */}
            <div className="bg-black/60 border border-white/10 rounded-3xl p-6 relative min-h-[480px] flex flex-col items-center justify-center">
              {loading && (
                <div className="absolute inset-0 bg-black/80 rounded-3xl flex flex-col items-center justify-center z-30">
                  <RefreshCcw className="animate-spin text-cyan-400 mb-3" size={40} />
                  <span className="text-xs font-black text-cyan-400 uppercase tracking-widest animate-pulse">Computing Spatial Occlusion & ViT Attention...</span>
                </div>
              )}

              {xaiData ? (
                <div>
                  {viewMode === 'overlay' && (
                    <div className="flex flex-col items-center space-y-3">
                      <div className="relative rounded-2xl overflow-hidden border border-white/10 shadow-2xl max-w-lg">
                        <img src={xaiData.overlay_image} alt="Overlay Explanation" className="w-full h-auto object-contain" />
                        <div className="absolute top-4 left-4 px-3 py-1.5 bg-black/70 border border-cyan-500/40 rounded-xl text-[11px] font-black text-cyan-400 uppercase tracking-widest backdrop-blur-md">
                          Occlusion Sensitivity Overlay ({colormap.toUpperCase()})
                        </div>
                      </div>
                      <div className="flex gap-4">
                        <button
                          onClick={() => handleDownloadImage(xaiData.overlay_image, 'xai_overlay.png')}
                          className="px-4 py-2 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 rounded-xl text-xs font-bold flex items-center gap-2"
                        >
                          <Download size={14} /> Download Overlay PNG
                        </button>
                        <button
                          onClick={() => handleDownloadImage(xaiData.heatmap_image, 'xai_heatmap.png')}
                          className="px-4 py-2 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 rounded-xl text-xs font-bold flex items-center gap-2"
                        >
                          <Download size={14} /> Download Raw Heatmap
                        </button>
                      </div>
                    </div>
                  )}

                  {viewMode === 'side-by-side' && (
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 w-full">
                      <div className="space-y-2 text-center">
                        <div className="text-xs font-black text-slate-400 uppercase tracking-wider">Original Input</div>
                        <img src={xaiData.original_image} alt="Original" className="rounded-xl border border-white/10 w-full object-cover" />
                      </div>
                      <div className="space-y-2 text-center">
                        <div className="text-xs font-black text-rose-400 uppercase tracking-wider">Occlusion Heatmap</div>
                        <img src={xaiData.heatmap_image} alt="Heatmap" className="rounded-xl border border-white/10 w-full object-cover" />
                      </div>
                      <div className="space-y-2 text-center">
                        <div className="text-xs font-black text-cyan-400 uppercase tracking-wider">Blended Overlay</div>
                        <img src={xaiData.overlay_image} alt="Blended" className="rounded-xl border border-white/10 w-full object-cover" />
                      </div>
                    </div>
                  )}

                  {viewMode === 'attention' && (
                    <div className="flex flex-col items-center space-y-3">
                      <div className="relative rounded-2xl overflow-hidden border border-white/10 shadow-2xl max-w-lg">
                        <img src={xaiData.attention_overlay} alt="Attention Overlay" className="w-full h-auto object-contain" />
                        <div className="absolute top-4 left-4 px-3 py-1.5 bg-black/70 border border-emerald-500/40 rounded-xl text-[11px] font-black text-emerald-400 uppercase tracking-widest backdrop-blur-md">
                          ViT 14×14 Patch Attention Rollout
                        </div>
                      </div>
                      <button
                        onClick={() => handleDownloadImage(xaiData.attention_overlay, 'vit_attention_rollout.png')}
                        className="px-4 py-2 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 rounded-xl text-xs font-bold flex items-center gap-2"
                      >
                        <Download size={14} /> Download Attention Overlay
                      </button>
                    </div>
                  )}
                </div>
              ) : previewUrl ? (
                <img src={previewUrl} alt="Preview" className="max-h-[400px] rounded-2xl border border-white/10 object-contain" />
              ) : null}
            </div>

            {/* Model Reasoning Summary Box */}
            {xaiData && (
              <div className="p-6 bg-cyan-500/5 border border-cyan-500/20 rounded-3xl space-y-3">
                <div className="flex items-center gap-3 text-cyan-400 font-black text-xs uppercase tracking-widest">
                  <Info size={16} />
                  Clinical Model Reasoning Explanation
                </div>
                <p className="text-sm text-slate-300 leading-relaxed font-sans font-medium">
                  {xaiData.explanation_summary}
                </p>
              </div>
            )}
          </div>

          {/* Right Column: Diagnostic & Feature Driver Panels */}
          <div className="lg:col-span-4 space-y-6">
            {/* Prediction & Confidence Box */}
            <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-6">
              <div className="text-xs font-black text-slate-400 uppercase tracking-widest">XAI Diagnosis Assessment</div>

              {xaiData ? (
                <div className="space-y-4">
                  <div className={`text-3xl font-black italic uppercase ${xaiData.prediction.includes("Tuberculosis") ? "text-rose-400" : "text-emerald-400"}`}>
                    {xaiData.prediction}
                  </div>

                  <div className="space-y-2">
                    <div className="flex justify-between text-xs font-bold">
                      <span className="text-slate-400">Model Confidence P(TB):</span>
                      <span className="text-cyan-400 font-mono">{xaiData.confidence_pct}%</span>
                    </div>
                    <div className="h-2 bg-white/5 rounded-full overflow-hidden">
                      <div className={`h-full ${xaiData.prediction.includes("Tuberculosis") ? "bg-rose-500" : "bg-emerald-500"}`} style={{ width: `${xaiData.confidence_pct}%` }} />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3 pt-2 text-xs">
                    <div className="p-3 bg-white/5 rounded-xl">
                      <div className="text-slate-500 font-bold">Top Alt. Prediction</div>
                      <div className="text-slate-300 font-bold mt-1">{xaiData.top_alternative}</div>
                      <div className="text-slate-400 font-mono text-[10px] mt-0.5">({(xaiData.alternative_confidence * 100).toFixed(1)}%)</div>
                    </div>
                    <div className="p-3 bg-white/5 rounded-xl">
                      <div className="text-slate-500 font-bold">Uncertainty Level</div>
                      <div className="text-indigo-400 font-bold font-mono mt-1">{(xaiData.uncertainty_level * 100).toFixed(1)}%</div>
                      <div className="text-slate-400 text-[10px] mt-0.5">Entropy Score</div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-slate-500 font-bold py-6 text-center">Awaiting image computation...</div>
              )}
            </div>

            {/* Top-Attended Patch Inspector */}
            {xaiData && (
              <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-emerald-400 font-black text-xs uppercase tracking-widest">
                    <Grid size={16} /> Top-5 Attended Patches (14×14)
                  </div>
                </div>

                <div className="space-y-2">
                  {xaiData.top_attended_patches.slice(0, 5).map((p) => (
                    <div key={p.rank} className="flex items-center justify-between p-2.5 bg-white/5 rounded-xl text-xs font-mono">
                      <div className="flex items-center gap-2">
                        <span className="w-5 h-5 bg-emerald-500/20 text-emerald-400 rounded-full flex items-center justify-center font-bold text-[10px]">{p.rank}</span>
                        <span className="text-slate-300">{p.grid_pos}</span>
                      </div>
                      <span className="text-emerald-400 font-bold">{p.relative_importance_pct}% rel.</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Top ViT Feature Drivers */}
            {xaiData && (
              <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-indigo-400 font-black text-xs uppercase tracking-widest">
                    <BarChart3 size={16} /> Top ViT Feature Drivers
                  </div>
                </div>

                <div className="space-y-2">
                  {xaiData.top_feature_drivers.slice(0, 5).map((f) => (
                    <div key={f.rank} className="space-y-1">
                      <div className="flex justify-between text-xs font-mono text-slate-300">
                        <span>{f.feature_name}</span>
                        <span className="text-indigo-400 font-bold">{f.importance_pct}%</span>
                      </div>
                      <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                        <div className="h-full bg-indigo-500" style={{ width: `${f.importance_pct * 4}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
