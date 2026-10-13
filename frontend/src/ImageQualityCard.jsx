import React from 'react';
import { ShieldCheck, AlertTriangle, CheckCircle2, AlertCircle, Eye, Activity } from 'lucide-react';

export default function ImageQualityCard({ iqaReport, loading }) {
  if (loading) {
    return (
      <div className="p-6 bg-black/40 border border-white/5 rounded-2xl flex items-center justify-center gap-3 text-cyan-400 font-mono text-xs animate-pulse">
        <Activity size={16} className="animate-spin" />
        Assessing Image Quality & Microscopy Relevance...
      </div>
    );
  }

  if (!iqaReport) return null;

  const {
    eligible,
    overall_status,
    quality_score,
    rejection_reason,
    duplicate_detected,
    duplicate_message,
    blur_assessment,
    brightness_contrast_assessment,
    noise_assessment,
    microscopy_relevance,
    integrity
  } = iqaReport;

  // Determine badge colors based on quality_score & eligibility
  const isEligible = eligible !== false;
  const badgeBg = !isEligible ? "bg-rose-500/20 text-rose-400 border-rose-500/40" :
    quality_score >= 85 ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/40" :
      quality_score >= 70 ? "bg-cyan-500/20 text-cyan-400 border-cyan-500/40" :
        "bg-amber-500/20 text-amber-400 border-amber-500/40";

  return (
    <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-5 text-slate-200 font-['Outfit'] backdrop-blur-xl">
      {/* Header & Overall Status Badge */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <ShieldCheck size={20} className={isEligible ? "text-cyan-400" : "text-rose-400"} />
          <span className="text-xs font-black uppercase tracking-widest text-slate-300">Input Quality Assessment</span>
        </div>
        <div className={`px-4 py-1.5 border rounded-full text-xs font-black uppercase tracking-widest flex items-center gap-2 ${badgeBg}`}>
          {isEligible ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
          {overall_status}
        </div>
      </div>

      {/* Duplicate Warning */}
      {duplicate_detected && (
        <div className="p-3 bg-amber-500/10 border border-amber-500/30 rounded-xl text-xs text-amber-300 flex items-center gap-2">
          <AlertCircle size={16} className="text-amber-400 flex-shrink-0" />
          <span>{duplicate_message || "Duplicate upload detected."}</span>
        </div>
      )}

      {/* Rejection Alert Banner */}
      {!isEligible && (
        <div className="p-4 bg-rose-500/10 border border-rose-500/40 rounded-2xl space-y-2 text-rose-200 text-xs">
          <div className="font-black uppercase tracking-widest text-rose-400 flex items-center gap-2">
            <AlertTriangle size={16} /> Inference Gated: Image Rejected
          </div>
          <p className="font-medium leading-relaxed">
            {rejection_reason || "This image failed medical image quality standards."}
          </p>
        </div>
      )}

      {/* Composite Quality Score Bar */}
      <div className="space-y-2">
        <div className="flex justify-between items-center text-xs font-bold">
          <span className="text-slate-400 uppercase tracking-wider">Composite Quality Score</span>
          <span className={`font-mono text-sm font-black ${isEligible ? 'text-cyan-400' : 'text-rose-400'}`}>
            {quality_score} / 100
          </span>
        </div>
        <div className="h-2 bg-white/5 rounded-full overflow-hidden">
          <div
            className={`h-full transition-all duration-700 ${!isEligible ? 'bg-rose-500' : quality_score >= 80 ? 'bg-emerald-400' : 'bg-cyan-400'}`}
            style={{ width: `${quality_score}%` }}
          />
        </div>
      </div>

      {/* Metric Breakdown Grid */}
      <div className="grid grid-cols-2 gap-3 pt-2">
        {/* Blur / Focus Metric */}
        <div className="p-3 bg-white/5 border border-white/5 rounded-2xl space-y-1.5">
          <div className="flex justify-between text-[11px] font-bold">
            <span className="text-slate-400">Sharpness / Focus</span>
            <span className={blur_assessment?.passed ? "text-emerald-400" : "text-rose-400"}>
              {blur_assessment?.blur_score ?? 0}%
            </span>
          </div>
          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div className={`h-full ${blur_assessment?.passed ? "bg-emerald-500" : "bg-rose-500"}`} style={{ width: `${blur_assessment?.blur_score ?? 0}%` }} />
          </div>
          <div className="text-[10px] text-slate-500 font-mono truncate">{blur_assessment?.status}</div>
        </div>

        {/* Microscopy Relevance Metric */}
        <div className="p-3 bg-white/5 border border-white/5 rounded-2xl space-y-1.5">
          <div className="flex justify-between text-[11px] font-bold">
            <span className="text-slate-400">Microscopy Signature</span>
            <span className={microscopy_relevance?.passed ? "text-cyan-400" : "text-rose-400"}>
              {microscopy_relevance?.relevance_pct ?? 0}%
            </span>
          </div>
          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div className={`h-full ${microscopy_relevance?.passed ? "bg-cyan-500" : "bg-rose-500"}`} style={{ width: `${microscopy_relevance?.relevance_pct ?? 0}%` }} />
          </div>
          <div className="text-[10px] text-slate-500 font-mono truncate">{microscopy_relevance?.passed ? "Valid Microscopy" : "Non-Microscopy"}</div>
        </div>

        {/* Contrast Metric */}
        <div className="p-3 bg-white/5 border border-white/5 rounded-2xl space-y-1.5">
          <div className="flex justify-between text-[11px] font-bold">
            <span className="text-slate-400">RMS Contrast</span>
            <span className="text-indigo-400">{brightness_contrast_assessment?.contrast_score ?? 0}%</span>
          </div>
          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div className="h-full bg-indigo-500" style={{ width: `${brightness_contrast_assessment?.contrast_score ?? 0}%` }} />
          </div>
          <div className="text-[10px] text-slate-500 font-mono truncate">{brightness_contrast_assessment?.contrast_status}</div>
        </div>

        {/* Noise Metric */}
        <div className="p-3 bg-white/5 border border-white/5 rounded-2xl space-y-1.5">
          <div className="flex justify-between text-[11px] font-bold">
            <span className="text-slate-400">Signal Clarity / Noise</span>
            <span className="text-purple-400">{noise_assessment?.noise_score ?? 0}%</span>
          </div>
          <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
            <div className="h-full bg-purple-500" style={{ width: `${noise_assessment?.noise_score ?? 0}%` }} />
          </div>
          <div className="text-[10px] text-slate-500 font-mono truncate">{noise_assessment?.status}</div>
        </div>
      </div>
    </div>
  );
}
