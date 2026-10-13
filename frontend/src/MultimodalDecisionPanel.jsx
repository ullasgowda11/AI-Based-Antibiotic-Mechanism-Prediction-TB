import React from 'react';
import {
  Layers, CheckCircle2, AlertTriangle, ShieldAlert, Activity,
  ArrowRight, FileCheck, RefreshCw, Cpu, GitMerge
} from 'lucide-react';

export default function MultimodalDecisionPanel({ decisionFusion, loading }) {
  if (loading) {
    return (
      <div className="p-6 bg-black/40 border border-white/5 rounded-2xl flex items-center justify-center gap-3 text-cyan-400 font-mono text-xs animate-pulse">
        <GitMerge size={18} className="animate-spin" />
        Evaluating Multimodal Decision Consistency & Safety Rules...
      </div>
    );
  }

  if (!decisionFusion) return null;

  const {
    case_id,
    consistency_status,
    final_prediction,
    diagnosis_issued,
    safety_warning,
    case_description,
    image_modality,
    metabolomics_modality,
    fusion_metrics,
    decision_timeline
  } = decisionFusion;

  const isVerified = consistency_status === "VERIFIED CONSISTENT";

  return (
    <div className="p-8 bg-black/70 border border-white/10 rounded-3xl space-y-8 text-slate-200 font-['Outfit'] backdrop-blur-2xl shadow-[0_0_50px_rgba(0,0,0,0.5)]">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-6">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center text-cyan-400">
            <GitMerge size={24} />
          </div>
          <div>
            <div className="flex items-center gap-3">
              <h3 className="text-xl font-black text-white italic tracking-tight uppercase">Multimodal Decision Fusion</h3>
              <span className="px-3 py-0.5 bg-cyan-500/10 border border-cyan-500/30 rounded-full text-[10px] font-black text-cyan-400 uppercase tracking-widest">
                60% Image / 40% CSV
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">Cross-modality prediction consistency verification & safety gating.</p>
          </div>
        </div>

        {/* Consistency Badge */}
        <div className={`px-5 py-2 border rounded-2xl text-xs font-black uppercase tracking-widest flex items-center gap-2 ${isVerified
            ? "bg-emerald-500/20 text-emerald-400 border-emerald-500/40 shadow-[0_0_20px_rgba(16,185,129,0.2)]"
            : "bg-rose-500/20 text-rose-400 border-rose-500/40 shadow-[0_0_20px_rgba(244,63,94,0.3)] animate-pulse"
          }`}>
          {isVerified ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
          {consistency_status}
        </div>
      </div>

      {/* Prominent Discrepancy / Safety Warning Banner */}
      {!diagnosis_issued && (
        <div className="p-6 bg-rose-500/10 border border-rose-500/40 rounded-3xl space-y-3">
          <div className="flex items-center gap-3 text-rose-400 font-black text-xs uppercase tracking-widest">
            <ShieldAlert size={20} className="animate-bounce" />
            Clinical Safety Warning: Modality Discrepancy Gated
          </div>
          <p className="text-sm text-rose-200 leading-relaxed font-sans font-medium">
            {safety_warning || "The uploaded microscopy image and CSV metabolomics analysis are inconsistent. Please verify that both files belong to the same patient/sample and repeat the analysis."}
          </p>
          <div className="text-[11px] text-rose-400 font-mono italic">
            Action Required: Re-verify sample ID matching and upload replacement files above.
          </div>
        </div>
      )}

      {/* Modality Comparison Cards (Side-by-Side) */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Microscopy Image Modality */}
        <div className="p-6 bg-white/5 border border-white/10 rounded-2xl space-y-4">
          <div className="flex justify-between items-center text-xs font-black uppercase tracking-widest text-slate-400">
            <span>Microscopy Image AI</span>
            <span className="text-cyan-400">Weight: 60%</span>
          </div>
          <div className={`text-2xl font-black italic uppercase ${image_modality?.prediction === 'Positive' ? 'text-rose-400' : 'text-emerald-400'}`}>
            {image_modality?.prediction === 'Positive' ? 'Tuberculosis Detected' : 'No TB Detected'}
          </div>
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs font-mono">
              <span className="text-slate-400">Confidence P(TB):</span>
              <span className="text-cyan-400 font-bold">{image_modality?.confidence_pct}%</span>
            </div>
            <div className="h-2 bg-white/5 rounded-full overflow-hidden">
              <div className={`h-full ${image_modality?.prediction === 'Positive' ? 'bg-rose-500' : 'bg-emerald-500'}`} style={{ width: `${image_modality?.confidence_pct}%` }} />
            </div>
          </div>
        </div>

        {/* Metabolomics CSV Modality */}
        <div className="p-6 bg-white/5 border border-white/10 rounded-2xl space-y-4">
          <div className="flex justify-between items-center text-xs font-black uppercase tracking-widest text-slate-400">
            <span>Metabolomics CSV AI</span>
            <span className="text-purple-400">Weight: 40%</span>
          </div>
          <div className={`text-2xl font-black italic uppercase ${metabolomics_modality?.prediction === 'Positive' ? 'text-rose-400' : 'text-emerald-400'}`}>
            {metabolomics_modality?.prediction === 'Positive' ? 'Tuberculosis Detected' : 'No TB Detected'}
          </div>
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs font-mono">
              <span className="text-slate-400">Confidence P(TB):</span>
              <span className="text-purple-400 font-bold">{metabolomics_modality?.confidence_pct}%</span>
            </div>
            <div className="h-2 bg-white/5 rounded-full overflow-hidden">
              <div className={`h-full ${metabolomics_modality?.prediction === 'Positive' ? 'bg-rose-500' : 'bg-emerald-500'}`} style={{ width: `${metabolomics_modality?.confidence_pct}%` }} />
            </div>
          </div>
        </div>
      </div>

      {/* Agreement & Disagreement Metric Bars */}
      <div className="p-6 bg-black/50 border border-white/10 rounded-2xl space-y-4">
        <div className="flex justify-between items-center">
          <span className="text-xs font-black uppercase tracking-widest text-slate-300">Cross-Modality Agreement Score</span>
          <span className={`font-mono text-sm font-black ${isVerified ? 'text-emerald-400' : 'text-rose-400'}`}>
            {fusion_metrics?.agreement_score_pct}% Agreement
          </span>
        </div>
        <div className="h-3 bg-white/5 rounded-full overflow-hidden p-0.5 border border-white/10">
          <div
            className={`h-full rounded-full transition-all duration-700 ${isVerified ? 'bg-gradient-to-r from-cyan-400 to-emerald-400' : 'bg-rose-500'}`}
            style={{ width: `${fusion_metrics?.agreement_score_pct}%` }}
          />
        </div>
        <div className="grid grid-cols-3 gap-4 text-center text-xs font-mono pt-2">
          <div className="p-2 bg-white/5 rounded-xl">
            <div className="text-slate-500">Disagreement Score</div>
            <div className="text-slate-300 font-bold mt-0.5">{fusion_metrics?.disagreement_score_pct}%</div>
          </div>
          <div className="p-2 bg-white/5 rounded-xl">
            <div className="text-slate-500">Confidence Delta</div>
            <div className="text-cyan-400 font-bold mt-0.5">{fusion_metrics?.confidence_difference}</div>
          </div>
          <div className="p-2 bg-white/5 rounded-xl">
            <div className="text-slate-500">Fused Probability</div>
            <div className="text-emerald-400 font-bold mt-0.5">{fusion_metrics?.fused_confidence_pct}%</div>
          </div>
        </div>
      </div>

      {/* Decision Processing Timeline */}
      <div className="space-y-4">
        <div className="text-xs font-black uppercase tracking-widest text-slate-400">Step-by-Step Decision Timeline</div>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {decision_timeline?.map((st) => (
            <div key={st.step} className="p-4 bg-white/5 border border-white/10 rounded-2xl space-y-2 relative">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                <span>Step 0{st.step}</span>
                <span className={`px-2 py-0.5 rounded-full text-[9px] font-bold uppercase ${st.status.includes('PASSED') || st.status.includes('COMPLETED') || st.status.includes('GENERATED')
                    ? 'bg-emerald-500/20 text-emerald-400'
                    : 'bg-rose-500/20 text-rose-400'
                  }`}>
                  {st.status}
                </span>
              </div>
              <div className="text-xs font-bold text-slate-200">{st.name}</div>
              <div className="text-[10px] text-slate-400 font-mono truncate">{st.details}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
