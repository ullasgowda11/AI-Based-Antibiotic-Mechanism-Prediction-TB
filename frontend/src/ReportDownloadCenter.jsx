import React from 'react';
import { Download, FileText, Code, Table, Image, ShieldCheck, X } from 'lucide-react';

export default function ReportDownloadCenter({ isOpen, onClose, onGeneratePDF, result, patientInfo }) {
  if (!isOpen) return null;

  const handleJSONExport = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(result, null, 2));
    const link = document.createElement('a');
    link.href = dataStr;
    link.download = `TB_CLINICAL_REPORT_${patientInfo?.patient_id || 'ANON'}.json`;
    link.click();
  };

  const handleCSVExport = () => {
    const csvContent = `Report_ID,Patient_ID,Prediction,Confidence_Pct,Risk_Level,IQA_Score\n` +
      `"TB-2026-REPORT","${patientInfo?.patient_id || 'ANON'}","${result?.prediction}","${Math.round((result?.confidence || 0) * 100)}%","${result?.prediction?.includes('Tuberculosis') ? 'High Risk' : 'Low Risk'}","${result?.quality_assessment?.quality_score || 85}"`;
    const dataStr = "data:text/csv;charset=utf-8," + encodeURIComponent(csvContent);
    const link = document.createElement('a');
    link.href = dataStr;
    link.download = `TB_CLINICAL_DATASET_${patientInfo?.patient_id || 'ANON'}.csv`;
    link.click();
  };

  return (
    <div className="fixed inset-0 bg-black/80 backdrop-blur-md flex items-center justify-center z-50 p-4 font-['Outfit']">
      <div className="bg-[#090d14] border border-cyan-500/30 rounded-3xl p-8 max-w-xl w-full space-y-6 shadow-[0_0_80px_rgba(34,211,238,0.15)] relative text-slate-200">
        <button onClick={onClose} className="absolute top-6 right-6 p-2 rounded-xl bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white">
          <X size={20} />
        </button>

        <div className="flex items-center gap-4 border-b border-white/10 pb-4">
          <div className="w-12 h-12 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center text-cyan-400">
            <Download size={24} />
          </div>
          <div>
            <h3 className="text-xl font-black text-white italic uppercase tracking-tight">Clinical Report Download Center</h3>
            <p className="text-xs text-slate-400 mt-0.5">Multi-format export engine for electronic medical records & lab archives.</p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* PDF Export */}
          <button
            onClick={() => { onGeneratePDF(); onClose(); }}
            className="p-5 bg-cyan-500/10 border border-cyan-500/30 hover:bg-cyan-500/20 rounded-2xl text-left space-y-2 group transition-all"
          >
            <div className="flex justify-between items-center text-cyan-400">
              <FileText size={22} />
              <span className="text-[10px] font-black uppercase tracking-widest px-2 py-0.5 bg-cyan-500/20 rounded-full">PDF Report</span>
            </div>
            <div className="text-sm font-black text-white group-hover:text-cyan-400">Hospital Medical PDF</div>
            <p className="text-[11px] text-slate-400">Multi-page printable diagnostic report with embedded heatmaps & SHA-256 checksum.</p>
          </button>

          {/* JSON Export */}
          <button
            onClick={handleJSONExport}
            className="p-5 bg-purple-500/10 border border-purple-500/30 hover:bg-purple-500/20 rounded-2xl text-left space-y-2 group transition-all"
          >
            <div className="flex justify-between items-center text-purple-400">
              <Code size={22} />
              <span className="text-[10px] font-black uppercase tracking-widest px-2 py-0.5 bg-purple-500/20 rounded-full">JSON Payload</span>
            </div>
            <div className="text-sm font-black text-white group-hover:text-purple-400">Structured JSON Data</div>
            <p className="text-[11px] text-slate-400">Complete raw diagnostic JSON payload for HL7 / EMR system integration.</p>
          </button>

          {/* CSV Export */}
          <button
            onClick={handleCSVExport}
            className="p-5 bg-emerald-500/10 border border-emerald-500/30 hover:bg-emerald-500/20 rounded-2xl text-left space-y-2 group transition-all"
          >
            <div className="flex justify-between items-center text-emerald-400">
              <Table size={22} />
              <span className="text-[10px] font-black uppercase tracking-widest px-2 py-0.5 bg-emerald-500/20 rounded-full">CSV Dataset</span>
            </div>
            <div className="text-sm font-black text-white group-hover:text-emerald-400">Laboratory CSV Record</div>
            <p className="text-[11px] text-slate-400">Tabular format for statistical research and LIMS database archiving.</p>
          </button>

          {/* PNG Summary */}
          <button
            onClick={() => { alert("Heatmap PNGs can be downloaded directly from the XAI Dashboard tab."); onClose(); }}
            className="p-5 bg-amber-500/10 border border-amber-500/30 hover:bg-amber-500/20 rounded-2xl text-left space-y-2 group transition-all"
          >
            <div className="flex justify-between items-center text-amber-400">
              <Image size={22} />
              <span className="text-[10px] font-black uppercase tracking-widest px-2 py-0.5 bg-amber-500/20 rounded-full">XAI Heatmap PNG</span>
            </div>
            <div className="text-sm font-black text-white group-hover:text-amber-400">Visual Heatmap PNG</div>
            <p className="text-[11px] text-slate-400">High-resolution image overlay & ViT patch attention rollout visuals.</p>
          </button>
        </div>
      </div>
    </div>
  );
}
