import React, { useState, useEffect } from 'react';
import { History, Search, Download, Filter, RefreshCw, FileText, CheckCircle2, AlertTriangle } from 'lucide-react';

export default function AnalysisHistoryPanel() {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [filterDiag, setFilterDiag] = useState('all');

  const fetchHistory = async () => {
    setLoading(true);
    try {
      const res = await fetch(`http://127.0.0.1:5000/reports/history?query=${searchTerm}&diagnosis=${filterDiag}`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data.history || []);
      }
    } catch (e) {
      console.error("History fetch error:", e);
    }
    setLoading(false);
  };

  useEffect(() => {
    fetchHistory();
  }, [filterDiag]);

  const handleDownload = (id, format) => {
    window.open(`http://127.0.0.1:5000/reports/export/${format}/${id}`, '_blank');
  };

  return (
    <div className="w-full text-slate-200 font-['Outfit'] space-y-6">
      {/* Header Banner */}
      <div className="flex flex-wrap items-center justify-between bg-black/60 border border-white/10 p-6 rounded-3xl gap-4">
        <div className="flex items-center gap-4">
          <div className="w-12 h-12 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center text-cyan-400">
            <History size={24} />
          </div>
          <div>
            <h2 className="text-2xl font-black text-white italic uppercase tracking-tight">Clinical Analysis History Ledger</h2>
            <p className="text-xs text-slate-400 mt-0.5">Persistent database records, audit traceability, and export archive.</p>
          </div>
        </div>

        {/* Filter Controls */}
        <div className="flex items-center gap-3">
          <div className="relative">
            <Search size={14} className="absolute left-3 top-3 text-slate-500" />
            <input
              type="text"
              placeholder="Search Patient / Sample ID..."
              value={searchTerm}
              onChange={e => setSearchTerm(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && fetchHistory()}
              className="bg-black/60 border border-white/10 rounded-xl pl-9 pr-4 py-2 text-xs text-white placeholder-slate-500 outline-none focus:border-cyan-400 w-56"
            />
          </div>

          <select
            value={filterDiag}
            onChange={e => setFilterDiag(e.target.value)}
            className="bg-black border border-white/10 rounded-xl px-3 py-2 text-xs text-cyan-400 font-bold outline-none"
          >
            <option value="all">All Diagnoses</option>
            <option value="positive">Positive (TB Detected)</option>
            <option value="negative">Negative (No TB)</option>
          </select>

          <button
            onClick={fetchHistory}
            className="p-2.5 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 rounded-xl transition-all"
          >
            <RefreshCw size={14} className={loading ? "animate-spin text-cyan-400" : ""} />
          </button>
        </div>
      </div>

      {/* Ledger Table */}
      <div className="bg-black/60 border border-white/10 rounded-3xl p-6 overflow-x-auto">
        {history.length === 0 ? (
          <div className="py-12 text-center text-slate-500 text-xs font-bold">
            No historical analysis records found in database.
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 text-slate-400 uppercase tracking-wider font-mono text-[11px]">
                <th className="pb-3">Record ID</th>
                <th className="pb-3">Timestamp</th>
                <th className="pb-3">Sample ID</th>
                <th className="pb-3">Diagnosis</th>
                <th className="pb-3">Confidence</th>
                <th className="pb-3">Risk Tier</th>
                <th className="pb-3">IQA Score</th>
                <th className="pb-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5 font-mono">
              {history.map(row => (
                <tr key={row.id} className="hover:bg-white/[0.02] transition-colors">
                  <td className="py-3 text-cyan-400 font-bold">#{row.id}</td>
                  <td className="py-3 text-slate-400">{new Date(row.timestamp).toLocaleString()}</td>
                  <td className="py-3 text-slate-200">{row.sample_id}</td>
                  <td className="py-3 font-bold">
                    <span className={`px-2 py-0.5 rounded-full text-[10px] ${row.prediction?.includes('Tuberculosis Detected') ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'
                      }`}>
                      {row.prediction}
                    </span>
                  </td>
                  <td className="py-3 text-cyan-400">{Math.round(row.confidence * 100)}%</td>
                  <td className="py-3 text-slate-300">{row.risk_level}</td>
                  <td className="py-3 text-slate-400">{row.quality_score} / 100</td>
                  <td className="py-3 text-right">
                    <div className="flex justify-end gap-2">
                      <button
                        onClick={() => handleDownload(row.id, 'json')}
                        className="px-2.5 py-1 bg-white/5 border border-white/10 hover:bg-white/10 text-slate-300 rounded-lg text-[10px] flex items-center gap-1"
                      >
                        <FileText size={12} /> JSON
                      </button>
                      <button
                        onClick={() => handleDownload(row.id, 'csv')}
                        className="px-2.5 py-1 bg-cyan-500/10 border border-cyan-500/30 hover:bg-cyan-500/20 text-cyan-400 rounded-lg text-[10px] flex items-center gap-1"
                      >
                        <Download size={12} /> CSV
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
