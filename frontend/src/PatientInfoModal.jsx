import React from 'react';
import { UserCheck, X, Building, User, Calendar, MapPin, FileText } from 'lucide-react';

export default function PatientInfoModal({ isOpen, onClose, patientInfo, setPatientInfo }) {
  if (!isOpen) return null;

  const handleChange = (field, val) => {
    setPatientInfo(prev => ({ ...prev, [field]: val }));
  };

  return (
    <div className="fixed inset-0 bg-black/80 backdrop-blur-md flex items-center justify-center z-50 p-4 font-['Outfit']">
      <div className="bg-[#090d14] border border-cyan-500/30 rounded-3xl p-8 max-w-2xl w-full space-y-6 shadow-[0_0_80px_rgba(34,211,238,0.15)] relative text-slate-200">
        {/* Close Button */}
        <button onClick={onClose} className="absolute top-6 right-6 p-2 rounded-xl bg-white/5 hover:bg-white/10 text-slate-400 hover:text-white">
          <X size={20} />
        </button>

        {/* Header */}
        <div className="flex items-center gap-4 border-b border-white/10 pb-4">
          <div className="w-12 h-12 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center text-cyan-400">
            <UserCheck size={24} />
          </div>
          <div>
            <h3 className="text-xl font-black text-white italic uppercase tracking-tight">Patient & Clinical Metadata</h3>
            <p className="text-xs text-slate-400 mt-0.5">Optional clinical record details for printable hospital diagnostic reports.</p>
          </div>
        </div>

        {/* Form Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Patient ID</label>
            <input
              type="text"
              placeholder="e.g. PT-2026-8841"
              value={patientInfo.patient_id || ''}
              onChange={e => handleChange('patient_id', e.target.value)}
              className="w-full bg-black/60 border border-white/10 rounded-xl px-4 py-2.5 text-white font-mono outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Patient Name</label>
            <input
              type="text"
              placeholder="e.g. John Doe (Optional)"
              value={patientInfo.patient_name || ''}
              onChange={e => handleChange('patient_name', e.target.value)}
              className="w-full bg-black/60 border border-white/10 rounded-xl px-4 py-2.5 text-white outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Age & Gender</label>
            <div className="flex gap-2">
              <input
                type="text"
                placeholder="Age (e.g. 45)"
                value={patientInfo.age || ''}
                onChange={e => handleChange('age', e.target.value)}
                className="w-1/2 bg-black/60 border border-white/10 rounded-xl px-3 py-2.5 text-white font-mono outline-none focus:border-cyan-400"
              />
              <select
                value={patientInfo.gender || 'Unspecified'}
                onChange={e => handleChange('gender', e.target.value)}
                className="w-1/2 bg-black/60 border border-white/10 rounded-xl px-3 py-2.5 text-cyan-400 font-bold outline-none focus:border-cyan-400"
              >
                <option value="Unspecified">Gender: Unspecified</option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
              </select>
            </div>
          </div>
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Sample ID</label>
            <input
              type="text"
              placeholder="e.g. SMPL-TB-9910"
              value={patientInfo.sample_id || ''}
              onChange={e => handleChange('sample_id', e.target.value)}
              className="w-full bg-black/60 border border-white/10 rounded-xl px-4 py-2.5 text-white font-mono outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Hospital / Clinic ID</label>
            <input
              type="text"
              placeholder="e.g. HOSP-CENTRAL-01"
              value={patientInfo.hospital_id || ''}
              onChange={e => handleChange('hospital_id', e.target.value)}
              className="w-full bg-black/60 border border-white/10 rounded-xl px-4 py-2.5 text-white font-mono outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-slate-400 font-bold uppercase tracking-wider block mb-1">Attending Physician / Doctor</label>
            <input
              type="text"
              placeholder="e.g. Dr. Sarah Jenkins, M.D."
              value={patientInfo.doctor_name || ''}
              onChange={e => handleChange('doctor_name', e.target.value)}
              className="w-full bg-black/60 border border-white/10 rounded-xl px-4 py-2.5 text-white outline-none focus:border-cyan-400"
            />
          </div>
        </div>

        {/* Footer Actions */}
        <div className="flex justify-between items-center pt-4 border-t border-white/10">
          <button
            onClick={() => setPatientInfo({})}
            className="text-xs font-bold text-slate-500 hover:text-slate-300"
          >
            Clear Fields
          </button>
          <button
            onClick={onClose}
            className="px-6 py-2.5 bg-cyan-500/20 border border-cyan-500/40 hover:bg-cyan-500/30 text-cyan-400 rounded-xl text-xs font-black uppercase tracking-widest transition-all shadow-[0_0_20px_rgba(34,211,238,0.2)]"
          >
            Save Metadata
          </button>
        </div>
      </div>
    </div>
  );
}
