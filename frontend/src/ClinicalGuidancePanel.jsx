import React, { useState, useEffect } from 'react';
import {
  Stethoscope, BookOpen, ShieldAlert, CheckCircle2, ArrowRight,
  HelpCircle, ExternalLink, Info, AlertTriangle, Pill, HeartPulse, Search
} from 'lucide-react';

export default function ClinicalGuidancePanel({ result }) {
  const [cdssData, setCdssData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('summary'); // 'summary' | 'guidance' | 'medications' | 'knowledge'
  const [searchQuery, setSearchQuery] = useState('');

  const fetchGuidance = async () => {
    if (!result) return;
    setLoading(true);
    try {
      const res = await fetch("http://127.0.0.1:5000/cdss/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(result)
      });
      if (res.ok) {
        const data = await res.json();
        setCdssData(data);
      }
    } catch (e) {
      console.error("CDSS evaluation network error:", e);
    }
    setLoading(false);
  };

  useEffect(() => {
    fetchGuidance();
  }, [result]);

  if (!result && !cdssData) {
    return (
      <div className="p-16 border border-dashed border-white/10 rounded-3xl bg-black/40 flex flex-col items-center justify-center text-center space-y-4 font-['Outfit'] text-slate-300">
        <Stethoscope size={56} className="text-cyan-400 animate-pulse" />
        <h3 className="text-3xl font-black text-white italic uppercase">Awaiting AI Analysis Result</h3>
        <p className="text-base lg:text-lg max-w-md leading-relaxed text-slate-400">Run a prediction in Live Diagnostics to generate post-analysis clinical guidance, WHO/CDC citations, and educational protocols.</p>
      </div>
    );
  }

  const isPositive = result?.prediction?.includes("Tuberculosis Detected");

  return (
    <div className="w-full text-slate-200 font-['Outfit'] space-y-8">
      {/* Header Banner */}
      <div className="flex flex-wrap justify-between items-center bg-black/60 border border-cyan-500/20 p-8 rounded-3xl backdrop-blur-2xl shadow-[0_0_50px_rgba(34,211,238,0.05)]">
        <div className="flex items-center gap-6">
          <div className="w-16 h-16 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center shadow-[0_0_30px_rgba(34,211,238,0.2)] text-cyan-400">
            <Stethoscope size={36} />
          </div>
          <div>
            <div className="flex items-center gap-4">
              <h2 className="text-4xl font-black text-white italic tracking-tight uppercase">Clinical Decision Support (CDSS)</h2>
              <span className="px-4 py-1.5 bg-cyan-500/10 border border-cyan-500/30 rounded-full text-sm font-black text-cyan-400 uppercase tracking-widest">
                WHO / CDC Aligned
              </span>
            </div>
            <p className="text-base lg:text-lg text-slate-300 font-medium mt-1">Post-analysis clinical recommendations, patient precautions, and public health knowledge base.</p>
          </div>
        </div>

        {/* Tab Navigation */}
        <div className="flex bg-white/5 border border-white/10 rounded-2xl p-1.5 gap-1.5">
          {[
            { id: 'summary', label: 'AI Clinical Summary' },
            { id: 'guidance', label: 'Clinical Next Steps' },
            { id: 'medications', label: 'Standard Rx Info' },
            { id: 'knowledge', label: 'WHO/CDC Knowledge' },
          ].map(t => (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`px-6 py-3 rounded-xl text-base font-black uppercase tracking-wider transition-all ${activeTab === t.id
                  ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/40 shadow-[0_0_15px_rgba(34,211,238,0.15)]'
                  : 'text-slate-400 hover:text-slate-200'
                }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Mandatory Safety Disclaimer Banner */}
      <div className="p-5 bg-amber-500/10 border border-amber-500/30 rounded-2xl flex items-center gap-4 text-base lg:text-lg text-amber-200 font-medium leading-relaxed">
        <ShieldAlert size={28} className="text-amber-400 flex-shrink-0" />
        <div>
          <span className="font-black uppercase tracking-widest text-amber-400 block mb-1 text-base lg:text-lg">Clinical Decision Support Safety Notice:</span>
          <span>This AI system provides decision support and educational guidance only. Final diagnosis and treatment decisions must be made by qualified healthcare professionals.</span>
        </div>
      </div>

      {/* Main Tab Views */}
      {cdssData && (
        <div className="space-y-6">
          {/* TAB 1: AI Clinical Summary */}
          {activeTab === 'summary' && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              {/* Narrative Summary Box */}
              <div className="lg:col-span-8 p-8 bg-black/60 border border-white/10 rounded-3xl space-y-6">
                <div className="flex items-center gap-3 text-cyan-400 font-black text-base uppercase tracking-widest">
                  <HeartPulse size={22} />
                  AI-Assisted Narrative Clinical Summary
                </div>
                <p className="text-lg lg:text-xl text-slate-200 leading-relaxed font-sans font-medium bg-white/5 p-6 rounded-2xl border border-white/5">
                  {cdssData.clinical_summary}
                </p>

                {/* Risk Explanation Box */}
                <div className="p-6 bg-cyan-500/5 border border-cyan-500/20 rounded-2xl space-y-2">
                  <div className="text-base font-black text-cyan-400 uppercase tracking-widest">Model Probability & Certainty Interpretation</div>
                  <p className="text-base lg:text-lg text-slate-200 font-medium leading-relaxed">
                    {cdssData.risk_explanation?.explanation_text}
                  </p>
                </div>
              </div>

              {/* Diagnosis Badge & Timeline Card */}
              <div className="lg:col-span-4 space-y-6">
                <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-4">
                  <div className="text-base font-black text-slate-300 uppercase tracking-widest">Primary Classification</div>
                  <div className={`text-4xl font-black italic uppercase ${isPositive ? 'text-rose-400' : 'text-emerald-400'}`}>
                    {result?.prediction}
                  </div>
                  <div className="flex justify-between text-base font-mono border-t border-white/10 pt-3">
                    <span className="text-slate-400">Fused Confidence:</span>
                    <span className="text-cyan-400 font-bold">{Math.round((result?.confidence || 0) * 100)}%</span>
                  </div>
                </div>

                {/* Follow-up Timeline */}
                <div className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-3">
                  <div className="text-base font-black text-slate-300 uppercase tracking-widest">Recommended Follow-up Timeline</div>
                  <div className="space-y-3 font-mono">
                    {cdssData.followup_schedule?.map((item, idx) => (
                      <div key={idx} className="p-3 bg-white/5 rounded-xl space-y-1">
                        <div className="text-cyan-400 font-bold text-base">{item.timeline}</div>
                        <div className="text-slate-200 text-base font-sans font-medium">{item.action}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: Clinical Next Steps & Precautions */}
          {activeTab === 'guidance' && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
              {/* Recommended Next Clinical Steps */}
              <div className="p-8 bg-black/60 border border-white/10 rounded-3xl space-y-6">
                <div className="flex items-center gap-3 text-emerald-400 font-black text-lg uppercase tracking-widest">
                  <CheckCircle2 size={22} />
                  Recommended Next Clinical Actions
                </div>
                <ul className="space-y-4">
                  {cdssData.recommended_next_steps?.map((step, i) => (
                    <li key={i} className="flex items-start gap-4 p-4 bg-white/5 rounded-xl border border-white/5">
                      <ArrowRight size={20} className="text-emerald-400 flex-shrink-0 mt-0.5" />
                      <span className="text-base lg:text-lg text-slate-200 font-medium leading-relaxed">{step}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Patient Precautions */}
              <div className="p-8 bg-black/60 border border-white/10 rounded-3xl space-y-6">
                <div className="flex items-center gap-3 text-amber-400 font-black text-lg uppercase tracking-widest">
                  <AlertTriangle size={22} />
                  Patient Precautions & Infection Control
                </div>
                <ul className="space-y-4">
                  {cdssData.patient_precautions?.map((prec, i) => (
                    <li key={i} className="flex items-start gap-4 p-4 bg-white/5 rounded-xl border border-white/5">
                      <ShieldAlert size={20} className="text-amber-400 flex-shrink-0 mt-0.5" />
                      <span className="text-base lg:text-lg text-slate-200 font-medium leading-relaxed">{prec}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* TAB 3: Standard Anti-TB Medication Educational Overview */}
          {activeTab === 'medications' && (
            <div className="space-y-6">
              <div className="p-5 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl text-base lg:text-lg text-cyan-200 font-medium leading-relaxed">
                <strong>Educational Notice:</strong> Active drug selection depends on laboratory testing and physician evaluation. Below is information regarding commonly used first-line anti-tuberculosis medicines used under medical supervision. These are <strong>NOT personalized prescriptions or dosage recommendations</strong>.
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {cdssData.standard_medications_info?.map((med, idx) => (
                  <div key={idx} className="p-6 bg-black/60 border border-white/10 rounded-3xl space-y-4">
                    <div className="flex justify-between items-center">
                      <div className="text-xl font-black text-white italic">{med.name}</div>
                      <Pill size={24} className="text-cyan-400" />
                    </div>
                    <div className="text-base font-bold text-cyan-400 uppercase tracking-wider">{med.category}</div>

                    <div className="space-y-3 text-base lg:text-lg text-slate-200 font-sans pt-1 leading-relaxed">
                      <div><strong className="text-slate-400 font-bold">Purpose:</strong> {med.purpose || med.mechanism}</div>
                      <div><strong className="text-slate-400 font-bold">Role in Treatment:</strong> {med.role || med.note}</div>
                      <div><strong className="text-rose-400 font-bold">Common Side Effects:</strong> {med.side_effects || 'Gastrointestinal upset, hepatic enzyme elevation.'}</div>
                      <div><strong className="text-amber-400 font-bold">Important Precautions:</strong> {med.precautions || 'Take under medical supervision only.'}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* TAB 4: WHO/CDC Knowledge Base & Citations */}
          {activeTab === 'knowledge' && (
            <div className="space-y-8">
              {/* Citations Section */}
              <div className="p-8 bg-black/60 border border-white/10 rounded-3xl space-y-6">
                <div className="flex items-center gap-3 text-cyan-400 font-black text-lg uppercase tracking-widest">
                  <BookOpen size={22} />
                  Recognized Public Health Guidelines & References
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                  {cdssData.references?.map((ref) => (
                    <div key={ref.id} className="p-6 bg-white/5 border border-white/10 rounded-2xl space-y-4 flex flex-col justify-between">
                      <div>
                        <div className="text-sm font-bold text-cyan-400">{ref.organization} ({ref.year})</div>
                        <div className="text-lg font-black text-white mt-1">{ref.title}</div>
                        <p className="text-base text-slate-300 mt-2 leading-normal">{ref.summary}</p>
                      </div>
                      <a
                        href={ref.url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-base text-cyan-400 hover:text-cyan-300 font-bold flex items-center gap-2 pt-2"
                      >
                        Read Official Guideline <ExternalLink size={16} />
                      </a>
                    </div>
                  ))}
                </div>
              </div>

              {/* FAQs Section */}
              <div className="p-8 bg-black/60 border border-white/10 rounded-3xl space-y-6">
                <div className="flex items-center gap-3 text-purple-400 font-black text-lg uppercase tracking-widest">
                  <HelpCircle size={22} />
                  Clinical & Patient FAQs
                </div>

                <div className="space-y-4">
                  {cdssData.faqs?.map((faq, idx) => (
                    <div key={idx} className="p-5 bg-white/5 border border-white/5 rounded-2xl space-y-2">
                      <div className="text-lg font-black text-white">{faq.question}</div>
                      <p className="text-base lg:text-lg text-slate-200 font-sans leading-relaxed">{faq.answer}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
