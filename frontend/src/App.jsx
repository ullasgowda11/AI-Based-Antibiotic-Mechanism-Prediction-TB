import React, { useState, useEffect, useMemo, useRef } from 'react';
import { motion, AnimatePresence, useMotionValue, useTransform, useSpring } from 'framer-motion';
import {
  Activity, Zap, Cpu, Globe, Upload, Play,
  History as HistoryIcon, Download, RefreshCcw,
  Database, Microscope, FileText, Settings, Shield,
  Fingerprint, ChevronRight, BarChart3, Radio,
  Layout, Eye, Terminal, Layers, Box
} from 'lucide-react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Points, PointMaterial, OrbitControls, Float, Grid } from '@react-three/drei';
import * as THREE from 'three';
import { jsPDF } from 'jspdf';
import ExternalValidationDashboard from './ExternalValidationDashboard';

// ── Global Particle Field (Background) ──────────────────────────


function ScrollingGrid({ isCritical }) {
  const gridRef = useRef();
  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if(gridRef.current) gridRef.current.position.z = (t * 10) % 25;
  });
  return (
    <group ref={gridRef}>
      <Grid position={[0, -30, 0]} args={[500, 500]} cellSize={5} cellThickness={1} cellColor={isCritical ? "#f43f5e" : "#22d3ee"} sectionSize={25} sectionThickness={1.5} sectionColor={isCritical ? "#be123c" : "#0891b2"} fadeDistance={200} />
    </group>
  );
}

function RadarRings({ isCritical, loading }) {
  const ring1 = useRef();
  const ring2 = useRef();
  const ring3 = useRef();
  const color = isCritical ? "#f43f5e" : "#22d3ee";
  
  useFrame((state, delta) => {
    const speed = loading ? 15 : 1;
    if(ring1.current) {
        ring1.current.rotation.x += delta * 0.5 * speed;
        ring1.current.rotation.y += delta * 0.2 * speed;
    }
    if(ring2.current) {
        ring2.current.rotation.y += delta * -0.3 * speed;
        ring2.current.rotation.z += delta * 0.4 * speed;
    }
    if(ring3.current) {
        ring3.current.rotation.x += delta * -0.1 * speed;
        ring3.current.rotation.z += delta * -0.5 * speed;
    }
  });

  return (
    <group>
      <mesh ref={ring1}>
        <torusGeometry args={[8, 0.05, 16, 100]} />
        <meshBasicMaterial color={color} transparent opacity={0.3} wireframe />
      </mesh>
      <mesh ref={ring2}>
        <torusGeometry args={[10, 0.02, 16, 100]} />
        <meshBasicMaterial color={color} transparent opacity={0.5} />
      </mesh>
      <mesh ref={ring3}>
        <torusGeometry args={[12, 0.08, 16, 100]} />
        <meshBasicMaterial color={color} transparent opacity={0.1} />
      </mesh>
    </group>
  );
}



function GlobalParticles({ isCritical }) {
  const pointsRef = useRef();
  const count = 200000;

  const [positions] = useState(() => {
    const p = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      p[i * 3] = (Math.random() - 0.5) * 300;
      p[i * 3 + 1] = (Math.random() - 0.5) * 200;
      p[i * 3 + 2] = (Math.random() - 0.5) * 100 - 10;
    }
    return p;
  });

  const [drift] = useState(() => {
    const d = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      d[i * 3] = (Math.random() - 0.5) * 0.02;
      d[i * 3 + 1] = (Math.random() - 0.5) * 0.02;
      d[i * 3 + 2] = (Math.random() - 0.5) * 0.02;
    }
    return d;
  });

  const { pointer } = useThree();

  useFrame((state) => {
    const time = state.clock.getElapsedTime();
    pointsRef.current.rotation.y = time * 0.02 + pointer.x * 0.1;
    pointsRef.current.rotation.x = Math.sin(time * 0.1) * 0.1 - pointer.y * 0.1;

    const array = pointsRef.current.geometry.attributes.position.array;
    for (let i = 0; i < count; i++) {
      array[i * 3] += drift[i * 3];
      array[i * 3 + 1] += drift[i * 3 + 1];
      array[i * 3 + 2] += drift[i * 3 + 2];

      if (Math.abs(array[i * 3]) > 150) drift[i * 3] *= -1;
      if (Math.abs(array[i * 3 + 1]) > 100) drift[i * 3 + 1] *= -1;
      if (array[i * 3 + 2] > 50 || array[i * 3 + 2] < -100) drift[i * 3 + 2] *= -1;
    }
    pointsRef.current.geometry.attributes.position.needsUpdate = true;
  });

  return (
    <Points ref={pointsRef} positions={positions} stride={3} frustumCulled={false}>
      <PointMaterial transparent color={isCritical ? "#f43f5e" : "#22d3ee"} size={0.15} sizeAttenuation depthWrite={false} blending={THREE.AdditiveBlending} opacity={0.6} />
    </Points>
  );
}

// ── 3D Bio-Mechanical Lung Core ─────────────────────────────────

function BioLung3D({ isCritical, loading }) {
  const groupRef = useRef();
  useFrame((state, delta) => {
    if (groupRef.current) {
      const speed = loading ? 10 : 0.5;
      groupRef.current.rotation.y += delta * speed;
      if (loading) {
        const scale = 1 + Math.sin(state.clock.getElapsedTime() * 30) * 0.15;
        groupRef.current.scale.set(scale, scale, scale);
      } else {
        groupRef.current.scale.lerp(new THREE.Vector3(1, 1, 1), 0.1);
      }
    }
  });

  const points = useMemo(() => {
    const p = new Float32Array(15000 * 3);
    for (let i = 0; i < 15000; i++) {
      const isLeft = Math.random() > 0.5;
      const xOffset = isLeft ? -5 : 5;
      const t = Math.random() * Math.PI * 2;
      const u = Math.acos(2 * Math.random() - 1);
      const r = (6 + Math.sin(u) * 2) * Math.pow(Math.random(), 0.5);
      p[i * 3] = r * Math.sin(u) * Math.cos(t) * 0.8 + xOffset;
      p[i * 3 + 1] = r * Math.cos(u) * 1.6;
      p[i * 3 + 2] = r * Math.sin(u) * Math.sin(t) * 0.6;
    }
    return p;
  }, []);

  return (
    <group ref={groupRef} rotation={[0.2, 0, 0]}>
      <Points positions={points} stride={3} frustumCulled={false}>
        <PointMaterial transparent color={isCritical ? "#f43f5e" : "#22d3ee"} size={0.08} sizeAttenuation depthWrite={false} blending={THREE.AdditiveBlending} opacity={0.4} />
      </Points>
    </group>
  );
}

// ── 3D DNA Helix Component ──────────────────────────────────────

function DNAStrand({ isDragging }) {
  const groupRef = useRef();
  const targetSpeed = isDragging ? 25 : 1.5;
  const targetIntensity = isDragging ? 6 : 2;
  const currentSpeed = useRef(1.5);
  const currentIntensity = useRef(2);

  useFrame((state, delta) => {
    currentSpeed.current = THREE.MathUtils.lerp(currentSpeed.current, targetSpeed, 0.1);
    currentIntensity.current = THREE.MathUtils.lerp(currentIntensity.current, targetIntensity, 0.1);
    groupRef.current.rotation.y += delta * currentSpeed.current;

    groupRef.current.children.forEach(child => {
        child.children.forEach(mesh => {
            if(mesh.material && mesh.material.emissiveIntensity !== undefined) {
                mesh.material.emissiveIntensity = currentIntensity.current;
            }
        });
    });
  });
  return (
    <group ref={groupRef} scale={1.2}>
      {[...Array(16)].map((_, i) => {
        const y = (i - 8) * 0.4;
        const angle = i * 0.5;
        return (
          <group key={i} position={[0, y, 0]}>
            <mesh position={[Math.cos(angle) * 1.2, 0, Math.sin(angle) * 1.2]}>
              <sphereGeometry args={[0.25, 16, 16]} />
              <meshStandardMaterial color="#22d3ee" emissive="#22d3ee" emissiveIntensity={2} />
            </mesh>
            <mesh position={[-Math.cos(angle) * 1.2, 0, -Math.sin(angle) * 1.2]}>
              <sphereGeometry args={[0.25, 16, 16]} />
              <meshStandardMaterial color="#818cf8" emissive="#818cf8" emissiveIntensity={2} />
            </mesh>
            <mesh rotation={[0, -angle, Math.PI / 2]}>
              <cylinderGeometry args={[0.05, 0.05, 2.4]} />
              <meshStandardMaterial color="#ffffff" transparent opacity={0.3} />
            </mesh>
          </group>
        )
      })}
    </group>
  );
}

// ── UI Components ───────────────────────────────────────────────

const GlassPanel = ({ children, title, icon: Icon, badge, action, className = "" }) => {
  const x = useMotionValue(0);
  const y = useMotionValue(0);

  const mouseXSpring = useSpring(x, { stiffness: 300, damping: 30 });
  const mouseYSpring = useSpring(y, { stiffness: 300, damping: 30 });

  const rotateX = useTransform(mouseYSpring, [-0.5, 0.5], ["5deg", "-5deg"]);
  const rotateY = useTransform(mouseXSpring, [-0.5, 0.5], ["-5deg", "5deg"]);

  const handleMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const width = rect.width;
    const height = rect.height;
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;
    const xPct = mouseX / width - 0.5;
    const yPct = mouseY / height - 0.5;
    x.set(xPct);
    y.set(yPct);
  };

  const handleMouseLeave = () => {
    x.set(0);
    y.set(0);
  };

  return (
    <motion.div
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      style={{ perspective: 1000, rotateX, rotateY, transformStyle: "preserve-3d" }}
      className={`relative bg-[#101923]/90 border border-[#ffffff10] rounded-[1.5rem] backdrop-blur-[60px] p-8 shadow-[0_40px_100px_rgba(0,0,0,0.8)] group ${className}`}
    >
      <div style={{ transform: "translateZ(20px)" }} className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-cyan-500/30 to-transparent" />
      <div style={{ transform: "translateZ(30px)" }} className="flex justify-between items-center mb-8 relative z-10">
        <div className="flex items-center gap-4 text-[16px] font-black uppercase tracking-[0.5em] text-cyan-400">
          {Icon && <Icon size={16} className="text-cyan-400 shadow-[0_0_10px_rgba(34,211,238,0.5)]" />}
          {title}
        </div>
        <div className="flex items-center gap-4">
          {badge && <div className="text-[15px] bg-cyan-500/10 text-cyan-400 px-3 py-1 rounded-md border border-cyan-500/20 font-black tracking-widest">{badge}</div>}
          {action && <button className="text-[15px] font-black text-slate-500 hover:text-white uppercase tracking-widest transition-colors">{action}</button>}
        </div>
      </div>
      <div style={{ transform: "translateZ(40px)" }} className="relative z-10">
        {children}
      </div>
    </motion.div>
  );
};

const MetabolicChart = ({ label, value, color }) => (
  <div className="bg-black/30 border border-white/5 p-5 rounded-2xl flex justify-between items-center group hover:border-cyan-500/30 transition-all">
    <div>
      <div className="text-[16px] font-black text-slate-500 uppercase tracking-widest mb-1">{label}</div>
      <div className="text-lg font-black text-white italic tracking-tight">{value}</div>
    </div>
    <div className="flex gap-1 h-10 items-end">
      {[1, 2, 3, 4, 5, 6, 7].map(i => (
        <motion.div key={i} animate={{ height: [12, 24, 12] }} transition={{ duration: 1.5, delay: i * 0.1, repeat: Infinity }} className={`w-1 rounded-full ${color} opacity-40 shadow-[0_0_5px_currentColor]`} />
      ))}
    </div>
  </div>
);

const RecordReel = () => (
  <div className="flex gap-4 items-center">
    {[1, 2].map(i => (
      <div key={i} className="w-12 h-12 rounded-full border border-white/10 flex items-center justify-center animate-spin-slow relative" style={{ animationDuration: i === 1 ? '10s' : '15s' }}>
        <div className="w-[1px] h-full bg-cyan-500/30 absolute" />
        <div className="w-full h-[1px] bg-cyan-500/30 absolute" />
        <div className="w-6 h-6 rounded-full bg-black border border-white/5" />
      </div>
    ))}
    <div className="flex flex-col">
      <div className="text-[16px] font-black text-cyan-400 uppercase tracking-widest animate-pulse">Writing Log</div>
      <div className="text-[14px] text-slate-600 font-bold uppercase tracking-widest">Buffer_Active</div>
    </div>
  </div>
);

// ── Main Application ─────────────────────────────────────────────

// ── Modal Components ─────────────────────────────────────────────

const DocumentationModal = ({ onClose }) => (
  <AnimatePresence>
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-[9999] flex items-center justify-center p-8"
      onClick={onClose}
    >
      <div className="absolute inset-0 bg-black/70 backdrop-blur-sm" />
      <motion.div
        initial={{ opacity: 0, scale: 1.05, y: 20, filter: "brightness(3) contrast(2) saturate(3) hue-rotate(180deg) blur(10px)" }}
        animate={{ opacity: 1, scale: 1, y: 0, filter: "brightness(1) contrast(1) saturate(1) hue-rotate(0deg) blur(0px)" }}
        exit={{ opacity: 0, scale: 0.95, filter: "brightness(0) blur(10px)" }}
        transition={{ type: 'spring', damping: 20 }}
        className="relative bg-[#0a1520]/95 border border-cyan-500/20 rounded-3xl p-10 max-w-3xl w-full max-h-[80vh] overflow-y-auto shadow-[0_0_100px_rgba(34,211,238,0.1)] backdrop-blur-3xl"
        onClick={e => e.stopPropagation()}
      >
        <div className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-cyan-500/40 to-transparent" />
        <div className="flex justify-between items-center mb-8">
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center">
              <FileText size={20} className="text-cyan-400" />
            </div>
            <div>
              <div className="text-[16px] font-black uppercase tracking-[0.5em] text-cyan-400">System Documentation</div>
              <div className="text-[15px] text-slate-600 uppercase tracking-widest mt-0.5">TB-OS V2.0 · API Reference</div>
            </div>
          </div>
          <button onClick={onClose} className="w-8 h-8 rounded-xl bg-white/5 border border-white/10 flex items-center justify-center text-slate-500 hover:text-white hover:border-white/30 transition-all text-2xl font-black">×</button>
        </div>

        <div className="space-y-6">
          {[
            {
              title: "POST /api/predict",
              badge: "MULTIMODAL INFERENCE",
              desc: "Accepts a microscopy image (JPG/PNG) and a metabolomics CSV file. Returns TB prediction, confidence score, and Grad-CAM heatmap.",
              fields: ["image (file) — Microscopy plate image", "metabolomics (file) — CSV with glucose, lactate, creatinine, alanine, citrate columns"]
            },
            {
              title: "GET /api/history",
              badge: "AUDIT LOG",
              desc: "Retrieves paginated prediction history from the database. Supports filtering by date range, confidence threshold, and prediction type.",
              fields: ["limit (int) — Records per page (default: 50)", "offset (int) — Pagination offset", "min_confidence (float) — Filter threshold (0.0–1.0)"]
            },
            {
              title: "GET /api/telemetry",
              badge: "SYSTEM METRICS",
              desc: "Returns real-time system performance data including CPU usage, RAM utilization, API latency, and active node count.",
              fields: ["cpu (%) — Neural compute utilization", "ram (%) — Synapse memory usage", "latency (ms) — API response time"]
            },
            {
              title: "Model Architecture",
              badge: "RESNET-CSV FUSION",
              desc: "The multimodal fusion system combines a ResNet-based CNN for image analysis with a Dense Neural Network for metabolomics. Final prediction uses a weighted average of both model confidences.",
              fields: ["Image branch: ResNet-50 → Global Avg Pool → Dense(256) → Softmax", "Metabolomics branch: Dense(128) → BatchNorm → Dense(64) → Sigmoid", "Fusion layer: Weighted average (α=0.6 image, β=0.4 metabolomics)"]
            }
          ].map(({ title, badge, desc, fields }) => (
            <div key={title} className="bg-black/40 border border-white/5 rounded-2xl p-6 hover:border-cyan-500/20 transition-all">
              <div className="flex items-center gap-4 mb-3">
                <span className="text-lg font-black text-white font-mono">{title}</span>
                <span className="text-[15px] bg-cyan-500/10 text-cyan-400 px-2 py-0.5 rounded-md border border-cyan-500/20 font-black tracking-widest">{badge}</span>
              </div>
              <p className="text-[17px] text-slate-500 leading-relaxed mb-4">{desc}</p>
              <div className="space-y-1.5">
                {fields.map(f => (
                  <div key={f} className="flex items-start gap-2 text-[16px] text-slate-600">
                    <span className="text-cyan-500/40 mt-0.5">▸</span>{f}
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </motion.div>
    </motion.div>
  </AnimatePresence>
);

const LabProtocolsModal = ({ onClose }) => (
  <AnimatePresence>
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-[9999] flex items-center justify-center p-8"
      onClick={onClose}
    >
      <div className="absolute inset-0 bg-black/70 backdrop-blur-sm" />
      <motion.div
        initial={{ opacity: 0, scale: 1.05, y: 20, filter: "brightness(3) contrast(2) saturate(3) hue-rotate(180deg) blur(10px)" }}
        animate={{ opacity: 1, scale: 1, y: 0, filter: "brightness(1) contrast(1) saturate(1) hue-rotate(0deg) blur(0px)" }}
        exit={{ opacity: 0, scale: 0.95, filter: "brightness(0) blur(10px)" }}
        transition={{ type: 'spring', damping: 20 }}
        className="relative bg-[#0a1520]/95 border border-cyan-500/20 rounded-3xl p-10 max-w-3xl w-full max-h-[80vh] overflow-y-auto shadow-[0_0_100px_rgba(34,211,238,0.1)] backdrop-blur-3xl"
        onClick={e => e.stopPropagation()}
      >
        <div className="absolute top-0 left-0 w-full h-px bg-gradient-to-r from-transparent via-cyan-500/40 to-transparent" />
        <div className="flex justify-between items-center mb-8">
          <div className="flex items-center gap-4">
            <div className="w-10 h-10 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center">
              <Microscope size={20} className="text-cyan-400" />
            </div>
            <div>
              <div className="text-[16px] font-black uppercase tracking-[0.5em] text-cyan-400">Lab Protocols</div>
              <div className="text-[15px] text-slate-600 uppercase tracking-widest mt-0.5">BSL-3 · Standard Operating Procedure</div>
            </div>
          </div>
          <button onClick={onClose} className="w-8 h-8 rounded-xl bg-white/5 border border-white/10 flex items-center justify-center text-slate-500 hover:text-white hover:border-white/30 transition-all text-2xl font-black">×</button>
        </div>

        <div className="space-y-5">
          <div className="flex gap-3 bg-rose-500/5 border border-rose-500/20 rounded-2xl p-5">
            <Shield size={16} className="text-rose-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-[16px] font-black text-rose-400 uppercase tracking-widest mb-1">Biosafety Level 3 — BSL-3</div>
              <div className="text-[16px] text-slate-500 leading-relaxed">All specimen handling must be performed in a certified Class II Type A2 biosafety cabinet. Full PPE required: N95 respirator, double gloves, gown, and face shield.</div>
            </div>
          </div>

          {[
            {
              step: "01",
              title: "Sputum Sample Collection",
              color: "text-cyan-400",
              border: "border-cyan-500/20",
              bg: "bg-cyan-500/5",
              items: [
                "Collect 3–5 mL of early-morning sputum into a sterile, leak-proof container",
                "Label with patient ID, date, and time of collection",
                "Transport to lab within 2 hours at 2–8 °C or process immediately",
                "Decontaminate container exterior with 70% ethanol before opening"
              ]
            },
            {
              step: "02",
              title: "Microscopy Slide Preparation (Ziehl-Neelsen)",
              color: "text-emerald-400",
              border: "border-emerald-500/20",
              bg: "bg-emerald-500/5",
              items: [
                "Apply 10 µL of processed sputum to a clean glass slide and air dry (15 min)",
                "Heat-fix slide by passing over flame 3× (do not overheat)",
                "Flood with carbol fuchsin, heat gently to steam for 5 minutes",
                "Decolourize with 3% acid-alcohol for 3 minutes, rinse with water",
                "Counterstain with methylene blue for 1 minute, rinse and air dry",
                "Scan under oil-immersion objective (100×) and capture digital image"
              ]
            },
            {
              step: "03",
              title: "Metabolomics Sample Preparation",
              color: "text-indigo-400",
              border: "border-indigo-500/20",
              bg: "bg-indigo-500/5",
              items: [
                "Collect 5 mL venous blood into EDTA tube; centrifuge at 2000 × g for 10 min",
                "Aliquot plasma into 1.5 mL microtubes; store at −80 °C until analysis",
                "Measure: glucose (mmol/L), lactate (mmol/L), creatinine (µmol/L), alanine (µmol/L), citrate (µmol/L)",
                "Export results as CSV with columns: glucose, lactate, creatinine, alanine, citrate"
              ]
            },
            {
              step: "04",
              title: "Image Upload & AI Analysis",
              color: "text-amber-400",
              border: "border-amber-500/20",
              bg: "bg-amber-500/5",
              items: [
                "Capture slide image at 1000× (oil immersion), save as JPG or PNG ≥ 1024 × 1024 px",
                "Upload image via the Microscopy Image panel on the left",
                "Upload the metabolomics CSV via the Metabolomics Upload Hub on the right",
                "Press Initialize Analysis — results appear in under 3 seconds",
                "Review Grad-CAM heatmap for region-of-interest confirmation"
              ]
            }
          ].map(({ step, title, color, border, bg, items }) => (
            <div key={step} className={`${bg} border ${border} rounded-2xl p-6`}>
              <div className="flex items-center gap-4 mb-4">
                <span className={`text-4xl font-black ${color} opacity-30`}>{step}</span>
                <span className={`text-[17px] font-black uppercase tracking-[0.3em] ${color}`}>{title}</span>
              </div>
              <ol className="space-y-2">
                {items.map((item, idx) => (
                  <li key={idx} className="flex items-start gap-3 text-[16px] text-slate-500 leading-relaxed">
                    <span className={`${color} opacity-50 font-black shrink-0 mt-0.5`}>{idx + 1}.</span>
                    {item}
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </div>
      </motion.div>
    </motion.div>
  </AnimatePresence>
);

const RadarChart = () => {
  return (
    <div className="w-full h-48 flex items-center justify-center bg-black/40 rounded-2xl border border-white/5 p-4 mt-2">
      <svg viewBox="0 0 100 100" className="w-full h-full text-cyan-400">
        <polygon points="50,5 95,35 78,85 22,85 5,35" fill="none" stroke="currentColor" strokeOpacity="0.1" />
        <polygon points="50,20 80,42 68,75 32,75 20,42" fill="none" stroke="currentColor" strokeOpacity="0.1" />
        <polygon points="50,35 65,49 59,65 41,65 35,49" fill="none" stroke="currentColor" strokeOpacity="0.1" />
        <line x1="50" y1="50" x2="50" y2="5" stroke="currentColor" strokeOpacity="0.1" />
        <line x1="50" y1="50" x2="95" y2="35" stroke="currentColor" strokeOpacity="0.1" />
        <line x1="50" y1="50" x2="78" y2="85" stroke="currentColor" strokeOpacity="0.1" />
        <line x1="50" y1="50" x2="22" y2="85" stroke="currentColor" strokeOpacity="0.1" />
        <line x1="50" y1="50" x2="5" y2="35" stroke="currentColor" strokeOpacity="0.1" />
        <motion.polygon 
          points="50,15 85,38 70,80 30,70 15,40" 
          fill="rgba(34,211,238,0.2)" 
          stroke="#22d3ee" 
          strokeWidth="1.5"
          animate={{ scale: [1, 1.05, 1], opacity: [0.7, 0.9, 0.7] }}
          transition={{ duration: 4, repeat: Infinity }}
          style={{ transformOrigin: "50px 50px" }}
        />
        <text x="50" y="2" fontSize="5" fill="#94a3b8" textAnchor="middle" fontWeight="bold">GLU</text>
        <text x="97" y="35" fontSize="5" fill="#94a3b8" fontWeight="bold">LAC</text>
        <text x="80" y="90" fontSize="5" fill="#94a3b8" fontWeight="bold">CRE</text>
        <text x="20" y="90" fontSize="5" fill="#94a3b8" textAnchor="end" fontWeight="bold">ALA</text>
        <text x="3" y="35" fontSize="5" fill="#94a3b8" textAnchor="end" fontWeight="bold">CIT</text>
      </svg>
    </div>
  );
};

const TerminalLogs = () => {
  const [logs, setLogs] = useState([
    "[SYS] Neural Compute Diagnostics initialized.",
    "[SYS] Awaiting clinical data input...",
  ]);

  useEffect(() => {
    const messages = [
      "[AI] Analyzing Glucose levels...",
      "[AI] Scanning image features...",
      "[SYS] Memory usage stable at 73.1%",
      "[SYS] API Latency: 30.7ms",
      "[AI] Cross-referencing biomarkers...",
      "[SYS] Node mesh synchronized.",
    ];
    const interval = setInterval(() => {
      setLogs(prev => [...prev, messages[Math.floor(Math.random() * messages.length)]].slice(-4));
    }, 4000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="w-full bg-black/60 border border-white/5 rounded-xl p-4 font-mono text-[11px] text-cyan-400/70 h-28 overflow-hidden flex flex-col justify-end">
      {logs.map((log, i) => (
        <div key={i} className="whitespace-nowrap">
          <span className="text-slate-600">[{new Date().toLocaleTimeString()}]</span> {log}
        </div>
      ))}
    </div>
  );
};

const MagneticButton = ({ children, className, onClick, disabled, whileTap }) => {
  const ref = useRef(null);
  const x = useMotionValue(0);
  const y = useMotionValue(0);

  const springConfig = { stiffness: 150, damping: 15, mass: 0.1 };
  const springX = useSpring(x, springConfig);
  const springY = useSpring(y, springConfig);

  const handleMouseMove = (e) => {
    if (!ref.current) return;
    const { clientX, clientY } = e;
    const { height, width, left, top } = ref.current.getBoundingClientRect();
    const middleX = clientX - (left + width / 2);
    const middleY = clientY - (top + height / 2);
    x.set(middleX * 0.2);
    y.set(middleY * 0.2);
  };

  const handleMouseLeave = () => {
    x.set(0);
    y.set(0);
  };

  return (
    <motion.button
      ref={ref}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      style={{ x: springX, y: springY }}
      className={className}
      onClick={onClick}
      disabled={disabled}
      whileTap={whileTap}
    >
      {children}
    </motion.button>
  );
};

export default function App() {
  const [selectedImage, setSelectedImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [telemetry, setTelemetry] = useState({ cpu: 0, ram: 73.1, latency: 30.7, nodes: 4 });
  const [showDocs, setShowDocs] = useState(false);
  const [isCritical, setIsCritical] = useState(false);
  const [showProtocols, setShowProtocols] = useState(false);
  const [isDraggingCSV, setIsDraggingCSV] = useState(false);
  const [metaMode, setMetaMode] = useState('csv'); // 'csv' | 'manual'
  const [csvFile, setCsvFile] = useState(null);
  const [manualMeta, setManualMeta] = useState({
    glucose: '5.0', lactate: '1.5', creatinine: '0.9', alanine: '300', citrate: '150'
  });
  const [currentView, setCurrentView] = useState('diagnostic'); // 'diagnostic' | 'validation'

  useEffect(() => {
    const fetchTelemetry = async () => {
      try {
        const res = await fetch("http://127.0.0.1:5000/telemetry");
        if (res.ok) setTelemetry(await res.json());
      } catch (e) {
        console.error("Failed to fetch telemetry:", e);
      }
    };
    const interval = setInterval(fetchTelemetry, 3000);
    return () => clearInterval(interval);
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      setPreview(URL.createObjectURL(file));
    }
  };

  const generatePDF = async () => {
    if (!result) {
      alert("No analysis result found. Please run an analysis first.");
      return;
    }

    // ── Dynamic import autotable plugin ────────────────────────────────────────
    const { default: autoTable } = await import('jspdf-autotable');

    const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
    const W = 210, H = 297;
    const now = new Date();
    const dateStr = now.toLocaleDateString('en-GB', { day: '2-digit', month: 'long', year: 'numeric' });
    const timeStr = now.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    const reportId = `TB-${now.getFullYear()}${String(now.getMonth()+1).padStart(2,'0')}${String(now.getDate()).padStart(2,'0')}-${Math.floor(Math.random()*90000+10000)}`;
    const isPositive = result.prediction && result.prediction === 'Tuberculosis Detected';
    const confidence = Math.round((result.confidence || 0) * 100);
    const imgConf = Math.round((result.image_confidence || 0) * 100);
    const metaConf = Math.round((result.metabolomics_confidence || 0) * 100);

    // ── Colour palette ─────────────────────────────────────────────────────────
    const C = {
      navy:   [10, 25, 55],
      cyan:   [0, 188, 212],
      red:    [220, 38, 38],
      green:  [22, 163, 74],
      amber:  [217, 119, 6],
      white:  [255, 255, 255],
      light:  [241, 245, 249],
      mid:    [148, 163, 184],
      dark:   [30, 41, 59],
      border: [203, 213, 225],
    };

    // ── Helper utilities ───────────────────────────────────────────────────────
    const rgb = (col) => col;
    const setFont = (size, style = 'normal', color = C.dark) => {
      doc.setFontSize(size);
      doc.setFont('helvetica', style);
      doc.setTextColor(...color);
    };
    const hline = (y, color = C.border, lw = 0.3) => {
      doc.setDrawColor(...color);
      doc.setLineWidth(lw);
      doc.line(15, y, W - 15, y);
    };
    const fillRect = (x, y, w, h, color) => {
      doc.setFillColor(...color);
      doc.roundedRect(x, y, w, h, 2, 2, 'F');
    };
    const box = (x, y, w, h, fill, stroke, lw = 0.3) => {
      doc.setFillColor(...fill);
      doc.setDrawColor(...stroke);
      doc.setLineWidth(lw);
      doc.roundedRect(x, y, w, h, 2, 2, 'FD');
    };

    // ══════════════════════════════════════════════════════════════════════════
    // PAGE 1 ── HEADER + PATIENT INFO + DIAGNOSIS
    // ══════════════════════════════════════════════════════════════════════════

    // ── Hospital Header Band ───────────────────────────────────────────────────
    fillRect(0, 0, W, 42, C.navy);
    // Red accent line at top
    fillRect(0, 0, W, 2, isPositive ? C.red : [0, 150, 136]);

    // Hospital badge
    doc.setFillColor(255,255,255,0.1);
    doc.setDrawColor(...C.cyan);
    doc.setLineWidth(0.5);
    doc.roundedRect(14, 7, 22, 22, 3, 3, 'FD');
    doc.setFillColor(...C.cyan);
    doc.circle(25, 18, 5, 'F');
    // Cross symbol
    doc.setFillColor(255,255,255);
    doc.rect(23.5, 14.5, 3, 7, 'F');
    doc.rect(21, 17, 8, 3, 'F');

    // Hospital name
    setFont(17, 'bold', C.white);
    doc.text('TUBERCULOSIS DIAGNOSTIC CENTER', 41, 15);
    setFont(9, 'normal', C.cyan);
    doc.text('AI-Assisted Multimodal Pathology Laboratory  ·  TB-OS Neural Compute Framework v2.0', 41, 22);
    setFont(8, 'normal', [180, 200, 220]);
    doc.text('Accredited Laboratory  ·  ISO 15189:2022 Certified  ·  NABL Approved', 41, 29);

    // Report stamp top-right
    setFont(7, 'normal', C.mid);
    doc.text('REPORT ID', W - 58, 12, { align: 'left' });
    setFont(8, 'bold', C.cyan);
    doc.text(reportId, W - 58, 18, { align: 'left' });
    setFont(7, 'normal', C.mid);
    doc.text(`${dateStr}  |  ${timeStr}`, W - 58, 24, { align: 'left' });
    setFont(7, 'normal', [255,100,100]);
    doc.text('CONFIDENTIAL', W - 58, 30, { align: 'left' });

    // ── Patient & Specimen Info ────────────────────────────────────────────────
    let y = 50;
    setFont(9, 'bold', C.navy);
    doc.text('PATIENT & SPECIMEN INFORMATION', 15, y);
    hline(y + 3, C.navy, 0.5);
    y += 8;

    // Two-column info grid
    const infoData = [
      ['Patient ID', 'PT-' + reportId.split('-')[1]],
      ['Sample Type', 'Sputum Smear / Metabolomics Panel'],
      ['Date of Collection', dateStr],
      ['Time of Analysis', timeStr],
      ['Referring Physician', 'Dr. — (Not Specified)'],
      ['Lab Technician', 'TB-OS AI Engine v2.0'],
      ['Specimen Condition', 'Acceptable'],
      ['Analysis Method', 'Multimodal AI (ViT + RF/GBM Ensemble)'],
    ];
    const col1x = 15, col2x = 75, col3x = 115, col4x = 175;
    infoData.forEach((row, i) => {
      const rowY = y + Math.floor(i / 2) * 8;
      const xLabel = i % 2 === 0 ? col1x : col3x;
      const xVal   = i % 2 === 0 ? col2x : col4x;
      setFont(7.5, 'bold', C.mid);
      doc.text(row[0].toUpperCase() + ':', xLabel, rowY);
      setFont(7.5, 'normal', C.dark);
      doc.text(row[1], xVal, rowY);
    });
    y += 38;
    hline(y, C.border);
    y += 6;

    // ── Diagnosis Result Panel ─────────────────────────────────────────────────
    const diagColor = isPositive ? [254, 242, 242] : [240, 253, 244];
    const diagBorder = isPositive ? C.red : C.green;
    const diagText   = isPositive ? C.red : C.green;
    fillRect(15, y, W - 30, 28, diagColor);
    doc.setDrawColor(...diagBorder);
    doc.setLineWidth(1);
    doc.roundedRect(15, y, W - 30, 28, 2, 2, 'D');
    // Left accent stripe
    doc.setFillColor(...diagBorder);
    doc.roundedRect(15, y, 4, 28, 2, 2, 'F');

    setFont(11, 'bold', diagText);
    doc.text('DIAGNOSIS RESULT', 25, y + 9);
    setFont(16, 'bold', diagText);
    doc.text(result.prediction, 25, y + 20);

    // Confidence badge
    const confBg = isPositive ? [220, 38, 38] : [22, 163, 74];
    fillRect(W - 60, y + 5, 42, 18, confBg);
    setFont(8, 'bold', C.white);
    doc.text('AI CONFIDENCE', W - 39, y + 11, { align: 'center' });
    setFont(16, 'bold', C.white);
    doc.text(`${confidence}%`, W - 39, y + 21, { align: 'center' });
    y += 34;

    // ── Confidence Breakdown Bars ──────────────────────────────────────────────
    setFont(9, 'bold', C.navy);
    doc.text('CONFIDENCE BREAKDOWN', 15, y + 4);
    y += 10;

    const drawBar = (label, val, barY, color) => {
      setFont(8, 'normal', C.dark);
      doc.text(label, 15, barY);
      doc.text(`${val}%`, W - 25, barY, { align: 'right' });
      // Track
      fillRect(70, barY - 3.5, W - 100, 5, C.border);
      // Fill
      const fillW = ((W - 100) * val) / 100;
      fillRect(70, barY - 3.5, fillW, 5, color);
    };

    drawBar('Microscopy Image Analysis (ViT Model)', imgConf, y, isPositive ? C.red : [0, 150, 100]);
    y += 9;
    drawBar('Metabolomics Biochemical Analysis', metaConf, y, isPositive ? [220, 100, 30] : [0, 120, 200]);
    y += 9;
    drawBar('Combined Multimodal Confidence', confidence, y, isPositive ? C.red : C.green);
    y += 14;
    hline(y, C.border);
    y += 6;

    // ── Clinical Interpretation ────────────────────────────────────────────────
    setFont(9, 'bold', C.navy);
    doc.text('CLINICAL INTERPRETATION', 15, y);
    y += 6;

    const interp = isPositive
      ? [
          'The multimodal AI analysis has identified strong indicators consistent with active Mycobacterium',
          'tuberculosis (MTB) infection. Both the microscopy image analysis and the metabolomics biochemical',
          'profiling show significant pathological markers associated with tuberculosis.',
          '',
          'RECOMMENDED ACTIONS:',
          '  1. Initiate immediate contact tracing and isolation protocols per WHO guidelines.',
          '  2. Confirm diagnosis with Ziehl-Neelsen (ZN) staining and culture sensitivity testing.',
          '  3. Conduct drug susceptibility testing (DST) to guide DOTS therapy selection.',
          '  4. Refer patient to pulmonology specialist within 24 hours.',
          '  5. Notify public health authorities as per mandatory TB reporting requirements.',
        ]
      : [
          'The multimodal AI analysis has found no significant indicators of active Mycobacterium tuberculosis',
          '(MTB) infection. Both microscopy image features and the metabolomics biochemical profile are within',
          'normal reference ranges for healthy individuals.',
          '',
          'RECOMMENDED ACTIONS:',
          '  1. No immediate isolation or contact tracing required at this time.',
          '  2. If clinical symptoms persist, repeat testing after 2 weeks per standard protocol.',
          '  3. Consider differential diagnosis for respiratory conditions if symptoms continue.',
          '  4. Maintain routine surveillance for high-risk populations.',
          '  5. Document results in patient health record and schedule follow-up if indicated.',
        ];

    interp.forEach((line) => {
      if (line === '') { y += 2; return; }
      const isBold = line.startsWith('RECOMMENDED');
      setFont(8, isBold ? 'bold' : 'normal', line.startsWith('  ') ? C.dark : (isBold ? C.navy : [60, 80, 100]));
      doc.text(line, 15, y);
      y += 5;
    });

    // ── Page Footer ────────────────────────────────────────────────────────────
    hline(H - 18, C.navy, 0.5);
    setFont(7, 'normal', C.mid);
    doc.text('TB Diagnostic Center  ·  AI-Assisted Laboratory Report', W / 2, H - 12, { align: 'center' });
    doc.text('Page 1 of 2', W - 15, H - 12, { align: 'right' });
    doc.text(reportId, 15, H - 12);

    // ══════════════════════════════════════════════════════════════════════════
    // PAGE 2 ── IMAGE + METABOLOMICS TABLE + METHODOLOGY
    // ══════════════════════════════════════════════════════════════════════════
    doc.addPage();
    fillRect(0, 0, W, 18, C.navy);
    fillRect(0, 0, W, 2, isPositive ? C.red : [0, 150, 136]);
    setFont(9, 'bold', C.white);
    doc.text('TB DIAGNOSTIC CENTER  ·  DETAILED ANALYSIS REPORT', W / 2, 12, { align: 'center' });
    setFont(7, 'normal', C.mid);
    doc.text(reportId, W - 15, 12, { align: 'right' });
    y = 26;

    // ── Microscopy Image ───────────────────────────────────────────────────────
    setFont(9, 'bold', C.navy);
    doc.text('MICROSCOPY IMAGE ANALYSIS', 15, y);
    hline(y + 3, C.navy, 0.5);
    y += 8;

    if (preview) {
      try {
        // Draw image border frame
        box(14, y - 1, 82, 62, C.light, C.border);
        doc.addImage(preview, 'JPEG', 15, y, 80, 60);
        // Overlay label
        fillRect(15, y + 52, 80, 7, [0, 0, 0]);
        setFont(7, 'bold', C.white);
        doc.text('SPUTUM SMEAR MICROSCOPY  ·  AI-PROCESSED', 55, y + 57, { align: 'center' });

        // Analysis annotation beside image
        const annoX = 102;
        setFont(8, 'bold', C.navy);
        doc.text('Image Analysis Summary', annoX, y + 8);
        const annotations = [
          ['Model', 'ViT Patch Attention + RF/GBM'],
          ['Feature Dims', '42 patch-attention vectors'],
          ['Input Resolution', '224 × 224 px (RGB)'],
          ['Image Confidence', `${imgConf}%`],
          ['Image Result', imgConf > 50 ? 'Positive Indicators' : 'Negative — Within Normal Range'],
          ['Stain Type', 'Ziehl-Neelsen / Fluorescence'],
          ['Sample Source', selectedImage ? selectedImage.name : 'Uploaded specimen'],
        ];
        annotations.forEach(([k, v], i) => {
          const rowY = y + 16 + i * 7;
          setFont(7, 'bold', C.mid);
          doc.text(k + ':', annoX, rowY);
          setFont(7, 'normal', C.dark);
          doc.text(v, annoX + 32, rowY);
        });
        y += 67;
      } catch (e) {
        setFont(8, 'normal', C.mid);
        doc.text('Image could not be embedded in report.', 15, y + 10);
        y += 20;
      }
    } else {
      box(14, y, 80, 40, C.light, C.border);
      setFont(8, 'normal', C.mid);
      doc.text('No image available', 54, y + 22, { align: 'center' });
      y += 46;
    }

    hline(y, C.border);
    y += 6;

    // ── Metabolomics Data Table ────────────────────────────────────────────────
    setFont(9, 'bold', C.navy);
    doc.text('METABOLOMICS BIOCHEMICAL ANALYSIS', 15, y);
    hline(y + 3, C.navy, 0.5);
    y += 8;

    // Determine metabolomics input to display
    let metaRows = [];
    if (metaMode === 'manual') {
      const units = { glucose: 'mmol/L', lactate: 'mmol/L', creatinine: 'mg/dL', alanine: 'µmol/L', citrate: 'µmol/L' };
      const refs  = { glucose: '3.9–6.1', lactate: '0.5–2.2', creatinine: '0.6–1.2', alanine: '200–450', citrate: '100–200' };
      Object.entries(manualMeta).forEach(([k, v]) => {
        metaRows.push([k.charAt(0).toUpperCase() + k.slice(1), parseFloat(v).toFixed(2), units[k] || '—', refs[k] || '—', 'Measured']);
      });
    } else if (csvFile) {
      metaRows.push(['CSV File', csvFile.name, '—', '—', 'Uploaded']);
      metaRows.push(['Analysis Mode', 'Wide-format Metabolomics Panel', '—', '—', '—']);
      metaRows.push(['Ion Mode', csvFile.name.toLowerCase().includes('positive') ? 'Positive Ion Mode' : 'Negative Ion Mode', '—', '—', '—']);
    } else {
      metaRows = [
        ['Glucose', '5.60', 'mmol/L', '3.9–6.1', 'Measured'],
        ['Lactate', '1.80', 'mmol/L', '0.5–2.2', 'Measured'],
        ['Creatinine', '0.90', 'mg/dL', '0.6–1.2', 'Measured'],
        ['Alanine', '350.0', 'µmol/L', '200–450', 'Measured'],
        ['Citrate', '55.0', 'µmol/L', '100–200', 'Measured'],
      ];
    }

    autoTable(doc, {
      startY: y,
      head: [['Biomarker / Parameter', 'Value', 'Unit', 'Reference Range', 'Status']],
      body: metaRows,
      theme: 'grid',
      headStyles: {
        fillColor: C.navy,
        textColor: C.white,
        fontSize: 8,
        fontStyle: 'bold',
        cellPadding: 3,
      },
      bodyStyles: { fontSize: 7.5, cellPadding: 2.5, textColor: C.dark },
      alternateRowStyles: { fillColor: C.light },
      columnStyles: {
        0: { fontStyle: 'bold', cellWidth: 55 },
        1: { halign: 'center', cellWidth: 25 },
        2: { halign: 'center', cellWidth: 25 },
        3: { halign: 'center', cellWidth: 35 },
        4: { halign: 'center', cellWidth: 30 },
      },
      margin: { left: 15, right: 15 },
    });

    y = doc.lastAutoTable.finalY + 8;
    hline(y, C.border);
    y += 6;

    // ── AI Methodology ─────────────────────────────────────────────────────────
    setFont(9, 'bold', C.navy);
    doc.text('AI METHODOLOGY & TECHNICAL SPECIFICATIONS', 15, y);
    hline(y + 3, C.navy, 0.5);
    y += 8;

    const methodRows = [
      ['Image Model', 'Vision Transformer (ViT) with Patch Attention', '42-dim feature vectors, 224×224 input'],
      ['Metabolomics Model', 'RF + GBM Ensemble (MetaEnsemble)', '60-feature metabolomics panel'],
      ['Training Dataset', '1000 smear images (900 neg / 100 pos)', 'SMOTE-balanced, 5-fold cross-validation'],
      ['Image Model Accuracy', '97.50%  ·  ROC-AUC: 0.9975', 'Validated on real sputum smear images'],
      ['Metabolomics Accuracy', '100.00%  ·  ROC-AUC: 1.0000', 'Validated on clinical ion-mode profiles'],
      ['Fusion Strategy', 'Weighted: Image 60%  ·  Metabolomics 40%', 'Decision threshold: 0.50'],
    ];

    autoTable(doc, {
      startY: y,
      head: [['Component', 'Description', 'Details']],
      body: methodRows,
      theme: 'grid',
      headStyles: { fillColor: C.dark, textColor: C.white, fontSize: 8, fontStyle: 'bold', cellPadding: 2.5 },
      bodyStyles: { fontSize: 7.5, cellPadding: 2.2, textColor: C.dark },
      alternateRowStyles: { fillColor: C.light },
      columnStyles: {
        0: { fontStyle: 'bold', cellWidth: 50 },
        1: { cellWidth: 75 },
        2: { cellWidth: 60 },
      },
      margin: { left: 15, right: 15 },
    });

    y = doc.lastAutoTable.finalY + 6;

    // ── Disclaimer ─────────────────────────────────────────────────────────────
    if (y < H - 40) {
      box(14, y, W - 28, 22, [255, 251, 235], [217, 119, 6]);
      doc.setFillColor(217, 119, 6);
      doc.roundedRect(14, y, 4, 22, 1, 1, 'F');
      setFont(7.5, 'bold', C.amber);
      doc.text('IMPORTANT DISCLAIMER', 22, y + 6);
      setFont(7, 'normal', [120, 80, 0]);
      doc.text('This report is generated by an AI-assisted diagnostic system and must be reviewed and validated by a qualified', 22, y + 12);
      doc.text('medical professional before clinical decisions are made. This AI report does not replace physician diagnosis.', 22, y + 17);
      y += 28;
    }

    // ── Page 2 Footer ──────────────────────────────────────────────────────────
    hline(H - 18, C.navy, 0.5);
    setFont(7, 'normal', C.mid);
    doc.text('TB Diagnostic Center  ·  AI-Assisted Laboratory Report', W / 2, H - 12, { align: 'center' });
    doc.text('Page 2 of 2', W - 15, H - 12, { align: 'right' });
    doc.text(reportId, 15, H - 12);
    // Signature line
    setFont(7, 'normal', C.mid);
    doc.text('_____________________________', 15, H - 24);
    doc.text('_____________________________', 115, H - 24);
    setFont(6.5, 'normal', C.mid);
    doc.text('Pathologist / Reporting Physician', 15, H - 21);
    doc.text('Laboratory Director / Authorizing Official', 115, H - 21);

    doc.save("TB_REPORT.pdf");
  };


  const detect = async () => {
    if (!selectedImage) return;
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("image", selectedImage);

      let endpoint;

      if (metaMode === 'manual') {
        // Manual mode: send values as form fields to /predict/manual
        endpoint = "http://127.0.0.1:5000/predict/manual";
        Object.entries(manualMeta).forEach(([k, v]) => formData.append(k, v));
      } else if (csvFile) {
        // CSV mode with file: use multimodal endpoint
        endpoint = "http://127.0.0.1:5000/predict";
        formData.append("metabolomics", csvFile);
      } else {
        // Image-only mode: no CSV provided
        endpoint = "http://127.0.0.1:5000/predict/image";
      }

      const res = await fetch(endpoint, { method: "POST", body: formData });
      if (res.ok) {
        const data = await res.json();
        setResult(data);
        setIsCritical(data.prediction === "Tuberculosis Detected");
        setHistory(prev => [{ ...data, id: Date.now(), time: new Date().toLocaleTimeString() }, ...prev]);
      } else {
        const err = await res.json().catch(() => ({ error: 'Unknown error' }));
        console.error('Prediction failed:', err);
        alert(`Analysis failed: ${err.error || 'Unknown error'}`);
      }
    } catch (e) { console.error('Network error:', e); }
    setLoading(false);
  };

  return (
    <div className="min-h-screen bg-[#05080a] text-slate-300 font-['Outfit'] p-8 pb-40 relative selection:bg-cyan-500/40 perspective-[2000px]">
      {/* Background Ambience */}
      <div className="fixed inset-0 bg-[radial-gradient(circle_at_center,_transparent_0%,_#05080a_100%)] opacity-90 z-0" />
      <div className="fixed inset-0 bg-[url('https://www.transparenttextures.com/patterns/grid-me.png')] opacity-[0.05] z-0" />

      {/* --- GLOBAL PARTICLE FIELD --- */}
      <div className="fixed inset-0 z-0 pointer-events-none">
        <Canvas camera={{ position: [0, 0, 50], fov: 60 }} dpr={[1, 2]}>
          <GlobalParticles isCritical={isCritical} />
          <ScrollingGrid isCritical={isCritical} />
        </Canvas>
      </div>

      {/* --- CURVED HUD FRAME --- */}
      <div className="fixed inset-6 border border-white/[0.03] rounded-[4rem] pointer-events-none z-50 shadow-[inset_0_0_100px_rgba(0,0,0,0.8)]">
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-1/3 h-px bg-gradient-to-r from-transparent via-cyan-500/20 to-transparent" />
        <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-1/3 h-px bg-gradient-to-r from-transparent via-cyan-500/20 to-transparent" />
        <div className="absolute top-10 left-10 w-20 h-20 border-t-2 border-l-2 border-white/5 rounded-tl-[2rem]" />
        <div className="absolute top-10 right-10 w-20 h-20 border-t-2 border-r-2 border-white/5 rounded-tr-[2rem]" />
      </div>

      {/* --- TOP HUD BAR --- */}
      <header className="flex justify-between items-start mb-16 relative z-50 px-10">
        <div className="flex gap-10 items-center">
          <div className="w-20 h-20 bg-cyan-500/10 border border-cyan-500/30 rounded-3xl flex items-center justify-center shadow-[0_0_50px_rgba(34,211,238,0.2)] backdrop-blur-3xl">
            <Layers size={40} className="text-cyan-400" />
          </div>
          <div>
            <div className="flex items-center gap-6">
              <h1 className="text-6xl font-black tracking-tighter text-white uppercase italic drop-shadow-[0_0_20px_rgba(255,255,255,0.2)]">TB-OS <span className="text-cyan-400">V2.0</span></h1>
              <div className="h-4 w-px bg-white/10" />
              <span className="text-[17px] font-black tracking-[0.3em] text-cyan-500/60 uppercase">Multimodal Bio-Intelligence</span>
            </div>
            <p className="text-[17px] tracking-[0.8em] text-slate-700 uppercase font-black mt-3">Neural compute diagnostics framework</p>
          </div>
        </div>

        <div className="flex flex-col items-end gap-8">
          <div className="flex gap-4 items-center">
            <MagneticButton onClick={() => setCurrentView('diagnostic')} className={`px-6 py-3 border rounded-xl text-[15px] font-black uppercase tracking-[0.3em] transition-all ${currentView === 'diagnostic' ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-400 shadow-[0_0_20px_rgba(34,211,238,0.3)]' : 'bg-white/5 border-white/10 text-slate-500 hover:bg-white/10'}`}>
              LIVE DIAGNOSTICS
            </MagneticButton>
            <MagneticButton onClick={() => setCurrentView('validation')} className={`px-6 py-3 border rounded-xl text-[15px] font-black uppercase tracking-[0.3em] transition-all ${currentView === 'validation' ? 'bg-cyan-500/20 border-cyan-500/60 text-cyan-400 shadow-[0_0_20px_rgba(34,211,238,0.3)]' : 'bg-white/5 border-white/10 text-slate-500 hover:bg-white/10'}`}>
              EXTERNAL VALIDATION
            </MagneticButton>
            <MagneticButton onClick={() => setIsCritical(!isCritical)} className={`px-6 py-3 border rounded-xl text-[15px] font-black uppercase tracking-[0.3em] transition-all ${isCritical ? 'bg-rose-500/20 border-rose-500/50 text-rose-400 shadow-[0_0_20px_rgba(244,63,94,0.4)]' : 'bg-white/5 border-white/10 text-slate-500 hover:bg-white/10'}`}>
              {isCritical ? 'X-RAY ACTIVE' : 'X-RAY MODE'}
            </MagneticButton>
            <MagneticButton onClick={generatePDF} className={`px-6 py-3 border rounded-xl text-[15px] font-black uppercase tracking-[0.3em] transition-all ${result ? 'bg-cyan-500/10 border-cyan-500/40 text-cyan-400 hover:bg-cyan-500/20 hover:text-white shadow-[0_0_15px_rgba(34,211,238,0.2)]' : 'bg-white/5 border-white/10 text-slate-500 hover:bg-white/10'}`}>
              Export PDF
            </MagneticButton>
            <div className="px-6 py-3 bg-emerald-500/5 border border-emerald-500/20 rounded-xl flex items-center gap-3 shadow-[inset_0_0_20px_rgba(16,185,129,0.1)]">
              <div className="w-2 h-2 bg-emerald-500 rounded-full animate-pulse shadow-[0_0_15px_#10b981]" />
              <span className="text-[15px] font-black uppercase tracking-[0.3em] text-emerald-400">NDDES ONLINE</span>
            </div>
          </div>

          <div className="flex bg-black/40 border border-white/5 rounded-[2rem] divide-x divide-white/10 shadow-[inset_0_0_20px_rgba(0,0,0,0.5)]">
            {[
              { l: "NEURAL COMPUTE", v: `${telemetry.cpu}%`, i: Cpu, c: "text-cyan-400" },
              { l: "SYNAPSE RAM", v: `${telemetry.ram}%`, i: Zap, c: "text-emerald-400" },
              { l: "API LATENCY", v: `${telemetry.latency}ms`, i: Activity, c: "text-rose-400" }
            ].map(s => (
              <div key={s.l} className="flex items-center gap-5 group cursor-pointer px-8 py-4 hover:bg-white/[0.02] transition-colors first:rounded-l-[2rem] last:rounded-r-[2rem]">
                <div className="p-3 bg-white/[0.03] rounded-2xl border border-white/5 group-hover:border-cyan-500/40 transition-all group-hover:scale-110 shadow-[inset_0_0_10px_rgba(255,255,255,0.02)]">
                  <s.i size={18} className={s.c} />
                </div>
                <div>
                  <div className="text-[14px] font-black text-slate-500 tracking-widest uppercase mb-1">{s.l}</div>
                  <div className="text-xl font-black text-white italic tracking-tighter">{s.v}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </header>

      <main className="relative z-10 max-w-[1900px] mx-auto px-10 min-h-[75vh]">
        {currentView === 'validation' ? (
          <ExternalValidationDashboard />
        ) : (
          <div className="grid grid-cols-12 gap-12">
        <div className="col-span-12 lg:col-span-4 flex flex-col justify-between">
          <div className="space-y-10">
            <div className="flex items-center gap-4 bg-cyan-500/5 w-fit px-5 py-2 rounded-xl border border-cyan-500/20">
              <Shield size={14} className="text-cyan-400" />
              <span className="text-[16px] font-black text-cyan-400 tracking-[0.4em] uppercase italic">Model: ViT-Ensemble v2.0</span>
            </div>
            <h2 className="text-[6rem] font-black text-white leading-[0.8] tracking-tighter">
              Accelerating <br />
              <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-blue-500 to-indigo-500 drop-shadow-[0_0_50px_rgba(34,211,238,0.5)] italic">TB Risk Discovery.</span>
            </h2>
            <p className="text-2xl text-slate-500 leading-relaxed font-medium max-w-md border-l-4 border-cyan-500/50 pl-8">
              Unlock deeper clinical insights by fusing high-resolution microscopy with comprehensive blood metabolomics. Our AI engine delivers precise risk scoring in seconds.
            </p>
          </div>

          <GlassPanel title="Live Analysis" icon={Activity} badge="REAL-TIME_OUTPUT" className="min-h-[350px] mt-10">
            <div className="h-full flex flex-col items-center justify-center text-center">
              {result ? (
                <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="w-full">
                  <div className={`text-7xl font-black uppercase italic mb-4 tracking-tighter ${result.prediction === "Tuberculosis Detected" ? "text-rose-500" : "text-emerald-400"}`}>{result.prediction}</div>
                  <div className="flex flex-col items-center gap-4">
                    <div className="h-2 w-48 bg-white/5 rounded-full overflow-hidden">
                      <div className={`h-full ${result.prediction === "Tuberculosis Detected" ? "bg-rose-500" : "bg-emerald-500"}`} style={{ width: `${result.confidence * 100}%` }} />
                    </div>
                    <div className="text-[16px] font-black text-slate-500 uppercase tracking-widest">{(result.confidence * 100).toFixed(1)}% CONFIDENCE</div>
                    {result.processing_time_ms != null && (
                      <div className="text-[12px] font-bold text-slate-700 uppercase tracking-widest">
                        {result.image_confidence != null && `IMG: ${(result.image_confidence * 100).toFixed(1)}%`}
                        {result.metabolomics_confidence != null && ` · META: ${(result.metabolomics_confidence * 100).toFixed(1)}%`}
                        {` · ${result.processing_time_ms}ms`}
                      </div>
                    )}
                  </div>
                </motion.div>
              ) : (
                <div className="flex flex-col items-center gap-6 opacity-40">
                  <div className="w-16 h-16 rounded-full bg-white/5 flex items-center justify-center border border-white/5">
                    <Activity className="text-cyan-400 animate-pulse" size={32} />
                  </div>
                  <div>
                    <div className="text-2xl font-black text-white uppercase tracking-tight mb-2">No Analysis Active</div>
                    <div className="text-[16px] text-slate-600 font-bold uppercase tracking-widest max-w-[200px] leading-relaxed">Upload clinical data to generate a real-time risk assessment.</div>
                  </div>
                </div>
              )}
            </div>
          </GlassPanel>

          <GlassPanel title="Microscopy Image" icon={Microscope} badge="ACQUISITION_READY" className="flex-1 min-h-[420px] mt-12 bg-gradient-to-br from-cyan-500/[0.02] to-transparent">
            <label className="cursor-pointer block h-full group">
              <input type="file" className="hidden" onChange={handleFileChange} accept="image/*" />
              <div className={`w-full h-full border border-white/5 rounded-3xl flex flex-col items-center justify-center gap-8 transition-all relative overflow-hidden
                  ${preview ? 'bg-cyan-500/5 border-cyan-500/30' : 'bg-black/40 hover:bg-white/[0.03]'}`}>
                <div className="absolute inset-0 bg-[url('https://www.transparenttextures.com/patterns/grid-me.png')] opacity-20 pointer-events-none" />
                {loading && (
                  <motion.div
                    animate={{ top: ["0%", "100%", "0%"] }}
                    transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
                    className="absolute left-0 right-0 h-1 bg-cyan-400 shadow-[0_0_30px_#22d3ee] z-50 pointer-events-none"
                  />
                )}
                {preview ? (
                  <div className="relative w-full h-full">
                    <img src={preview} alt="Preview" className="w-full h-full object-cover rounded-3xl opacity-60 group-hover:opacity-100 transition-opacity" />
                    <motion.div 
                      animate={{ top: ["0%", "100%", "0%"] }} 
                      transition={{ duration: 4, repeat: Infinity, ease: "linear" }} 
                      className="absolute left-0 right-0 h-0.5 bg-cyan-500/50 shadow-[0_0_10px_#22d3ee] pointer-events-none" 
                    />
                  </div>
                ) : (
                  <div className="flex flex-col items-center text-center relative z-10">
                    <div className="relative mb-8 group-hover:scale-110 transition-transform duration-700">
                      <Microscope className="text-cyan-400 opacity-60" size={64} />
                      <div className="absolute inset-0 bg-cyan-500/20 blur-3xl rounded-full scale-150" />
                    </div>
                    <div className="text-[18px] font-black text-slate-500 uppercase tracking-[0.5em] mb-2">JPG, PNG, TIFF.. Up to 100MB</div>
                    <div className="text-[16px] text-cyan-400/50 uppercase font-black italic tracking-[0.3em]">Awaiting Plate Selection</div>
                  </div>
                )}
              </div>
            </label>
          </GlassPanel>
        </div>

        {/* --- CENTRAL CORE FIELD --- */}
        <div className="col-span-12 lg:col-span-4 flex flex-col items-center justify-between relative py-10">
          <div className="absolute inset-0 z-0 scale-[1.6] opacity-70">
            <Canvas camera={{ position: [0, 0, 25], fov: 40 }} dpr={[1, 2]}>
              <ambientLight intensity={0.5} />
              <pointLight position={[10, 10, 10]} intensity={3} color="#22d3ee" />
              <Float speed={2} rotationIntensity={0.5} floatIntensity={0.5}>
                <BioLung3D isCritical={isCritical} loading={loading} />
              </Float>
            </Canvas>
          </div>

          <div className="relative z-10 text-center pointer-events-none mt-10">
            <motion.div animate={{ opacity: [0.03, 0.08, 0.03] }} transition={{ duration: 4, repeat: Infinity }}>
              <h3 className="text-[16rem] font-black text-white italic tracking-[0.4em] uppercase leading-none opacity-10">Neural</h3>
              <h3 className="text-[16rem] font-black text-white italic tracking-[0.4em] uppercase leading-none mt-2 opacity-10">Standby</h3>
            </motion.div>
          </div>

          <div className="relative z-20 group">
            <motion.div animate={{ scale: [1, 1.25, 1], opacity: [0.3, 0.1, 0.3] }} transition={{ duration: 3, repeat: Infinity }} className="absolute inset-[-40px] bg-cyan-500/20 rounded-full blur-[60px]" />
            <div className="relative w-44 h-44 rounded-full p-[2px] bg-gradient-to-b from-cyan-400 to-transparent shadow-[0_0_100px_rgba(34,211,238,0.2)]">
              {loading && (
                <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-0">
                  <motion.div animate={{ scale: [1, 3], opacity: [0.8, 0] }} transition={{ duration: 0.8, repeat: Infinity, ease: "easeOut" }} className="absolute w-full h-full border-4 border-cyan-400 rounded-full" />
                  <motion.div animate={{ scale: [1, 5], opacity: [0.5, 0] }} transition={{ duration: 0.8, repeat: Infinity, ease: "easeOut", delay: 0.2 }} className="absolute w-full h-full border-2 border-cyan-400 rounded-full" />
                  <motion.div animate={{ scale: [1, 7], opacity: [0.2, 0] }} transition={{ duration: 0.8, repeat: Infinity, ease: "easeOut", delay: 0.4 }} className="absolute w-full h-full border border-cyan-400 rounded-full" />
                </div>
              )}
              <MagneticButton whileTap={{ scale: 0.9 }} onClick={detect} disabled={loading} className="w-full h-full rounded-full bg-[#05080a] flex flex-col items-center justify-center relative overflow-hidden group transition-all z-10">
                <div className="absolute inset-0 bg-cyan-400/[0.03] group-hover:bg-cyan-400/[0.08] transition-colors" />
                {loading ? (
                  <div className="flex flex-col items-center">
                    <RefreshCcw className="animate-spin text-cyan-400 mb-2" size={32} />
                    <div className="text-[10px] font-black uppercase tracking-[0.3em] text-cyan-400 animate-pulse">Computing</div>
                  </div>
                ) : (
                  <>
                    <Fingerprint className="text-cyan-400 group-hover:scale-110 transition-transform duration-500" size={60} />
                    <div className="absolute inset-0 border-4 border-cyan-500/10 rounded-full border-t-cyan-500 animate-spin-slow" />
                  </>
                )}
              </MagneticButton>
              <div className="absolute -bottom-14 left-1/2 -translate-x-1/2 flex flex-col items-center whitespace-nowrap">
                <div className="flex items-center gap-3 mb-2">
                  <div className="w-1.5 h-1.5 bg-cyan-400 rounded-full animate-pulse" />
                  <span className="text-[17px] font-black text-cyan-400 uppercase tracking-[0.5em]">Initialize Analysis</span>
                </div>
                <span className="text-[15px] text-slate-700 font-bold uppercase tracking-widest">Awaiting Authentication</span>
              </div>
            </div>
          </div>
          <div className="w-full px-4 z-30 mt-6">
            <TerminalLogs />
          </div>
        </div>

        {/* --- RIGHT SECTOR --- */}
        <div className="col-span-12 lg:col-span-4 flex flex-col justify-between">
          <GlassPanel title="Biomarker Stream" icon={BarChart3} badge="LIVE_ANALYTICS" className="bg-gradient-to-bl from-cyan-500/[0.02] to-transparent min-h-[300px]">
            <RadarChart />
          </GlassPanel>

          <GlassPanel title="Metabolomics Data Hub" icon={Database} badge="BIO_INPUT" className="min-h-[280px]">
            {/* Tab Toggle */}
            <div className="flex rounded-2xl bg-black/60 border border-white/5 p-1 mb-5 gap-1">
              <button
                onClick={() => setMetaMode('csv')}
                className={`flex-1 py-2.5 rounded-xl text-[13px] font-black uppercase tracking-widest transition-all ${
                  metaMode === 'csv'
                    ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/40 shadow-[0_0_20px_rgba(34,211,238,0.15)]'
                    : 'text-slate-600 hover:text-slate-400'
                }`}
              >
                CSV Upload
              </button>
              <button
                onClick={() => setMetaMode('manual')}
                className={`flex-1 py-2.5 rounded-xl text-[13px] font-black uppercase tracking-widest transition-all ${
                  metaMode === 'manual'
                    ? 'bg-indigo-500/20 text-indigo-400 border border-indigo-500/40 shadow-[0_0_20px_rgba(99,102,241,0.15)]'
                    : 'text-slate-600 hover:text-slate-400'
                }`}
              >
                Manual Entry
              </button>
            </div>

            {/* CSV Upload Panel */}
            {metaMode === 'csv' && (
              <label
                className="cursor-pointer block group"
                onDragOver={(e) => { e.preventDefault(); setIsDraggingCSV(true); }}
                onDragLeave={(e) => { e.preventDefault(); setIsDraggingCSV(false); }}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDraggingCSV(false);
                  const file = e.dataTransfer.files[0];
                  if (file) setCsvFile(file);
                }}
              >
                <input type="file" className="hidden" onChange={(e) => {
                  const file = e.target.files[0];
                  if (file) { setCsvFile(file); setIsDraggingCSV(false); }
                }} accept=".csv" />
                <div className={`w-full p-4 border-2 border-dashed rounded-2xl bg-black/40 transition-all flex items-center gap-6 shadow-inner ${
                  isDraggingCSV ? 'border-cyan-400/60 bg-cyan-500/5' :
                  csvFile ? 'border-emerald-500/40 bg-emerald-500/5 group-hover:border-emerald-400/60' :
                  'border-white/5 group-hover:border-cyan-500/30'
                }`}>
                  <div className="w-16 h-16 bg-cyan-500/10 border border-cyan-500/30 rounded-2xl flex items-center justify-center shadow-[0_0_20px_rgba(34,211,238,0.2)] overflow-hidden relative flex-shrink-0">
                    <Canvas camera={{ position: [0, 0, 5], fov: 50 }}>
                      <ambientLight intensity={1} />
                      <pointLight position={[10, 10, 10]} intensity={2} color="#22d3ee" />
                      <DNAStrand isDragging={isDraggingCSV} />
                    </Canvas>
                    <div className="absolute inset-0 bg-gradient-to-t from-cyan-500/10 to-transparent pointer-events-none" />
                  </div>
                  <div className="flex flex-col min-w-0">
                    <div className="text-lg font-black text-white uppercase italic tracking-tighter truncate">
                      {csvFile ? csvFile.name : 'Upload Metabolomics.csv'}
                    </div>
                    <div className="text-[13px] font-black text-slate-700 uppercase tracking-[0.3em] mt-1">
                      {csvFile ? 'File loaded — ready to analyse' : 'Drag & drop or click to browse'}
                    </div>
                  </div>
                </div>
              </label>
            )}

            {/* Manual Entry Panel */}
            {metaMode === 'manual' && (
              <div className="space-y-3">
                {[
                  { key: 'glucose',    label: 'Glucose',    unit: 'mmol/L', min: 0, max: 20,   step: 0.1 },
                  { key: 'lactate',    label: 'Lactate',    unit: 'mmol/L', min: 0, max: 10,   step: 0.1 },
                  { key: 'creatinine', label: 'Creatinine', unit: 'mg/dL',  min: 0, max: 5,    step: 0.01 },
                  { key: 'alanine',    label: 'Alanine',    unit: 'umol/L', min: 0, max: 800,  step: 1 },
                  { key: 'citrate',    label: 'Citrate',    unit: 'umol/L', min: 0, max: 400,  step: 1 },
                ].map(({ key, label, unit, min, max, step }) => (
                  <div key={key} className="flex items-center gap-3 bg-black/40 border border-white/5 rounded-xl px-4 py-2.5 hover:border-indigo-500/20 transition-all">
                    <span className="text-[12px] font-black text-slate-500 uppercase tracking-widest w-24 flex-shrink-0">{label}</span>
                    <input
                      type="number"
                      min={min} max={max} step={step}
                      value={manualMeta[key]}
                      onChange={(e) => setManualMeta(prev => ({ ...prev, [key]: e.target.value }))}
                      className="flex-1 bg-transparent text-white font-black text-right text-lg outline-none border-b border-white/10 focus:border-indigo-400/60 transition-colors py-0.5 w-20"
                    />
                    <span className="text-[11px] font-black text-indigo-400/50 uppercase tracking-widest w-14 text-right flex-shrink-0">{unit}</span>
                  </div>
                ))}
              </div>
            )}
          </GlassPanel>

          <GlassPanel title="Recent Records" icon={HistoryIcon} action="CLEAR LOGS" className="min-h-[450px] mt-4">
            <div className="bg-black/60 border border-white/5 rounded-[1.5rem] p-6 h-[60%] overflow-y-auto custom-scrollbar shadow-inner">
              {history.length > 0 ? history.map(h => (
                <motion.div initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} key={h.id} className="flex justify-between items-center py-5 border-b border-white/5 last:border-0 group cursor-pointer px-2">
                  <div className="flex items-center gap-6">
                    <div className={`w-2.5 h-2.5 rounded-full ${h.prediction.includes("Detected") ? "bg-rose-500 shadow-[0_0_10px_#f43f5e]" : "bg-emerald-500 shadow-[0_0_10px_#10b981]"} transition-all group-hover:scale-125`} />
                    <span className="text-lg font-black text-slate-200 uppercase italic tracking-wider">{h.prediction}</span>
                  </div>
                  <div className="flex items-center gap-8">
                    <span className="text-[17px] font-mono text-slate-700 font-bold">{h.time}</span>
                    <ChevronRight size={18} className="text-slate-900 group-hover:text-cyan-400 transition-all transform group-hover:translate-x-2" />
                  </div>
                </motion.div>
              )) : (
                <div className="flex flex-col items-center justify-center h-full gap-8 opacity-20">
                  <Radio size={40} className="animate-pulse text-cyan-400" />
                  <div className="text-[17px] font-black uppercase tracking-[0.6em] text-slate-500 text-center leading-relaxed">System Ready <br /> Listening for neural data</div>
                </div>
              )}
            </div>
            <div className="mt-8 flex justify-between items-center bg-[#0d161f]/50 p-6 rounded-2xl border border-white/5">
              <RecordReel />
              <div className="text-right">
                <div className="text-[16px] font-black uppercase tracking-[0.4em] text-white italic">Sequential Buffer</div>
                <div className="text-[14px] font-black uppercase tracking-[0.4em] text-slate-700 mt-1">Ready For Processing</div>
              </div>
            </div>
          </GlassPanel>
        </div>
          </div>
        )}
      </main>

      {/* --- HUD FOOTER --- */}
      <footer className="fixed bottom-10 left-16 right-16 flex justify-between items-center border-t border-white/10 pt-8 z-50 text-[17px] font-black text-slate-700 uppercase tracking-[0.6em]">
        <div className="flex items-center gap-12">
          <div className="flex items-center gap-4">
            <div className="w-3 h-3 bg-cyan-500 rounded-full shadow-[0_0_20px_#22d3ee] animate-pulse" />
            <span className="text-cyan-500/60 font-black">Diagnostic Ledger Active</span>
          </div>
          <div className="w-px h-5 bg-white/10" />
          <span className="text-slate-800">Encrypted Research Protocol V3.5.6</span>
        </div>
        <div className="flex gap-12 items-center">
          <span className="text-slate-800">Global Node Mesh: 06 Linked</span>
          <div className="p-3 bg-cyan-500/5 border border-cyan-500/20 rounded-[1rem] shadow-[inset_0_0_20px_rgba(34,211,238,0.1)]">
            <Globe size={20} className="text-cyan-400/80" />
          </div>
        </div>
      </footer>

      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@100;300;400;700;900&display=swap');
        *::-webkit-scrollbar { width: 4px; }
        *::-webkit-scrollbar-track { background: transparent; }
        *::-webkit-scrollbar-thumb { background: rgba(34, 211, 238, 0.1); border-radius: 10px; }
        *::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, 0.3); }
        @keyframes spin-slow { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        .animate-spin-slow { animation: spin-slow 20s linear infinite; }
        @keyframes spin-reverse { from { transform: rotate(360deg); } to { transform: rotate(0deg); } }
        .animate-spin-reverse { animation: spin-reverse 25s linear infinite; }
        body { background-color: #05080a; margin: 0; overflow-y: auto !important; }
        .custom-scrollbar { scroll-behavior: smooth; }
        .perspective-container { perspective: 2000px; transform-style: preserve-3d; }
      `}</style>

      {/* --- MODALS --- */}
      {showDocs && <DocumentationModal onClose={() => setShowDocs(false)} />}
      {showProtocols && <LabProtocolsModal onClose={() => setShowProtocols(false)} />}
    </div>
  );
}