import re

with open('src/App.jsx', 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Update imports
code = code.replace(
    "import { Points, PointMaterial, OrbitControls, Float } from '@react-three/drei';",
    "import { Points, PointMaterial, OrbitControls, Float, Grid } from '@react-three/drei';"
)

# 2. Add ScrollingGrid and RadarRings components
components_code = """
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

function RadarRings({ isCritical }) {
  const ring1 = useRef();
  const ring2 = useRef();
  const ring3 = useRef();
  const color = isCritical ? "#f43f5e" : "#22d3ee";
  
  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if(ring1.current) {
        ring1.current.rotation.x = t * 0.5;
        ring1.current.rotation.y = t * 0.2;
    }
    if(ring2.current) {
        ring2.current.rotation.y = -t * 0.3;
        ring2.current.rotation.z = t * 0.4;
    }
    if(ring3.current) {
        ring3.current.rotation.x = -t * 0.1;
        ring3.current.rotation.z = -t * 0.5;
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
"""

code = code.replace("function GlobalParticles() {", components_code + "\nfunction GlobalParticles({ isCritical }) {")

# Global particles is already modified to take no props, let's fix that.
if "function GlobalParticles() {" not in code:
    code = code.replace("function GlobalParticles({ isCritical }) {", components_code + "\nfunction GlobalParticles({ isCritical }) {")
    
code = code.replace("function BioLung3D() {", "function BioLung3D({ isCritical }) {")

# Fix GlobalParticles colors
code = code.replace(
    '<PointMaterial transparent color="#22d3ee"',
    '<PointMaterial transparent color={isCritical ? "#f43f5e" : "#22d3ee"}'
)

# Replace BioLung3D useMemo with the new one
start_idx = code.find("const [positions] = useMemo(() => {", code.find("function BioLung3D"))
if start_idx != -1:
    end_idx = code.find("return [p];", start_idx) + len("return [p];\n  }, []);")
    
    bio_lung_replacement = """
  const [positions, colors] = useMemo(() => {
    const count = 15000;
    const p = new Float32Array(count * 3);
    const c = new Float32Array(count * 3);
    const colorObj = new THREE.Color();
    
    for (let i = 0; i < count; i++) {
      const isLeft = Math.random() > 0.5;
      const xOffset = isLeft ? -5 : 5;
      const t = Math.random() * Math.PI * 2;
      const u = Math.acos(2 * Math.random() - 1);
      const r = (6 + Math.sin(u) * 2) * Math.pow(Math.random(), 0.5);
      
      p[i*3] = xOffset + r * Math.cos(t) * Math.sin(u);
      p[i*3+1] = r * Math.sin(t) * Math.sin(u);
      p[i*3+2] = r * Math.cos(u) * 0.5;
      
      const intensity = Math.random();
      if(isCritical) {
          colorObj.setHSL(0.95 + intensity * 0.05, 1.0, 0.5 + intensity * 0.2); // Red/Orange
      } else {
          colorObj.setHSL(0.5 + intensity * 0.1, 1.0, 0.5 + intensity * 0.2); // Cyan/Blue
      }
      colorObj.toArray(c, i * 3);
    }
    return [p, c];
  }, [isCritical]);
"""
    code = code[:start_idx] + bio_lung_replacement.strip() + code[end_idx:]

code = code.replace(
    '<PointMaterial transparent color="#22d3ee" size={0.1} sizeAttenuation depthWrite={false} blending={THREE.AdditiveBlending} opacity={0.8} />',
    '<PointMaterial transparent vertexColors size={0.1} sizeAttenuation depthWrite={false} blending={THREE.AdditiveBlending} opacity={0.8} />'
)
code = code.replace(
    '<Points ref={pointsRef} positions={positions} stride={3} frustumCulled={false}>',
    '<Points ref={pointsRef} positions={positions} colors={colors} stride={3} frustumCulled={false}>'
)

# 3. Add isCritical state to App
code = code.replace(
    'const [showDocs, setShowDocs] = useState(false);',
    'const [showDocs, setShowDocs] = useState(false);\n  const [isCritical, setIsCritical] = useState(false);'
)

# 4. Add the button
btn_code = """
            <button onClick={() => setIsCritical(!isCritical)} className={`px-6 py-3 border rounded-xl text-[16px] font-black uppercase tracking-[0.4em] transition-all ${isCritical ? 'bg-rose-500/20 border-rose-500/50 text-rose-400 shadow-[0_0_20px_rgba(244,63,94,0.4)]' : 'bg-white/5 border-white/10 text-slate-500 hover:bg-white/10'}`}>
              {isCritical ? 'X-RAY ACTIVE' : 'X-RAY MODE'}
            </button>
            <button onClick={generatePDF}
"""
code = code.replace('<button onClick={generatePDF}', btn_code.strip())

# 5. Pass isCritical to components
code = code.replace('<GlobalParticles />', '<GlobalParticles isCritical={isCritical} />\n          <ScrollingGrid isCritical={isCritical} />')
code = code.replace('<BioLung3D />', '<BioLung3D isCritical={isCritical} />\n                  <RadarRings isCritical={isCritical} />')

with open('src/App.jsx', 'w', encoding='utf-8') as f:
    f.write(code)

print("Modifications applied.")
