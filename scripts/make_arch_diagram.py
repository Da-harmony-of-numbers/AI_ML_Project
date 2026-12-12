"""Generate a publication-grade Deep Learning architecture layer diagram for MSTemporalPyramidCNN (Exp 10).

    python scripts/make_arch_diagram.py

Output:
  results/figures/fig0_architecture.png
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "results" / "figures" / "fig0_architecture.png"
TMP_HTML = ROOT / "outputs" / "_arch_diagram.html"

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1580px;
    height: 920px;
    background: #ffffff;
    font-family: "Apple SD Gothic Neo", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    overflow: hidden;
  }
  svg { display: block; width: 1580px; height: 920px; }
</style>
</head>
<body>
<svg viewBox="0 0 1580 920" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="shadow" x="-8%" y="-8%" width="118%" height="122%">
      <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0f172a" flood-opacity="0.10"/>
    </filter>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto">
      <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#334155"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto">
      <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto">
      <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#0d9488"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.8" markerHeight="6.8" orient="auto">
      <path d="M 0 1.2 L 8.5 5 L 0 8.8 z" fill="#ea580c"/>
    </marker>
    <linearGradient id="g-pos" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#dbeafe"/><stop offset="100%" stop-color="#bfdbfe"/>
    </linearGradient>
    <linearGradient id="g-vel" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#e0e7ff"/><stop offset="100%" stop-color="#c7d2fe"/>
    </linearGradient>
    <linearGradient id="g-conv1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#3b82f6"/><stop offset="100%" stop-color="#1d4ed8"/>
    </linearGradient>
    <linearGradient id="g-ms" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#2563eb"/><stop offset="100%" stop-color="#1e40af"/>
    </linearGradient>
    <linearGradient id="g-tpp1" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#14b8a6"/><stop offset="100%" stop-color="#0d9488"/>
    </linearGradient>
    <linearGradient id="g-tpp2a" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#fb923c"/><stop offset="100%" stop-color="#ea580c"/>
    </linearGradient>
    <linearGradient id="g-tpp2b" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#d97706"/>
    </linearGradient>
    <linearGradient id="g-fc" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#6366f1"/><stop offset="100%" stop-color="#4338ca"/>
    </linearGradient>
    <linearGradient id="g-mlp" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#94a3b8"/><stop offset="100%" stop-color="#64748b"/>
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="1580" height="920" fill="#ffffff"/>

  <!-- HEADER -->
  <text x="36" y="42" font-size="19.5" font-weight="800" fill="#0f172a">
    Architecture: MS-TCN + Temporal Pyramid Network (Exp 10) vs. Baseline ActionMLP (Exp 0)
  </text>
  <text x="36" y="66" font-size="13" fill="#475569">
    final-project : motion-cognition inference for touchless media (Clap / Swipe-Left / Swipe-Right)  |  Window: 1.0 s @ 30 Hz (T = 30 frames)
  </text>

  <!-- Legend -->
  <g transform="translate(966, 20)">
    <rect x="0" y="0" width="578" height="44" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
    <rect x="14" y="14" width="15" height="15" rx="3" fill="url(#g-pos)" stroke="#3b82f6" stroke-width="1.2"/>
    <text x="34" y="26" font-size="11" font-weight="600" fill="#334155">Input (Pos+Δp)</text>
    <rect x="132" y="14" width="15" height="15" rx="3" fill="url(#g-conv1)"/>
    <text x="152" y="26" font-size="11" font-weight="600" fill="#334155">Stem / MS-TCN</text>
    <rect x="260" y="14" width="15" height="15" rx="3" fill="url(#g-tpp1)"/>
    <text x="280" y="26" font-size="11" font-weight="600" fill="#334155">TPP Global (1)</text>
    <rect x="382" y="14" width="15" height="15" rx="3" fill="url(#g-tpp2a)"/>
    <text x="402" y="26" font-size="11" font-weight="600" fill="#334155">TPP Split (2)</text>
    <rect x="492" y="14" width="15" height="15" rx="3" fill="url(#g-fc)"/>
    <text x="512" y="26" font-size="11" font-weight="600" fill="#334155">FC Head</text>
  </g>

  <!-- ==================== MAIN CARD: PROPOSED MS-TCN + TPP ==================== -->
  <rect x="32" y="88" width="1516" height="556" rx="14" fill="#fbfdff" stroke="#cbd5e1" stroke-width="1.5"/>
  <rect x="32" y="88" width="1516" height="40" rx="14" fill="#eff6ff"/>
  <rect x="32" y="114" width="1516" height="14" fill="#eff6ff"/>
  <line x1="32" y1="128" x2="1548" y2="128" stroke="#bfdbfe" stroke-width="1.2"/>
  <text x="52" y="114" font-size="14.8" font-weight="800" fill="#1e3a8a">
    A. Proposed Architecture — Multi-Scale Dilated TCN + Temporal Pyramid Pooling (Exp 10, Frozen Final Model)
  </text>
  <rect x="1226" y="96" width="302" height="24" rx="12" fill="#1d4ed8"/>
  <text x="1377" y="112" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">
    Total Parameters: 30,435  (12.8× smaller!)
  </text>

  <!-- 1. INPUT TENSOR (72 x 30) -->
  <g transform="translate(60, 224)">
    <rect x="10" y="-10" width="144" height="220" rx="5" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>
    <rect x="5" y="-5" width="144" height="220" rx="5" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1"/>
    <g filter="url(#shadow)">
      <rect x="0" y="0" width="144" height="110" rx="4" fill="url(#g-pos)" stroke="#2563eb" stroke-width="1.5"/>
      <rect x="0" y="110" width="144" height="110" rx="4" fill="url(#g-vel)" stroke="#4f46e5" stroke-width="1.5"/>
    </g>
    <rect x="116" y="4" width="22" height="212" rx="3" fill="#2563eb" fill-opacity="0.14" stroke="#1d4ed8" stroke-width="1.6" stroke-dasharray="4,3"/>
    <text x="127" y="-16" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">k=5</text>

    <text x="64" y="46" text-anchor="middle" font-size="12" font-weight="800" fill="#1e3a8a">Position (36)</text>
    <text x="64" y="64" text-anchor="middle" font-size="10" fill="#334155">12 upper joints</text>
    <text x="64" y="79" text-anchor="middle" font-size="9.5" fill="#475569">shoulder-yaw norm</text>

    <text x="64" y="156" text-anchor="middle" font-size="12" font-weight="800" fill="#3730a3">Velocity Δp (36)</text>
    <text x="64" y="174" text-anchor="middle" font-size="10" fill="#334155">p(t) − p(t−1)</text>
    <text x="64" y="189" text-anchor="middle" font-size="9.5" fill="#475569">signed Δx direction</text>

    <text x="-12" y="110" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 -12 110)">Channels C = 72</text>
    <text x="72" y="244" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">T = 30 (1.0 s)</text>
    <text x="72" y="272" text-anchor="middle" font-size="12.5" font-weight="800" fill="#0f172a">Input Tensor</text>
    <text x="72" y="290" text-anchor="middle" font-size="11.5" font-family="SF Mono, Menlo, monospace" fill="#2563eb">(B, 72, 30)</text>
  </g>

  <!-- Arrow Input -> Stem -->
  <g transform="translate(216, 334)">
    <line x1="0" y1="0" x2="48" y2="0" stroke="#334155" stroke-width="2.2" marker-end="url(#arr-dark)"/>
    <text x="24" y="-22" text-anchor="middle" font-size="10.5" font-weight="800" fill="#1d4ed8">Conv1d</text>
    <text x="24" y="-8" text-anchor="middle" font-size="9.5" fill="#475569">72→64, k=5</text>
    <text x="24" y="17" text-anchor="middle" font-size="9.5" fill="#64748b">BN + ReLU</text>
  </g>

  <!-- 2. STEM FEATURE MAP H1 (64 x 30) -->
  <g transform="translate(274, 240)">
    <rect x="10" y="-10" width="124" height="188" rx="6" fill="#93c5fd" stroke="#2563eb" stroke-width="1"/>
    <rect x="5" y="-5" width="124" height="188" rx="6" fill="#60a5fa" stroke="#1d4ed8" stroke-width="1"/>
    <g filter="url(#shadow)">
      <rect x="0" y="0" width="124" height="188" rx="6" fill="url(#g-conv1)" stroke="#1e3a8a" stroke-width="1.5"/>
    </g>
    <text x="62" y="64" text-anchor="middle" font-size="13" font-weight="800" fill="#ffffff">Stem Conv</text>
    <text x="62" y="84" text-anchor="middle" font-size="11" fill="#dbeafe">Feature H₁</text>
    <rect x="14" y="98" width="96" height="22" rx="11" fill="#1e3a8a" fill-opacity="0.58"/>
    <text x="62" y="113" text-anchor="middle" font-size="10.2" font-weight="700" fill="#ffffff">RF = 5f (0.17s)</text>
    <text x="62" y="145" text-anchor="middle" font-size="10" fill="#e0f2fe">23,232 params</text>

    <text x="62" y="222" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Stem Output</text>
    <text x="62" y="240" text-anchor="middle" font-size="11.5" font-family="SF Mono, Menlo, monospace" fill="#2563eb">(B, 64, 30)</text>
  </g>

  <!-- ==================== 3. 4-BRANCH MULTI-SCALE DILATED TCN BLOCK ==================== -->
  <rect x="432" y="152" width="356" height="388" rx="12" fill="#f0f7ff" stroke="#60a5fa" stroke-width="1.6" stroke-dasharray="6,4"/>
  <text x="610" y="174" text-anchor="middle" font-size="13" font-weight="800" fill="#1e3a8a">
    4-Branch Multi-Scale Dilated TCN Block (MS-TCN)
  </text>
  <text x="610" y="191" text-anchor="middle" font-size="10.3" fill="#334155">
    6,624 params (−68% vs. single k=5 conv!)  |  Multi-rate temporal cameras
  </text>

  <!-- Clean orthogonal Residual Skip routed above MS-TCN box (zero text overlap) -->
  <path d="M 336 230 L 336 140 L 816 140 L 816 314" fill="none" stroke="#1d4ed8" stroke-width="2.0" stroke-dasharray="5,3" marker-end="url(#arr-blue)"/>
  <rect x="526" y="131" width="128" height="18" rx="9" fill="#dbeafe" stroke="#60a5fa" stroke-width="1"/>
  <text x="590" y="144" text-anchor="middle" font-size="10" font-weight="700" fill="#1e40af">Residual Skip (+x)</text>

  <!-- Fan-out arrows from Stem to 4 branches -->
  <path d="M 406 334 C 424 334, 424 234, 450 234" fill="none" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>
  <path d="M 406 334 C 424 334, 424 304, 450 304" fill="none" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>
  <path d="M 406 334 C 424 334, 424 374, 450 374" fill="none" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>
  <path d="M 406 334 C 424 334, 424 444, 450 444" fill="none" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <!-- 4 Parallel Branches -->
  <g transform="translate(456, 206)">
    <!-- B1 -->
    <rect x="0" y="0" width="238" height="54" rx="7" fill="url(#g-ms)" filter="url(#shadow)"/>
    <text x="119" y="21" text-anchor="middle" font-size="11.3" font-weight="800" fill="#ffffff">B1: 1×1(64→16) + Conv(k=3, d=1)</text>
    <text x="119" y="39" text-anchor="middle" font-size="10" fill="#dbeafe">RF = 7f (0.23s) · Fast Clap impact peak</text>

    <!-- B2 -->
    <rect x="0" y="70" width="238" height="54" rx="7" fill="url(#g-ms)" filter="url(#shadow)"/>
    <text x="119" y="91" text-anchor="middle" font-size="11.3" font-weight="800" fill="#ffffff">B2: 1×1(64→16) + Conv(k=3, d=2)</text>
    <text x="119" y="109" text-anchor="middle" font-size="10" fill="#dbeafe">RF = 9f (0.30s) · Mid-speed stroke</text>

    <!-- B3 -->
    <rect x="0" y="140" width="238" height="54" rx="7" fill="url(#g-ms)" filter="url(#shadow)"/>
    <text x="119" y="161" text-anchor="middle" font-size="11.3" font-weight="800" fill="#ffffff">B3: 1×1(64→16) + Conv(k=3, d=4)</text>
    <text x="119" y="179" text-anchor="middle" font-size="10" fill="#fef08a">RF = 13f (0.43s) · Broad Swipe trajectory</text>

    <!-- B4 -->
    <rect x="0" y="210" width="238" height="54" rx="7" fill="#334155" filter="url(#shadow)"/>
    <text x="119" y="231" text-anchor="middle" font-size="11.3" font-weight="800" fill="#ffffff">B4: MaxPool1d(k=3) + 1×1(64→16)</text>
    <text x="119" y="249" text-anchor="middle" font-size="10" fill="#e2e8f0">Local peak preservation (16 ch)</text>
  </g>

  <!-- Merge inside MS-TCN: Concat 4x16 -> 64 + BN + (+x) + ReLU -->
  <path d="M 694 234 C 714 234, 714 334, 730 334" fill="none" stroke="#334155" stroke-width="1.6"/>
  <path d="M 694 304 C 714 304, 714 334, 730 334" fill="none" stroke="#334155" stroke-width="1.6"/>
  <path d="M 694 374 C 714 374, 714 334, 730 334" fill="none" stroke="#334155" stroke-width="1.6"/>
  <path d="M 694 444 C 714 444, 714 334, 730 334" fill="none" stroke="#334155" stroke-width="1.6"/>

  <g transform="translate(730, 256)">
    <rect x="0" y="0" width="46" height="156" rx="6" fill="#1e40af" stroke="#1e3a8a" stroke-width="1.4"/>
    <text x="23" y="74" text-anchor="middle" font-size="10.5" font-weight="800" fill="#ffffff" transform="rotate(-90 23 78)">Concat (64) + BN</text>
  </g>

  <!-- Residual Add node (+x) -->
  <circle cx="816" cy="334" r="16" fill="#dbeafe" stroke="#1d4ed8" stroke-width="2"/>
  <text x="816" y="339" text-anchor="middle" font-size="15" font-weight="800" fill="#1e3a8a">+</text>
  <line x1="776" y1="334" x2="798" y2="334" stroke="#334155" stroke-width="2"/>
  <text x="816" y="368" text-anchor="middle" font-size="10" font-weight="700" fill="#1e3a8a">ReLU</text>
  <text x="816" y="384" text-anchor="middle" font-size="10.5" font-family="SF Mono, Menlo, monospace" fill="#2563eb">(B,64,30)</text>

  <!-- ==================== 4. TEMPORAL PYRAMID POOLING (TPP 1+2) ==================== -->
  <rect x="862" y="168" width="292" height="332" rx="12" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6,4"/>
  <text x="1008" y="191" text-anchor="middle" font-size="12.8" font-weight="800" fill="#0f172a">
    Temporal Pyramid Pooling (TPP 1 + 2)
  </text>
  <text x="1008" y="208" text-anchor="middle" font-size="10.2" fill="#475569">
    0 params  |  Preserves start → end directional order
  </text>

  <path d="M 832 334 C 852 334, 852 258, 880 258" fill="none" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>
  <path d="M 832 334 C 852 334, 852 384, 880 384" fill="none" stroke="#ea580c" stroke-width="2.2" marker-end="url(#arr-orange)"/>

  <!-- Level 1 -->
  <g transform="translate(886, 224)">
    <rect x="0" y="0" width="244" height="68" rx="8" fill="url(#g-tpp1)" stroke="#0f766e" stroke-width="1.5" filter="url(#shadow)"/>
    <text x="122" y="25" text-anchor="middle" font-size="12" font-weight="800" fill="#ffffff">Level 1: AdaptiveAvgPool1d(1)</text>
    <text x="122" y="43" text-anchor="middle" font-size="10.5" fill="#ccfbf1">Global 0.0–1.0 s  →  64 dims</text>
    <text x="122" y="59" text-anchor="middle" font-size="9.8" fill="#99f6e4">Periodic symmetric summary (Clap)</text>
  </g>

  <!-- Level 2 -->
  <g transform="translate(886, 326)">
    <text x="122" y="-8" text-anchor="middle" font-size="11.2" font-weight="800" fill="#c2410c">Level 2: AdaptiveAvgPool1d(2) → 128d</text>
    <rect x="0" y="2" width="118" height="84" rx="8" fill="url(#g-tpp2a)" stroke="#9a3412" stroke-width="1.5" filter="url(#shadow)"/>
    <rect x="126" y="2" width="118" height="84" rx="8" fill="url(#g-tpp2b)" stroke="#92400e" stroke-width="1.5" filter="url(#shadow)"/>
    <text x="59" y="28" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">1st Half</text>
    <text x="59" y="46" text-anchor="middle" font-size="10.5" fill="#ffedd5">0.0 – 0.5 s</text>
    <text x="59" y="64" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">64 dims</text>
    <text x="185" y="28" text-anchor="middle" font-size="11.5" font-weight="800" fill="#ffffff">2nd Half</text>
    <text x="185" y="46" text-anchor="middle" font-size="10.5" fill="#fef3c7">0.5 – 1.0 s</text>
    <text x="185" y="64" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ffffff">64 dims</text>
    <text x="122" y="108" text-anchor="middle" font-size="10.2" font-weight="700" fill="#9a3412">Swipe-Left (R→L) vs. Swipe-Right (L→R)</text>
    <text x="122" y="124" text-anchor="middle" font-size="9.5" fill="#64748b">Fixes GAP order blindness (+384 FC params)</text>
  </g>

  <!-- Concat 192 -->
  <path d="M 1130 258 C 1162 258, 1162 316, 1188 316" fill="none" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>
  <path d="M 1130 370 C 1162 370, 1162 354, 1188 354" fill="none" stroke="#ea580c" stroke-width="2" marker-end="url(#arr-orange)"/>

  <g transform="translate(1194, 224)">
    <g filter="url(#shadow)">
      <rect x="0" y="0" width="40" height="72" rx="4" fill="url(#g-tpp1)" stroke="#0f766e" stroke-width="1.3"/>
      <rect x="0" y="74" width="40" height="72" rx="4" fill="url(#g-tpp2a)" stroke="#9a3412" stroke-width="1.3"/>
      <rect x="0" y="148" width="40" height="72" rx="4" fill="url(#g-tpp2b)" stroke="#92400e" stroke-width="1.3"/>
    </g>
    <text x="20" y="40" text-anchor="middle" font-size="10.5" font-weight="800" fill="#ffffff">64</text>
    <text x="20" y="114" text-anchor="middle" font-size="10.5" font-weight="800" fill="#ffffff">64</text>
    <text x="20" y="188" text-anchor="middle" font-size="10.5" font-weight="800" fill="#ffffff">64</text>
    <text x="20" y="244" text-anchor="middle" font-size="12" font-weight="800" fill="#0f172a">Concat</text>
    <text x="20" y="262" text-anchor="middle" font-size="11" font-family="SF Mono, Menlo, monospace" fill="#2563eb">(B,192)</text>
  </g>

  <!-- Arrow Concat -> FC Head -->
  <g transform="translate(1240, 334)">
    <line x1="0" y1="0" x2="50" y2="0" stroke="#334155" stroke-width="2" marker-end="url(#arr-dark)"/>
    <text x="25" y="-12" text-anchor="middle" font-size="10" font-weight="700" fill="#475569">Drop</text>
    <text x="25" y="16" text-anchor="middle" font-size="9.5" fill="#64748b">0.3</text>
  </g>

  <!-- 6. FC HEAD + OUTPUT -->
  <g transform="translate(1296, 240)">
    <rect x="0" y="0" width="84" height="188" rx="8" fill="url(#g-fc)" stroke="#312e81" stroke-width="1.5" filter="url(#shadow)"/>
    <text x="42" y="70" text-anchor="middle" font-size="12.5" font-weight="800" fill="#ffffff">Linear</text>
    <text x="42" y="89" text-anchor="middle" font-size="11" fill="#e0e7ff">192 → 3</text>
    <text x="42" y="112" text-anchor="middle" font-size="10" fill="#c7d2fe">579 params</text>
    <text x="42" y="134" text-anchor="middle" font-size="9.5" fill="#fef08a">LS = 0.05</text>

    <line x1="84" y1="36" x2="118" y2="36" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>
    <line x1="84" y1="94" x2="118" y2="94" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>
    <line x1="84" y1="152" x2="118" y2="152" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

    <g transform="translate(124, 16)">
      <rect x="0" y="0" width="104" height="38" rx="19" fill="#eff6ff" stroke="#257de0" stroke-width="2"/>
      <text x="52" y="24" text-anchor="middle" font-size="11.5" font-weight="800" fill="#1d4ed8">0: Clap</text>
    </g>
    <g transform="translate(124, 75)">
      <rect x="0" y="0" width="104" height="38" rx="19" fill="#fff7ed" stroke="#f47230" stroke-width="2"/>
      <text x="52" y="24" text-anchor="middle" font-size="11.5" font-weight="800" fill="#c2410c">1: Swipe-L</text>
    </g>
    <g transform="translate(124, 134)">
      <rect x="0" y="0" width="104" height="38" rx="19" fill="#ecfdf5" stroke="#00b894" stroke-width="2"/>
      <text x="52" y="24" text-anchor="middle" font-size="11.5" font-weight="800" fill="#047857">2: Swipe-R</text>
    </g>

    <text x="114" y="226" text-anchor="middle" font-size="12" font-weight="800" fill="#0f172a">Output Probabilities</text>
    <text x="114" y="244" text-anchor="middle" font-size="11" font-family="SF Mono, Menlo, monospace" fill="#2563eb">(B, 3)</text>
  </g>

  <!-- Training & Test Strip -->
  <rect x="52" y="590" width="1476" height="38" rx="8" fill="#f1f5f9" stroke="#e2e8f0" stroke-width="1"/>
  <text x="70" y="614" font-size="11.8" font-weight="700" fill="#1e293b">
    Exp 10 Regime &amp; Results:
  </text>
  <text x="236" y="614" font-size="11.6" fill="#334155">
    Mirror + Label Swap (SL↔SR)  ·  CosineAnnealingLR (30 ep)  ·  Label Smoothing (0.05)   |
  </text>
  <text x="802" y="614" font-size="11.6" font-weight="800" fill="#1d4ed8">
    5-Split Person CV Clip 91.0%±3.7% (Overconf 26.1%)  ·  Unseen Test Clip 87.5% (21/24, McNemar p=0.004)
  </text>

  <!-- ==================== BOTTOM CARD: BASELINE ACTIONMLP ==================== -->
  <rect x="32" y="662" width="1516" height="226" rx="14" fill="#fafafa" stroke="#cbd5e1" stroke-width="1.5"/>
  <rect x="32" y="662" width="1516" height="36" rx="14" fill="#f1f5f9"/>
  <rect x="32" y="684" width="1516" height="14" fill="#f1f5f9"/>
  <line x1="32" y1="698" x2="1548" y2="698" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="52" y="686" font-size="14.2" font-weight="800" fill="#334155">
    B. Provided Baseline Comparison — ActionMLP (Exp 0: Raw 33-Joint Flatten MLP)
  </text>
  <rect x="1226" y="668" width="302" height="24" rx="12" fill="#64748b"/>
  <text x="1377" y="684" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">
    Total Parameters: 388,739  (12.8× larger)
  </text>

  <g transform="translate(60, 720)">
    <rect x="0" y="8" width="176" height="84" rx="8" fill="#e2e8f0" stroke="#64748b" stroke-width="1.5"/>
    <text x="88" y="37" text-anchor="middle" font-size="12.2" font-weight="800" fill="#1e293b">Raw 33-Joint Input</text>
    <text x="88" y="56" text-anchor="middle" font-size="11.5" font-family="SF Mono, Menlo, monospace" fill="#475569">(B, 30, 99)</text>
    <text x="88" y="75" text-anchor="middle" font-size="10" fill="#64748b">source fps · incl. lower body</text>
    <line x1="176" y1="50" x2="224" y2="50" stroke="#475569" stroke-width="2" marker-end="url(#arr-dark)"/>

    <rect x="232" y="16" width="136" height="68" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
    <text x="300" y="46" text-anchor="middle" font-size="12.2" font-weight="800" fill="#334155">Flatten</text>
    <text x="300" y="66" text-anchor="middle" font-size="11.5" font-family="SF Mono, Menlo, monospace" fill="#475569">(B, 2970)</text>
    <line x1="368" y1="50" x2="416" y2="50" stroke="#475569" stroke-width="2" marker-end="url(#arr-dark)"/>

    <rect x="424" y="8" width="196" height="84" rx="8" fill="url(#g-mlp)" stroke="#475569" stroke-width="1.5"/>
    <text x="522" y="36" text-anchor="middle" font-size="12.2" font-weight="800" fill="#ffffff">Linear(2970 → 128)</text>
    <text x="522" y="55" text-anchor="middle" font-size="11" fill="#f1f5f9">+ ReLU</text>
    <text x="522" y="75" text-anchor="middle" font-size="11" font-weight="700" fill="#fef08a">380,288 params (97.8%!)</text>
    <line x1="620" y1="50" x2="668" y2="50" stroke="#475569" stroke-width="2" marker-end="url(#arr-dark)"/>

    <rect x="676" y="14" width="154" height="72" rx="8" fill="url(#g-mlp)" stroke="#475569" stroke-width="1.5"/>
    <text x="753" y="41" text-anchor="middle" font-size="12.2" font-weight="800" fill="#ffffff">Linear(128 → 64)</text>
    <text x="753" y="59" text-anchor="middle" font-size="10.5" fill="#e2e8f0">+ ReLU · 8,256 params</text>
    <line x1="830" y1="50" x2="878" y2="50" stroke="#475569" stroke-width="2" marker-end="url(#arr-dark)"/>

    <rect x="886" y="14" width="134" height="72" rx="8" fill="url(#g-mlp)" stroke="#475569" stroke-width="1.5"/>
    <text x="953" y="41" text-anchor="middle" font-size="12.2" font-weight="800" fill="#ffffff">Linear(64 → 3)</text>
    <text x="953" y="59" text-anchor="middle" font-size="10.5" fill="#e2e8f0">195 params</text>

    <rect x="1052" y="2" width="406" height="96" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.4"/>
    <text x="1070" y="25" font-size="12" font-weight="800" fill="#9f1239">Baseline ActionMLP vs. Proposed MS-TCN + TPP:</text>
    <text x="1070" y="46" font-size="11" fill="#334155">• 97.8% weights bound to fixed frame index (no shift equivariance)</text>
    <text x="1070" y="65" font-size="11" fill="#334155">• Fails 100% on right-hand Swipe-Right (0/8) &amp; oblique 35° (40%)</text>
    <text x="1070" y="84" font-size="11" font-weight="700" fill="#9f1239">• Unseen Test: Baseline 50.0% (Win 42.6%) → Proposed 87.5% (Win 83.8%)</text>
  </g>

  <text x="60" y="864" font-size="11.3" fill="#475569">
    Structural Summary: 4-branch MS-TCN (d=1,2,4 + MaxPool + Residual) captures both 0.1s Clap impacts and 0.43s Swipe sweeps with 32% fewer params than single-scale Conv, while TPP(1+2) preserves Swipe order.
  </text>
</svg>
</body>
</html>
"""

TMP_HTML.parent.mkdir(parents=True, exist_ok=True)
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
TMP_HTML.write_text(HTML, encoding="utf-8")

subprocess.run([
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--hide-scrollbars",
    "--window-size=1580,920",
    "--force-device-scale-factor=2",
    f"--screenshot={OUT_PNG}",
    TMP_HTML.as_uri(),
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print(f"Saved 2x high-DPI MS-TCN architecture diagram: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")
