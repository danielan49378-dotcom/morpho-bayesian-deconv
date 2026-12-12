import base64
from pathlib import Path

REPO = Path(r"C:\Users\dduck\Desktop\morpho-bayesian-deconv")
OUT_DIR = REPO / "poster"
OUT_HTML = OUT_DIR / "poster_48x36.html"


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


FIG_HE = b64_png(REPO / "docs" / "real_he_histology_pipeline.png")
FIG3_URI = b64_png(OUT_DIR / "fig3_benchmarks_calibration_ood.png")
FIG4_URI = b64_png(OUT_DIR / "fig4_biological_validation.png")
FIG_PAIRED = b64_png(REPO / "docs" / "paired_slide_wins.png")
FIG_SPATIAL = b64_png(REPO / "results_visium_demo" / "V1_Mouse_Brain_Sagittal_Anterior_spatial_maps.png")

SVG_FIG1 = """
<svg viewBox="0 0 980 310" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;">
  <rect x="0" y="0" width="980" height="310" fill="#FFFFFF" rx="8"/>
  <rect x="14" y="12" width="458" height="286" rx="10" fill="#F4F7FA" stroke="#CBD5E1" stroke-width="2"/>
  <text x="243" y="42" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="#1B365D">Dense Core / Myelin Barrier (Low ε, High τ)</text>
  <text x="243" y="65" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="15.5" fill="#2D3748">High Beer-Lambert chromatin/Eosin OD impeded mRNA flux</text>
  <circle cx="243" cy="158" r="62" fill="#E2E8F0" stroke="#1B365D" stroke-width="3.2"/>
  <g fill="#475569" opacity="0.88">
    <circle cx="220" cy="132" r="9"/><circle cx="245" cy="124" r="9"/><circle cx="270" cy="136" r="9"/>
    <circle cx="206" cy="158" r="9"/><circle cx="233" cy="154" r="9"/><circle cx="260" cy="158" r="9"/>
    <circle cx="282" cy="162" r="8"/><circle cx="220" cy="184" r="9"/><circle cx="247" cy="186" r="9"/>
    <circle cx="272" cy="184" r="8"/><circle cx="234" cy="202" r="8"/><circle cx="258" cy="202" r="8"/>
  </g>
  <g stroke="#64748B" stroke-width="2.4" stroke-linecap="round">
    <line x1="310" y1="158" x2="336" y2="158"/><polyline points="328,152 336,158 328,164" fill="none"/>
    <line x1="176" y1="158" x2="150" y2="158"/><polyline points="158,152 150,158 158,164" fill="none"/>
  </g>
  <rect x="36" y="242" width="414" height="44" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="243" y="269" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="15.5" font-weight="600" fill="#1B365D">Nuclear mRNAs stayed local; uniform scrubbing added noise</text>

  <rect x="508" y="12" width="458" height="286" rx="10" fill="#F4F7FA" stroke="#CBD5E1" stroke-width="2"/>
  <text x="737" y="42" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="21" font-weight="700" fill="#1B365D">Porous Margin &amp; 5xFAD Plaque (Open Sink)</text>
  <text x="737" y="65" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="15.5" fill="#2D3748">Porous ECM &amp; cytosolic mRNAs (1.45×) bled 70 μm onto glass</text>
  <circle cx="652" cy="158" r="60" fill="#EBF2FA" stroke="#1B365D" stroke-width="3.2"/>
  <circle cx="652" cy="158" r="22" fill="#CBD5E1" stroke="#1B365D" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="652" y="163" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#1B365D">Plaque</text>
  <g fill="#475569" opacity="0.88">
    <circle cx="622" cy="132" r="8"/><circle cx="682" cy="132" r="8"/>
    <circle cx="620" cy="184" r="8"/><circle cx="684" cy="186" r="8"/>
  </g>
  <circle cx="868" cy="158" r="50" fill="#FFFFFF" stroke="#64748B" stroke-width="2.4" stroke-dasharray="6,4"/>
  <text x="868" y="154" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="14.5" font-weight="700" fill="#2D3748">Bare Glass</text>
  <text x="868" y="172" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="13.5" fill="#475569">(1,823 spots)</text>
  <g stroke="#1B365D" stroke-width="3.8" stroke-linecap="round">
    <line x1="718" y1="144" x2="808" y2="144"/><polyline points="796,136 808,144 796,152" fill="none"/>
    <line x1="718" y1="172" x2="808" y2="172"/><polyline points="796,164 808,172 796,180" fill="none"/>
    <line x1="586" y1="158" x2="536" y2="158"/><polyline points="548,150 536,158 548,166" fill="none"/>
  </g>
  <rect x="530" y="242" width="414" height="44" rx="6" fill="#FFFFFF" stroke="#1B365D" stroke-width="1.8"/>
  <text x="737" y="269" text-anchor="middle" font-family="Inter, Helvetica Neue, Arial, sans-serif" font-size="13.8" font-weight="700" fill="#1B365D">Open-boundary flux recovered 34.24M glass UMIs across 21 slides</text>
</svg>
"""

SVG_FIG2 = """
<svg viewBox="0 0 1120 246" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;">
  <rect x="0" y="0" width="1120" height="246" fill="#F4F7FA" rx="10"/>
  <rect x="14" y="12" width="246" height="222" rx="10" fill="#FFFFFF" stroke="#1B365D" stroke-width="2.5"/>
  <rect x="14" y="12" width="246" height="44" rx="10" fill="#1B365D"/>
  <text x="137" y="40" text-anchor="middle" font-family="Inter, Arial" font-size="17.5" font-weight="700" fill="#FFFFFF">1. STAIN BIOPHYSICS</text>
  <text x="137" y="82" text-anchor="middle" font-family="Inter, Arial" font-size="15.5" font-weight="700" fill="#1B365D">Beer-Lambert H&amp;E OD</text>
  <text x="137" y="106" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Porosity ε &amp; Eosin tensor J</text>
  <line x1="36" y1="124" x2="238" y2="124" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="137" y="150" text-anchor="middle" font-family="Inter, Arial" font-size="15.5" font-weight="700" fill="#1B365D">35+ Real Slides + Xenium</text>
  <text x="137" y="174" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">11,927 glass + 14-slide 5xFAD</text>
  <text x="137" y="196" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">+ 278,555 Xenium single cells</text>

  <line x1="266" y1="123" x2="292" y2="123" stroke="#1B365D" stroke-width="4"/>
  <polygon points="300,123 288,114 288,132" fill="#1B365D"/>

  <rect x="304" y="12" width="246" height="222" rx="10" fill="#FFFFFF" stroke="#1B365D" stroke-width="2.5"/>
  <rect x="304" y="12" width="246" height="44" rx="10" fill="#1B365D"/>
  <text x="427" y="40" text-anchor="middle" font-family="Inter, Arial" font-size="17.5" font-weight="700" fill="#FFFFFF">2. O(|E|) SPARSE VI</text>
  <text x="427" y="82" text-anchor="middle" font-family="Inter, Arial" font-size="15.5" font-weight="700" fill="#1B365D">Empirical Bayes Stage 1</text>
  <text x="427" y="106" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Platform bias &amp; NB α cache</text>
  <text x="427" y="130" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Cytometry confusion matrix</text>
  <text x="427" y="154" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Zero O(N²) dense matrices</text>
  <rect x="322" y="172" width="210" height="46" rx="6" fill="#F4F7FA" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="427" y="200" text-anchor="middle" font-family="Inter, Arial" font-size="14" font-weight="700" fill="#1B365D">100k HD bins: 24.1 s, 736 MB</text>

  <line x1="556" y1="123" x2="582" y2="123" stroke="#1B365D" stroke-width="4"/>
  <polygon points="590,123 578,114 578,132" fill="#1B365D"/>

  <rect x="594" y="12" width="246" height="222" rx="10" fill="#FFFFFF" stroke="#1B365D" stroke-width="2.5"/>
  <rect x="594" y="12" width="246" height="44" rx="10" fill="#1B365D"/>
  <text x="717" y="40" text-anchor="middle" font-family="Inter, Arial" font-size="17.5" font-weight="700" fill="#FFFFFF">3. FICKIAN UNMIXING</text>
  <text x="717" y="82" text-anchor="middle" font-family="Inter, Arial" font-size="15.5" font-weight="700" fill="#1B365D">Open-Boundary Sink</text>
  <text x="717" y="106" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Column-stochastic tissue+glass</text>
  <text x="717" y="130" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Gene mobility d_g (1.45× cyto)</text>
  <text x="717" y="154" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Zero-shot cross-slide physics</text>
  <rect x="612" y="172" width="210" height="46" rx="6" fill="#F4F7FA" stroke="#CBD5E1" stroke-width="1.5"/>
  <text x="717" y="200" text-anchor="middle" font-family="Inter, Arial" font-size="14" font-weight="700" fill="#1B365D">De-bled X_somatic &amp; SPIS QC</text>

  <line x1="846" y1="123" x2="872" y2="123" stroke="#1B365D" stroke-width="4"/>
  <polygon points="880,123 868,114 868,132" fill="#1B365D"/>

  <rect x="884" y="12" width="222" height="222" rx="10" fill="#FFFFFF" stroke="#1B365D" stroke-width="2.5"/>
  <rect x="884" y="12" width="222" height="44" rx="10" fill="#1B365D"/>
  <text x="995" y="40" text-anchor="middle" font-family="Inter, Arial" font-size="17.5" font-weight="700" fill="#FFFFFF">4. SANDWICH &amp; LFSR</text>
  <text x="995" y="82" text-anchor="middle" font-family="Inter, Arial" font-size="15.5" font-weight="700" fill="#1B365D">Spatial Uncertainty</text>
  <text x="995" y="106" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Float64 HC1 Fisher sandwich</text>
  <text x="995" y="130" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Neumann neighbor coupling</text>
  <text x="995" y="154" text-anchor="middle" font-family="Inter, Arial" font-size="14.5" fill="#2D3748">Local False Sign Rate (lfsr)</text>
  <rect x="900" y="172" width="190" height="46" rx="6" fill="#F4F7FA" stroke="#1B365D" stroke-width="1.5"/>
  <text x="995" y="200" text-anchor="middle" font-family="Inter, Arial" font-size="14" font-weight="700" fill="#1B365D">1.0 s/slide infer on 1 CPU</text>
</svg>
"""

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>RCSEF / ISEF Senior Division Research Poster (48in x 36in) — morpho-deconv v5.0.0</title>
<style>
  @page {{ size: 48in 36in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 48in; height: 36in; background: #FFFFFF;
    font-family: 'Inter', 'Helvetica Neue', 'Segoe UI', Arial, sans-serif;
    color: #2D3748; overflow: hidden;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .poster {{ position: relative; width: 48in; height: 36in; background: #FFFFFF; display: flex; flex-direction: column; }}
  .fold-line {{ position: absolute; top: 0; bottom: 0; width: 0; border-left: 1.5pt dashed #CBD5E1; pointer-events: none; z-index: 50; }}
  .fold-left {{ left: 12in; }}
  .fold-right {{ left: 36in; }}

  .header {{
    width: 48in; padding: 0.34in 0.80in 0.26in 0.80in;
    border-bottom: 4pt solid #1B365D; background: #FFFFFF; text-align: center;
  }}
  .header h1 {{
    font-size: 52pt; font-weight: 800; color: #1B365D;
    letter-spacing: -0.5pt; line-height: 1.07; margin-bottom: 0.08in;
  }}
  .header .subtitle {{ font-size: 23.5pt; font-weight: 500; color: #2D3748; line-height: 1.14; }}

  .panels {{ display: flex; flex: 1; width: 48in; }}
  .panel {{ padding: 0.30in 0.52in 0.30in 0.52in; display: flex; flex-direction: column; justify-content: space-between; }}
  .panel-left {{ width: 12in; }}
  .panel-center {{ width: 24in; padding-left: 0.62in; padding-right: 0.62in; }}
  .panel-right {{ width: 12in; }}

  .section {{ margin-bottom: 0.12in; }}
  .section:last-child {{ margin-bottom: 0; }}
  .sec-title {{
    font-size: 32pt; font-weight: 800; color: #1B365D;
    border-bottom: 2pt solid #1B365D; padding-bottom: 0.04in; margin-bottom: 0.10in; line-height: 1.05;
  }}

  ul.main-list {{ list-style: none; padding-left: 0; }}
  ul.main-list > li {{ font-size: 22.5pt; line-height: 1.25; color: #1A202C; margin-bottom: 0.12in; text-wrap: pretty; }}
  ul.main-list > li:last-child {{ margin-bottom: 0.04in; }}
  .main-head {{ font-weight: 700; color: #1B365D; display: block; margin-bottom: 0.04in; }}
  .apa-cite {{ font-size: 12pt; line-height: 1.26; color: #000000; display: block; margin-bottom: 0.05in; font-weight: 600; text-wrap: pretty; }}
  .plain-url {{ color: #000000; text-decoration: none; font-weight: 400; }}
  ul.sub-list {{ list-style: none; padding-left: 0.24in; margin-top: 0.03in; }}
  ul.sub-list > li {{
    position: relative; font-size: 19.6pt; font-weight: 400; color: #2D3748;
    line-height: 1.27; margin-bottom: 0.08in; text-wrap: pretty;
  }}
  ul.sub-list > li::before {{ content: "▪"; position: absolute; left: -0.18in; color: #1B365D; font-size: 13.5pt; top: 0.03in; }}
  ul.sub-list > li:last-child {{ margin-bottom: 0.06in; }}
  strong {{ color: #1A202C; font-weight: 700; }}
  em.just {{ color: #2D3748; font-style: italic; }}

  .glossary-box {{
    background: #F4F7FA; border-left: 3.5pt solid #1B365D; border-radius: 0 7px 7px 0;
    padding: 0.10in 0.14in; font-size: 15.2pt; line-height: 1.24; color: #1A202C; margin-top: 0.06in;
  }}

  .fig-box {{ background: #F4F7FA; border-radius: 10px; padding: 0.11in 0.13in; margin-top: 0.08in; }}
  .fig-box img {{ width: 100%; height: auto; display: block; background: #FFFFFF; border-radius: 6px; }}
  .fig-caption {{ font-size: 11.8pt; line-height: 1.24; color: #000000; margin-top: 0.055in; text-wrap: pretty; }}
  .fig-caption strong {{ color: #000000; }}

  .tbl-wrap {{ margin: 0; }}
  .tbl-title {{ font-size: 14.5pt; font-weight: 700; color: #1B365D; margin-bottom: 0.05in; }}
  table.acad {{
    width: 100%; border-collapse: collapse; font-size: 15.5pt; color: #1A202C;
    border-top: 2pt solid #1B365D; border-bottom: 2pt solid #1B365D;
  }}
  table.acad th {{ text-align: left; padding: 0.065in 0.09in; font-weight: 700; color: #1B365D; border-bottom: 1.2pt solid #1B365D; }}
  table.acad td {{ padding: 0.06in 0.09in; }}
  table.acad tr.ours {{ background: #F4F7FA; font-weight: 700; color: #1B365D; }}

  .eq-block {{
    background: #F4F7FA; border-left: 4pt solid #1B365D; border-radius: 0 8px 8px 0;
    padding: 0.10in 0.16in; margin-top: 0.07in; font-family: Georgia, 'Times New Roman', serif;
  }}
  .eq-title {{ font-family: 'Inter', Arial, sans-serif; font-size: 16.5pt; font-weight: 700; color: #1B365D; margin-bottom: 0.04in; }}
  .eq-row {{ font-size: 15.2pt; line-height: 1.28; color: #1A202C; margin-bottom: 0.03in; }}
  .eq-row:last-child {{ margin-bottom: 0; }}
  .eq-def {{ font-family: 'Inter', Arial, sans-serif; font-size: 13.8pt; color: #2D3748; }}

  .methods-grid {{ display: grid; grid-template-columns: 0.96fr 1.04fr; gap: 0.30in; align-items: start; }}
  .results-figs-stack {{ display: flex; flex-direction: column; gap: 0.16in; margin-bottom: 0.16in; }}
  .results-figs-stack .fig-box {{ margin-top: 0; padding: 0.11in 0.14in; }}
  .results-figs-stack .fig-box img {{ max-height: 5.95in; object-fit: contain; }}
  .results-bottom-grid {{ display: grid; grid-template-columns: 1.15fr 1fr 1fr; gap: 0.26in; align-items: start; }}
</style>
</head>
<body>
<div class="poster">
  <div class="fold-line fold-left"></div>
  <div class="fold-line fold-right"></div>

  <header class="header">
    <h1>Porous-Media Variational Empirical Bayes Deconvolution &amp; Somatic mRNA<br>De-bleeding Across 21-Organ Visium, 100k Visium HD, Xenium &amp; 5xFAD Trials</h1>
    <div class="subtitle">Beer-Lambert H&amp;E Porosity/Tortuosity, Open-Boundary Bare-Glass Flux Conservation, Subcellular Transcript Mobility &amp; Spatial Sandwich Uncertainty</div>
  </header>

  <div class="panels">
    <!-- LEFT COLUMN (12in) -->
    <section class="panel panel-left">
      <div class="section">
        <h2 class="sec-title">Introduction / Background</h2>
        <ul class="main-list">
          <li>
            <span class="main-head">Porous-Media mRNA Bleed &amp; Resolution Loss</span>
            <ul class="sub-list">
              <li>Permeabilization released mRNA 65–70 μm sideways across 55 μm Visium spots and ~200 adjacent 8 μm Visium HD bins</li>
              <li>Extracellular porosity, myelin barriers, and cytosolic vs. nuclear mRNA localization drove uneven bleed across borders and plaques</li>
              <li>Uniform or closed-boundary scrubbers distorted dense cores, induced phantom boundary signaling, and crashed on 100k-bin HD grids</li>
            </ul>
          </li>
        </ul>
        <div class="glossary-box">
          <strong>Key Acronyms &amp; Terms:</strong> <strong>OD</strong> = Beer-Lambert optical density; <strong>ε, τ</strong> = H&amp;E free-space porosity &amp; fiber tortuosity; <strong>d<sub>g</sub></strong> = gene diffusivity; <strong>SPIS</strong> = Slide Permeabilization Integrity Score (0–100); <strong>lfsr</strong> = local false sign rate; <strong>DAM / PIG</strong> = plaque microglia / plaque-induced genes.
        </div>
        <div class="fig-box">
          {SVG_FIG1}
          <div class="fig-caption"><strong>Figure 1.</strong> Anisotropic porous-media mRNA diffusion across dense myelin barriers versus porous margins/plaques onto bare glass. Diagram created by D. An; ref: <span class="plain-url">https://www.10xgenomics.com/products/spatial-gene-expression</span></div>
        </div>
      </div>

      <div class="section">
        <h2 class="sec-title">Review of Literature</h2>
        <ul class="main-list">
          <li>
            <span class="apa-cite">Ni, Z., Prasad, A., Chen, S., Halberg, R. B., Arkin, L. M., Drolet, B. A., Newton, M. A., &amp; Kendziorski, C. (2022). SpotClean adjusts for spot swapping in spatial transcriptomics data. Nature Communications, 13, 2971. <span class="plain-url">https://doi.org/10.1038/s41467-022-30587-y</span></span>
            <ul class="sub-list">
              <li><strong>Limitation:</strong> Applied one isotropic bleed scalar across all genes and tissue morphologies, amplifying interior noise</li>
            </ul>
          </li>
          <li>
            <span class="apa-cite">Cable, D. M., Murray, E., Zou, L. S., Goeva, A., Macosko, E. Z., Chen, F., &amp; Irizarry, R. A. (2022). Robust decomposition of cell type mixtures in spatial transcriptomics. Nature Biotechnology, 40, 517–526. <span class="plain-url">https://doi.org/10.1038/s41587-021-00830-w</span></span>
            <ul class="sub-list">
              <li><strong>Limitation:</strong> Modeled spots independently without H&amp;E stain biophysics, open glass sinks, or de-bled count matrices</li>
            </ul>
          </li>
          <li>
            <span class="apa-cite">Müller, U. K. (2013). Risk of Bayesian inference in misspecified models, and the sandwich covariance matrix. Biometrika, 100(2), 273–288. <span class="plain-url">https://doi.org/10.1093/biomet/ass081</span></span>
            <ul class="sub-list">
              <li><strong>Foundation:</strong> Proved sandwich posteriors restored valid frequentist coverage when likelihoods were misspecified</li>
            </ul>
          </li>
        </ul>
      </div>

      <div class="section">
        <h2 class="sec-title">Problem Statements</h2>
        <ul class="sub-list">
          <li><strong>Problem 1:</strong> Closed-boundary and uniform models ignored Beer-Lambert H&amp;E porosity, myelin tortuosity, open glass loss, and gene mobility d<sub>g</sub></li>
          <li><strong>Problem 2:</strong> Dense O(N²) graphs failed at 100k Visium HD bins, and prior benchmarks lacked Xenium single-cell and real 5xFAD tissue</li>
        </ul>
      </div>

      <div class="section">
        <h2 class="sec-title">Goals</h2>
        <ul class="sub-list">
          <li><strong>Goal 1:</strong> Derived open-boundary Fickian transport, whole-transcriptome somatic count de-bleeding, and clinical SPIS QC from H&amp;E + bare glass</li>
          <li><strong>Goal 2:</strong> Benchmarked against 5 published baselines across 21 pan-organ Visium slides, 14 5xFAD trial sections, 100k HD bins, and 278,555 Xenium cells</li>
        </ul>
      </div>

      <div class="section">
        <h2 class="sec-title">Hypothesis</h2>
        <ul class="sub-list">
          <li><strong>H1:</strong> Beer-Lambert porosity/tortuosity &amp; open glass conservation would beat uniform bleed — <em class="just">even under zero-shot cross-slide transfer</em></li>
          <li><strong>H2:</strong> Cytosolic/synaptic mRNAs and disrupted 5xFAD plaques would diffuse faster — <em class="just">somatic unmixing would cut phantom L–R overlap</em></li>
          <li><strong>H3:</strong> Sparse O(|E|) spatial sandwich posteriors would scale linearly to 100k HD bins while maintaining ~87–88% OOD 90% HPD coverage</li>
        </ul>
      </div>
    </section>

    <!-- CENTER COLUMN (24in) -->
    <section class="panel panel-center">
      <div class="section">
        <h2 class="sec-title">Methodology &amp; Materials</h2>
        <div class="methods-grid">
          <div>
            <ul class="main-list">
              <li>
                <span class="main-head">Stain Biophysics &amp; Open-Boundary Transport</span>
                <ul class="sub-list">
                  <li>H&amp;E intensities were unmixed via Beer-Lambert optical density into Hematoxylin chromatin, Eosin ECM, free-space porosity ε<sub>s</sub>, and Eosin structure tensors J<sub>s</sub></li>
                  <li>Column-stochastic Fickian transport conserved exact mRNA mass across tissue and bare-glass sinks while learning gene diffusivity d<sub>g</sub> via empirical Bayes shrinkage</li>
                  <li>Rao-Blackwell / Richardson-Lucy somatic attribution pulled bled tissue and bare-glass UMIs back to originating somas with zero negative counts or zero-count hallucination</li>
                </ul>
              </li>
              <li>
                <span class="main-head">O(|E|) Fast Solver &amp; Multi-Species Cohort Scale-Up</span>
                <ul class="sub-list">
                  <li>Sparse CSR/COO operators and cached NB lgamma statistics eliminated O(N²) allocations (1.0 s at 3k spots; 24.1 s at 100k Visium HD 8 μm bins on 1 CPU)</li>
                  <li>Benchmarked vs. 5 published baselines (RCTD, Cell2location, Tangram, SpotClean, NNLS) across 12 cohort folds, 16 OOD folds, <strong>278,555 real 10x Xenium cells</strong> (Mouse Brain + Human Breast Cancer), <strong>21 pan-organ Visium slides</strong> (68,054 tissue + 11,927 glass spots), CytAssist Breast, and the complete <strong>14-slide 41-wk 5xFAD therapeutic trial</strong> (30,749 spots; 11/11 tests passing)</li>
                </ul>
              </li>
            </ul>
            <div class="eq-block">
              <div class="eq-title">Governing Biophysical &amp; Statistical Equations</div>
              <div class="eq-row"><strong>1. Porous-Media Kernel:</strong> &nbsp;K<sub>all</sub>(s→j) = softmax(−d<sub>sj</sub>/λ + η<sub>glass</sub>I<sub>glass</sub> + c<sub>ε</sub>Δε<sub>sj</sub> − c<sub>τ</sub>τ<sub>⊥</sub>(s→j) + f<sub>θ</sub>(e<sub>sj</sub>))</div>
              <div class="eq-row"><strong>2. Somatic Attribution:</strong> &nbsp;X̂<sup>som</sup><sub>sg</sub> = μ̂<sup>self</sup><sub>sg</sub> Σ<sub>j∈N(s)</sub> M<sub>js</sub> (X<sub>jg</sub> / μ̂<sub>jg</sub>) &nbsp;<span class="eq-def">— exact tissue + glass UMI conservation</span></div>
              <div class="eq-row"><strong>3. Spatial Sandwich CI:</strong> &nbsp;Σ<sub>SW</sub>(s) = H(s)<sup>−1</sup>(J<sub>HC1</sub>(s) + H<sub>prior</sub>(s))H(s)<sup>−1</sup> + Σ<sub>Neumann</sub>(s)</div>
            </div>
          </div>

          <div>
            <div class="fig-box" style="margin-top:0;">
              {SVG_FIG2}
              <div class="fig-caption"><strong>Figure 2.</strong> Morpho-deconv v5.0 pipeline integrating Beer-Lambert H&amp;E porosity/tortuosity, O(|E|) sparse VI, open-boundary somatic UMI de-bleeding, SPIS QC, and spatial sandwich lfsr. Created by D. An; ref: <span class="plain-url">https://doi.org/10.1093/biomet/ass081</span></div>
            </div>
            <div class="fig-box" style="margin-top:0.10in;">
              <img src="{FIG_HE}" alt="Real 10x Visium H&E Microscopy, Bare-Glass Ring, Nuclear Cytometry, and Bleed Map"/>
              <div class="fig-caption"><strong>Figure 3.</strong> Real 10x Visium mouse brain H&amp;E showing: (A) 2,695 tissue + 591 bare-glass spots; (B) nuclear &amp; porosity contrast (Dense Core 96 vs. Margin 14 nuclei); (C) learned open-boundary bleed β̂. Created by D. An; raw data: <span class="plain-url">https://www.10xgenomics.com/datasets/mouse-brain-section-sagittal-anterior-1-standard-1-1-0</span></div>
            </div>
          </div>
        </div>
      </div>

      <!-- RESULTS (FULL-WIDTH PANORAMIC FIGURES FOR MAXIMUM READABILITY & ZERO WHITE CHASM) -->
      <div class="section">
        <h2 class="sec-title">Results / Discussion / Analysis</h2>
        <div class="results-figs-stack">
          <div class="fig-box">
            <img src="{FIG3_URI}" alt="9-Model 12-Fold LOSO-CV, Dual 278k-Cell Xenium Ground Truth, OOD Sandwich Coverage, and 100k-Bin Visium HD Scaling"/>
            <div class="fig-caption"><strong>Figure 4.</strong> Head-to-head benchmarking, OOD uncertainty calibration &amp; Visium HD scale: (A) 9-model 12-fold LOSO-CV sweep vs. Tangram, NNLS, RCTD, Cell2location, SpotClean, M0, M6a &amp; M6b (12/12 wins, p = 4.88×10<sup>−4</sup>); (B) dual real 10x Xenium single-cell ground truth across 120,525 mouse brain + 158,030 human breast cancer cells (278,555 total); (C) 86.5%–88.0% empirical 90% OOD HPD coverage and 414× RAM reduction up to 100,000 Visium HD 8 μm bins (24.1 s, 736.5 MB RAM). Charts created by D. An.</div>
          </div>
          <div class="fig-box">
            <img src="{FIG4_URI}" alt="21-Slide Pan-Organ Atlas, Cross-Chemistry Fresh-Frozen vs FFPE Mobility Conservation, Serial Replicates, and 14-Slide 5xFAD Trial"/>
            <div class="fig-caption"><strong>Figure 5.</strong> Real-tissue pan-organ &amp; clinical discoveries: (A) 21-slide Space Ranger atlas across 10 organs &amp; 6 human cancers (+7.17% unseen bare-glass bleed r vs. Uniform-Bleed, Wilcoxon p = 0.0103; 34.24M recovered glass UMIs); (B) conserved cytosolic vs. nuclear transcript diffusivity across Fresh-Frozen (1.49×) &amp; FFPE (1.41×) chemistries plus ρ = 0.804 serial replicate reproducibility (p &lt; 5×10<sup>−80</sup>); (C) complete 14-slide 41-wk 5xFAD therapeutic trial (GSE209583, 30,749 spots, KW p = 0.0232). Created by D. An.</div>
          </div>
        </div>

        <div class="results-bottom-grid">
          <div class="tbl-wrap">
            <div class="tbl-title">Table 1. 9-Model Benchmark (12-Fold LOSO &amp; 278k Xenium)</div>
            <table class="acad">
              <thead>
                <tr><th>Model</th><th>Cohort</th><th>Bound.</th><th>Brain Xen</th><th>Breast Xen</th></tr>
              </thead>
              <tbody>
                <tr><td>Ext_Tangram_KL</td><td>0.0274</td><td>0.0331</td><td>0.0568</td><td>0.0638</td></tr>
                <tr><td>Ext_NNLS</td><td>0.0179</td><td>0.0207</td><td>0.0675</td><td>0.0354</td></tr>
                <tr><td>Ext_RCTD_PoissonLN</td><td>0.0156</td><td>0.0191</td><td>0.0456</td><td>0.0452</td></tr>
                <tr><td>Ext_Cell2loc_NB</td><td>0.0130</td><td>0.0159</td><td>0.0498</td><td>0.0390</td></tr>
                <tr><td>Ext_SpotClean / M0</td><td>0.0127</td><td>0.0140</td><td>0.0491</td><td>0.0340</td></tr>
                <tr><td>Uniform-Bleed (M6b)</td><td>0.0109</td><td>0.0110</td><td>0.0478</td><td>0.0424</td></tr>
                <tr class="ours"><td>Porous-Media (Ours v5)</td><td>0.0105</td><td>0.0107</td><td>0.0477</td><td>0.0424</td></tr>
              </tbody>
            </table>
          </div>

          <div>
            <ul class="main-list">
              <li>
                <span class="main-head">Baseline Sweep &amp; 21-Slide Pan-Organ Proof</span>
                <ul class="sub-list">
                  <li>Won <strong>12/12 cohort folds</strong> against all 8 comparators incl. RCTD (−33.2%), Cell2location (−19.6%), SpotClean (−19.3%), Tangram (−61.8%), NNLS (−41.5%), and Uniform-Bleed (<strong>p = 4.88×10<sup>−4</sup>, q = 5.04×10<sup>−4</sup></strong>); ranked #2 on 120,525 brain Xenium cells despite a 1.58× snRNA→Xenium shift</li>
                  <li>Across <strong>21 real Visium slides</strong> (68,054 tissue + 11,927 glass spots), beat Uniform-Bleed on unseen glass bleed by <strong>+7.17%</strong> (<strong>p = 0.0103</strong>) and up to <strong>+46.7%</strong> in brain, with <strong>zero-shot Anterior physics</strong> beating target-fitted Uniform-Bleed</li>
                </ul>
              </li>
            </ul>
          </div>

          <div>
            <ul class="main-list">
              <li>
                <span class="main-head">Cross-Chemistry Law &amp; 14-Slide 5xFAD Trial</span>
                <ul class="sub-list">
                  <li>Cytosolic/ECM vs. nuclear mRNA diffusivity replicated identically across <strong>Fresh-Frozen (1.49×)</strong> &amp; <strong>FFPE (1.41×)</strong> tissues (p = 0.351) and paired sections (<strong>ρ = 0.804, p &lt; 5×10<sup>−80</sup></strong>; cell-type <strong>r = 0.997–0.999</strong>)</li>
                  <li>On all <strong>14 real 41-wk 5xFAD slides</strong> (30,749 spots; WT n=4, 5xFAD n=4, hNSC n=6), resolved <strong>13,448 lfsr &lt; 0.05 DAM spots</strong>, 3-arm PIG sharpening separation (<strong>KW p = 0.0232</strong>; hNSC vs. 5xFAD <strong>p = 0.0190</strong>), and plaque Δporosity rescue (+1.35% → −0.06%)</li>
                </ul>
              </li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- RIGHT COLUMN (12in) -->
    <section class="panel panel-right">
      <div class="section">
        <h2 class="sec-title">Applications / Implications</h2>
        <ul class="main-list">
          <li>
            <span class="main-head">Drop-In Pan-Organ De-bleeding &amp; Visium HD Scale</span>
            <ul class="sub-list">
              <li>Attributed <strong>34.24 million</strong> bled bare-glass UMIs back to originating somas across 21 pan-organ Space Ranger slides (10 organs, 6 human cancers), exporting Scanpy .h5ad layers that curbed phantom border crosstalk (p ≤ 3.5×10<sup>−20</sup>)</li>
              <li>Deconvolved <strong>100,000 Visium HD (8 μm) bins in 24.1 s</strong> using <strong>736.5 MB RAM</strong> on 1 laptop CPU (414× less memory than 305.2 GB dense O(N²) graphs), removing GPU barriers</li>
            </ul>
          </li>
          <li>
            <span class="main-head">Clinical SPIS QC &amp; Cross-Chemistry Standardization</span>
            <ul class="sub-list">
              <li>Automatically stratified permeabilization integrity across Fresh-Frozen (FF med SPIS = 64.3) &amp; FFPE (70.3), intact CytAssist Breast (85.4) &amp; Cerebellum (91.8) vs. necrotic Human Glioblastoma (63.5 / 54.1 on targeted brain panel) and Kidney (52.4)</li>
            </ul>
          </li>
        </ul>
        <div class="fig-box">
          <img src="{FIG_PAIRED}" alt="12 of 12 Paired Fold Wins Over All 8 Baselines"/>
          <div class="fig-caption"><strong>Figure 6.</strong> Paired fold-level dominance across all 12 held-out LOSO-CV folds over RCTD, No-Bleed, and Uniform-Bleed (12/12 wins vs. all 8 comparators, Wilcoxon p = 4.88×10<sup>−4</sup>, q<sub>FDR</sub> = 5.04×10<sup>−4</sup>). Chart created by D. An.</div>
        </div>
        <div class="fig-box">
          <img src="{FIG_SPATIAL}" alt="Real 10x Visium Mouse Brain Cortical Laminar Cascade, Bleed Map, and Sandwich CI Width"/>
          <div class="fig-caption"><strong>Figure 7.</strong> Unsupervised real 10x Visium cortical cascade (L2/3 → L5 → L6 → Oligo &amp; pial meninges), nuclear density, learned bleed β̂, and OOD-aware sandwich CI width. Created by D. An; atlas ref: <span class="plain-url">https://doi.org/10.1038/s41586-021-03500-8</span></div>
        </div>
      </div>

      <div class="section">
        <h2 class="sec-title">Future Research</h2>
        <ul class="main-list">
          <li>
            <span class="main-head">3D Z-Stack Transport &amp; Same-Slide Xenium+HD</span>
            <ul class="sub-list">
              <li><strong>3D Serial-Section Transport:</strong> Will couple the Beer-Lambert porous-media operator across registered Z-stacked H&amp;E sections to reconstruct 3D amyloid plaque halos and glioblastoma invasion fronts</li>
              <li><strong>Same-Slide Xenium + Visium HD Kinetics:</strong> Will apply consecutive same-section Xenium-then-Visium HD assays on human Alzheimer's brain bank tissue to calibrate pepsin diffusion per transcript RNA-binding complex</li>
            </ul>
          </li>
        </ul>
      </div>

      <div class="section">
        <h2 class="sec-title">Conclusion</h2>
        <ul class="main-list">
          <li>
            <span class="main-head">Biophysics &amp; Linear Scalability</span>
            <ul class="sub-list">
              <li>Derived Beer-Lambert H&amp;E porous-media Fickian unmixing with exact open-boundary glass conservation, scaling in O(|E|) to 100,000 Visium HD bins in 24.1 s on 1 CPU</li>
            </ul>
          </li>
          <li>
            <span class="main-head">Experimental &amp; Translational Proof</span>
            <ul class="sub-list">
              <li>Hypotheses 1–3 were supported: swept 12/12 cohort folds vs. 8 baselines, ranked #2 on 120,525 brain Xenium cells, beat Uniform-Bleed across 21 pan-organ Space Ranger slides (p = 0.0103), uncovered conserved Fresh-Frozen (1.49×) &amp; FFPE (1.41×) transcript diffusivity (ρ = 0.804 replicates), and detected 3-arm therapeutic rescue in 14 real 5xFAD brains (KW p = 0.0232)</li>
            </ul>
          </li>
        </ul>
      </div>
    </section>
  </div>
</div>
</body>
</html>
"""

OUT_HTML.write_text(HTML, encoding="utf-8")
print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024 / 1024:.2f} MB)")
