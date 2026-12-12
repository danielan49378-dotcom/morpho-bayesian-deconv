"""Compile the 3 companion v6.0.0 documents (Science Fair Submission, Study Guide, Judge Playbook) to PDF."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
DOCS_DIR = ROOT / "docs"
ART_DIR = Path(r"C:\Users\dduck\.gemini\antigravity\brain\d53e9167-f274-4d30-9afb-9de1e0bfbea2")

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("Chrome/Edge not found for headless PDF compilation.")


def load_svg(name: str) -> str:
    txt = (PAPER_DIR / "equations" / name).read_text(encoding="utf-8")
    idx = txt.find("<svg")
    return txt[idx:] if idx >= 0 else txt


def fig_uri(name: str) -> str:
    return (PAPER_DIR / "figures" / name).resolve().as_uri()


BASE_CSS = """
  * { box-sizing: border-box; }
  body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10.2pt;
    line-height: 1.42;
    color: #000000;
    margin: 0;
    padding: 0;
  }
  .header-block {
    border-bottom: 1.5px solid #000000;
    padding-bottom: 8px;
    margin-bottom: 12px;
  }
  h1.title {
    font-family: 'Times New Roman', Times, serif;
    font-size: 16.5pt;
    line-height: 1.22;
    color: #000000;
    margin: 0 0 4px 0;
    font-weight: 700;
  }
  .meta { font-size: 9.5pt; color: #000000; }
  .meta strong { color: #000000; }
  h1.sec {
    font-family: 'Times New Roman', Times, serif;
    font-size: 12.6pt;
    color: #000000;
    border-bottom: 1px solid #000000;
    padding-bottom: 2px;
    margin: 13px 0 6px 0;
    break-after: avoid;
  }
  h2.subsec {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10.8pt;
    color: #000000;
    margin: 9px 0 4px 0;
    break-after: avoid;
  }
  p { margin: 0 0 6px 0; text-align: justify; }
  ul, ol { margin: 3px 0 7px 18px; padding: 0; }
  li { margin-bottom: 3px; text-align: justify; }
  code {
    font-family: 'Times New Roman', Times, serif;
    font-size: 9.8pt;
    background: transparent;
    color: #000000;
    padding: 0;
  }
  .box-blue, .box-green {
    background: #FFFFFF;
    border-left: 2px solid #000000;
    padding: 6px 10px;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }
  .eq-box {
    background: #FFFFFF;
    border: none;
    padding: 4px 8px;
    margin: 6px auto 8px auto;
    text-align: center;
    break-inside: avoid;
    position: relative;
  }
  .eq-box svg { max-width: 95%; height: auto; display: block; margin: 0 auto; }
  figure {
    margin: 8px 0 10px 0;
    text-align: center;
    break-inside: avoid;
  }
  figure img { max-width: 100%; height: auto; border: none; }
  figcaption {
    font-family: 'Times New Roman', Times, serif;
    font-size: 8.8pt;
    line-height: 1.3;
    color: #000000;
    text-align: left;
    margin-top: 3px;
  }
  figcaption strong { color: #000000; }
  .table-wrap { margin: 7px 0 9px 0; break-inside: avoid; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Times New Roman', Times, serif;
    font-size: 8.6pt;
    color: #000000;
    border-top: 1.5px solid #000000;
    border-bottom: 1.5px solid #000000;
  }
  th { background: #FFFFFF; color: #000000; font-weight: 700; padding: 4px 5px; text-align: left; border-bottom: 1px solid #000000; }
  th code { background: transparent; color: #000000; }
  td { padding: 3.5px 5px; border-bottom: 0.5px solid #000000; text-align: left; vertical-align: top; color: #000000; }
  tr.win-row { background: #FFFFFF; font-weight: 700; }
  .qa-card {
    border: 1px solid #000000;
    padding: 6px 10px;
    margin: 6px 0;
    break-inside: avoid;
    color: #000000;
  }
  .qa-q { font-weight: 700; color: #000000; margin-bottom: 3px; }
"""


def wrap_doc(doc_title: str, header_title: str, subtitle: str, body_html: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{doc_title}</title>
<style>
  @page {{
    size: letter;
    margin: 0.65in 0.68in 0.68in 0.68in;
    @top-left {{ content: ""; }}
    @top-center {{ content: "{doc_title}"; font-family: 'Times New Roman', Times, serif; font-size: 8.5pt; color: #000000; }}
    @top-right {{ content: ""; }}
    @bottom-center {{ content: "Page " counter(page) " of " counter(pages); font-family: 'Times New Roman', Times, serif; font-size: 8.5pt; color: #000000; }}
  }}
  {BASE_CSS}
</style>
</head>
<body>
<div class="header-block">
  <h1 class="title">{header_title}</h1>
  <div class="meta">{subtitle}</div>
</div>
{body_html}
</body>
</html>"""


def build_science_fair_html() -> str:
    abstract_text = (
        "Spatial transcriptomics (10x Visium) measures gene expression across tissue spots paired with H&amp;E histology, "
        "but tissue permeabilization causes mRNA to leak sideways into neighboring spots and onto surrounding bare glass. "
        "This bleed blurs Alzheimer&rsquo;s amyloid-&beta; plaque niches and tumor&ndash;stroma borders in breast cancer. "
        "Standard deconvolution tools treat each spot as closed with zero export, while uniform spot cleaners add noise inside "
        "uniform regions. I built morpho-deconv (v6.0.0), a sparse-matrix Variational Empirical Bayes model that uses H&amp;E nuclear "
        "density, Beer&ndash;Lambert optical porosity, and bare-glass border spots to infer cell-type proportions, recover diffused "
        "mRNA back to its source spots, and compute calibrated 90% credible intervals using a float64 M&uuml;ller (2013) HC1 sandwich "
        "covariance. Across 12 held-out simulation folds, morpho-deconv had the lowest error against all eight competing methods "
        "(MAE = 0.0105; Wilcoxon p = 4.88e-4) and won all four out-of-distribution stress tests. Across 21 bare-glass Space Ranger "
        "slides (68,054 tissue and 11,927 glass spots; 34.24M recovered glass UMIs), tissue-conditioned diffusion beat a uniform "
        "kernel by +7.17% on unseen glass spots (p = 0.0103) and isolated higher cytoplasmic diffusivity d_g (partial &rho; = +0.3911, "
        "p = 8.14e-4) where raw glass/tissue ratios fail. On Human Breast Cancer Visium, de-bleeding cut false SPP1&ndash;CD44 "
        "crosstalk by up to 6.35%, sharpened CD274&ndash;PDCD1 enrichment (3.92x to 4.35x), raised marker PeakContrast across 69 "
        "evaluations (p = 5.21e-13), uncovered mislabeled controls in 14 GSE209583 5xFAD slides, transferred across 278,555 Xenium "
        "cells, and scaled to 100,000 Visium HD bins in 24.09 s and 736.5 MB RAM."
    )
    wc = len(abstract_text.replace("&amp;", "&").replace("&ndash;", "-").replace("&rsquo;", "'").split())
    eq1 = load_svg("eq1_diffusion.svg")
    eq3 = load_svg("eq3_eb_gates.svg")
    eq4 = load_svg("eq4_hc1_sandwich.svg")

    body = f"""
<h1 class="sec">1. Official ISEF Abstract ({wc} Words &mdash; &le;250-Word Compliant)</h1>
<div class="box-blue">
  <p>{abstract_text}</p>
</div>

<h1 class="sec">2. Problem, Engineering Goal &amp; Hypotheses</h1>
<p><strong>Biological Problem:</strong> During Visium tissue permeabilization, mRNA molecules diffuse laterally into neighboring capture spots and onto surrounding bare glass. In 5xFAD Alzheimer&rsquo;s brain and invasive breast tumors, this diffusion blurs sharp disease niches and creates false ligand&ndash;receptor (L&ndash;R) interactions along tissue borders.</p>
<p><strong>Engineering Goal:</strong> Build an open-source, sparse-memory solver (<code>morpho-deconv</code> v6.0.0) that learns lateral diffusion directly from H&amp;E histology and bare-glass spots, recovers diffused UMI counts back to their source spots (<code>counts_debled</code>), outputs calibrated credible intervals without manual scaling factors, and generates automated slide quality-control reports (SPIS).</p>
<ul>
  <li><strong>H1 (Open-Boundary Physics):</strong> Conditioning lateral bleed &beta;<sub>i</sub> and directional weights K<sub>ij</sub> on Beer&ndash;Lambert H&amp;E porosity and edge contrast will outperform closed-compartment solvers (RCTD, Cell2location, Tangram, NNLS) and uniform spot cleaners (SpotClean) on held-out accuracy and bare-glass UMI prediction.</li>
  <li><strong>H2 (Confounder-Controlled Transport):</strong> Raw bare-glass/tissue UMI ratios are confounded by gene expression level and spatial clustering (Moran&rsquo;s I), whereas inverse-solved diffusivity <em>d<sub>g</sub></em> will preserve true cytoplasmic vs. nuclear physical differences.</li>
  <li><strong>H3 (Calibrated Uncertainty &amp; Shift Checks):</strong> <code>float64</code> M&uuml;ller (2013) HC1 sandwich intervals plus unlabeled marginal checks for platform and organ shifts will keep empirical coverage calibrated under stress and Xenium transfer.</li>
</ul>

<h1 class="sec">3. Methods &amp; Architecture</h1>
<p><code>morpho-deconv</code> maps true somatic abundances <em>W</em> to captured abundances <em>W&#771;</em> identically during training and evaluation within radius <em>r</em> = 2.1&times;pitch (210&thinsp;&mu;m), fitting in-tissue Negative Binomial counts together with bare-glass border spots:</p>
<div class="eq-box">{eq1}</div>
<p>Two automatic checks computed only from unlabeled slide marginals adapt gene biases under large platform shifts (Gate A) and scale down training-organ image priors under large composition shifts (Gate B). Both stay inactive on matched Mouse Brain LOSO folds (<em>s</em><sub>plat</sub> = 0.421 &lt; 0.85, &Delta;<sub>strata</sub> = 0.0793 &lt; 0.30):</p>
<div class="eq-box">{eq3}</div>
<p>Uncertainty intervals come from a <code>float64</code> M&uuml;ller (2013) HC1 Bayesian sandwich covariance over (<em>u<sub>s</sub></em>, <em>v<sub>s</sub></em>):</p>
<div class="eq-box">{eq4}</div>
<figure>
  <img src="{fig_uri('fig1_architecture.png')}" alt="Architecture" style="width:94%;" />
  <figcaption><strong>Figure 1. Pipeline Overview.</strong> Sparse-COO PyTorch implementation (<code>learned.py</code>, <code>debleed.py</code>, <code>vision.py</code>) verified by 13/13 automated <code>pytest</code> checks.</figcaption>
</figure>

<h1 class="sec">4. Simulation Results &amp; Component Ablations</h1>
<p>Across <em>n</em> = 12 held-out Leave-One-Slide-Out folds (3 seeds &times; 4 slides), <code>M6_Learned_MorphoKernel</code> had the lowest error in all 12 folds against all eight comparators (<code>MAE_27 = 0.0105</code> vs. NNLS 0.0179, Tangram 0.0274, RCTD 0.0156, Cell2location 0.0130, SpotClean 0.0130, M0 0.0127, M6a 0.0117, M6b 0.0109; exact Wilcoxon <em>p</em> = 4.88&times;10<sup>&minus;4</sup>, <em>q</em><sub>FDR</sub> = 5.04&times;10<sup>&minus;4</sup>). Ablating spatial bleed variation across 6 real Visium slides dropped unseen glass prediction by &minus;0.0668 (0.4445 &rarr; 0.3776), and closing the boundary dropped it to 0.0000. Across 4 OOD stress tests, M6 won all 4 regimes with 86.5%&ndash;88.0% 90% HPD coverage.</p>
<figure>
  <img src="{fig_uri('fig2_loso_ablation_ood.png')}" alt="LOSO Ablation OOD" />
  <figcaption><strong>Figure 2.</strong> (A) 9-model LOSO-CV accuracy. (B) Real-slide component ablations. (C) 4-regime OOD stress &amp; HC1 coverage.</figcaption>
</figure>

<h1 class="sec">5. Real-Tissue Validation &amp; Engineering Scale</h1>
<div class="table-wrap">
  <table>
    <thead><tr><th>Experiment</th><th>Dataset / Scale</th><th>Key Verified Finding</th></tr></thead>
    <tbody>
      <tr class="win-row"><td>Pan-Organ 21-Slide Atlas</td><td>68,054 tissue + 11,927 glass spots (34.24M glass UMIs)</td><td>M6 beat isotropic M6b by +7.17% on unseen glass (<em>p</em> = 0.0103); FF vs FFPE parity (1.49&times; vs 1.41&times;, <em>p</em> = 0.351); serial <em>d<sub>g</sub></em> &rho; = 0.804</td></tr>
      <tr><td>Confounder-Controlled Mobility Law</td><td>20 bare-glass slides (<em>n</em>=1,030 raw; <em>n</em>=70 <em>d<sub>g</sub></em>)</td><td>Raw glass/tissue ratios collapse controlling for abundance &amp; Moran&rsquo;s I (&rho; = 0.031, <em>p</em> = 0.316); inverse <em>d<sub>g</sub></em> keeps &rho; = +0.3911 (<em>p</em> = 8.14e-4)</td></tr>
      <tr><td>17-Type Human Breast Visium</td><td>3 bare-glass slides + 3 Brain slides (<em>n</em>=69 markers)</td><td>0.6531 unseen glass <em>r</em> (+18.8% vs M6b); cuts false <em>SPP1&ndash;CD44</em> &minus;6.35%; sharpens <em>CD274&ndash;PDCD1</em> 4.35&times;; PeakContrast <em>p</em> = 5.21e-13</td></tr>
      <tr><td><code>GSE209583</code> 14-Slide 5xFAD Audit</td><td>14 mouse brain sections (<em>n</em>=7 mice)</td><td>Found mislabeled controls <code>GSM6380084/85</code> (36.8%&ndash;38.1% <em>Cst7</em><sup>+</sup>) &amp; 4/6 shallow hNSC slides (&lt;1k UMI); 5xFAD vs WT DAM <em>p</em> = 0.0230</td></tr>
      <tr><td>Dual Xenium + Visium HD + QC</td><td>278,555 Xenium cells; 100k HD bins; 4 QC slides</td><td>Mouse Brain Xenium 0.0481 MAE; Breast Xenium 0.0423 MAE; 100k bins in 24.09&thinsp;s &amp; 736.5&thinsp;MB (414&times; RAM cut); SPIS QC A/B/C</td></tr>
    </tbody>
  </table>
</div>
<figure>
  <img src="{fig_uri('fig4_pan_organ_mobility_law.png')}" alt="Atlas and Mobility Law" />
  <figcaption><strong>Figure 3.</strong> 21-slide pan-organ atlas, confounder-controlled diffusivity law, and serial replicate reproducibility.</figcaption>
</figure>
<figure>
  <img src="{fig_uri('fig6_breast_downstream_biology.png')}" alt="Breast Cancer Downstream" />
  <figcaption><strong>Figure 4.</strong> 17-type Human Breast Cancer Visium benchmark, tumor&ndash;stroma L&ndash;R de-bleeding, and PeakContrast sharpening.</figcaption>
</figure>
<figure>
  <img src="{fig_uri('fig7_5xfad_xenium_hd_qc.png')}" alt="5xFAD Xenium HD" />
  <figcaption><strong>Figure 5.</strong> <code>GSE209583</code> raw-count check, Dual Xenium cross-platform MAE, and 100k-bin Visium HD scaling.</figcaption>
</figure>

<h1 class="sec">6. ISEF Safety, Ethics &amp; Reproducibility Statement</h1>
<div class="box-green">
  <p><strong>No Wet-Lab or Biohazard Risk:</strong> All experiments use strictly de-identified, publicly available datasets (10x Genomics Space Ranger public datasets, Allen Institute / BICCN MOp snRNA-seq, GEO <code>GSE209583</code>, and 10x Xenium). No live animals, human tissue handling, or wet-lab reagents were used. All code and 13/13 passing <code>pytest</code> checks are released under an MIT license.</p>
</div>
"""
    return wrap_doc(
        "morpho-deconv v6.0.0 — Science Fair Submission",
        "Science Fair Submission Package: Histology-Guided Spatial Deconvolution &amp; De-bleeding",
        "<strong>Daniel An</strong> &nbsp;&bull;&nbsp; <code>morpho-deconv</code> v6.0.0 &nbsp;&bull;&nbsp; December 2026 &nbsp;&bull;&nbsp; ISEF Computational Biology &amp; Bioinformatics",
        body,
    )


def build_study_guide_html() -> str:
    eq1 = load_svg("eq1_diffusion.svg")
    eq2 = load_svg("eq2_likelihood.svg")
    eq3 = load_svg("eq3_eb_gates.svg")
    eq4 = load_svg("eq4_hc1_sandwich.svg")

    body = f"""
<h1 class="sec">1. Biology &amp; Physical Problem: Why Spatial Spots Bleed</h1>
<p>On 10x Visium arrays (55&thinsp;&mu;m spots, 100&thinsp;&mu;m spacing), tissue is permeabilized so mRNA binds to primers on the glass slide. However, molecules also drift sideways through porous tissue and across tissue borders onto bare glass. In 5xFAD Alzheimer&rsquo;s brain, amyloid-&beta; plaques sit inside porous halos rich in reactive Disease-Associated Microglia (DAM: <em>Cst7</em>, <em>Trem2</em>, <em>Tyrobp</em>) next to dense neurons. In Human Breast Cancer, invasive tumor edges border stromal fibroblasts. Lateral diffusion blurs these boundaries and creates false cell-to-cell signaling.</p>

<h1 class="sec">2. Computer Vision &amp; Beer&ndash;Lambert Histological Physics (<code>vision.py</code>, <code>graphs.py</code>)</h1>
<ul>
  <li><strong>Nuclear Cytometry (<code>segment_patch_nuclei</code>):</strong> OpenCV HSV + Otsu segmentation extracts per-spot nuclear density <em>n&#771;<sub>s</sub></em>, 3-stratum fractions (dense neuronal, stromal/glial, low-density/extracellular), and 64-d stain texture features.</li>
  <li><strong>Beer&ndash;Lambert Optical Porosity (&epsilon;<sub><em>i</em></sub>):</strong> Estimates tissue porosity from H&amp;E light attenuation, identifying loose plaques and stromal clefts where mRNA diffuses faster.</li>
  <li><strong>Sparse Spatial Graph (<code>build_spatial_graphs</code>):</strong> Connects each spot to neighbors within <em>r</em> = 2.1&times;pitch (210&thinsp;&mu;m), including bare-glass spots (<code>in_tissue == 0</code>), using sparse COO indices instead of O(<em>S</em><sup>2</sup>) dense matrices (cutting 100k-bin Visium HD RAM from 305.2&thinsp;GB to 736.5&thinsp;MB, a 414.3&times; reduction).</li>
</ul>

<h1 class="sec">3. Core Equations &amp; Shift Checks (<code>learned.py</code>)</h1>
<p><strong>1. Open-Boundary Diffusion &amp; Gene Mobility:</strong></p>
<div class="eq-box">{eq1}</div>
<p><strong>2. Overdispersed NB Counts + H&amp;E Cytometry Likelihood:</strong></p>
<div class="eq-box">{eq2}</div>
<p><strong>3. Unlabeled Platform (Gate A) &amp; Organ (Gate B) Shift Checks:</strong> Gate A anchors &gamma;<sub><em>g</em></sub> when platform log-fold spread exceeds 0.85 (e.g., snRNA-seq &rarr; Xenium). Gate B scales down training-organ image priors when composition shifts by &ge;0.30. Both stay off on matched Visium LOSO folds (<em>s</em><sub>plat</sub> = 0.421, &Delta;<sub>strata</sub> = 0.0793).</p>
<div class="eq-box">{eq3}</div>
<p><strong>4. Exact <code>float64</code> M&uuml;ller (2013) HC1 Bayesian Sandwich Covariance:</strong></p>
<div class="eq-box">{eq4}</div>

<h1 class="sec">4. Model Comparisons &amp; Ablation Hooks</h1>
<div class="table-wrap">
  <table>
    <thead><tr><th>Model / Hook</th><th>What Changed</th><th>Result &amp; Takeaway</th></tr></thead>
    <tbody>
      <tr><td><code>Ext_NNLS</code>, <code>RCTD</code>, <code>Cell2loc</code>, <code>Tangram</code></td><td>Closed-spot models (&beta; = 0)</td><td>Predict 0.0000 on bare glass; higher boundary &amp; DAM error (MAE 0.0130&ndash;0.0274 vs M6 0.0105)</td></tr>
      <tr><td><code>Ext_SpotClean_2Step</code></td><td>Uniform spot decontamination</td><td>Helps boundaries (0.0140) but adds interior noise (0.0122 vs M6 0.0103)</td></tr>
      <tr><td><code>M6_ClosedBoundary</code></td><td>Zeroes out-of-tissue glass export</td><td>Bare-glass prediction drops to 0.0000; worsens LOSO boundary MAE &amp; 90% coverage</td></tr>
      <tr><td><code>M6b_UniformBleed</code></td><td>Constant bleed without H&amp;E features</td><td>Drops real bare-glass <em>r</em> by &minus;0.0668 overall (up to &minus;0.1538 on posterior brain)</td></tr>
      <tr><td><code>M6_NoStainPhysics</code></td><td>Removes Beer&ndash;Lambert optical features</td><td>Drops bare-glass <em>r</em> up to &minus;0.0185 on FFPE Prostate Cancer</td></tr>
      <tr class="win-row"><td><code>Full_M6</code> (v6.0.0)</td><td>Full physics + shift checks + HC1</td><td>Best across all 12 LOSO folds (<em>p</em>=4.88e-4), 4/4 OOD regimes, +7.17% across 21 slides</td></tr>
    </tbody>
  </table>
</div>

<h1 class="sec">5. Key Findings to Know Cold</h1>
<ul>
  <li><strong>Confounder-Controlled Mobility Law (20 bare-glass slides):</strong> Raw cytoplasmic/nuclear glass-to-tissue UMI ratios look significant (1.345&times;, <em>p</em> = 1.34e-10) only because highly expressed, clustered genes spill onto glass by mass action. Controlling for abundance and Moran&rsquo;s I collapses raw ratios (&rho;<sub>partial</sub> = 0.0313, <em>p</em> = 0.3158), while inverse-solved <em>d<sub>g</sub></em> keeps cytoplasmic enrichment (&rho;<sub>partial</sub> = +0.3911, <em>p</em> = 8.14e-4, <em>n</em> = 70).</li>
  <li><strong>Human Breast Cancer 17-Type De-bleeding:</strong> Across 3 bare-glass breast slides, M6 reaches 0.6531 unseen glass <em>r</em> (+18.8% vs M6b), cuts false <em>SPP1&ndash;CD44</em> by up to 6.35% and collagen L&ndash;R by 3.9%&ndash;5.6%, sharpens <em>CD274&ndash;PDCD1</em> (3.92&times; &rarr; 4.35&times;) and <em>APOE&ndash;TREM2</em> (6.68&times; &rarr; 7.02&times;), and boosts PeakContrast across 69 evaluations (4.9205 &rarr; 5.2880, <em>p</em> = 5.21e-13).</li>
  <li><strong><code>GSE209583</code> 14-Slide Check:</strong> GEO lists <code>GSM6380084/85</code> as wild-type vehicle, yet raw counts show 22.3&ndash;24.7 CPM <em>Thy1</em>, 0.50&ndash;0.53 CPM <em>Psen1</em>, and 36.8%&ndash;38.1% <em>Cst7</em><sup>+</sup> spots (vs 0.17% in verified WT), showing they are <code>5xFAD_Vehicle</code>. Also, 4/6 <code>hNSC</code> slides have 6&ndash;10&times; lower depth (648&ndash;997 UMIs/spot vs 5,678&ndash;11,696). With verified labels, <code>5xFAD</code> vs <code>WT</code> separates clearly (DAM <em>p</em> = 0.0230), and H&amp;E porosity correlates with PIG score (&rho; = +0.225 to +0.243, <em>p</em> &lt; 10<sup>&minus;27</sup>).</li>
  <li><strong>Dual Xenium &amp; Clinical SPIS QC:</strong> Gate A improves Mouse Brain Xenium Pearson <em>r</em> (0.5266 &rarr; 0.5353, MAE 0.0481); Breast Xenium reaches MAE 0.0423 (<em>r</em> = 0.6931). Clinical QC grades <code>Human_GBM_FF</code> (66.9 B), <code>Human_Breast_FFPE</code> (53.8 C), <code>Human_Prostate_Cancer_FFPE</code> (72.2 B), and <code>5xFAD_Rep1_Sec1</code> (91.9 A).</li>
</ul>

<h1 class="sec">6. Quick Self-Test Quiz</h1>
<ol>
  <li><strong>Why do raw glass-to-tissue UMI ratios fail as transcript mobility biomarkers?</strong><br/><em>Answer:</em> Abundant and spatially clustered (high Moran&rsquo;s I) genes bleed onto glass by mass action. Controlling for both collapses raw ratios to &rho; = 0.031 (<em>p</em> = 0.316), whereas inverse-solved <em>d<sub>g</sub></em> keeps &rho; = +0.391 (<em>p</em> = 8.14e-4).</li>
  <li><strong>How do we know Gate A and Gate B don&rsquo;t leak ground truth or change matched LOSO-CV?</strong><br/><em>Answer:</em> They only inspect unlabeled slide marginals, and on matched brain folds both stay below threshold (<em>s</em><sub>plat</sub> = 0.421 &lt; 0.85, &Delta;<sub>strata</sub> = 0.0793 &lt; 0.30).</li>
  <li><strong>What two anomalies did we catch in <code>GSE209583</code>?</strong><br/><em>Answer:</em> Mislabeled vehicle controls (<code>GSM6380084/85</code> carry 5xFAD transgenes and 37%&ndash;38% <em>Cst7</em><sup>+</sup> spots) and low-depth bias in 4/6 hNSC slides (&lt;1,000 UMIs/spot).</li>
  <li><strong>Why does <code>SpotClean</code> have higher PeakContrast (7.90) than <code>MorphoDeconv_Somatic</code> (5.29), yet lower Moran&rsquo;s I (0.3957 vs 0.3959)?</strong><br/><em>Answer:</em> Aggressive subtraction spikes contrast at peaks while adding noise inside regions; morphology-guided de-bleeding raises PeakContrast over raw counts (4.92 &rarr; 5.29, <em>p</em> = 5.21e-13) while conserving mass and keeping higher spatial coherence than SpotClean (<em>p</em> = 5.58e-3).</li>
</ol>
"""
    return wrap_doc(
        "morpho-deconv v6.0.0 — Complete Study Guide",
        "Complete Study Guide: <code>morpho-deconv</code> v6.0.0",
        "<strong>Daniel An</strong> &nbsp;&bull;&nbsp; Biology, Math, Codebase Map, Key Findings &amp; Quiz",
        body,
    )


def build_playbook_html() -> str:
    body = """
<h1 class="sec">Part 1. Three Timed Judge Pitches (v6.0.0)</h1>

<div class="box-blue">
  <p><strong>Pitch 1 &mdash; Generalist Judge (90 Seconds):</strong><br/>
  &ldquo;Spatial transcriptomics maps which genes are active across a tissue slice alongside a microscope image. When labs permeabilize tissue to capture RNA, molecules leak sideways&mdash;like watercolor bleeding on wet paper. That bleed blurs Alzheimer&rsquo;s plaques and makes tumor edges look like immune cells are signaling when they aren&rsquo;t. Standard tools either ignore bleeding or blur the whole tissue uniformly. My tool, <code>morpho-deconv</code>, uses tissue porosity from the microscope image and empty bare-glass spots around the tissue as sensors to reverse that diffusion. Across 12 cross-validation folds it beat all 8 competing methods 12 out of 12 times, across 21 human and mouse slides it recovered 34 million leaked UMIs, and in breast cancer it cut false tumor&ndash;immune crosstalk by up to 6.35% while generating automated QC grades.&rdquo;</p>
</div>

<div class="box-blue">
  <p><strong>Pitch 2 &mdash; Science-Literate / Bio &amp; ML Judge (3&ndash;5 Minutes):</strong><br/>
  &ldquo;Reference-based deconvolvers like RCTD, Cell2location, and Tangram assume closed spots with zero export, while SpotClean applies uniform two-step smoothing without looking at histology. <code>morpho-deconv</code> v6.0.0 solves the coupled open-boundary problem: bleed fraction &beta;<sub>i</sub> and edge weights K<sub>ij</sub> depend on OpenCV H&amp;E nuclear density and Beer&ndash;Lambert porosity, trained jointly on tissue spots and bare-glass border spots. In a 9-model LOSO-CV benchmark, M6 beat every comparator across all 12 folds (MAE 0.0105, Wilcoxon <em>p</em>=4.88e-4). Ablations on 6 real Visium slides show that removing bleed heterogeneity drops unseen glass prediction by &minus;0.067, and closing the boundary drops it to zero. Across 21 Space Ranger slides, I also found why simple glass/tissue ratios fail: controlling for expression level and Moran&rsquo;s I collapses raw ratios (<em>p</em>=0.316), whereas inverse-solved diffusivity <em>d<sub>g</sub></em> keeps cytoplasmic enrichment (&rho;=+0.391, <em>p</em>=8.14e-4). Finally, I validated L&ndash;R de-bleeding on 17-type Breast Cancer Visium, caught mislabeled 5xFAD controls in <code>GSE209583</code>, scaled to 100k Visium HD bins in 24 seconds with 736 MB RAM, and built automated clinical SPIS QC reports.&rdquo;</p>
</div>

<div class="box-blue">
  <p><strong>Pitch 3 &mdash; Technical / Domain Expert (~10 Minutes):</strong><br/>
  Walk through: (1) Two-stage stop-gradient Empirical Bayes + 60-step dispersion pass preventing variance collapse; (2) Unlabeled marginal checks Gate A (<em>s</em><sub>plat</sub>&ge;0.85) &amp; Gate B (&Delta;<sub>strata</sub>&ge;0.30) staying off on matched folds (0.421 / 0.0793) while helping on 120.5k-cell Mouse Brain Xenium (+0.0087 Pearson <em>r</em>); (3) Exact <code>float64</code> M&uuml;ller (2013) HC1 sandwich intervals giving 86.5%&ndash;88.0% 90% HPD coverage under OOD stress with no manual multipliers; (4) Confounder-controlled partial Spearman mobility law; and (5) Raw-count audit of <code>GSE209583</code> exposing <code>GSM6380084/85</code> and low-depth <code>hNSC</code> slides.</p>
</div>

<h1 class="sec">Part 2. Tough Judge Q&amp;A Defense Bank</h1>

<div class="qa-card">
  <div class="qa-q">Q1. Why didn&rsquo;t you beat RCTD on Mouse Brain Xenium MAE or M0 on Breast Xenium MAE?</div>
  <div>Xenium is an imaging assay with no physical permeabilization diffusion, whereas <code>morpho-deconv</code> uses spatial smoothing and diffusion priors built for capture arrays. Even without diffusion, Gate A raised M6&rsquo;s Mouse Brain Xenium Pearson <em>r</em> (0.5266 &rarr; 0.5353, MAE 0.0481, beating Cell2location, SpotClean, Tangram, and NNLS), and on 158k Breast Xenium cells M6 beat RCTD (0.0423 vs 0.0452) and Tangram (0.0638) while providing calibrated HPD intervals.</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q2. Isn&rsquo;t bare-glass RNA just uniform ambient noise rather than tissue diffusion?</div>
  <div>Two checks rule that out. First, across 21 bare-glass slides, our tissue-conditioned kernel (<code>M6</code>) beat a uniform bleed kernel (<code>M6b</code>) by +7.17% on unseen glass spots (<em>p</em> = 0.0103), and up to +0.1538 on posterior mouse brain. Second, raw glass/tissue ratios collapse once adjusted for abundance and Moran&rsquo;s I (<em>p</em> = 0.316), while inverse-solved <em>d<sub>g</sub></em> keeps cytoplasmic vs. nuclear specificity (&rho; = +0.3911, <em>p</em> = 8.14e-4).</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q3. How did you prove <code>GSM6380084/85</code> in <code>GSE209583</code> were mislabeled?</div>
  <div>GEO lists them as <code>C57BL6/J, vehicle</code>, but raw counts showed 22.33&ndash;24.73 CPM of <em>Thy1</em>, 0.50&ndash;0.53 CPM <em>Psen1</em>, and 36.76%&ndash;38.14% <em>Cst7</em><sup>+</sup> spots&mdash;matching confirmed 5xFAD mice rather than verified WT mice (5.21&ndash;5.43 CPM <em>Thy1</em>, 0.17% <em>Cst7</em><sup>+</sup>). Checking both genetics and depth (&lt;1k UMI/spot in 4/6 hNSC slides) prevented misleading group comparisons.</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q4. Can this scale to high-definition Visium HD arrays?</div>
  <div>Yes. Dense <em>S</em>&times;<em>S</em> diffusion matrices need 305.2&thinsp;GB at 100,000 bins. Using sparse COO edge lists cut peak RAM to <strong>736.5&thinsp;MB</strong> (414.3&times; less memory) and finished in 24.09&thinsp;s on CPU.</div>
</div>

<div class="qa-card">
  <div class="qa-q">Q5. How do you guarantee no data leakage across comparators?</div>
  <div>All baselines (<code>Ext_NNLS</code>, <code>Ext_SpotClean_2Step</code>, <code>Ext_RCTD_PoissonLN</code>, <code>Ext_Cell2loc_NB</code>, <code>Ext_Tangram_KL</code>) run inside the same train/eval harness, and <code>pytest</code> overwrites every ground-truth array with <code>NaN</code>s to confirm bitwise identical predictions for every non-oracle model.</div>
</div>

<h1 class="sec">Part 3. Codebase Map &amp; 5-Day Fair Prep</h1>
<div class="table-wrap">
  <table>
    <thead><tr><th>File</th><th>Role in <code>morpho-deconv</code> v6.0.0</th></tr></thead>
    <tbody>
      <tr><td><code>src/morpho_deconv/learned.py</code></td><td>Sparse-COO Variational EB model, Beer&ndash;Lambert kernel, Gate A/B, ablation hooks, float64 HC1 sandwich</td></tr>
      <tr><td><code>src/morpho_deconv/debleed.py</code></td><td>Somatic UMI recovery (<code>counts_debled</code>), SPIS scoring, and <code>generate_clinical_qc_report</code></td></tr>
      <tr><td><code>src/morpho_deconv/baselines.py</code></td><td>Leak-free Python implementations of RCTD, Cell2location, Tangram, SpotClean, and NNLS</td></tr>
      <tr><td><code>src/morpho_deconv/vision.py</code> &amp; <code>graphs.py</code></td><td>OpenCV nuclear cytometry, Beer&ndash;Lambert optical porosity, and sparse COO spatial/bare-glass graphs</td></tr>
      <tr><td><code>tests/test_scientific_validity.py</code></td><td>NaN-leakage, gate-silence, ablation-hook, mass-conservation, and clinical QC tests (13/13 passing)</td></tr>
    </tbody>
  </table>
</div>
<p><strong>5-Day Prep Schedule:</strong> Day 1: Practice Pitch 1 &amp; 2 aloud; Day 2: Walk through Fig 1 &amp; Fig 2 + ablation logic; Day 3: Review the 20-slide mobility law &amp; <code>GSE209583</code> raw-count check; Day 4: Drill Q1&ndash;Q5 without notes; Day 5: Run a 3-minute board walkthrough + clinical SPIS QC demo.</p>
"""
    return wrap_doc(
        "morpho-deconv v6.0.0 — Judge Pitch & Playbook",
        "Science Fair Judging Playbook &amp; Project Mastery Guide",
        "<strong>Daniel An</strong> &nbsp;&bull;&nbsp; <code>morpho-deconv</code> v6.0.0 &nbsp;&bull;&nbsp; Timed Pitches, Q&amp;A Defense &amp; Codebase Map",
        body,
    )


def compile_doc(browser: Path, name_stem: str, html_content: str) -> None:
    html_path = DOCS_DIR / f"{name_stem}.html"
    pdf_path = DOCS_DIR / f"{name_stem}.pdf"
    html_path.write_text(html_content, encoding="utf-8")
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Failed compiling {pdf_path}: {res.stderr}")
    html_path.unlink(missing_ok=True)
    shutil.copy2(pdf_path, ART_DIR / f"{name_stem}.pdf")
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    print(f"Compiled {pdf_path.relative_to(ROOT)} ({size_mb:.2f} MB) + copied to artifacts")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    compile_doc(browser, "science_fair_submission_v6", build_science_fair_html())
    compile_doc(browser, "complete_study_guide_v6", build_study_guide_html())
    compile_doc(browser, "judge_pitch_playbook_v6", build_playbook_html())


if __name__ == "__main__":
    main()
