"""Build clean HTML manuscript with embedded STIX SVG equations & PNG figures and compile PDF via Chrome/Edge."""
from __future__ import annotations

import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "morpho_deconv_paper.html"
PDF_PATH = PAPER_DIR / "morpho_deconv_paper_v6.pdf"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def load_svg(name: str) -> str:
    txt = (PAPER_DIR / "equations" / name).read_text(encoding="utf-8")
    idx = txt.find("<svg")
    return txt[idx:] if idx >= 0 else txt


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>morpho-deconv v6.0.0 — Research Manuscript</title>
<style>
  @page {
    size: letter;
    margin: 0.68in 0.70in 0.72in 0.70in;
    @top-left { content: ""; }
    @top-center {
      content: "morpho-deconv v6.0.0";
      font-family: 'Times New Roman', Times, serif;
      font-size: 8.5pt;
      color: #000000;
    }
    @top-right { content: ""; }
    @bottom-center {
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Times New Roman', Times, serif;
      font-size: 8.5pt;
      color: #000000;
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10.5pt;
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
    margin: 0 0 6px 0;
    font-weight: 700;
  }
  .authors {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10pt;
    color: #000000;
  }
  .authors strong { color: #000000; }
  h1, h2 {
    font-family: 'Times New Roman', Times, serif;
    color: #000000;
    break-after: avoid;
    page-break-after: avoid;
  }
  h1.sec {
    font-size: 13pt;
    border-bottom: 1px solid #000000;
    padding-bottom: 2px;
    margin: 14px 0 6px 0;
  }
  h2.subsec {
    font-size: 11pt;
    color: #000000;
    margin: 10px 0 4px 0;
  }
  p { margin: 0 0 6px 0; text-align: justify; }
  code {
    font-family: 'Times New Roman', Times, serif;
    font-size: 10pt;
    background: transparent;
    color: #000000;
    padding: 0;
  }
  .abstract-box {
    background: #FFFFFF;
    border-top: 1px solid #000000;
    border-bottom: 1px solid #000000;
    padding: 8px 4px;
    margin: 8px 0 12px 0;
    font-size: 9.8pt;
    line-height: 1.4;
  }
  .abstract-box p { margin: 0; }
  .eq-box {
    background: #FFFFFF;
    border: none;
    padding: 4px 8px;
    margin: 6px auto 8px auto;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
    position: relative;
  }
  .eq-box svg {
    max-width: 96%;
    height: auto;
    display: block;
    margin: 0 auto;
  }
  .eq-num {
    font-family: 'Times New Roman', Times, serif;
    font-size: 9.5pt;
    color: #000000;
    position: absolute;
    right: 8px;
    top: 50%;
    transform: translateY(-50%);
  }
  figure {
    margin: 9px 0 10px 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  figure img {
    max-width: 100%;
    height: auto;
    border: none;
  }
  figcaption, .table-caption {
    font-family: 'Times New Roman', Times, serif;
    font-size: 9pt;
    line-height: 1.32;
    color: #000000;
    text-align: left;
    margin-top: 4px;
  }
  figcaption strong, .table-caption strong { color: #000000; }
  .table-wrap {
    margin: 8px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'Times New Roman', Times, serif;
    font-size: 8.6pt;
    color: #000000;
    border-top: 1.5px solid #000000;
    border-bottom: 1.5px solid #000000;
  }
  th {
    background: #FFFFFF;
    color: #000000;
    font-weight: 700;
    text-align: center;
    padding: 4px 5px;
    border-bottom: 1px solid #000000;
  }
  th:first-child, td:first-child { text-align: left; }
  td {
    padding: 3.5px 5px;
    border-bottom: 0.5px solid #000000;
    text-align: center;
    color: #000000;
  }
  tr.ext-row { background: #FFFFFF; }
  tr.win-row { background: #FFFFFF; font-weight: 700; }
  td.best { color: #000000; font-weight: 700; }
  .callout-green {
    background: #FFFFFF;
    border-left: 2px solid #000000;
    padding: 6px 10px;
    margin: 8px 0;
    font-size: 9.5pt;
    color: #000000;
    break-inside: avoid;
  }
  .refs {
    font-size: 8.6pt;
    line-height: 1.35;
  }
  .refs p { margin-bottom: 3.5px; text-align: left; padding-left: 18px; text-indent: -18px; }
</style>
</head>
<body>

<div class="header-block">
  <h1 class="title">Histology-Guided Bayesian Deconvolution and Correction of Lateral mRNA Diffusion in Spatial Transcriptomics</h1>
  <div class="authors"><strong>Daniel An</strong> &nbsp;&bull;&nbsp; <code>morpho-deconv</code> v6.0.0 &nbsp;&bull;&nbsp; December 2026</div>
</div>

<div class="abstract-box">
  <p><strong>Abstract.</strong> Capture-array spatial transcriptomics (10x Visium) measures gene expression alongside H&amp;E histology, but tissue permeabilization causes mRNA molecules to diffuse laterally into neighboring spots and onto surrounding bare glass. This bleed blurs anatomical borders, amyloid-&beta; plaque niches in Alzheimer&rsquo;s disease brain, and tumor&ndash;stroma margins in breast cancer. Most deconvolution tools treat each spot as an isolated compartment with no lateral export, while uniform spot cleaners ignore tissue structure and add noise to uniform regions. Here I present <code>morpho-deconv</code> (v6.0.0), a sparse-matrix Variational Empirical Bayes model that uses H&amp;E nuclear density, Beer&ndash;Lambert optical porosity, and bare-glass capture spots to jointly estimate cell-type proportions, recover diffused mRNA back to its originating spots, and compute calibrated 90% credible intervals using a <code>float64</code> M&uuml;ller (2013) HC1 sandwich covariance. Across 12 held-out simulation folds, <code>morpho-deconv</code> had the lowest error against all eight competing methods (27-type MAE = 0.0105; Wilcoxon <em>p</em> = 4.88&times;10<sup>&minus;4</sup>, <em>q</em><sub>FDR</sub> = 5.04&times;10<sup>&minus;4</sup>) and maintained 86.5%&ndash;88.0% interval coverage across four stress tests. Across 21 bare-glass Space Ranger slides (68,054 tissue and 11,927 glass spots; 34.24M recovered glass UMIs), tissue-conditioned diffusion outperformed a uniform kernel by +7.17% on unseen glass spots (<em>p</em> = 0.0103) and recovered higher cytoplasmic mobility (<em>d<sub>g</sub></em> partial &rho; = +0.3911, <em>p</em> = 8.14&times;10<sup>&minus;4</sup>) even after controlling for gene expression and spatial autocorrelation, where raw glass/tissue ratios fail (&rho; = 0.0313, <em>p</em> = 0.3158). On Human Breast Cancer Visium, de-bleeding reduced false boundary <em>SPP1&ndash;CD44</em> signaling by up to 6.35%, sharpened <em>CD274&ndash;PDCD1</em> enrichment (3.92&times; &rarr; 4.35&times;), and improved marker PeakContrast across 69 evaluations (<em>p</em> = 5.21&times;10<sup>&minus;13</sup>). I also identified mislabeled vehicle controls and low-depth sections in the 14-slide <code>GSE209583</code> 5xFAD dataset, evaluated transfer across 278,555 Xenium cells, and scaled to 100,000 Visium HD bins in 24.09&thinsp;s and 736.5&thinsp;MB RAM.</p>
</div>

<h1 class="sec">1. Introduction</h1>
<p>In spot-based spatial transcriptomics such as 10x Genomics Visium (55&thinsp;&mu;m capture spots spaced 100&thinsp;&mu;m apart), each spot captures mRNA from roughly 5&ndash;30 cells alongside a paired H&amp;E histology image. Before sequencing, the tissue is permeabilized so mRNA can bind to barcoded primers on the slide. During this step, some transcripts drift sideways through porous tissue and across tissue borders onto surrounding bare glass. In heterogeneous tissues&mdash;such as amyloid-&beta; plaques in 5xFAD mouse brain or tumor&ndash;stroma margins in breast cancer&mdash;this lateral diffusion mixes signals between adjacent cell types and creates false ligand&ndash;receptor co-expression at boundaries.</p>
<p>Existing deconvolution methods handle this poorly for three reasons. First, reference-based solvers such as NNLS, RCTD, Cell2location, and Tangram treat every spot as a closed box with zero lateral export, so they predict zero signal on bare glass and misassign leaked mRNA inside the tissue. Second, two-step spot cleaners such as SpotClean apply uniform smoothing across the slide without looking at H&amp;E tissue density, which helps boundaries slightly but increases noise in uniform regions. Third, standard mean-field variational posteriors ignore cross-type correlations and model mismatch, producing overly narrow error bars unless manually scaled, and fixed cohort priors can break when tested across different platforms or organs.</p>
<p>To solve these issues, I built <code>morpho-deconv</code> (v6.0.0). Instead of treating spot cleaning and cell-type deconvolution as separate steps, the model learns lateral diffusion directly from H&amp;E tissue porosity and bare-glass border spots inside a single sparse-COO PyTorch framework. It also includes automatic checks for platform and organ shifts, exact <code>float64</code> M&uuml;ller (2013) HC1 sandwich intervals, somatic count recovery (<code>counts_debled</code>), and an automated quality-control score (SPIS).</p>

<h1 class="sec">2. Methods</h1>

<h2 class="subsec">2.1 Observation Model and Histology-Guided Diffusion</h2>
<p>Suppose a slide has <em>S</em> in-tissue spots and <em>N</em><sub>off</sub> bare-glass border spots (<em>N</em> = <em>S</em> + <em>N</em><sub>off</sub>), <em>G</em> shared genes, and a single-cell reference matrix <em>R</em><sub>obs</sub> &isin; &#8477;<sub>+</sub><sup><em>C</em>&times;<em>G</em></sup> over <em>C</em> cell types. Let <em>u<sub>s</sub></em> &isin; &#8477;<sup><em>C</em></sup> be the latent log cell abundance at spot <em>s</em>, with <em>w<sub>s</sub></em> = exp(<em>u<sub>s</sub></em>), total cells <em>t<sub>s</sub></em> = &Sigma;<sub><em>c</em></sub> <em>w<sub>sc</sub></em>, and cell-type proportions <em>p<sub>s</sub></em> = <em>w<sub>s</sub></em>/<em>t<sub>s</sub></em>. Within a neighbor radius of <em>r</em> = 2.1&times;pitch (210&thinsp;&mu;m on standard Visium), lateral diffusion maps true somatic abundances <em>W</em> to observed spot abundances <em>W&#771;</em> using the same physics during both training and evaluation, with &beta;<sub>max</sub> = 0.42:</p>
<div class="eq-box">__EQ1__<span class="eq-num">(1)</span></div>
<p>Observed UMI counts and OpenCV H&amp;E cytometry (nuclear density <em>n&#771;<sub>s</sub></em>, 3-stratum fractions <em>f<sub>s</sub></em>) follow an overdispersed Negative Binomial and Dirichlet-log-normal model with gene-level platform biases &gamma;<sub><em>g</em></sub>, spot capture efficiency <em>v<sub>i</sub></em> &sim; <em>N</em>(0, &sigma;<sub><em>y</em></sub><sup>2</sup>), and learned 3&times;3 segmentation confusion matrix <em>C</em>:</p>
<div class="eq-box">__EQ2__<span class="eq-num">(2)</span></div>

<figure>
  <img src="figures/fig1_architecture.png" alt="morpho-deconv architecture" style="width:94%;" />
  <figcaption><strong>Figure 1. Overview of <code>morpho-deconv</code>.</strong> Spatial counts (tissue and bare-glass spots), single-cell references, and OpenCV H&amp;E features pass through Stage 1 Empirical Bayes calibration, Stage 2 diffusion training, and sparse-COO inference with <code>float64</code> HC1 sandwich intervals.</figcaption>
</figure>

<h2 class="subsec">2.2 Two-Stage Training and Platform/Organ Shift Checks</h2>
<p>Training runs in two stages so that histology priors and diffusion parameters do not overfit each other. In Stage 1, the model fits local posteriors <em>q</em>(<em>u<sub>s</sub></em>) = <em>N</em>(<em>m<sub>s</sub></em>, diag(<em>s<sub>s</sub></em><sup>2</sup>)), <em>v<sub>s</sub></em>, and log&thinsp;<em>b<sub>g</sub></em> along with shared hyperparameters (&gamma;<sub><em>g</em></sub>, &alpha;<sub><em>g</em></sub>, &sigma;<sub><em>n</em></sub>, &sigma;<sub><em>y</em></sub>, &kappa;, <em>C</em>, image prior &mu;<sub>&psi;</sub>(<em>h<sub>s</sub></em>), and sparse GMRF smoothness &sigma;<sub>graph</sub>), detaching clr(<em>u<sub>s</sub></em>) during prior updates to prevent variance collapse. In Stage 2, the model anchors concordant somatic expectations <em>w</em><sub>soma</sub>, fits (<em>b</em><sub>0</sub>, log&thinsp;&lambda;, <em>s</em><sub>&beta;</sub>, <em>g</em><sub>&phi;</sub>, <em>f</em><sub>&theta;</sub>, <em>d<sub>g</sub></em>) on tissue plus bare-glass counts with light L2 regularization, and runs a 60-step pass to recalibrate (&sigma;<sub><em>n</em></sub>, &sigma;<sub><em>y</em></sub>) with active diffusion.</p>
<p>When deploying a trained model to a new slide from a different platform or organ, fixed training priors can hurt accuracy. To handle this without touching ground truth, I added two automatic checks computed solely from unlabeled slide marginals:</p>
<div class="eq-box">__EQ3__<span class="eq-num">(3)</span></div>
<p>Gate A anchors &gamma;<sub><em>g</em></sub> to empirical slide-vs.-reference log-fold ratios under large platform shifts, while Gate B scales down training-organ image priors when cell-type composition shifts strongly. On matched Mouse Brain Visium folds, both values stay far below cutoff (<em>s</em><sub>plat</sub> = 0.421 &lt; 0.85, &Delta;<sub>strata</sub> = 0.0793 &lt; 0.30), so matched cross-validation behavior is unchanged.</p>

<h2 class="subsec">2.3 Calibrated HC1 Sandwich Intervals, Count Recovery &amp; QC Scoring</h2>
<p>At the fitted mode, I compute the (<em>C</em>+1)&times;(<em>C</em>+1) expected Fisher Hessian <em>H</em><sub>full,<em>s</em></sub> over (<em>u<sub>s</sub></em>, <em>v<sub>s</sub></em>) and replace the expected NB Fisher weights in the sandwich meat with MacKinnon&ndash;White HC1 squared score residuals (M&uuml;ller, 2013) in <code>float64</code>, drawing 400 Cholesky samples on the simplex to extract 90% Highest Posterior Density (HPD) intervals without manual scaling factors:</p>
<div class="eq-box">__EQ4__<span class="eq-num">(4)</span></div>
<p>Using the inferred diffusion weights, <code>counts_debled</code> reassigns leaked UMIs from neighboring spots and bare glass back to originating tissue spots while removing ambient background. Finally, <code>generate_clinical_qc_report</code> summarizes slide quality with a 0&ndash;100 Spatial Permeabilization Integrity Score (SPIS), grades <code>A</code>&ndash;<code>D</code>, bleed quantiles, and top boundary L&ndash;R alerts.</p>

<h2 class="subsec">2.4 Simulation Design &amp; Statistical Testing</h2>
<p>To avoid circular evaluation, the simulator generates 4 whole-brain slides per seed (2 WT, 2 5xFAD; ~360 tissue and ~117 glass spots/slide; 180 genes; 27 cell types) with five independent noise sources: log-normal gene bias (&sigma;=0.35), reference noise (&sigma;=0.15), anisotropic plaque-enriched bleed (&lambda;=65&thinsp;&mu;m, 1.45&times; cross-region permeability), batch-shifted H&amp;E patches segmented via OpenCV, and 0.58&times;&ndash;0.78&times; subicular dropout. All LOSO-CV comparisons treat each (seed, held-out slide) pair as one independent unit (<em>n</em> = 12 across 3 seeds &times; 4 folds) using two-sided exact Wilcoxon tests, Benjamini&ndash;Hochberg FDR (<em>q</em><sub>FDR</sub>), and 5,000-resample slide bootstraps.</p>

<h1 class="sec">3. Results</h1>

<h2 class="subsec">3.1 9-Model LOSO-CV Comparison &amp; Component Ablations</h2>
<p>In a 9-model LOSO-CV benchmark against leak-free Python implementations of <code>Ext_RCTD_PoissonLN</code>, <code>Ext_Cell2loc_NB</code>, <code>Ext_Tangram_KL</code>, <code>Ext_NNLS</code>, and <code>Ext_SpotClean_2Step</code> (Table 1, Figure 2A), <code>M6_Learned_MorphoKernel</code> achieved the lowest error in all 12 held-out folds for 27-type MAE (0.0105), boundary MAE (0.0107), and JSD (0.0290; exact Wilcoxon <em>p</em> = 4.88&times;10<sup>&minus;4</sup>, <em>q</em><sub>FDR</sub> = 5.04&times;10<sup>&minus;4</sup>). Closed-compartment models showed larger boundary errors (0.0159&ndash;0.0331) and 5xFAD DAM errors (0.0206&ndash;0.0403 vs. 0.0136 for <code>M6</code>). <code>Ext_SpotClean_2Step</code> improved boundary MAE over <code>M0_Baseline</code> (0.0140 vs. 0.0151) but raised interior error (0.0122 vs. 0.0109).</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr>
        <th>Model</th><th>MAE 27</th><th>JSD 27</th><th>MAE 9</th><th>Bnd MAE</th><th>Int MAE</th><th>DAM MAE</th><th>Cells MAE</th><th>r PIG</th><th>Wins vs M6 (&Delta; MAE 27)</th>
      </tr>
    </thead>
    <tbody>
      <tr class="ext-row"><td>Ext_Tangram_KL</td><td>0.0274</td><td>0.1417</td><td>0.0673</td><td>0.0331</td><td>0.0229</td><td>0.0403</td><td>5.4231</td><td>0.5199</td><td>12/12 (&minus;61.8%)</td></tr>
      <tr class="ext-row"><td>Ext_NNLS</td><td>0.0179</td><td>0.0799</td><td>0.0403</td><td>0.0207</td><td>0.0156</td><td>0.0370</td><td>6.0079</td><td>0.4492</td><td>12/12 (&minus;41.5%)</td></tr>
      <tr class="ext-row"><td>Ext_RCTD_PoissonLN</td><td>0.0156</td><td>0.0676</td><td>0.0372</td><td>0.0191</td><td>0.0130</td><td>0.0244</td><td>7.8034</td><td>0.5378</td><td>12/12 (&minus;33.2%)</td></tr>
      <tr class="ext-row"><td>Ext_Cell2loc_NB</td><td>0.0130</td><td>0.0512</td><td>0.0295</td><td>0.0159</td><td>0.0107</td><td>0.0206</td><td>7.6007</td><td>0.5823</td><td>12/12 (&minus;19.6%)</td></tr>
      <tr class="ext-row"><td>Ext_SpotClean_2Step</td><td>0.0130</td><td>0.0473</td><td>0.0268</td><td>0.0140</td><td>0.0122</td><td>0.0199</td><td>4.3701</td><td>0.6183</td><td>12/12 (&minus;19.3%)</td></tr>
      <tr><td>M0_Baseline</td><td>0.0127</td><td>0.0464</td><td>0.0273</td><td>0.0151</td><td>0.0109</td><td>0.0193</td><td>4.2629</td><td>0.6241</td><td>12/12 (&minus;17.9%)</td></tr>
      <tr><td>M6a_Learned_NoUnmix</td><td>0.0117</td><td>0.0387</td><td>0.0265</td><td>0.0139</td><td class="best">0.0099</td><td>0.0145</td><td class="best">1.1397</td><td>0.7016</td><td>12/12 (&minus;10.4%)</td></tr>
      <tr><td>M6b_Learned_GlobalKernel</td><td>0.0109</td><td>0.0306</td><td>0.0227</td><td>0.0110</td><td>0.0108</td><td>0.0142</td><td>1.2004</td><td class="best">0.7162</td><td>12/12 (&minus;4.0%)</td></tr>
      <tr class="win-row"><td>M6_Learned_MorphoKernel</td><td>0.0105</td><td>0.0290</td><td>0.0221</td><td>0.0107</td><td>0.0103</td><td>0.0136</td><td>1.1964</td><td>0.7152</td><td>&mdash;</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 1. 9-Model LOSO-CV Benchmark (<em>n</em> = 12 held-out folds).</strong> Every M6 MAE 27 improvement is significant (exact Wilcoxon <em>p</em> = 4.88&times;10<sup>&minus;4</sup>, <em>q</em><sub>FDR</sub> = 5.04&times;10<sup>&minus;4</sup>). Heuristic <code>M4_Morpho_Bayesian</code> and negative control <code>M5_Permuted_Control</code> score 0.0110 and 0.0147, respectively.</div>
</div>

<figure>
  <img src="figures/fig2_loso_ablation_ood.png" alt="LOSO, ablation, and OOD stress" />
  <figcaption><strong>Figure 2. LOSO-CV Accuracy, Component Ablations, and Stress Tests.</strong> (A) Mean held-out errors across 9 models (<em>n</em> = 12 folds). (B) Ablation results across 6 real Visium slides measured by unseen bare-glass log-UMI correlation. (C) Out-of-distribution MAE and M6 90% HPD coverage across four stress regimes.</figcaption>
</figure>

<p>To verify which physical parts of the model mattered most, I ablated individual terms across 6 real bare-glass Visium slides and 4-fold LOSO-CV (Table 2, Figure 2B). Removing spatial bleed variation (<code>M6b_UniformBleed</code>) dropped unseen bare-glass correlation from 0.4445 to 0.3776 (&minus;0.0668, up to &minus;0.1538 on <code>Mouse_Brain_FF_Posterior_Sec1</code>). Turning off H&amp;E stain physics lowered bare-glass correlation by up to &minus;0.0185 on <code>Human_Prostate_Cancer_FFPE</code>, and closing the out-of-tissue boundary dropped glass prediction to 0.0000 while hurting LOSO boundary MAE and interval coverage.</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Ablation Variant</th><th>Real Glass r (6 Slides)</th><th>&Delta; vs Full M6</th><th>LOSO MAE 27</th><th>LOSO JSD 27</th><th>LOSO Bnd MAE</th><th>LOSO 90% Cov</th></tr>
    </thead>
    <tbody>
      <tr class="win-row"><td>Full_M6</td><td>0.4445</td><td>0.0000</td><td>0.0105</td><td>0.0295</td><td>0.0108</td><td>0.8905</td></tr>
      <tr><td>M6_NoGeneMobility</td><td>0.4445</td><td>+0.0001</td><td>0.0105</td><td>0.0295</td><td>0.0108</td><td>0.8907</td></tr>
      <tr><td>M6_NoStainPhysics</td><td>0.4413</td><td>&minus;0.0031</td><td>0.0105</td><td>0.0295</td><td>0.0108</td><td>0.8901</td></tr>
      <tr><td>M6b_UniformBleed</td><td>0.3776</td><td>&minus;0.0668</td><td>0.0110</td><td>0.0310</td><td>0.0110</td><td>0.8896</td></tr>
      <tr><td>M6_ClosedBoundary</td><td>0.0000</td><td>&minus;0.4445</td><td>0.0106</td><td>0.0306</td><td>0.0111</td><td>0.8859</td></tr>
      <tr><td>M6a_NoUnmix</td><td>0.0000</td><td>&minus;0.4445</td><td>0.0116</td><td>0.0383</td><td>0.0137</td><td>0.8625</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 2. Component Ablation Summary</strong> across 6 real bare-glass Visium slides and 4-fold Cohort LOSO-CV.</div>
</div>

<h2 class="subsec">3.2 Blind Diffusion Recovery, Sandwich Calibration &amp; Stress Tests</h2>
<p>Without seeing ground-truth bleed values, <code>M6</code> recovered spot-level diffusion rankings with Spearman &rho; = 0.7348 on 5xFAD slides and &rho; = 0.7008 on WT slides, including a +0.0381 density-adjusted increase in plaque-niche bleed versus &minus;0.0076 in WT (Figure 3). Across four stress-test perturbations (Table 3, Figure 2C), <code>M6</code> had the lowest error in all four regimes while keeping 86.5%&ndash;88.0% overall (82.6%&ndash;83.6% present-type) 90% HPD coverage.</p>

<figure>
  <img src="figures/fig3_spatial_slide_maps.png" alt="Spatial maps on held-out 5xFAD coronal" style="width:95%;" />
  <figcaption><strong>Figure 3. Spatial Maps on Held-Out <code>Slide_2_5xFAD_Coronal</code>.</strong> True vs. predicted DAM proportions, boundary MAE gains around plaque borders, inferred bleed map &beta;&#770;<sub><em>s</em></sub>, and HC1 90% CI widths.</figcaption>
</figure>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>OOD Stress Regime</th><th>Ext_NNLS</th><th>SpotClean</th><th>M0_Base</th><th>M4_Morpho</th><th>M6b_Global</th><th>M6_Morpho (90% Cov All / Pres.)</th></tr>
    </thead>
    <tbody>
      <tr><td>Standard_Realistic</td><td>0.0174</td><td>0.0129</td><td>0.0127</td><td>0.0111</td><td>0.0110</td><td class="best">0.0105 (88.0% / 83.6%)</td></tr>
      <tr><td>Severe_Batch_Shift</td><td>0.0204</td><td>0.0143</td><td>0.0140</td><td>0.0127</td><td>0.0115</td><td class="best">0.0110 (86.5% / 82.6%)</td></tr>
      <tr><td>High_Diffusion_1.4x</td><td>0.0185</td><td>0.0145</td><td>0.0141</td><td>0.0119</td><td>0.0119</td><td class="best">0.0112 (87.7% / 82.9%)</td></tr>
      <tr><td>Missing_Ref_CellType</td><td>0.0176</td><td>0.0133</td><td>0.0131</td><td>0.0115</td><td>0.0116</td><td class="best">0.0110 (88.0% / 83.3%)</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 3. 4-Regime OOD Stress Suite</strong> showing 27-type MAE and M6 90% HPD coverage (all / present).</div>
</div>

<h2 class="subsec">3.3 21-Slide Pan-Organ Visium Atlas &amp; Confounder-Controlled Mobility Law</h2>
<p>I next tested <code>morpho-deconv</code> across 21 public Space Ranger Visium slides covering Fresh-Frozen (<em>n</em>=14) and FFPE (<em>n</em>=7) human and mouse tissues (68,054 tissue spots, 11,927 bare-glass spots, 34.24M recovered glass UMIs). Tissue-conditioned diffusion (<code>M6</code>) improved unseen glass log-UMI correlation by +7.17% over isotropic <code>M6b</code> (0.3628 vs. 0.3385, one-sided Wilcoxon <em>p</em> = 0.0103, 14/21 wins; Figure 4A). Bulk bleed ratios were similar between Fresh-Frozen (1.49&times;) and FFPE (1.41&times;, <em>p</em> = 0.3507), and serial mouse brain sections showed consistent per-gene diffusivity <em>d<sub>g</sub></em> (Spearman &rho; = 0.8039 Anterior, &rho; = 0.8044 Posterior, <em>p</em> &lt; 5&times;10<sup>&minus;80</sup>; cell-type <em>r</em> = 0.9969&ndash;0.9990; Figure 4C). On <code>V1_Mouse_Brain_Sagittal_Anterior</code> paired with 26,431 Allen/BICCN motor-cortex snRNA-seq nuclei (18 subclasses, 342 markers, 34.6&thinsp;s CPU; Figure 5), <code>M6</code> recovered the expected cortical layers (<code>L2/3 IT</code> &rarr; <code>L5 IT</code> &rarr; <code>L6 CT</code> &rarr; <code>Oligo</code>) and raised 80/20 held-out gene median Pearson <em>r</em> to 0.1825 (+22.8% over <code>Ext_NNLS</code> 0.1486; +8.8% over <code>Ext_SpotClean_2Step</code> 0.1678).</p>
<p>When I first compared cytoplasmic and nuclear genes across 20 bare-glass slides using raw glass-to-tissue UMI ratios, cytoplasmic genes looked 1.3451&times; more mobile (<em>n</em> = 1,030, Mann&ndash;Whitney <em>p</em> = 1.34&times;10<sup>&minus;10</sup>). However, highly expressed or spatially clustered genes can spill onto glass simply by mass action. To test this, I ran OLS and partial Spearman regressions controlling for log expression abundance and spatial Moran&rsquo;s I (Table 4, Figure 4B). After adjustment, the naive ratio collapsed (&rho;<sub>partial</sub> = 0.0313, <em>p</em> = 0.3158). In contrast, <code>morpho-deconv</code>&rsquo;s inverse-solved diffusivity <em>d<sub>g</sub></em> kept a clear positive correlation with cytoplasmic localization (&rho;<sub>partial</sub> = +0.3911, <em>p</em> = 8.14&times;10<sup>&minus;4</sup>, <em>n</em> = 70).</p>

<figure>
  <img src="figures/fig4_pan_organ_mobility_law.png" alt="21-slide pan-organ atlas and mobility law" />
  <figcaption><strong>Figure 4. 21-Slide Pan-Organ Atlas and Confounder-Controlled Mobility Law.</strong> (A) Unseen bare-glass log-UMI correlation (<code>M6</code> vs. <code>M6b</code>) across 21 Fresh-Frozen and FFPE slides. (B) Partial Spearman correlation controlling for expression abundance and Moran&rsquo;s I across 20 bare-glass slides. (C) Serial replicate reproducibility and chemistry parity.</figcaption>
</figure>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Analysis Subset</th><th>n<sub>obs</sub> (Cyto/Nuc)</th><th>Raw Median FC</th><th>Raw MW p</th><th>OLS Adj. FC</th><th>OLS p</th><th>Partial &rho; (Ctrl)</th><th>Partial p</th></tr>
    </thead>
    <tbody>
      <tr><td>All_20_Slides_Empirical_Ratio</td><td>1,030 (539/491)</td><td>1.3451</td><td>1.34&times;10<sup>&minus;10</sup></td><td>1.0365</td><td>0.4827</td><td>+0.0313</td><td>0.3158</td></tr>
      <tr><td>Fresh_Frozen_Empirical_Ratio</td><td>678 (349/329)</td><td>1.5320</td><td>7.95&times;10<sup>&minus;8</sup></td><td>1.0528</td><td>0.4485</td><td>+0.0571</td><td>0.1376</td></tr>
      <tr><td>FFPE_Empirical_Ratio</td><td>352 (190/162)</td><td>1.1346</td><td>1.51&times;10<sup>&minus;4</sup></td><td>1.0006</td><td>0.9936</td><td>&minus;0.0348</td><td>0.5147</td></tr>
      <tr class="win-row"><td>Learned_d_g_Subset</td><td>70 (37/33)</td><td>1.0012</td><td>0.0234</td><td>1.0085</td><td>0.2813</td><td>+0.3911</td><td>8.14&times;10<sup>&minus;4</sup></td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 4. Confounder-Controlled Transcript Mobility Law across 20 Bare-Glass Slides</strong> adjusting for abundance and spatial Moran&rsquo;s I.</div>
</div>

<figure>
  <img src="figures/fig5_real_mouse_brain_visium.png" alt="V1 Mouse Brain Visium spatial maps" style="width:94%;" />
  <figcaption><strong>Figure 5. Real 10x Space Ranger <code>V1_Mouse_Brain_Sagittal_Anterior</code> Results.</strong> Cortical laminar layers (<code>L2/3 IT</code>, <code>L5 IT</code>, <code>L6 CT</code>, corpus callosum <code>Oligo</code>), pial meninges, H&amp;E nuclear density, glass-supervised bleed map &beta;&#770;<sub><em>s</em></sub>, and region-aware HC1 90% CI width.</figcaption>
</figure>

<h2 class="subsec">3.4 17-Type Human Breast Cancer Visium &amp; Downstream Spatial Sharpening</h2>
<p>On 3 bare-glass Human Breast Cancer Visium slides (<code>FF_Sec1</code>, <code>FF_Sec2</code>, <code>FFPE</code>) paired with the matched 17-type Janesick reference (Table 5, Figure 6A), <code>M6</code> reached 0.6531 unseen bare-glass correlation compared to 0.5498 for <code>M6b</code> (+18.8%; 0.0000 for closed models) and 0.1822 unseen tissue gene correlation (ahead of <code>Ext_RCTD</code> 0.1760, <code>Ext_Cell2loc</code> 0.1750, <code>Ext_Tangram</code> 0.1723, <code>M0</code> 0.1674, <code>Ext_SpotClean</code> 0.1628, and <code>Ext_NNLS</code> 0.1560), with <em>r</em> = 0.9924 across Block A serial replicates. Somatic count de-bleeding reduced false boundary <em>SPP1&ndash;CD44</em> crosstalk by up to 6.35% and collagen L&ndash;R interactions by 3.89%&ndash;5.60%, while increasing enrichment in true niches (<em>APOE&ndash;TREM2</em> 6.68&times; &rarr; 7.02&times; in FFPE; <em>CD274&ndash;PDCD1</em> 3.65&times; &rarr; 3.97&times; in FF Sec1 and 3.92&times; &rarr; 4.35&times; in FF Sec2; Figure 6B). Across 69 marker-slide evaluations spanning 3 Breast and 3 Mouse Brain slides (Figure 6C), somatic counts raised mean marker <code>PeakContrast</code> from 4.9205 (<code>Raw</code>) to 5.2880 (Wilcoxon <em>p</em> = 5.21&times;10<sup>&minus;13</sup>) while maintaining slightly higher Moran&rsquo;s I than <code>SpotClean_Cleaned</code> (0.3959 vs. 0.3957, <em>p</em> = 5.58&times;10<sup>&minus;3</sup>).</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Model</th><th>FF Sec1 Glass r</th><th>FF Sec2 Glass r</th><th>FFPE Glass r</th><th>Mean Glass r</th><th>Mean Tissue Gene r (3 Slides)</th></tr>
    </thead>
    <tbody>
      <tr class="ext-row"><td>Ext_NNLS</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1560</td></tr>
      <tr class="ext-row"><td>Ext_SpotClean_2Step</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1628</td></tr>
      <tr><td>M0_Baseline</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1674</td></tr>
      <tr class="ext-row"><td>Ext_Tangram_KL</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1723</td></tr>
      <tr class="ext-row"><td>Ext_Cell2loc_NB</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1750</td></tr>
      <tr class="ext-row"><td>Ext_RCTD_PoissonLN</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.0000</td><td>0.1760</td></tr>
      <tr><td>M6b_Learned_GlobalKernel</td><td>0.4474</td><td>0.5032</td><td>0.6989</td><td>0.5498</td><td class="best">0.1825</td></tr>
      <tr class="win-row"><td>M6_Learned_MorphoKernel</td><td>0.5914</td><td>0.5919</td><td>0.7761</td><td>0.6531</td><td>0.1822</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 5. Matched 17-Type Human Breast Cancer Visium Benchmark</strong> across 3 bare-glass slides (mean glass <em>r</em> = 0.6531 for <code>M6</code> vs. 0.5498 for <code>M6b</code>, +18.8%).</div>
</div>

<figure>
  <img src="figures/fig6_breast_downstream_biology.png" alt="Breast cancer benchmark and L-R de-bleeding" />
  <figcaption><strong>Figure 6. Human Breast Cancer Deconvolution and Downstream Sharpening.</strong> (A) 8-model bare-glass and tissue gene correlation across 3 slides. (B) Tumor&ndash;stroma boundary phantom L&ndash;R reduction and niche sharpening. (C) Mean PeakContrast and Moran&rsquo;s I across <em>n</em> = 69 marker-slide pairs.</figcaption>
</figure>

<h2 class="subsec">3.5 Raw-Count Audit of 14 <code>GSE209583</code> 5xFAD Slides, Xenium Transfer, HD Scaling &amp; QC</h2>
<p>While analyzing all 14 mouse brain slides in <code>GSE209583</code> (Table 6, Figure 7A), I found two data-quality issues in the public metadata. First, two samples listed as &ldquo;C57BL6/J, vehicle&rdquo; (<code>GSM6380084/85</code>) expressed high levels of <em>Thy1</em> (22.33&ndash;24.73&thinsp;CPM), <em>Psen1</em> (0.50&ndash;0.53&thinsp;CPM), and 36.76%&ndash;38.14% <em>Cst7</em><sup>+</sup> microglia spots&mdash;matching confirmed 5xFAD mice rather than verified wild-type <code>GSM6380082/83</code> (5.21&ndash;5.43&thinsp;CPM <em>Thy1</em>, 0.28&ndash;0.29 <em>Psen1</em>, 0.17% <em>Cst7</em><sup>+</sup>). Second, 4 of the 6 <code>hNSC</code> therapy sections had 6&ndash;10&times; lower sequencing depth (648&ndash;997 median UMIs/spot vs. 5,678&ndash;11,696). After separating samples by verified genotype, <code>5xFAD_Ctrl</code> (<em>n</em>=6) differed significantly from <code>WT_Naive</code> (<em>n</em>=2) on <code>PlaqueNiche_DAM</code> (0.4445 vs. 0.1211, Kruskal <em>p</em> = 0.0230), <code>HighConf_DAM_Frac</code> (0.5838 vs. 0.1371, <em>p</em> = 0.0222), and <code>P95_PIG_Debled</code> (1.7706 vs. 0.7984, <em>p</em> = 0.0493). H&amp;E optical porosity also correlated positively with de-bled PIG score in deep untreated 5xFAD sections (<code>5xFAD_Rep1_Sec1</code> &rho; = +0.2247, <em>p</em> = 1.31&times;10<sup>&minus;28</sup>; <code>5xFAD_Rep2_Sec1</code> &rho; = +0.2434, <em>p</em> = 5.55&times;10<sup>&minus;33</sup>). Mouse-level averaging (<em>n</em>=7 mice) and depth-filtered checks (UMI &gt; 1,000) showed consistent trends.</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Analysis Level</th><th>Metric</th><th>WT Mean</th><th>5xFAD Ctrl Mean</th><th>hNSC Mean</th><th>Kruskal p</th><th>5xFAD vs WT MW p</th></tr>
    </thead>
    <tbody>
      <tr><td>Slide Level (n=2/6/6)</td><td>PlaqueNiche_DAM_Proportion</td><td>0.1211</td><td>0.4445</td><td>0.3209</td><td class="best">0.0230</td><td>0.0714</td></tr>
      <tr><td>Slide Level (n=2/6/6)</td><td>HighConf_DAM_Frac</td><td>0.1371</td><td>0.5838</td><td>0.3200</td><td class="best">0.0222</td><td>0.0714</td></tr>
      <tr><td>Slide Level (n=2/6/6)</td><td>P95_PIG_Score_Debled</td><td>0.7984</td><td>1.7706</td><td>1.5740</td><td class="best">0.0493</td><td>0.0714</td></tr>
      <tr><td>Mouse Level (n=1/3/3)</td><td>PlaqueNiche_DAM_Proportion</td><td>0.1211</td><td>0.4445</td><td>0.3209</td><td>0.1353</td><td>0.5000</td></tr>
      <tr><td>Depth QC &gt;1k (n=2/6/2)</td><td>PlaqueNiche_DAM_Proportion</td><td>0.1211</td><td>0.4445</td><td>0.4404</td><td>0.1128</td><td>0.0714</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 6. Verified Arm, Mouse-Level, and Depth-QC Statistics</strong> across all 14 <code>GSE209583</code> 5xFAD slides.</div>
</div>

<figure>
  <img src="figures/fig7_5xfad_xenium_hd_qc.png" alt="GSE209583 forensic audit, Xenium benchmark, and Visium HD scaling" />
  <figcaption><strong>Figure 7. <code>GSE209583</code> Count Audit, Dual Xenium Validation, and Visium HD Scaling.</strong> (A) <em>Thy1</em> vs. <em>Cst7</em><sup>+</sup> across 14 <code>GSE209583</code> slides showing mislabeled vehicle controls and &lt;1k-UMI sections. (B) Cross-platform held-out MAE across 120,525 Mouse Brain and 158,030 Human Breast Xenium cells. (C) Sparse-COO memory and runtime scaling up to 100,000 Visium HD bins.</figcaption>
</figure>

<p>To test cross-platform generalization, I evaluated all models on gridded single-cell Xenium datasets (Figure 7B). On 120,525 Mouse Brain Xenium cells (<code>snRNA</code> &rarr; <code>Xenium</code>), Gate A raised <code>M6</code> Pearson <em>r</em> from 0.5266 to 0.5353 (MAE = 0.0481, beating <code>Cell2location</code> 0.0498, <code>SpotClean</code> 0.0491, <code>M0</code> 0.0494, <code>Tangram</code> 0.0568, and <code>NNLS</code> 0.0675; behind <code>RCTD</code> 0.0456). On 158,030 Human Breast Xenium cells, <code>M6</code> (MAE = 0.0423, <em>r</em> = 0.6931) outperformed <code>M6a</code> (0.0430), <code>RCTD</code> (0.0452), and <code>Tangram</code> (0.0638), whereas zero-diffusion spots slightly favored unregularized <code>M0</code> (0.0340) and <code>SpotClean</code> (0.0341). On CytAssist FFPE Breast Visium (0 glass spots), <code>SPIS = 85.4</code> confirmed minimal bleed. Sparse-COO inference scaled to 100,000 Visium HD bins in 24.09&thinsp;s and 736.5&thinsp;MB RAM (414.3&times; below dense memory; Figure 7C), and Table 7 shows automated clinical QC reports generated on four real specimens.</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Specimen</th><th>Tissue Spots</th><th>Glass Spots</th><th>Raw Tissue UMIs</th><th>Glass UMIs Recovered</th><th>SPIS (0&ndash;100)</th><th>Clinical QC Grade &amp; Action</th></tr>
    </thead>
    <tbody>
      <tr><td>Human_GBM_FF</td><td>3,468</td><td>903</td><td>43,840,898</td><td>1,774,821</td><td>66.9</td><td>B &mdash; Mild Diffusion (use counts_debled)</td></tr>
      <tr><td>Human_Breast_FFPE</td><td>2,518</td><td>752</td><td>40,998,526</td><td>2,563,068</td><td>53.8</td><td>C &mdash; Mandatory De-bleeding Recommended</td></tr>
      <tr><td>Human_Prostate_Cancer_FFPE</td><td>4,371</td><td>386</td><td>60,642,590</td><td>1,283,549</td><td>72.2</td><td>B &mdash; Mild Diffusion (use counts_debled)</td></tr>
      <tr class="win-row"><td>5xFAD_Rep1_Sec1</td><td>2,380</td><td>0</td><td>18,801,916</td><td>0</td><td>91.9</td><td>A &mdash; Pass (Permeabilization Intact)</td></tr>
    </tbody>
  </table>
  <div class="table-caption"><strong>Table 7. Automated Clinical SPIS Spatial QC Reports</strong> generated by <code>generate_clinical_qc_report</code>.</div>
</div>

<div class="callout-green">
  <strong>Automated Tests (13/13 Passing):</strong> Unit tests verify zero ground-truth leakage under NaN masking, identical train/eval diffusion weights, matched-cohort gate silence, ablation hooks, sparse mass conservation, clinical QC report generation, and Space Ranger / <code>.h5ad</code> round-trip loading.
</div>

<h1 class="sec">4. Discussion &amp; Software Availability</h1>
<p>Modeling lateral mRNA bleed as a histology-conditioned, open-boundary diffusion process improves both cell-type deconvolution and downstream spatial biology compared to closed-compartment models and uniform spot cleaners. Across synthetic benchmarks, 21 multi-organ Visium slides, breast cancer crosstalk analysis, and 14 Alzheimer&rsquo;s disease slides, solving the spatial inverse problem also isolates intrinsic cytoplasmic vs. nuclear diffusivity <em>d<sub>g</sub></em> where simple glass/tissue ratios fail under abundance and autocorrelation confounding. Two limitations remain: on zero-diffusion imaging panels with extreme density clumping (such as Xenium breast quadrants), spatial smoothing priors trade slight point-MAE accuracy for interval calibration; and external baselines were run as unified Python re-implementations rather than separate R/GPU packages. All source code, 13/13 passing <code>pytest</code> checks, and reproduction scripts are available under an MIT license in <code>morpho-deconv</code> v6.0.0.</p>

<h2 class="subsec">References</h2>
<div class="refs">
  <p>[1] Chen, W.-T. et al. (2020). Spatial transcriptomics and in situ sequencing to study Alzheimer's disease. <em>Cell</em>, 182(4), 976&ndash;991.</p>
  <p>[2] Yao, Z. et al. (2021). A transcriptomic and epigenomic cell atlas of the mouse primary motor cortex. <em>Nature</em>, 598, 103&ndash;110.</p>
  <p>[3] Ni, Z. et al. (2022). SpotClean adjusts for spot swapping in spatial transcriptomics data. <em>Nature Communications</em>, 13, 2971.</p>
  <p>[4] Kleshchevnikov, V. et al. (2022). Cell2location maps fine-grained cell types in spatial transcriptomics. <em>Nature Biotechnology</em>, 40, 661&ndash;671.</p>
  <p>[5] Cable, D. M. et al. (2022). Robust decomposition of cell type mixtures in spatial transcriptomics. <em>Nature Biotechnology</em>, 40, 517&ndash;526.</p>
  <p>[6] Biancalani, T. et al. (2021). Deep learning and alignment of spatially resolved single-cell transcriptomes with Tangram. <em>Nature Methods</em>, 18, 1352&ndash;1362.</p>
  <p>[7] Janesick, A. et al. (2023). High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. <em>Nature Communications</em>, 14, 8353.</p>
  <p>[8] M&uuml;ller, U. K. (2013). Risk of Bayesian inference in misspecified models, and the sandwich covariance matrix. <em>Biometrika</em>, 100(2), 273&ndash;288.</p>
  <p>[9] MacKinnon, J. G., &amp; White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. <em>Journal of Econometrics</em>, 29(3), 305&ndash;325.</p>
  <p>[10] Blei, D. M., Kucukelbir, A., &amp; McAuliffe, J. D. (2017). Variational inference: A review for statisticians. <em>JASA</em>, 112(518), 859&ndash;877.</p>
</div>

</body>
</html>
"""


def find_browser() -> Path:
    for cand in CHROME_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("Neither Chrome nor Edge executable was found for headless PDF compilation.")


def main() -> None:
    html = HTML_TEMPLATE
    for idx, svg_name in enumerate(
        ["eq1_diffusion.svg", "eq2_likelihood.svg", "eq3_eb_gates.svg", "eq4_hc1_sandwich.svg"],
        start=1,
    ):
        html = html.replace(f"__EQ{idx}__", load_svg(svg_name))

    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {HTML_PATH}")

    browser = find_browser()
    file_url = HTML_PATH.resolve().as_uri()
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={PDF_PATH}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Headless PDF compilation failed ({res.returncode}): {res.stderr}")
    size_mb = PDF_PATH.stat().st_size / (1024 * 1024)
    print(f"Compiled PDF -> {PDF_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
