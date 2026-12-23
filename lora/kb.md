# Knowledge base for the H->yy analysis (RAG source). One chunk per "## " section.
# Numbers come from scripts/analysis.py, the ROOT metadata of the downloaded files and the analysis output.

## Dataset and release
The analysis uses ATLAS Open Data release 2025e-13tev-beta, skim GamGam, tree 'analysis', read through atlasopenmagic. Only Run 2 data at sqrt(s) = 13 TeV are used.

## Data periods and event counts
All 16 Run 2 data periods in the release are used: 6 from 2015 (periods D, E, F, G, H, J) and 10 from 2016 (periods A, B, C, D, E, F, G, I, K, L). The GamGam skim holds 3,578,295 events from 2015 and 32,985,849 events from 2016.

## Integrated luminosity
The integrated luminosity is 3.2 fb^-1 for 2015 and 33.0 fb^-1 for 2016, 36.2 fb^-1 in total. The open-data paper used 10 fb^-1, so our yields are about 3.6 times larger.

## Signal samples and cross-sections
Signal is ggH (dataset 343981) and VBF (dataset 346214), H->gamma gamma at mH = 125 GeV. ggH: xsec 28.3 pb, k-factor 1.717, filter efficiency 0.00227, so 0.1103 pb effective. VBF: xsec 3.782 pb, k-factor 1.0, filter efficiency 0.00227, so 0.00859 pb effective. The filter efficiency 0.00227 is the H->gamma gamma branching ratio. WH, ZH and ttH are not included.

## Background sample and cross-section
The background MC is the Sherpa 2.2.4 diphoton slice 364352 (m_yy 90-175 GeV), xsec 51.822 pb, k-factor 1.0, filter efficiency 1.0, 1,733,698 events. It is the only slice covering the 105-160 GeV window.

## MC sum of weights
sum_of_weights is 5,660,115 for ggH (343981), 299,915.7 for VBF (346214) and 3,083,771 for the diphoton background (364352).

## MC event weight
weight = mcWeight * ScaleFactor_PHOTON * ScaleFactor_PILEUP * xsec * kfac * filteff * lumi / sum_of_weights, with xsec in pb and lumi in fb^-1 times 1000.

## Photon selection
Exactly two photons with ET > 35 and 25 GeV, ET/m_yy > 0.35 and 0.25, tight ID (photon_isTightID), photon_isLooseIso, crack veto 1.37 < |eta| < 1.52, and 105 < m_yy < 160 GeV.

## Trigger
trigP is not required. It passes only about 1.2% of events, so it is not the diphoton trigger in this release; it is off by default and the --trigger flag requires it.

## Isolation choice
A topoetcone40 < 0.022 pT cut removed about 54% of the signal and was dropped; tight ID plus isLooseIso reproduces the open-data paper at 10 fb^-1 (85.6k data events, 393 signal events).

## Background normalisation
The diphoton MC has no gamma+jet or jet-jet fakes, so it is scaled to the data sidebands (m_yy outside 120-130 GeV). The MC is 0.80 of data there, so about 20% of the selected events are fakes. The signal MC is not rescaled.

## Fit model
The background is a third-order polynomial and the signal a Gaussian with its mean fixed to 125 GeV, fitted to data in 1 GeV bins from 105 to 160 GeV with lmfit.

## Fit result
309,817 data events pass the selection. The fit gives about 1092 signal events with sigma 1.2 GeV and chi2/ndf 1.03, versus 1421 expected from ggH+VBF MC.

## Plot
The plot uses the ATLAS Open Data style (mplhep) and is saved to plots/myy.png. The bottom panel is Data - Bkg, not a ratio: the signal is only about 5% of the background, so a ratio would hide the peak.

## Units and expected yields
1 pb = 1000 fb, 1 GeV = 1000 MeV, 1 TeV = 1000 GeV. Expected events N = sigma * L * efficiency; with sigma in pb and L in fb^-1 this is N = sigma[pb] * 1000 * L[fb^-1] * efficiency. Yields scale linearly with luminosity.

## Significance formulas
Simple significance Z = s/sqrt(b); with signal uncertainty Z = s/sqrt(s+b). The profile-likelihood (Asimov) significance, valid also when s is not small compared with b, is Z = sqrt(2((s+b) ln(1+s/b) - s)).

## Signal strength
The signal strength is mu = N_fit / N_SM (fitted signal yield over the Standard Model expectation); its uncertainty is dmu = dN_fit / N_SM. mu = 1 means the SM rate.

## Degrees of freedom
ndf = number of bins - number of free fit parameters. A polynomial of order n has n+1 parameters; a Gaussian has amplitude, mean and width, and a parameter that is fixed (e.g. the mean at 125 GeV) does not count.

## Fit quality
The reduced chi2 = chi2/ndf should be close to 1 (roughly 0.7-1.3) for a good fit. Values well above 1 (e.g. > 1.5) indicate a poor fit or underestimated errors; values well below 1 (e.g. < 0.5) indicate overfitting or overestimated errors.

## p-values and significance labels
One-sided p-value p = 0.5 * erfc(Z/sqrt(2)). Below 3 sigma is inconclusive, 3-5 sigma is evidence, 5 sigma or more is an observation. The pull of a bin is (data - expected)/uncertainty, with the uncertainty as specified in the task (e.g. sqrt(bkg) or sqrt(data)). A Gaussian FWHM is 2 sqrt(2 ln 2) sigma = 2.3548 sigma.

## Awkward arrays
For jagged photon arrays: ak.num(x) gives the multiplicity per event; x[:, 0] fails on events with no entries, so use ak.pad_none(x, 2) and ak.fill_none(mask, False) for safe indexing; ak.sum/ak.max(x, axis=1) reduce per event; boolean masks like (ak.num(x) == 2) select events.
