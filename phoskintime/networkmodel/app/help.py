"""Plain-language help of the app: what each input, setting and analysis is, what it does to the model and why it
matters, with the biology where it helps to choose. The page shows the short line next to a control and the long
text in an info pop-up (ⓘ). Texts only: nothing here changes a value or a default.
"""
from __future__ import annotations

#: input role -> (title, short line, long text)
INPUTS = {
    "kinase_net": (
        "Kinase–substrate network", "Which kinase phosphorylates which site.",
        "One row per kinase → phosphosite link, with the columns GeneID (the substrate protein), Psite (the site, "
        "e.g. Y_1172) and Kinase. These links decide which kinases can drive each site in the model: a site is "
        "phosphorylated only by the kinases listed for it. Required."),
    "tf_net": (
        "TF–target network", "Which transcription factor regulates which gene.",
        "One row per regulator → target gene, with the columns Source (the transcription factor) and Target (the "
        "gene). They decide which TFs change the transcription of each gene: a TF's activity raises (or, with a "
        "negative weight, lowers) the synthesis of its targets' mRNA. Required."),
    "ms": (
        "Mass-spectrometry time course", "Measured proteins and phosphosites over time.",
        "Protein rows (empty Psite) and phosphosite rows (Psite set), with one column per time point (x1, x2, …). "
        "These are the measurements the model is fitted to: the protein abundance and the phosphorylation of each "
        "site after the stimulus. Required."),
    "rna": (
        "RNA time course", "Measured mRNA over time (optional).",
        "One row per gene with one column per time point. With it the fit also has to reproduce transcription, which "
        "constrains the TF side of the network; without it, mRNA is predicted but not checked against data."),
    "kinopt": (
        "KinOpt results", "How strongly each kinase acts on each site (optional).",
        "The result workbook of KinOpt: the weight (α) of each kinase on each site and each kinase's activity "
        "share (β). The model uses these weights for the kinase → site links; without the workbook every link gets "
        "the same weight 1."),
    "tfopt": (
        "TFOpt results", "How strongly each TF acts on each gene (optional).",
        "The result workbook of TFOpt: the weight (α) of each TF on each target and the sign of each TF (β: "
        "activating or repressing). Without it every TF link gets weight 1 and counts as activating."),
}

#: setting -> (short line, long text)
SETTINGS = {
    "default_model": (
        "How phosphorylation is modelled.",
        "distributive: every site is phosphorylated on its own, in any order (the usual choice). sequential: sites "
        "are phosphorylated one after another in a fixed order. combinatorial: every combination of phosphorylated "
        "sites is its own state (exact, but the number of states grows fast with the sites per protein). "
        "saturation: the phosphorylation rate levels off when the kinase is in excess."),
    "fit_engine": (
        "Which optimiser fits the model.",
        "sbmlsim: least squares on the model's SBML (default). pypesto: AMICI sensitivities with the fides optimiser, "
        "useful for very large models; it needs the amici environment."),
    "n_starts": (
        "How many times the fit starts from a different place.",
        "The fit can end in a local optimum. Starting it many times from random parameter values and keeping the "
        "best makes finding the best fit more likely; 20 is the default, more helps for large networks but takes "
        "longer."),
    "cores": (
        "How many CPU cores the fit uses.",
        "0 uses all cores but one. On a shared machine set a smaller number so other work keeps running. The result "
        "does not depend on it."),
    "seed": (
        "Makes the random starts repeatable.",
        "The same seed gives the same starting values, so a run can be reproduced exactly."),
    "profile_likelihood": (
        "Check which parameters the data really pin down (slow).",
        "For each parameter, the fit is repeated with that parameter held at a series of values. A parameter whose "
        "fit gets clearly worse on both sides is determined by the data; one with a flat profile is not, and its "
        "value should not be interpreted. This can take hours to days on large networks."),
    "tf_data_drive_measurement": (
        "Which measurement drives a TF that has no sites in the network.",
        "Many TFs are not phosphoproteins of the kinase network. Their activity is then taken from their own "
        "measurement over time: mRNA (default), protein or phosphorylation."),
    "observation_model": (
        "How model and data are compared.",
        "linear_fc_mse: the squared differences of the fold changes (default). log_fc_gaussian: a statistical "
        "likelihood on log fold changes with one noise level per data type, needed for posterior distributions."),
    "fit_tolerance": (
        "How precisely the optimiser converges.",
        "Smaller values let the fit reach the minimum more exactly but take longer. The default 1e-12 reaches it; "
        "1e-8 is faster and stops slightly above it."),
    "tf_kinase_input": (
        "How a TF that is also a kinase regulates its targets.",
        "drive: through its activation over time (default). activity: through its catalytic activity, which also "
        "includes its fitted activity scale."),
    "tf_orphan_policy": (
        "How TFs without sites in the network are handled.",
        "Their own measurement drives them (see the setting above), so their regulation of targets follows the data."),
    "data_drive_fallback": (
        "A TF without the chosen measurement.",
        "state: it becomes a model species of its own. drop: its links are removed."),
    "weight_smoothing_kin": (
        "Blend each site's kinase weights towards equal (0 = as given).",
        "0 keeps the KinOpt weights; 1 gives every kinase of a site the same weight. Values in between soften "
        "weights that the upstream fit could not separate well."),
    "weight_smoothing_tf": (
        "Blend each gene's TF weights towards equal (0 = as given).",
        "0 keeps the TFOpt weights; 1 gives every TF of a gene the same weight."),
    "weight_smoothing_signed": (
        "Smoothing of links with negative weights.",
        "exclude: leave them as given. magnitude: smooth their size and keep each link's sign."),
    "weight_smoothing_estimate": (
        "Let the fit choose the amount of smoothing.",
        "The two blending amounts above become fitted parameters; the configured values are where the fit starts."),
    "missing_alpha_policy": (
        "Links that KinOpt/TFOpt give no weight.",
        "one: weight 1. row_mean: the mean weight of the other links of the same site or gene. drop: remove them."),
    "ck_prior_centre": (
        "Where each kinase's activity scale starts.",
        "kinopt_beta: from KinOpt's activity shares. design: the middle of the allowed range, when the KinOpt shares "
        "are not trusted as scales."),
    "tf_sign_source": (
        "Whether a TF activates or represses.",
        "beta: from TFOpt. network: from CollecTRI's curated mode of regulation. none: every link activates."),
    "tf_sign_policy_missing": (
        "A link with no sign in CollecTRI.",
        "activating, removed, or an error that stops the run."),
    "kinopt_alpha_source": (
        "Which KinOpt weights are used.",
        "workbook: the selected KinOpt solution. ensemble_mean: the mean over the KinOpt solutions that fit equally "
        "well, which is more robust when KinOpt's weights are not unique. ensemble_member: one of those solutions."),
    "kinopt_ensemble_tol": (
        "How close to KinOpt's best a solution must be to join the ensemble.",
        "0.01 keeps the solutions within 1 % of the best objective."),
    "kinopt_ensemble_member": (
        "The KinOpt solution used with ensemble_member.",
        "Its start number in the KinOpt run."),
    "noise_sigma": (
        "The noise level of each data type (log_fc_gaussian only).",
        "estimated: fitted together with the model. fixed: the values below."),
    "noise_delta_protein": ("Expected noise of protein data (log scale).", "The fixed value, or where the estimate is centred."),
    "noise_delta_mrna": ("Expected noise of mRNA data (log scale).", "The fixed value, or where the estimate is centred."),
    "noise_delta_phospho": ("Expected noise of phosphosite data (log scale).", "The fixed value, or where the estimate is centred."),
    "profile_walk": (
        "How each profile is stepped through.",
        "restarts: every step is re-fitted from several nearby starting points, which finds the true profile more "
        "reliably (default). legacy: one start per step; faster, but intervals can come out too narrow."),
    "profile_restarts": (
        "Extra starting points at every profile step.",
        "More restarts make the profiles more reliable and take longer."),
    "n_eff_rule": (
        "How many independent data points the profile threshold assumes.",
        "rows: every data point counts. autocorrelation: fewer, when neighbouring time points are correlated (e.g. "
        "smoothed data), which gives wider, more honest intervals."),
    "observable_reference": (
        "What fold changes are relative to.",
        "baseline_time: the first time point of each series (default). control: the unstimulated control, with the "
        "model starting from its own resting state."),
    "sigma_prior_sd": (
        "How far the fitted noise may move from the expected noise.",
        "Larger values give the estimate more freedom."),
}

#: analysis -> (title, what it does, why it matters, duration hint)
ANALYSES = {
    "summary": ("Run summary", "One table with the fit's objective, how many starts converged and were kept, and "
                "the run time.", "A quick check that the fit is sound before reading anything else.", "seconds"),
    "profiles": ("Parameter identifiability", "Profiles every fitted parameter: the fit is repeated with the "
                 "parameter held at a series of values.", "Shows which parameters the data determine and with what "
                 "range; only those should be interpreted biologically.", "hours to days on large networks"),
    "design": ("Which new data would help", "Scores candidate experiments (denser early sampling, later time "
               "points, absolute levels, one perturbation, replicates) by how much they would pin down the "
               "parameters the current data leave open.", "Points to the next experiment that is most informative.",
               "minutes to days on large networks"),
    "insights": ("Mechanistic insights", "From the fitted model: which signals switch off fast, how long protein "
                 "lags mRNA, which genes saturate, and TF → kinase → TF feedback loops.", "Turns the fitted numbers "
                 "into statements about the network's behaviour.", "minutes"),
    "temporal": ("Sensitivity over time", "Varies the kinases' activity and the TFs' rates together and measures "
                 "which of them each protein depends on, at each time.", "Shows which regulators control a protein "
                 "early and which later.", "minutes to an hour"),
    "ensemble": ("Uncertainty bands", "Simulates the model over many parameter sets drawn from the posterior.",
                 "Shows how certain each predicted curve is.", "minutes; needs a posterior"),
    "accumulators": ("Accumulating proteins", "Lists proteins whose predicted protein rises strongly while their "
                     "mRNA stays flat.", "Hints at regulation by protein stability or translation rather than "
                     "transcription.", "seconds"),
    "sbml": ("Fitted model as SBML", "Writes the fitted model in the standard model format SBML and checks it "
             "against the model's reactions.", "Lets other tools (COPASI, tellurium, …) open and simulate the model.",
             "about a minute"),
    "petab": ("Fitting problem as PEtab", "Writes the model, data and parameters in the PEtab format.",
              "Lets other fitting tools (pyPESTO, AMICI, …) repeat or extend the fit.", "a few minutes"),
}
