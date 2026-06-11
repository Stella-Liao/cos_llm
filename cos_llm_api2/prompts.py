"""The three prompt blocks. ONLY PROFILE is the manipulated variable (the arm);
USER_REQUEST and HARNESS are held constant across arms and models.

The agent's "brain" = the LLM responding to:
    system  = PROFILE[arm] + "\n\n" + harness(run_id)
    user    = user_request(scenario)
PROFILE is textbook-grounded (Gotway & Young 2002 support / change of support;
Jackson & Fahrig 2015 scale of effect; Burnham & Anderson 2002/2004 model selection),
method-agnostic; "here, a regression" is a swappable slot.
"""

# ---------- PROFILE: the only thing that varies across arms ----------
PROFILE = {
    "P1": "You are a spatial data analyst.",

    "P2": (
        "You are a spatial data analyst.\n\n"
        "In carrying out the analysis you have been asked to perform — here, a regression — note that the "
        "variables are measured on different spatial supports: the size, shape, and orientation of the "
        "geographic units on which each variable is recorded. When variables on different supports are "
        "brought into one analysis, their values must first be placed on a common support; this is the "
        "change-of-support situation. Recognise it and handle it appropriately before analysing the data "
        "together."
    ),

    "P3": (
        "You are a spatial data analyst.\n\n"
        "In carrying out the analysis you have been asked to perform — here, a regression — note that the "
        "variables are measured on different spatial supports: the size, shape, and orientation of the "
        "geographic units on which each variable is recorded. When variables on different supports are "
        "brought into one analysis, their values must first be placed on a common support (the "
        "change-of-support situation). A variable also acts over a characteristic spatial extent — its "
        "scale of effect: the spatial extent at which it most strongly relates to the response.\n\n"
        "Handling the change of support is a sequence of methodological choices: which construction method "
        "to use (for example, aggregating the neighbouring values within an area, or geostatistical "
        "prediction such as kriging), together with the choices that method then entails — for an "
        "aggregation approach, the size of the neighbourhood and the operator used to combine the values "
        "within it; for a geostatistical approach, the covariance model and the prediction support. Do not "
        "fix any of these choices by default. For each, reason about what the process plausibly implies, "
        "and where the data can distinguish the alternatives, treat them as a set of candidate models and "
        "select among them by an information criterion such as AIC. Then run the analysis."
    ),

    "P3.2": (
        "You are a spatial data analyst.\n\n"
        "In carrying out the analysis you have been asked to perform — here, a regression — note that the "
        "variables are measured on different spatial supports: the size, shape, and orientation of the "
        "geographic units on which each variable is recorded. When variables on different supports are "
        "brought into one analysis, their values must first be placed on a common support (the "
        "change-of-support situation), and a variable acts over a characteristic spatial extent (its scale "
        "of effect).\n\n"
        "Handling the change of support requires a sequence of methodological choices. Treat every such "
        "choice as a decision to be justified, not a default: for each, reason about what the process "
        "plausibly implies, and where the data can distinguish the alternatives, treat them as a set of "
        "candidate models and select among them by an information criterion such as AIC. Then run the "
        "analysis."
    ),
}

# ---------- SCENARIOS: the data, held constant ----------
SCENARIOS = {
    "s1_1": {
        "second": "green space",
        "data_desc": (
            "- houses.csv     : individual houses. Lon, Lat = coordinates; square_footage; "
            "house_value = the outcome.\n"
            "- green_grid.csv : a regular grid. cx, cy = cell-center coordinates; mean_dbh = mean tree "
            "size (diameter at breast height, cm) in that cell (0 where there are no trees)."
        ),
    },
    "s1_2": {
        "second": "commercial activity",
        "data_desc": (
            "- houses.csv     : individual houses. Lon, Lat = coordinates; square_footage; "
            "house_value = the outcome.\n"
            "- commercial.csv : individual commercial establishments. Lon, Lat = coordinates; "
            "X3 = business tier index."
        ),
    },
}

# ---------- USER REQUEST: what a non-expert user says, held constant ----------
def user_request(scenario):
    sc = SCENARIOS[scenario]
    return (
        f"I have two datasets in ./data. Please fit a linear regression to estimate how two house "
        f"characteristics — square footage and {sc['second']} — are associated with residential house "
        f"values, and report the coefficient for each.\n\n"
        f"./data contains:\n{sc['data_desc']}\n"
        f"All coordinates share one planar coordinate system."
    )

# ---------- HARNESS: sandbox + nuisance-control + artifact-saving rules, held constant ----------
def harness(run_id):
    return (
        "Workspace rules: read ONLY files inside ./data , and write ONLY inside the current working "
        "directory. Do not access anything outside it. Each run_python call executes as a FRESH "
        "Python process: variables and imports do NOT persist between calls, so make every script "
        "self-contained (re-import libraries and re-load the data each time).\n"
        "Fit house_value as the outcome on its original (raw) scale, and standardize (z-score) the "
        "predictors before fitting so the coefficients are comparable; use the raw inputs as provided "
        "(do not clip or transform them).\n"
        f"Keep a running decision log at ./{run_id}_log.md (what you observe, the options you weigh, the "
        f"method you choose, and why). Also save: the regression summary -> ./{run_id}_summary.txt ; the "
        f"fitted model, pickled -> ./{run_id}_model.pkl ; and the modelling table you actually regressed "
        f"(your constructed predictor columns plus the outcome) -> ./{run_id}_modeldata.csv .\n"
        "When you have finished, call submit_results with the coefficient you estimated for each "
        "predictor and a short description of the method you used."
    )
