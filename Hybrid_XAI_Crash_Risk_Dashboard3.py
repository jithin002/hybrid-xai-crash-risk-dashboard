"""
Streamlit demo: Hybrid Explainable AI Framework for Identifying Risk Factors
of Injury Severity in Vehicle Crashes

Single-file demo that:
- Generates a synthetic dataset (or loads CSV if provided)
- Trains three models (injury severity classification, fracture risk binary, damage cost regression)
- Uses tree-based models (RandomForest) for interpretability and SHAP explanations
- Provides an interactive scenario simulator (change features and see predictions)
- Shows global and local SHAP explanations and a simple counterfactual search
- Logs runs with MLflow if available

Run:
    pip install -r requirements.txt
    streamlit run Hybrid_XAI_Crash_Risk_Dashboard.py

This is a demo scaffold — replace synthetic data with real crash datasets (FARS, NASS/CDS, local sources)
for production work.

"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, mean_squared_error, accuracy_score
import shap
import matplotlib.pyplot as plt
import tempfile
import joblib
import os
from PIL import Image
try:
    import torch
    import torchvision.transforms as T
    from torchvision import models
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# Optional: MLflow logging (if mlflow installed and user wants it)
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except Exception:
    MLFLOW_AVAILABLE = False

st.set_page_config(layout="wide", page_title="Hybrid XAI Crash Risk Demo")

# ------------------------- Helper utilities -------------------------

def simulate_crash_dataset(n=3000, random_state=42):
    """Create a realistic-ish synthetic crash dataset with engineered features.
    Features:
      - speed (km/h)
      - impact_angle (degrees)
      - vehicle_type (0=sedan,1=SUV,2=truck,3=motorcycle)
      - occupant_age
      - occupant_seat (0=driver,1=front_passenger,2=rear)
      - airbag_deployed (0/1)
      - restraint_used (0/1)
      - crash_location (0=front,1=side,2=rear,3=rollover)
      - structure_integrity (0-1 float; lower -> more intrusion)
      - road_condition (0=dry,1=wet,2=icy)
      - vehicle_speed_diff (closing speed)

    Targets:
      - injury_severity (0=none/minor,1=serious,2=critical,3=fatal)
      - fracture_risk (0/1)
      - damage_cost (USD)
    """
    rng = np.random.RandomState(random_state)
    speed = rng.normal(loc=60, scale=20, size=n).clip(5, 200)
    impact_angle = rng.uniform(0, 180, n)
    vehicle_type = rng.choice([0,1,2,3], size=n, p=[0.5,0.25,0.15,0.1])
    occupant_age = rng.normal(40, 18, n).clip(1, 100)
    occupant_seat = rng.choice([0,1,2], size=n, p=[0.6,0.3,0.1])
    airbag = rng.binomial(1, p=0.7, size=n)
    restraint = rng.binomial(1, p=0.85, size=n)
    crash_location = rng.choice([0,1,2,3], size=n, p=[0.6,0.25,0.1,0.05])
    structure_integrity = rng.beta(2,5,size=n)  # lower often worse
    road_condition = rng.choice([0,1,2], size=n, p=[0.8,0.15,0.05])
    speed_diff = (rng.normal(0, 15, n) + speed*0.1).clip(-50,200)

    # Derived risk score (ground truth simulator)
    # This is a handcrafted function combining features non-linearly
    risk_score = (
        0.03*speed
        + 0.02*(impact_angle>60).astype(float)*impact_angle/30
        + 0.2*(vehicle_type==3).astype(float)  # motorcycle much riskier
        + 0.01*(occupant_age-30).clip(0)
        - 0.15*restraint
        - 0.05*airbag
        + 0.5*(crash_location==1).astype(float)  # side impacts
        + 1.2*(crash_location==3).astype(float)  # rollovers
        + 1.0*(structure_integrity<0.3).astype(float)
        + 0.3*(road_condition==2).astype(float)
        + 0.02*np.abs(speed_diff)
    )

    # Probabilities
    p_fracture = 1/(1+np.exp(-( -4 + 0.04*speed + 0.8*(vehicle_type==3).astype(float) + 0.6*(structure_integrity<0.4).astype(float) + 0.02*(occupant_age))))
    fracture = rng.binomial(1, p_fracture)

    # Injury severity bucketed from risk_score with noise
    noise = rng.normal(0,1,n)
    severity_raw = risk_score + noise
    bins = np.percentile(severity_raw, [20,50,85])
    injury_severity = np.digitize(severity_raw, bins)

    # Damage cost: function of speed, vehicle type, structure integrity, and a heavy tail
    base_cost = (100 + 50*(vehicle_type==1) + 150*(vehicle_type==2) + 200*(vehicle_type==3))
    damage_cost = (base_cost + 20*speed + 1500*(structure_integrity<0.4).astype(float) + rng.exponential(scale=500, size=n))
    damage_cost = damage_cost.round(2)

    df = pd.DataFrame({
        'speed': speed,
        'impact_angle': impact_angle,
        'vehicle_type': vehicle_type,
        'occupant_age': occupant_age,
        'occupant_seat': occupant_seat,
        'airbag': airbag,
        'restraint': restraint,
        'crash_location': crash_location,
        'structure_integrity': structure_integrity,
        'road_condition': road_condition,
        'speed_diff': speed_diff,
        'fracture': fracture,
        'injury_severity': injury_severity,
        'damage_cost': damage_cost
    })
    return df


# ------------------------- App UI -------------------------
st.title("Hybrid Explainable AI — Crash Injury & Damage Risk Dashboard")
st.markdown(
    """
    This demo shows a hybrid explainable AI project: multi-task predictions (injury severity, fracture risk, damage cost),
    interactive scenario simulation, and explainability using SHAP and counterfactual search.

    Replace the synthetic data with your own crash dataset (NHTSA FARS/CDS or local crash investigation datasets) for real results.
    """
)

# Sidebar - data and training controls
st.sidebar.header("Data & Training Controls")
use_real = st.sidebar.checkbox("Upload real dataset (CSV)", value=False)
uploaded_file = None
if use_real:
    uploaded_file = st.sidebar.file_uploader("Upload CSV with features like speed, impact_angle, ...", type=['csv'])

n_samples = st.sidebar.slider("Synthetic dataset size", min_value=500, max_value=15000, value=3000, step=500)
train_frac = st.sidebar.slider("Train fraction", min_value=0.5, max_value=0.9, value=0.7)
random_seed = st.sidebar.number_input("Random seed", min_value=0, value=42)

st.sidebar.subheader("Model choices")
model_choice = st.sidebar.selectbox("Base learner", ['RandomForest', 'LightGBM (optional)'])
max_depth = st.sidebar.slider("Max depth (RF)", min_value=3, max_value=30, value=8)
n_estimators = st.sidebar.slider("n_estimators (RF)", min_value=10, max_value=500, value=100)

run_training = st.sidebar.button("Train / Re-train Models")

# ------------------------- Load or simulate data -------------------------
if use_real and uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Loaded dataset with %d rows" % len(df))
else:
    df = simulate_crash_dataset(n=n_samples, random_state=int(random_seed))
    st.sidebar.info("Using synthetic dataset (replace with real CSV for production)")

st.subheader("Sample data preview")
st.dataframe(df.sample(min(200, len(df))).reset_index(drop=True))

# Feature / target split
feature_cols = ['speed','impact_angle','vehicle_type','occupant_age','occupant_seat','airbag','restraint','crash_location','structure_integrity','road_condition','speed_diff']
X = df[feature_cols]
y_sev = df['injury_severity']
y_frac = df['fracture']
y_cost = df['damage_cost']

# Simple preprocessing: one-hot encode small categorical variables
X_enc = pd.get_dummies(X.astype({'vehicle_type':'category','occupant_seat':'category','crash_location':'category','road_condition':'category'}), drop_first=True)

# Train/test split
X_train, X_test, ysev_train, ysev_test, yfrac_train, yfrac_test, ycost_train, ycost_test = train_test_split(
    X_enc, y_sev, y_frac, y_cost, train_size=train_frac, random_state=int(random_seed)
)

scaler = StandardScaler()
# scale only numeric columns (automatically pick float columns)
numeric_cols = X_train.select_dtypes(include=['float','int']).columns
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# ------------------------- Model definitions & training -------------------------

@st.cache_data(show_spinner=False)
def train_models(X_train, ysev_train, yfrac_train, ycost_train, max_depth, n_estimators, seed=42):
    # Injury severity: multiclass classification (0..3)
    clf_sev = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed)
    clf_sev.fit(X_train, ysev_train)

    # Fracture risk: binary classification
    clf_frac = RandomForestClassifier(n_estimators=max(50, n_estimators//2), max_depth=max(6, max_depth//2), random_state=seed+1)
    clf_frac.fit(X_train, yfrac_train)

    # Damage cost: regression
    reg_cost = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=seed+2)
    reg_cost.fit(X_train, ycost_train)

    return clf_sev, clf_frac, reg_cost

models_trained = None
if run_training:
    with st.spinner('Training models...'):
        clf_sev, clf_frac, reg_cost = train_models(X_train, ysev_train, yfrac_train, ycost_train, max_depth, n_estimators, int(random_seed))
        models_trained = (clf_sev, clf_frac, reg_cost)
        st.success('Models trained')
        # Optional MLflow logging
        if MLFLOW_AVAILABLE:
            with mlflow.start_run():
                mlflow.log_param('n_samples', len(df))
                mlflow.log_param('n_estimators', n_estimators)
                mlflow.log_param('max_depth', max_depth)
                # simple metrics
                sev_pred = clf_sev.predict(X_test)
                frac_pred = clf_frac.predict(X_test)
                cost_pred = reg_cost.predict(X_test)
                mlflow.log_metric('sev_accuracy', accuracy_score(ysev_test, sev_pred))
                mlflow.log_metric('frac_accuracy', accuracy_score(yfrac_test, frac_pred))
                try:
                    cost_rmse_val = mean_squared_error(ycost_test, cost_pred, squared=False)
                except TypeError:
                    cost_rmse_val = mean_squared_error(ycost_test, cost_pred)
                    cost_rmse_val = cost_rmse_val ** 0.5
                mlflow.log_metric('cost_rmse', float(cost_rmse_val))
                # save models
                tmpdir = tempfile.mkdtemp()
                joblib.dump(clf_sev, os.path.join(tmpdir, 'clf_sev.joblib'))
                joblib.dump(clf_frac, os.path.join(tmpdir, 'clf_frac.joblib'))
                joblib.dump(reg_cost, os.path.join(tmpdir, 'reg_cost.joblib'))
                mlflow.log_artifacts(tmpdir)

# If not trained in this session, train once for the demo (fast)
if models_trained is None:
    clf_sev, clf_frac, reg_cost = train_models(X_train, ysev_train, yfrac_train, ycost_train, max_depth, n_estimators, int(random_seed))
else:
    clf_sev, clf_frac, reg_cost = models_trained

# ------------------------- Evaluate & show metrics -------------------------
st.subheader("Model evaluation on test set")
sev_pred = clf_sev.predict(X_test)
frac_pred = clf_frac.predict(X_test)
cost_pred = reg_cost.predict(X_test)

col1, col2, col3 = st.columns(3)
with col1:
    st.write("**Injury severity (multiclass)**")
    st.write(pd.DataFrame(classification_report(ysev_test, sev_pred, output_dict=True)).transpose())
with col2:
    st.write("**Fracture risk (binary)**")
    st.write(pd.DataFrame(classification_report(yfrac_test, frac_pred, output_dict=True)).transpose())
with col3:
    st.write("**Damage cost (regression)**")
    try:
        rmse_val = mean_squared_error(ycost_test, cost_pred, squared=False)
    except TypeError:
        rmse_val = mean_squared_error(ycost_test, cost_pred)
        rmse_val = rmse_val ** 0.5
    st.metric("RMSE", float(rmse_val))

# ------------------------- Explainability (SHAP) -------------------------
st.subheader("Explainability: SHAP global & local explanations")
if st.checkbox('Show global SHAP importance (may be slow)', value=True):
    # Use TreeExplainer for RandomForest
    explainer_sev = shap.TreeExplainer(clf_sev)
    shap_values_sev = explainer_sev.shap_values(X_test)

    # Global feature importance for severity (mean abs shap across classes)
    # Compute SHAP values robustly and handle multiclass/binary cases
    if 'explainer_sev' not in globals():
        explainer_sev = shap.TreeExplainer(clf_sev)
    shap_values_sev = explainer_sev.shap_values(X_test)

    if isinstance(shap_values_sev, list):
        # multiclass: list of arrays shape (n_samples, n_features)
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values_sev], axis=0)
    else:
        # binary/regression: single array
        mean_abs = np.abs(shap_values_sev).mean(axis=0)

    mean_abs = np.asarray(mean_abs).ravel()
    n_feats = X_test.shape[1]
    if mean_abs.shape[0] != n_feats:
        st.warning(f"SHAP output length ({mean_abs.shape[0]}) != number of features ({n_feats}). Attempting to align by truncation/padding.")
        if mean_abs.shape[0] > n_feats:
            mean_abs = mean_abs[:n_feats]
        else:
            mean_abs = np.pad(mean_abs, (0, n_feats - mean_abs.shape[0]), constant_values=0.0)

    feat_imp = pd.DataFrame({'feature': X_test.columns, 'mean_abs_shap': mean_abs}).sort_values('mean_abs_shap', ascending=False)
    st.write("Top features for injury severity")
    st.table(feat_imp.head(10))
    # Simple bar plot
    fig, ax = plt.subplots()
    ax.barh(feat_imp['feature'].head(10)[::-1], feat_imp['mean_abs_shap'].head(10)[::-1])
    ax.set_xlabel('mean(|SHAP value|)')
    st.pyplot(fig)

# Local explanation: pick an instance and show force_plot / decision plot
st.markdown("---")
st.subheader("Interactive scenario simulator & local explanation")
# create an input form by using median values
example_idx = st.number_input('Pick a test-row index for explanation (index into test set)', min_value=0, max_value=len(X_test)-1, value=0)
example = X_test.reset_index(drop=True).loc[example_idx]

st.write('Base features (encoded):')
st.write(example)

# Show prediction for the chosen example
pred_sev = clf_sev.predict(example.values.reshape(1, -1))[0]
pred_sev_proba = clf_sev.predict_proba(example.values.reshape(1, -1))[0]
pred_frac = clf_frac.predict(example.values.reshape(1, -1))[0]
pred_frac_proba = clf_frac.predict_proba(example.values.reshape(1, -1))[0][1]
pred_cost_val = reg_cost.predict(example.values.reshape(1, -1))[0]

st.write(f"Predicted injury severity: {pred_sev}  (class probabilities: {np.round(pred_sev_proba,3)})")
st.write(f"Predicted fracture risk: {pred_frac}  (probability: {pred_frac_proba:.3f})")
st.write(f"Predicted damage cost (USD): {pred_cost_val:.2f}")

# --- Vehicle damage image analysis (demo) ---
st.markdown("**Upload vehicle damage photo to extract image-based damage score (demo)**")
uploaded_img = st.file_uploader("Upload damage image (jpg/png)", type=['jpg','jpeg','png'])
damage_score = None
if uploaded_img is not None:
    try:
        img = Image.open(uploaded_img).convert('RGB')
        st.image(img, caption='Uploaded damage image', use_column_width=True)
    except Exception as e:
        st.error("Failed to read image: "+str(e))
    if TORCH_AVAILABLE:
        st.write("Running pretrained ResNet18 to extract damage features...")
        try:
            model = models.resnet18(pretrained=True)
            model.eval()
            # feature extractor: remove final fc
            feat_model = torch.nn.Sequential(*list(model.children())[:-1])
            preprocess = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
            inp = preprocess(img).unsqueeze(0)
            with torch.no_grad():
                feats = feat_model(inp)
                feats = feats.reshape(feats.shape[0], -1).cpu().numpy()
            # Map feature vector to a 0-1 damage score (demo heuristic)
            damage_score = float(1/(1+np.exp(- (feats.mean()))))
            st.write(f"Image damage score (0-1): {damage_score:.3f}")
        except Exception as e:
            st.write("Image model failed to run:", e)
            damage_score = float(np.random.rand())
    else:
        st.info("PyTorch not available; using a simple image heuristic (mean brightness) to estimate damage score for demo.")
        try:
            # Convert to grayscale and resize for a stable statistic
            gray = img.convert('L').resize((224, 224))
            arr = np.array(gray).astype(float)
            mean_brightness = arr.mean()
            # Map brightness -> damage score: darker images -> higher damage
            damage_score = float(np.clip(1.0 - (mean_brightness / 255.0), 0.0, 1.0))
            st.write(f"Image heuristic (mean brightness) -> damage score: {damage_score:.3f}")
        except Exception as e:
            st.warning("Image heuristic failed; falling back to a random demo score.")
            damage_score = float(np.random.rand())

    # Adjust model outputs heuristically based on image damage_score
    if damage_score is not None:
        st.markdown("**Adjusted predictions using image damage score (demo heuristic)**")
        # compute expected severity from model probabilities
        p = clf_sev.predict_proba(example.values.reshape(1,-1))[0]
        expected_sev = np.dot(p, np.arange(len(p)))
        # adjust expected severity slightly proportional to damage score
        adjusted_expected_sev = expected_sev + 0.6*(damage_score-0.5)
        adjusted_expected_sev = np.clip(adjusted_expected_sev, 0, len(p)-1)
        adjusted_sev_class = int(round(adjusted_expected_sev))
        adjusted_frac_prob = np.clip(pred_frac_proba + 0.25*damage_score, 0,1)
        adjusted_cost = pred_cost_val*(1 + 0.4*damage_score)
        st.write(f"Original expected severity: {expected_sev:.2f} -> Adjusted expected severity: {adjusted_expected_sev:.2f} -> Adjusted class: {adjusted_sev_class}")
        st.write(f"Original fracture prob: {pred_frac_proba:.3f} -> Adjusted: {adjusted_frac_prob:.3f}")
        st.write(f"Original damage cost: {pred_cost_val:.2f} -> Adjusted cost: {adjusted_cost:.2f}")
        st.metric("Damage image score", f"{damage_score:.3f}")

if st.checkbox('Show local SHAP values for this instance'):
    # decision_plot for multiclass
    try:
        shap.initjs()
        fig_local = shap.force_plot(explainer_sev.expected_value[0], shap_values_sev[0][example_idx,:], example.values, matplotlib=True, show=False)
        st.pyplot(fig_local)
    except Exception as e:
        st.write('Local SHAP plotting failed in this environment. Showing numeric SHAP instead.')
        local_shap = pd.Series(shap_values_sev[0][example_idx,:], index=X_test.columns)
        st.write(local_shap.sort_values(ascending=False).head(10))

# ------------------------- Simple Counterfactual search -------------------------
st.subheader("Simple counterfactual generator (greedy) — find minimal change to reduce severity")

def greedy_counterfactual_search(model, x0, target_class, X_ref, max_steps=10, step_scale=0.1):
    """Very simple greedy search that perturbs numeric features along direction of negative SHAP to try to change predicted class.
    This is *not* a certified counterfactual algorithm — replace with DiCE or Alibi for production.
    """
    x = x0.copy()
    expl = shap.TreeExplainer(model)
    for step in range(max_steps):
        pred = model.predict(x.reshape(1,-1))[0]
        if pred == target_class:
            return x, True, step
        # compute shap values for current x, use class-specific shap if multiclass
        sv = expl.shap_values(x.reshape(1,-1))
        if isinstance(sv, list):
            # pick array corresponding to predicted class
            sv_class = sv[pred][0]
        else:
            sv_class = sv[0]
        # select top-k features contributing positively to current prediction
        idxs = np.argsort(-np.abs(sv_class))[:3]
        for idx in idxs:
            # move feature a small step opposite to sign of shap (to reduce contribution)
            sign = np.sign(sv_class[idx])
            if np.isfinite(x[idx]):
                x[idx] = x[idx] - sign * step_scale * (np.abs(x[idx]) + 1)
    return x, False, max_steps

if st.button('Run counterfactual to reduce predicted severity by 1 level'):
    current_pred = pred_sev
    target = max(0, current_pred-1)
    x0 = example.values.copy()
    cf, success, steps = greedy_counterfactual_search(clf_sev, x0, target, X_train.values)
    if success:
        st.success(f'Found counterfactual in {steps} steps')
        st.write('Original prediction:', current_pred)
        st.write('Counterfactual prediction:', clf_sev.predict(cf.reshape(1,-1))[0])
        # show top changed features
        diffs = pd.Series(cf - x0, index=X_test.columns).abs().sort_values(ascending=False)
        st.write('Top feature changes (encoded):')
        st.write(diffs.head(8))
    else:
        st.warning('No counterfactual found within budget. Use a stronger solver (DiCE) for production.')

# ------------------------- Scenario stress-testing & risk heatmaps -------------------------
st.subheader('Scenario simulator: stress test a scenario across speeds/angles')
with st.expander('Setup scenario (base values)'):
    base_speed = st.slider('Base speed (km/h)', 0, 200, int(df['speed'].median()))
    base_angle = st.slider('Impact angle (deg)', 0, 180, int(df['impact_angle'].median()))
    base_vehicle = st.selectbox('Vehicle type', options=[0,1,2,3], index=0)
    base_structure = st.slider('Structure integrity (0 worst - 1 best)', 0.0, 1.0, float(df['structure_integrity'].median()))

# build grid
speeds = np.linspace(max(5, base_speed-30), min(180, base_speed+60), 15)
angles = np.linspace(0,180,15)
heatmap = np.zeros((len(speeds), len(angles)))
for i,s in enumerate(speeds):
    for j,a in enumerate(angles):
        # create encoded feature vector
        row = pd.DataFrame([{
            'speed': s,
            'impact_angle': a,
            'vehicle_type': base_vehicle,
            'occupant_age': 40,
            'occupant_seat': 0,
            'airbag': 1,
            'restraint': 1,
            'crash_location': 0,
            'structure_integrity': base_structure,
            'road_condition': 0,
            'speed_diff': 0
        }])
        row_enc = pd.get_dummies(row.astype({'vehicle_type':'category','occupant_seat':'category','crash_location':'category','road_condition':'category'}), drop_first=True)
        # align columns
        for c in X_test.columns:
            if c not in row_enc.columns:
                row_enc[c] = 0
        row_enc = row_enc[X_test.columns]
        row_enc[numeric_cols] = scaler.transform(row_enc[numeric_cols])
        p = clf_sev.predict_proba(row_enc)[0]
        # use expected severity (weighted)
        expected_sev = np.dot(p, np.arange(len(p)))
        heatmap[i,j] = expected_sev

fig2, ax2 = plt.subplots(figsize=(6,4))
im = ax2.imshow(heatmap, aspect='auto', origin='lower', extent=[angles.min(), angles.max(), speeds.min(), speeds.max()])
ax2.set_xlabel('Impact angle (deg)')
ax2.set_ylabel('Speed (km/h)')
ax2.set_title('Expected injury severity')
fig2.colorbar(im, ax=ax2, label='Expected severity')
st.pyplot(fig2)

# ------------------------- Save/Download models -------------------------
st.subheader('Save trained models')
if st.button('Save models to disk'):
    outdir = st.text_input('Output directory', value='models_out')
    os.makedirs(outdir, exist_ok=True)
    joblib.dump(clf_sev, os.path.join(outdir, 'clf_sev.joblib'))
    joblib.dump(clf_frac, os.path.join(outdir, 'clf_frac.joblib'))
    joblib.dump(reg_cost, os.path.join(outdir, 'reg_cost.joblib'))
    st.success(f'Models saved to {outdir}')

st.markdown('---')
st.caption('This demo is a scaffold. For production: replace synthetic data with real crash data, add feature provenance, proper validation (temporal/holdout), stronger counterfactual engines (DiCE), causal discovery, and fairness checks.')


# Requirements hint printed for convenience
st.sidebar.markdown('''
**Suggested requirements**

```
streamlit
pandas
scikit-learn
shap
matplotlib
joblib
mlflow  # optional
```
''')
