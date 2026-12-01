import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score
from src.data import load_dataset, validate_dataset
from src.modeling import FEATURES, TARGET, evaluate_models, cross_validate_best, save_model, predict_one, permutation_importances, curves

st.set_page_config(page_title="MachineGuard Pro | Predictive Maintenance", page_icon="⚙️", layout="wide")
st.markdown("""<style>
.stApp{background:#f4f7fb}.block-container{padding-top:1.4rem;max-width:1450px}
.hero{background:linear-gradient(120deg,#10243e,#145b70);padding:26px 30px;border-radius:18px;color:white;margin-bottom:20px}
.hero h1{color:white;margin:0;font-size:2.25rem}.hero p{color:#d8e8f1;margin:.5rem 0 0}
[data-testid="stMetric"]{background:white;padding:15px;border-radius:12px;border:1px solid #e2e8f0}
.section{background:white;padding:18px;border:1px solid #e4eaf1;border-radius:14px}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>⚙️ MachineGuard Pro</h1><p>AI-powered industrial machine failure prediction & predictive maintenance analytics</p></div>', unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading machine dataset...")
def get_data():
    data, source, official = load_dataset(prefer_official=True)
    return validate_dataset(data), source, official

@st.cache_resource(show_spinner="Training and evaluating 7 machine-learning models. This may take a little time...")
def get_results(data_json):
    data = pd.read_json(data_json, orient="split")
    return evaluate_models(data)

try:
    df, source, official = get_data()
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.stop()
if official:
    st.success(f"Dataset source: {source}. The official UCI dataset is synthetic benchmark data, not live factory telemetry.")
else:
    st.warning(f"{source}. Metrics are for a generated demo dataset only. For your final placement evaluation, run with the official UCI AI4I dataset (internet required on first startup).")

with st.sidebar:
    st.title("MachineGuard Pro")
    page = st.radio("Navigation", ["Project Overview", "Model Lab & Evaluation", "Live Prediction", "Batch Prediction", "Explainability"])
    st.divider()
    st.caption("ML classification • Model evaluation • Decision support")
    st.caption(f"Rows: {len(df):,} | Failure rate: {df[TARGET].mean()*100:.2f}%")

if page == "Project Overview":
    st.subheader("Project at a glance")
    a,b,c,d=st.columns(4)
    a.metric("Dataset rows",f"{len(df):,}")
    b.metric("Input features",len(FEATURES))
    c.metric("Failure cases",f"{int(df[TARGET].sum()):,}")
    d.metric("Failure rate",f"{df[TARGET].mean()*100:.2f}%")
    st.markdown("### What problem does it solve?")
    st.write("Unexpected machine downtime can interrupt production and increase maintenance cost. MachineGuard analyzes operating readings and estimates whether a machine record resembles a failure case in the training dataset. It is a decision-support prototype, not a certified safety or maintenance controller.")
    left,right=st.columns(2)
    with left:
        st.markdown("#### Dataset preview")
        st.dataframe(df.head(12),use_container_width=True)
    with right:
        st.markdown("#### Target class distribution")
        counts=df[TARGET].value_counts().rename(index={0:"No failure",1:"Failure"})
        st.bar_chart(counts)
    st.markdown("#### Project workflow")
    st.code("Dataset → Data validation → Leakage-safe feature selection → Stratified train/test split → Preprocessing pipeline → 7 classifiers → Metrics & plots → Prediction / report",language="text")
    st.markdown("### Data quality and relationships")
    q1, q2 = st.columns(2)
    with q1:
        st.markdown("#### Missing values by column")
        missing = df.isna().sum().rename("Missing values").to_frame()
        st.dataframe(missing, use_container_width=True)
    with q2:
        st.markdown("#### Numeric feature correlation")
        numeric = df[FEATURES[1:] + [TARGET]].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(numeric, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(numeric.columns)), labels=numeric.columns, rotation=70, ha="right", fontsize=7)
        ax.set_yticks(range(len(numeric.index)), labels=numeric.index, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.info("Important: UCI AI4I 2020 is a synthetic benchmark dataset with 10,000 records. Good benchmark performance does not guarantee the same performance on real factory machines.")

elif page == "Model Lab & Evaluation":
    st.subheader("Train, compare and evaluate ML algorithms")
    st.write("All models use the same stratified 80/20 hold-out split, same input features and preprocessing pipeline. The best model is selected by hold-out F1-score, with Recall as tie-breaker.")
    with st.spinner("Preparing evaluation results..."):
        bundle=get_results(df.to_json(orient="split"))
    metrics=bundle["results"]
    st.markdown("### Model comparison")
    st.dataframe(metrics.style.format({c:"{:.4f}" for c in metrics.columns if c!="Model"}).highlight_max(subset=["Accuracy","Precision","Recall","F1-score","ROC-AUC","PR-AUC","Specificity","Balanced Accuracy"],color="#d9f2e6"),use_container_width=True)
    st.download_button("Download model comparison CSV",metrics.to_csv(index=False).encode(),"model_comparison.csv","text/csv")
    best=bundle["best_name"]
    st.success(f"Best model by test F1-score: {best}")
    row=metrics.iloc[0]
    cols=st.columns(4)
    for col,label in zip(cols,["Accuracy","Precision","Recall","F1-score"]): col.metric(label,f"{row[label]:.4f}")
    st.markdown("### Detailed evaluation")
    selected=st.selectbox("Choose a model",list(bundle["fitted"].keys()),index=list(bundle["fitted"].keys()).index(best))
    pred=bundle["predictions"][selected]["pred"]; prob=bundle["predictions"][selected]["prob"]
    y_test=bundle["y_test"]
    cm=confusion_matrix(y_test,pred,labels=[0,1])
    col1,col2=st.columns(2)
    with col1:
        st.markdown("#### Confusion matrix")
        fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(cm,cmap="Blues"); ax.set_xticks([0,1],labels=["Predicted 0","Predicted 1"]); ax.set_yticks([0,1],labels=["Actual 0","Actual 1"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center",fontsize=13)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.caption("TN: normal correctly identified • FP: false alarm • FN: missed failure • TP: failure correctly identified")
    with col2:
        st.markdown("#### Classification report")
        report=classification_report(y_test,pred,target_names=["No failure","Failure"],output_dict=True,zero_division=0)
        st.dataframe(pd.DataFrame(report).T.style.format("{:.3f}"),use_container_width=True)
    st.markdown("#### ROC and Precision–Recall curves")
    curve_data = curves(y_test, prob)
    roc_col, pr_col = st.columns(2)
    with roc_col:
        fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(curve_data["fpr"], curve_data["tpr"], label=f"AUC = {roc_auc_score(y_test, prob):.3f}"); ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.set_title("ROC curve"); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with pr_col:
        from sklearn.metrics import average_precision_score
        fig, ax = plt.subplots(figsize=(5, 4)); ax.plot(curve_data["recall"], curve_data["precision"], label=f"AP = {average_precision_score(y_test, prob):.3f}"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision–Recall curve"); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    cv=st.checkbox("Run 3-fold cross-validation for the selected model (takes extra time)",value=False)
    if cv:
        with st.spinner("Running cross-validation on training split..."):
            scores=cross_validate_best(selected,bundle["X_train"],bundle["y_train"],folds=3)
        st.metric("Mean CV F1-score",f"{scores.mean():.4f}",f"Std: {scores.std():.4f}")
        st.write("Fold F1 scores:",", ".join(f"{x:.4f}" for x in scores))
    save_model(bundle["fitted"][best],best,metrics.iloc[0].to_dict())
    st.caption("The selected best pipeline is saved locally under artifacts/ when the app runs. Cloud app storage may be ephemeral.")

elif page == "Live Prediction":
    st.subheader("Estimate failure risk for one machine record")
    with st.spinner("Training models for prediction..."):
        bundle=get_results(df.to_json(orient="split"))
    chosen=st.selectbox("Prediction model",list(bundle["fitted"].keys()),index=list(bundle["fitted"].keys()).index(bundle["best_name"]))
    left,right=st.columns(2)
    with left:
        typ=st.selectbox("Machine type",["L","M","H"])
        air=st.number_input("Air temperature [K]",250.0,400.0,300.0,0.1)
        process=st.number_input("Process temperature [K]",250.0,450.0,310.0,0.1)
    with right:
        rpm=st.number_input("Rotational speed [rpm]",500,5000,1500,10)
        torque=st.number_input("Torque [Nm]",1.0,100.0,40.0,0.5)
        wear=st.number_input("Tool wear [min]",0,500,100,1)
    threshold=st.slider("Failure alert threshold",0.10,0.90,0.50,0.05)
    if st.button("Assess Machine Risk",type="primary",use_container_width=True):
        values={"Type":typ,"Air temperature [K]":air,"Process temperature [K]":process,"Rotational speed [rpm]":rpm,"Torque [Nm]":torque,"Tool wear [min]":wear}
        label,prob=predict_one(bundle["fitted"][chosen],values,threshold)
        m1,m2=st.columns(2); m1.metric("Estimated failure probability",f"{prob*100:.2f}%"); m2.metric("Model decision", "Failure risk" if label else "No failure predicted")
        if prob>=threshold: st.error("Elevated model-estimated risk. Review the readings and follow your organization's maintenance procedure.")
        else: st.success("Model-estimated risk is below the selected alert threshold. Continue normal monitoring.")
        st.caption("This is a model probability estimate, not a calibrated physical failure probability or safety guarantee.")

elif page == "Batch Prediction":
    st.subheader("Analyze multiple machine records")
    with st.spinner("Preparing prediction model..."):
        bundle=get_results(df.to_json(orient="split"))
    up=st.file_uploader("Upload CSV with machine input columns",type=["csv"])
    st.caption("Required columns: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min].")
    st.download_button("Download sample CSV",df[FEATURES].head(20).to_csv(index=False).encode(),"sample_machine_readings.csv","text/csv")
    if up is not None:
        try:
            batch=pd.read_csv(up)
            missing=[c for c in FEATURES if c not in batch.columns]
            if missing: st.error("Missing columns: "+", ".join(missing))
            else:
                model_name=st.selectbox("Model for batch",list(bundle["fitted"].keys()),index=list(bundle["fitted"].keys()).index(bundle["best_name"]))
                threshold=st.slider("Batch threshold",0.1,0.9,0.5,0.05,key="batch_threshold")
                if st.button("Run batch analysis",type="primary"):
                    model=bundle["fitted"][model_name]; probs=model.predict_proba(batch[FEATURES])[:,1]
                    out=batch.copy(); out["Failure probability"] = probs; out["Predicted failure"]=(probs>=threshold).astype(int); out["Risk category"]=pd.cut(probs,bins=[-0.001,0.3,0.6,1.001],labels=["Low","Medium","High"])
                    st.dataframe(out,use_container_width=True); st.download_button("Download prediction results",out.to_csv(index=False).encode(),"machineguard_batch_predictions.csv","text/csv")
        except Exception as exc: st.error(f"Could not process CSV: {exc}")

elif page == "Explainability":
    st.subheader("Understand which inputs influence predictions")
    with st.spinner("Calculating model and permutation importance..."):
        bundle=get_results(df.to_json(orient="split"))
    name=st.selectbox("Model",list(bundle["fitted"].keys()),index=list(bundle["fitted"].keys()).index(bundle["best_name"]),key="explain_model")
    with st.spinner("Computing permutation importance on held-out data..."):
        imp=permutation_importances(bundle["fitted"][name],bundle["X_test"],bundle["y_test"])
    st.write("Permutation importance measures the drop in test-set F1 when one feature is shuffled. It is model-agnostic and computed on held-out data.")
    st.dataframe(imp.style.format({"Importance":"{:.5f}","Std":"{:.5f}"}),use_container_width=True)
    st.bar_chart(imp.set_index("Feature")["Importance"])
    st.caption("Importance is not causation. Correlated inputs can share or mask importance.")

st.divider()
st.caption("MachineGuard Pro • Academic / portfolio prototype • Benchmark predictions are not certified industrial safety advice.")
