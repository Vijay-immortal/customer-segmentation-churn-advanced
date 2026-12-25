"""Advanced customer segmentation + churn. Synthetic seeded data, time-split validation.
Features from months 0-17, churn label = no purchase in months 18-23 (no leakage)."""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, silhouette_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)

# --- synthetic transactions: 12k customers, latent behaviour types ---
N = 12000
types = rng.choice(["champion","loyal","regular","occasional","lapsing"], N, p=[.08,.22,.35,.25,.10])
lam = {"champion":3.2,"loyal":1.8,"regular":0.9,"occasional":0.35,"lapsing":0.8}
spend_mu = {"champion":5.6,"loyal":5.0,"regular":4.5,"occasional":4.0,"lapsing":4.4}
rows=[]
start = pd.Timestamp("2024-01-01")
for cid,(t) in enumerate(types):
    # lapsing customers stop buying after month ~10
    horizon = rng.integers(6,14) if t=="lapsing" else 24
    n_orders = rng.poisson(lam[t]*horizon)
    if n_orders==0: continue
    months = rng.uniform(0,horizon,n_orders)
    for m in months:
        rows.append((cid, start+pd.Timedelta(days=float(m*30.4)),
                     float(np.exp(rng.normal(spend_mu[t],0.55))),
                     int(rng.integers(1,12)), t))
tx = pd.DataFrame(rows, columns=["customer_id","date","amount","items","latent_type"])
tx.to_csv(ROOT/"data/transactions_synthetic.csv", index=False)

cutoff = start + pd.Timedelta(days=18*30.4)
train_tx, future_tx = tx[tx.date<cutoff], tx[tx.date>=cutoff]
active_future = set(future_tx.customer_id)
g = train_tx.groupby("customer_id")
feat = pd.DataFrame({
    "recency_days": (cutoff-g.date.max()).dt.days,
    "frequency": g.size(),
    "monetary": g.amount.sum(),
    "avg_basket": g.amount.mean(),
    "items_per_order": g["items"].mean(),
    "tenure_days": (g.date.max()-g.date.min()).dt.days,
})
feat["churn"] = [0 if i in active_future else 1 for i in feat.index]
feat = feat.reset_index()

# --- segmentation: KMeans on log-RFM, k by silhouette on sample ---
X = np.log1p(feat[["recency_days","frequency","monetary"]])
Xs = StandardScaler().fit_transform(X)
sils={}
for k in range(3,9):
    km=KMeans(k,n_init=10,random_state=42).fit(Xs)
    sils[k]=float(silhouette_score(Xs,km.labels_,sample_size=3000,random_state=42))
best_k=max(sils,key=sils.get)
feat["segment"]=KMeans(best_k,n_init=10,random_state=42).fit_predict(Xs)
prof=feat.groupby("segment").agg(customers=("customer_id","count"),recency=("recency_days","median"),
    frequency=("frequency","median"),monetary=("monetary","median"),churn_rate=("churn","mean")).round(3)
prof.to_csv(ROOT/"outputs/segment_profiles.csv")

# --- churn models ---
cols=["recency_days","frequency","monetary","avg_basket","items_per_order","tenure_days"]
Xtr,Xte,ytr,yte=train_test_split(np.log1p(feat[cols]),feat.churn,test_size=.25,random_state=42,stratify=feat.churn)
sc=StandardScaler().fit(Xtr)
models={"logistic_regression":LogisticRegression(max_iter=1000,class_weight="balanced"),
        "gradient_boosting":HistGradientBoostingClassifier(random_state=42)}
res={}
for name,m in models.items():
    m.fit(sc.transform(Xtr),ytr); p=m.predict_proba(sc.transform(Xte))[:,1]
    res[name]={"roc_auc":round(float(roc_auc_score(yte,p)),4),
               "pr_auc":round(float(average_precision_score(yte,p)),4)}
    if name=="gradient_boosting":
        pred=(p>=0.5).astype(int); cm=confusion_matrix(yte,pred).tolist()
        dec=pd.DataFrame({"y":yte.values,"p":p}); dec["decile"]=pd.qcut(dec.p,10,labels=False)
        lift=dec.groupby("decile").y.mean().round(4)
        lift.to_csv(ROOT/"outputs/churn_lift_by_decile.csv")
        plt.figure(figsize=(7,4)); lift.plot(kind="bar",color="#2563eb")
        plt.ylabel("actual churn rate"); plt.xlabel("predicted-risk decile (9=highest)")
        plt.title("Churn lift by risk decile"); plt.tight_layout()
        plt.savefig(ROOT/"charts/churn_lift.png",dpi=150); plt.close()

plt.figure(figsize=(7,5))
for s,sub in feat.groupby("segment"):
    plt.scatter(np.log1p(sub.frequency),np.log1p(sub.monetary),s=4,alpha=.35,label=f"segment {s}")
plt.xlabel("log frequency"); plt.ylabel("log monetary"); plt.legend(markerscale=3)
plt.title(f"K-Means segments (k={best_k})"); plt.tight_layout()
plt.savefig(ROOT/"charts/segments.png",dpi=150); plt.close()

summary={"data":"SEEDED SYNTHETIC transactions (not real customers)",
 "transactions":int(len(tx)),"customers_modelled":int(len(feat)),
 "churn_rate":round(float(feat.churn.mean()),4),"best_k":int(best_k),
 "silhouette_by_k":{str(k):round(v,4) for k,v in sils.items()},
 "models":res,"confusion_matrix_gb_at_0.5":cm,
 "segment_profiles":prof.reset_index().to_dict("records")}
(ROOT/"outputs/summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
