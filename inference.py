"""Aggregate-only demonstration on fictional workforce cohorts."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss

def fictional_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.uniform(0, 15, n), rng.uniform(0, 10, n), rng.uniform(1, 5, n)])
    p = 1/(1+np.exp(-(-1.4 + .12*x[:,0] - .09*x[:,1] - .35*x[:,2])))
    return x, rng.binomial(1,p)

def train_demo():
    x,y = fictional_data()
    a,b,c,d = train_test_split(x,y,test_size=.2,random_state=42,stratify=y)
    model = LogisticRegression().fit(a,c)
    scores = model.predict_proba(b)[:,1]
    return model, {"test_records":len(d),"roc_auc":float(roc_auc_score(d,scores)), "brier":float(brier_score_loss(d,scores))}

def cohort_summary(model, overtime, tenure, satisfaction, n=200, threshold=.5, seed=123):
    vals = np.asarray([overtime,tenure,satisfaction,threshold],dtype=float)
    if not np.isfinite(vals).all() or not (0<=overtime<=15 and 0<=tenure<=10 and 1<=satisfaction<=5 and 0<=threshold<=1):
        raise ValueError("Scenario outside fictional training ranges")
    if not isinstance(n,int) or not 50<=n<=10000:
        raise ValueError("Cohort size must be 50–10000")
    rng = np.random.default_rng(seed)
    x = np.clip(rng.normal([overtime,tenure,satisfaction],[2,1,.5],(n,3)),[0,0,1],[15,10,5])
    p = model.predict_proba(x)[:,1]
    return {"cohort_size":n,"mean_score":float(p.mean()),"expected_count":float(p.sum()),"above_threshold":int((p>=threshold).sum())}
