"""Predict English football results using only historical pre-match information."""
from pathlib import Path
from collections import defaultdict, deque
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix, classification_report
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; FIG=ROOT/'figures'
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def load():
    frames=[]
    for year in range(15,25):
        season=f'{year:02d}{year+1:02d}'
        for div in ['E0','E1','E2','E3']:
            p=DATA/f'{season}_{div}.csv'
            if not p.exists():
                p.write_bytes(urlopen(f'https://football-data.co.uk/mmz4281/{season}/{div}.csv',timeout=60).read())
            x=pd.read_csv(p,encoding='latin1',usecols=['Date','HomeTeam','AwayTeam','FTHG','FTAG','FTR'])
            x['date']=pd.to_datetime(x.Date,dayfirst=True,format='mixed',errors='coerce')
            # Compatibility with pandas versions without format='mixed'
            if x.date.isna().all(): x['date']=pd.to_datetime(x.Date,dayfirst=True,errors='coerce')
            x['season']=season; x['division']=div
            frames.append(x.drop(columns='Date'))
    raw=pd.concat(frames,ignore_index=True)
    clean=raw.dropna().query("FTR in ['H','D','A']").drop_duplicates(['date','division','HomeTeam','AwayTeam']).sort_values('date')
    return raw,clean
def features(df):
    hist=defaultdict(lambda:deque(maxlen=5)); elo=defaultdict(lambda:1500.)
    rows=[]
    def stats(team):
        a=np.array(hist[team]); return a.mean(axis=0) if len(a) else [1.3,1.3,1.3]
    for date,group in df.groupby('date',sort=True):
        for r in group.itertuples():
            h,a=r.HomeTeam,r.AwayTeam
            hs,aws=stats(h),stats(a)
            rows.append(dict(date=date,season=r.season,division=r.division,target=r.FTR,
                elo_diff=elo[h]-elo[a],home_points=hs[0],away_points=aws[0],
                home_scored=hs[1],away_scored=aws[1],home_conceded=hs[2],away_conceded=aws[2],
                home_history=len(hist[h]),away_history=len(hist[a]),tier=int(r.division[1])))
        for r in group.itertuples():
            h,a=r.HomeTeam,r.AwayTeam; hg,ag=r.FTHG,r.FTAG
            hp,ap=(3,0) if hg>ag else (0,3) if hg<ag else (1,1)
            hist[h].append([hp,hg,ag]); hist[a].append([ap,ag,hg])
            expected=1/(1+10**((elo[a]-elo[h]-65)/400))
            delta=20*((1 if hp==3 else .5 if hp==1 else 0)-expected)
            elo[h]+=delta; elo[a]-=delta
    return pd.DataFrame(rows)
def run():
    raw,clean=load(); df=features(clean)
    cols=[c for c in df if c not in ['date','season','division','target']]
    train=df[df.season<'2324']; test=df[df.season>='2324']
    X,y=train[cols],train.target; Xt,yt=test[cols],test.target
    models={'Majority baseline':DummyClassifier(strategy='most_frequent'),'Logistic regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)), 'Random forest':RandomForestClassifier(n_estimators=250,max_depth=8,min_samples_leaf=30,random_state=42,n_jobs=-1)}
    labels=['A','D','H']; results={}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(7,3)); df.target.value_counts().reindex(labels).plot.bar(ax=ax,color=['#3976a8','#a3a8b5','#13866d'],rot=0); ax.set(ylabel='Matches',xlabel='Outcome',title='Match outcome distribution'); fig.tight_layout(); fig.savefig(FIG/'outcomes.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3)); df.groupby('season').size().plot.bar(ax=ax,color='#3976a8',rot=0);ax.set(ylabel='Matches',title='Samples by season');fig.tight_layout();fig.savefig(FIG/'seasons.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.4))
    for name,m in models.items():
        m.fit(X,y); p=m.predict(Xt); pro=m.predict_proba(Xt); cm=confusion_matrix(yt,p,labels=labels)
        results[name]={'accuracy':accuracy_score(yt,p),'macro_f1':f1_score(yt,p,average='macro'), 'log_loss':log_loss(yt,pro,labels=m.classes_), 'matrix':cm.tolist(),'report':classification_report(yt,p,labels=labels,output_dict=True,zero_division=0)}
        if name!='Majority baseline':
            ax=axes[0 if name=='Logistic regression' else 1];ax.imshow(cm,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,title=name,xlabel='Predicted',ylabel='Actual')
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout();fig.savefig(FIG/'confusion.png',dpi=180);plt.close(fig)
    imp=pd.Series(models['Random forest'].feature_importances_,index=cols).sort_values()
    fig,ax=plt.subplots(figsize=(7,3.7));imp.plot.barh(ax=ax,color='#13866d');ax.set(xlabel='Mean impurity-based importance',title='Random forest feature importance');fig.tight_layout();fig.savefig(FIG/'importance.png',dpi=160);plt.close(fig)
    out={'raw':len(raw),'clean':len(clean),'train':len(train),'test':len(test),'counts':df.target.value_counts().to_dict(),'test_counts':yt.value_counts().to_dict(),'features':cols,'models':results,'importance':imp.to_dict(),'seasons':df.groupby('season').size().to_dict()}
    (ROOT/'results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':run()
