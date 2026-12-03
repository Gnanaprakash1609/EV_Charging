"""
EV Charging Station Usage Modelling for Infrastructure Placement

Usage:  python ev_analysis.py [path_to_real_kaggle_csv]
Expected columns (rename in load_real() if your CSV differs):
  station_id, latitude, longitude, connection_time, disconnect_time, energy_kwh
If no CSV is given, a synthetic dataset with the same schema is generated.
"""
import sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

def simulate(n_st=60, days=365):
    # city-like area with 4 demand hubs (CBD, mall, campus, highway)
    hubs = np.array([[28.60,77.20,1.0],[28.65,77.28,0.8],[28.55,77.15,0.6],[28.70,77.10,0.5]])
    st = []
    for i in range(n_st):
        h = hubs[rng.choice(4, p=hubs[:,2]/hubs[:,2].sum())]
        st.append((f"ST{i+1:03d}", h[0]+rng.normal(0,.025), h[1]+rng.normal(0,.025),
                   rng.choice([7,22,50],p=[.5,.35,.15]), rng.uniform(.5,1.6)*h[2]+.3))
    st = pd.DataFrame(st, columns=["station_id","latitude","longitude","power_kw","attract"])
    hp = np.array([.2,.1,.1,.1,.2,.5,1.2,2.4,3.0,2.2,1.6,1.8,2.2,1.9,1.6,1.7,2.2,3.0,3.2,2.6,1.8,1.1,.6,.3])
    rows = []
    for d in range(days):
        date = pd.Timestamp("2023-01-01")+pd.Timedelta(days=d)
        wk = 0.7 if date.dayofweek>=5 else 1.0
        season = 1+0.15*np.sin(2*np.pi*d/365)+0.0004*d
        for _, s in st.iterrows():
            lam = s.attract*wk*season*hp/ hp.mean()*0.12
            for h in range(24):
                for _ in range(rng.poisson(lam[h])):
                    start = date+pd.Timedelta(hours=h, minutes=float(rng.uniform(0,60)))
                    dur = rng.gamma(3,0.9)+0.3
                    e = min(s.power_kw*dur*rng.uniform(.3,.8), rng.uniform(8,60))
                    rows.append((s.station_id,s.latitude,s.longitude,start,start+pd.Timedelta(hours=dur),round(e,2)))
    return pd.DataFrame(rows, columns=["station_id","latitude","longitude","connection_time","disconnect_time","energy_kwh"])

def load_real(p):
    df = pd.read_csv(p, parse_dates=["connection_time","disconnect_time"]); return df

df = load_real(sys.argv[1]) if len(sys.argv)>1 else simulate()
raw_n = len(df)

# ---------- preprocessing ----------
df = df.drop_duplicates().dropna(subset=["station_id","connection_time","disconnect_time","energy_kwh"])
df["duration_h"] = (df.disconnect_time-df.connection_time).dt.total_seconds()/3600
df = df[(df.duration_h>0.05)&(df.duration_h<48)&(df.energy_kwh>0)]
q = df.energy_kwh.quantile(.995); df = df[df.energy_kwh<=q]
df["hour"]=df.connection_time.dt.hour; df["dow"]=df.connection_time.dt.dayofweek
df["month"]=df.connection_time.dt.month; df["date"]=df.connection_time.dt.date
df["weekend"]=(df.dow>=5).astype(int)
clean_n = len(df)

plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
C1,C2,C3="#1f6f8b","#e07a1f","#2e8b57"

# ---------- EDA ----------
fig,ax=plt.subplots(1,2,figsize=(9,3.2))
hr=df.groupby("hour").size(); ax[0].bar(hr.index,hr.values,color=C1); ax[0].set_title("Sessions by hour of day"); ax[0].set_xlabel("Hour"); ax[0].set_ylabel("Sessions")
dw=df.groupby("dow").size(); ax[1].bar(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],dw.values,color=C2); ax[1].set_title("Sessions by day of week")
plt.tight_layout(); plt.savefig("fig_temporal.png",dpi=200); plt.close()

fig,ax=plt.subplots(1,2,figsize=(9,3.2))
ax[0].hist(df.energy_kwh,bins=40,color=C1); ax[0].set_title("Energy delivered per session"); ax[0].set_xlabel("kWh")
ax[1].hist(df.duration_h.clip(upper=12),bins=40,color=C3); ax[1].set_title("Session duration"); ax[1].set_xlabel("Hours")
plt.tight_layout(); plt.savefig("fig_dist.png",dpi=200); plt.close()

pv=df.pivot_table(index="dow",columns="hour",values="energy_kwh",aggfunc="sum")
fig,ax=plt.subplots(figsize=(9,3));im=ax.imshow(pv.values,aspect="auto",cmap="YlOrRd")
ax.set_yticks(range(7));ax.set_yticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]);ax.set_xlabel("Hour");ax.set_title("Energy demand heatmap (kWh)")
plt.colorbar(im,ax=ax);plt.tight_layout();plt.savefig("fig_heat.png",dpi=200);plt.close()

# ---------- station-level features ----------
nd=df.date.nunique()
st=df.groupby("station_id").agg(lat=("latitude","first"),lon=("longitude","first"),
    sessions=("energy_kwh","size"),energy=("energy_kwh","sum"),avg_kwh=("energy_kwh","mean"),
    avg_dur=("duration_h","mean"),peak_share=("hour",lambda h:((h>=17)&(h<=21)).mean())).reset_index()
st["sessions_per_day"]=st.sessions/nd
st["occupancy"]=df.groupby("station_id").duration_h.sum().values/(nd*24)  # single-port assumption
st["utilisation_pct"]=100*st.occupancy
# ---------- clustering ----------
X=StandardScaler().fit_transform(st[["sessions_per_day","avg_kwh","avg_dur","peak_share"]])
from sklearn.metrics import silhouette_score
sil={k:silhouette_score(X,KMeans(k,n_init=10,random_state=0).fit_predict(X)) for k in range(2,6)}
kbest=max(sil,key=sil.get)
st["cluster"]=KMeans(kbest,n_init=10,random_state=0).fit_predict(X)
prof=st.groupby("cluster")[["sessions_per_day","avg_kwh","avg_dur","peak_share","utilisation_pct"]].mean().round(2)
prof["stations"]=st.groupby("cluster").size()
prof=prof.sort_values("sessions_per_day",ascending=False)
labels={c:n for c,n in zip(prof.index,["High-demand","Upper-medium","Medium-demand","Low-demand","Very-low-demand"][:len(prof)])}
st["segment"]=st.cluster.map(labels); prof.index=[labels[c] for c in prof.index]

fig,ax=plt.subplots(figsize=(9,3.2))
ax.plot(list(sil),list(sil.values()),marker="o",color=C1);ax.set_xlabel("k");ax.set_ylabel("Silhouette");ax.set_title(f"K-Means model selection (best k={kbest})")
plt.tight_layout();plt.savefig("fig_sil.png",dpi=200);plt.close()

fig,ax=plt.subplots(figsize=(6.5,4.6))
sc=ax.scatter(st.lon,st.lat,c=st.sessions_per_day,s=40+st.sessions_per_day*25,cmap="viridis",edgecolor="k",lw=.4)
plt.colorbar(sc,label="Sessions / day");ax.set_xlabel("Longitude");ax.set_ylabel("Latitude");ax.set_title("Station locations sized/coloured by demand")
plt.tight_layout();plt.savefig("fig_map.png",dpi=200);plt.close()

# ---------- demand forecasting (hourly, network-wide) ----------
h=df.set_index("connection_time").resample("h").agg(sessions=("energy_kwh","size"),kwh=("energy_kwh","sum"))
full=pd.date_range(h.index.min().floor("D"),h.index.max().ceil("D")-pd.Timedelta(hours=1),freq="h")
h=h.reindex(full,fill_value=0)
f=pd.DataFrame({"y":h.kwh})
f["hour"]=f.index.hour;f["dow"]=f.index.dayofweek;f["month"]=f.index.month;f["weekend"]=(f.dow>=5).astype(int)
f["hs"]=np.sin(2*np.pi*f.hour/24);f["hc"]=np.cos(2*np.pi*f.hour/24)
for L in (1,2,24,168): f[f"lag{L}"]=f.y.shift(L)
f["roll24"]=f.y.shift(1).rolling(24).mean()
f=f.dropna(); cut=int(len(f)*.8); tr,te=f.iloc[:cut],f.iloc[cut:]
feat=[c for c in f.columns if c!="y"]
# baseline: seasonal naive (same hour last week)
naive=te["lag168"]
lr=LinearRegression().fit(tr[feat],tr.y); p_lr=lr.predict(te[feat])
rf=RandomForestRegressor(300,min_samples_leaf=3,n_jobs=-1,random_state=0).fit(tr[feat],tr.y); p_rf=rf.predict(te[feat])
def met(y,p): return dict(MAE=mean_absolute_error(y,p),RMSE=mean_squared_error(y,p)**.5,R2=r2_score(y,p))
res={"Seasonal Naive (t-168h)":met(te.y,naive),"Linear Regression":met(te.y,p_lr),"Random Forest":met(te.y,p_rf)}
imp=pd.Series(rf.feature_importances_,feat).sort_values(ascending=False)

fig,ax=plt.subplots(figsize=(9,3.2)); w=te.iloc[:24*7]
ax.plot(w.index,w.y,label="Actual",color="k",lw=1.2);ax.plot(w.index,p_rf[:24*7],label="Random Forest",color=C2,lw=1.2)
ax.set_title("Hourly energy demand forecast, first test week");ax.set_ylabel("kWh");ax.legend();plt.tight_layout();plt.savefig("fig_fc.png",dpi=200);plt.close()
fig,ax=plt.subplots(figsize=(9,3));imp.head(8)[::-1].plot.barh(ax=ax,color=C3);ax.set_title("Random Forest feature importance");plt.tight_layout();plt.savefig("fig_imp.png",dpi=200);plt.close()

# ---------- placement scoring ----------
def mm(s): return (s-s.min())/(s.max()-s.min()+1e-9)
st["placement_score"]=(0.5*mm(st.sessions_per_day)+0.3*mm(st.utilisation_pct)+0.2*mm(st.peak_share)).round(3)
st=st.sort_values("placement_score",ascending=False)
top=st.head(10)[["station_id","sessions_per_day","utilisation_pct","peak_share","placement_score"]].round(2)
# candidate new sites: centroids of demand-weighted k-means on high/medium stations
hot=st[st.segment.isin(["High-demand","Upper-medium"])]
nk=min(5,len(hot)); km=KMeans(nk,n_init=10,random_state=0).fit(hot[["lat","lon"]],sample_weight=hot.sessions_per_day)
cand=pd.DataFrame(km.cluster_centers_,columns=["lat","lon"]); cand["rank"]=range(1,nk+1)
cand["covered_demand"]=[hot.sessions_per_day[km.labels_==i].sum() for i in range(nk)]
cand=cand.sort_values("covered_demand",ascending=False).reset_index(drop=True); cand["rank"]=cand.index+1
fig,ax=plt.subplots(figsize=(6.5,4.6))
ax.scatter(st.lon,st.lat,c="lightgray",s=25,label="Existing stations")
ax.scatter(hot.lon,hot.lat,c=C1,s=30,label="High/Medium demand")
ax.scatter(cand.lon,cand.lat,marker="*",s=260,c=C2,edgecolor="k",label="Proposed new sites")
for _,r in cand.iterrows(): ax.annotate(f"P{int(r['rank'])}",(r.lon,r.lat),xytext=(6,6),textcoords="offset points",fontweight="bold")
ax.legend(fontsize=8);ax.set_xlabel("Longitude");ax.set_ylabel("Latitude");ax.set_title("Recommended infrastructure expansion sites")
plt.tight_layout();plt.savefig("fig_place.png",dpi=200);plt.close()

peak_h=int(hr.idxmax()); 
out=dict(raw_n=raw_n,clean_n=clean_n,stations=int(df.station_id.nunique()),days=int(nd),
 start=str(df.connection_time.min().date()),end=str(df.connection_time.max().date()),
 total_kwh=float(df.energy_kwh.sum()),avg_kwh=float(df.energy_kwh.mean()),med_dur=float(df.duration_h.median()),
 peak_hour=peak_h,peak_share=float(((df.hour>=17)&(df.hour<=21)).mean()),
 weekend_ratio=float(df[df.weekend==1].groupby("date").size().mean()/df[df.weekend==0].groupby("date").size().mean()),
 kbest=int(kbest),sil=sil,res=res,imp=imp.head(6).round(3).to_dict(),
 train=len(tr),test=len(te))
json.dump(out,open("summary.json","w"),indent=1,default=float)
prof.to_csv("profile.csv");top.to_csv("top.csv",index=False);cand.round(4).to_csv("cand.csv",index=False)
st.to_csv("stations.csv",index=False)
print(json.dumps(out,indent=1,default=float));print(prof);print(top);print(cand)
