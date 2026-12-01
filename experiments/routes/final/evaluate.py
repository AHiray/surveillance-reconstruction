"""Locked final comparison. No model search or modification."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from controls import ARCHIVE, CONFIG, KEY, load, predictions
from models import train_predict
from wastewater_fgr.core import forecast_local_level_kalman

LOCK = json.loads((HERE/"lock.json").read_text())
CONDITIONS = LOCK["conditions"]
SEEDS = LOCK["seeds"]


def archived(protocol):
    controls = pd.read_csv(HERE.parent/"controls/origins.csv.gz")
    controls = controls[(controls.protocol==protocol) & controls.condition.isin(CONDITIONS)]
    archive = pd.read_csv(ARCHIVE/protocol/"origins.csv.gz",dtype={"mask":str})
    archive = archive[archive.condition.isin(CONDITIONS)]
    assert archive.groupby(["split"]+KEY)[["mask","targets"]].nunique().eq(1).all().all()
    ref = archive[archive.method=="kalman"][["split",*KEY,"mask","targets","retained","original","mae"]].rename(columns={"mae":"kalman"})
    out=[]
    for seed in SEEDS:
        g=controls[controls.seed==seed]
        index=["split",*KEY,"targets"]
        w=g.pivot(index=index,columns="method",values="mae").reset_index()
        paired=ref.merge(w,on=index,how="outer",validate="one_to_one",indicator=True)
        assert paired._merge.eq("both").all()
        out.append(paired.assign(seed=seed,A=paired[LOCK["A"]],B=paired[LOCK["B"][protocol]]))
    return pd.concat(out).assign(protocol=protocol)


def fresh_tycho():
    start,end=LOCK["heldout_tycho"]
    rows=load("tycho",end=end)
    rows=[r for r in rows if r["split"] in ("train","validation") or r["origin"]>=start]
    meta=[]
    for r in rows:
        if r["split"]!="test": continue
        x=r["x"]; pos=np.flatnonzero(np.isfinite(x))
        y=forecast_local_level_kalman(len(x)-1,pos,x[pos],1,q_over_r=CONFIG["kalman_q_over_r"])
        meta.append({**{k:r[k] for k in KEY},"mask":"".join(np.where(np.isfinite(x),"1","0")),
                     "original":np.isfinite(r["raw"]).sum(),"retained":len(pos),
                     "targets":json.dumps(r["truth"].tolist()),"kalman":abs(y-r["truth"]).mean()})
    info=pd.DataFrame(meta)
    original_val=pd.read_csv(HERE.parent/"controls/origins.csv.gz").query("protocol=='tycho' and split=='validation'")
    frames=[]
    for seed in SEEDS:
        CONFIG["seed"]=seed
        paired=info.copy()
        for col,method in [("A",LOCK["A"]),("B",LOCK["B"]["tycho"])]:
            pred,_=train_predict(rows,method)
            df=predictions(rows,pred,method,seed)
            val=df[df.split=="validation"].set_index(KEY).sort_index()
            ref=original_val[(original_val.seed==seed)&(original_val.method==method)].set_index(KEY).sort_index()
            pd.testing.assert_series_equal(val.targets,ref.targets)
            np.testing.assert_allclose(val.mae,ref.mae,rtol=2e-5,atol=0.001)
            pred=df[df.split=="test"][[*KEY,"targets","mae","prediction"]].rename(columns={"mae":col,"prediction":col+"_prediction"})
            paired=paired.merge(pred,on=[*KEY,"targets"],how="outer",validate="one_to_one",indicator=True)
            assert paired._merge.eq("both").all()
            paired=paired.drop(columns="_merge")
        frames.append(paired.assign(seed=seed))
    return pd.concat(frames).query("condition in @CONDITIONS").assign(protocol="tycho",split="new_holdout")


def run(dest):
    dest.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data=pd.concat([archived("tycho"),archived("cdc_matched"),fresh_tycho()],ignore_index=True)
    key=["protocol","split","stream","origin"]
    assert data.groupby(key).condition.nunique().eq(3).all()
    assert data.groupby(key)[["targets","retained","original"]].nunique().eq(1).all().all()
    assert data.retained.eq((data.original+1)//2).all()
    assert data.groupby(key+["condition"]).seed.nunique().eq(len(SEEDS)).all()
    assert data.groupby(key+["condition"]).mask.nunique().eq(1).all()
    assert data[["A","B","kalman"]].notna().all().all()
    data["delta"]=data.A-data.B
    fields=[*key,"condition","seed","targets","mask","original","retained","A","B","kalman","delta"]
    data[fields].to_csv(dest/"paired_origins.csv.gz",index=False)
    data[data.split=="new_holdout"][[*fields,"A_prediction","B_prediction"]].to_csv(dest/"new_tycho_predictions.csv.gz",index=False)
    group=["protocol","split","condition"]
    scores=["A","B","delta","kalman"]
    site=data.groupby(group+["seed","stream"])[scores].mean()
    site.to_csv(dest/"paired_series.csv")
    byseed=site.groupby(group+["seed"]).mean()
    byseed.to_csv(dest/"by_seed.csv")
    table=byseed.groupby(group).mean()
    counts=data[data.seed==SEEDS[0]].groupby(group)
    table["n_origins"]=counts.size()
    table["n_series"]=counts.stream.nunique()
    table["mean_retained"]=counts.retained.mean()
    table["coverage"]=1.
    table.reset_index().to_csv(dest/"main.csv",index=False)
    render(table.reset_index(),dest)


def render(table,dest):
    labels={"new_holdout":"新留出","validation":"验证集（选 B）","test":"已查看测试集（回顾性）"}
    dates={"tycho":{"validation":"1950–51","test":"1952–53","new_holdout":"1956–57"},
           "cdc_matched":{"validation":"2024","test":"2025–26"}}
    lines=["# 同样少的观测下，两条路线的未来预测 MAE","",
           "A 为线性插值、尾部持平并输入真实观测掩码的 Grid-GRU。B 在各数据源的原等数量协议验证集上独立锁定，两者均选中时间感知 GRU。差值为同一窗口 A − B，负值表示 A 更准。Kalman 是相同窗口上的参考。","",
           "| 来源 | 数据角色 | 缺失条件 | 序列 / 起点 | 平均保留数 | A | B | 配对差值 | Kalman |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for protocol,splits in [("tycho",["new_holdout","validation","test"]),("cdc_matched",["validation","test"])]:
        for split in splits:
            for cond,zh in zip(CONDITIONS,["规则","随机","连续"]):
                r=table.query("protocol==@protocol and split==@split and condition==@cond").iloc[0]
                name="Tycho" if protocol=="tycho" else "CDC（探索性）"
                n=2 if protocol=="tycho" else 4
                lines.append(f"| {name} | {labels[split]} {dates[protocol][split]} | {zh} | {r.n_series} / {r.n_origins} | {r.mean_retained:.2f} | {r.A:.{n}f} | {r.B:.{n}f} | {r.delta:+.{n}f} | {r.kalman:.{n}f} |")
    lines+=["","同一州或站点、同一日期的三种遮挡都保留原始报告数的一半（奇数向上取整）。各方法覆盖率均为 100%。起点为唯一的序列 × 日期，训练种子未重复计数。先按未来真实目标计算起点 MAE，再在各序列内平均，随后等权平均序列与三个种子。两数据源单位分别为周病例数和 log10(1 + 浓度)。",
            "","Tycho 新留出采用同一批八个州的后续时期，训练止于 1949 年，选 epoch 和路线 B 使用 1950–51 年；1954–55 年已用于尾部实验。CDC 来自已有等数量探索协议，旧测试只作回顾性配对，旧新增站点亦已被检查。本表不混入保留数量不同的 CDC 周采样和停采协议。",
            "","**单列的改进实验。** 在 Tycho 验证集，固定 Grid-GRU 后，双向 Chronos、单向 Chronos、线性插值的未来 MAE 分别为 87.53、89.02、87.33 例（原实验四条件等权，含原始采样）。双向改善了单向预测，仅一个训练种子优于线性插值，因此保留 A 的原始线性插值。"]
    (dest/"TABLE.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    run(parser.parse_args().destination)
