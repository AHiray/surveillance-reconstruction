"""Render the archived route table from the machine-readable comparison."""

import argparse
from pathlib import Path
import pandas as pd


def render(folder):
    data = pd.read_csv(folder / "main.csv")
    lines = [
        "# 两条预测路线的配对主表",
        "",
        "表内是未来真实目标的序列等权 MAE。Raw、插值和回填共用同一个冻结的 Chronos。Grid 使用插值和掩码。无时间和有时间两个 GRU 只读取保留的观测。三个 GRU 在各数据源上单独训练。这里是原实验的训练种子 8803；多种子复核另表。",
        "",
        "Δ填 = 回填 − 插值；Δ时 = 有时间 − 无时间；Δ网 = Grid − 有时间。负值表示前一方法误差较小。覆盖率按预定预测起点计算。逐方法覆盖率、相对原始观测的退步以及其余配对差值见同目录 main.csv。",
        "",
    ]
    headers = [
        "Raw",
        "插值",
        "回填",
        "Grid",
        "无时间",
        "有时间",
        "Δ填",
        "Δ时",
        "Δ网",
        "Kalman",
        "Equal-four",
        "FGR",
    ]
    for protocol, title in [
        ("tycho", "Tycho 麻疹（病例数）"),
        ("cdc", "CDC 污水（对数浓度）"),
        ("cdc_matched", "CDC 等数量（探索性，对数浓度）"),
    ]:
        lines += ["## " + title, ""]
        precision = 2 if protocol == "tycho" else 3
        subset = data[data.protocol == protocol].copy()
        subset["grid_minus_time"] = -subset.time_minus_grid
        columns = [
            "raw_chronos",
            "simple_chronos",
            "backfill_chronos",
            "grid_gru",
            "no_time_gru",
            "time_gru",
            "backfill_minus_linear",
            "time_minus_no_time",
            "grid_minus_time",
            "kalman",
            "equal_four",
            "fgr",
        ]
        for split in ["validation", "test"]:
            rows = subset[subset.split == split]
            cover = rows.filter(like="_coverage")
            assert cover.eq(1).all().all() and rows.n_planned.eq(rows.n_paired).all()
            lines += [
                "**"
                + ("验证" if split == "validation" else "已查看的测试")
                + "**　每条件 "
                + str(int(rows.n_planned.iloc[0]))
                + " 个起点，每个方法覆盖率 100%。",
                "",
                "| 条件 | " + " | ".join(headers) + " |",
                "|---|" + "---:|" * len(headers),
            ]
            for r in rows.itertuples():
                lines += [
                    "| "
                    + r.condition
                    + " | "
                    + " | ".join(f"{getattr(r,c):.{precision}f}" for c in columns)
                    + " |"
                ]
            lines += [""]
    (folder / "TABLE.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    render(p.parse_args().folder)
