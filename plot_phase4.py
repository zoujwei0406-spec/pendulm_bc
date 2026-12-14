"""Build publication-sized Phase 4 PNGs using NumPy and supersampled Pillow."""

import argparse
import json
import math
import os
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_phase4 import POLICIES, TRACE_POLICIES

W, SCALE = 1680, 2
INK, MUTED, GRID, AXIS = "#172b42", "#4c6073", "#e2e8ef", "#9caebd"
COLORS = {"zero": "#6b7280", "legacy_expert": "#bc6b25", "expert": "#2563a0", "state_affine": "#087f77",
          "state_mlp_default": "#bc6b25", "state_mlp_tuned": "#be4f61", "blip_vla": "#785496",
          "blip_no_image": "#48834e", "blip_vla_zero_img_test": "#a85519", "legacy_blip": "#785496"}
LABEL = {"zero": "零动作", "legacy_expert": "旧控制器", "expert": "LQR 专家", "state_affine": "仿射状态模型",
         "state_mlp_default": "默认 MLP", "state_mlp_tuned": "调优 MLP", "blip_vla": "BLIP VLA 有图",
         "blip_no_image": "BLIP 同架构无图", "blip_vla_zero_img_test": "BLIP 推理置零", "legacy_blip": "旧 BLIP"}
PATTERN = {"expert": (13, 5), "state_affine": (3, 5), "state_mlp_tuned": (11, 5, 2, 5),
           "blip_vla": (6, 5), "blip_no_image": (2, 5), "legacy_expert": (9, 4)}


def font_candidates():
    system = platform.system()
    if system == "Darwin":
        base = Path("/System/Library/Fonts")
        for name in ("Hiragino Sans GB.ttc", "PingFang.ttc", "STHeiti Medium.ttc", "Songti.ttc"):
            yield base / name
            yield base / "Supplemental" / name
    elif system == "Windows":
        base = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for name in ("msyh.ttc", "msyh.ttf", "simhei.ttf", "simsun.ttc"):
            yield base / name
    else:
        base = Path("/usr/share/fonts")
        for relative in ("opentype/noto/NotoSansCJK-Regular.ttc", "noto-cjk/NotoSansCJK-Regular.ttc",
                         "google-noto-cjk/NotoSansCJK-Regular.ttc", "truetype/wqy/wqy-zenhei.ttc",
                         "truetype/wqy/wqy-microhei.ttc", "opentype/noto/NotoSerifCJK-Regular.ttc"):
            yield base / relative


def resolve_font(requested=None):
    candidates = [Path(requested).expanduser()] if requested is not None else font_candidates()
    for path in candidates:
        if not path.is_file():
            continue
        try:
            ImageFont.truetype(str(path), size=18)
        except OSError:
            continue
        return str(path)
    detail = f"Cannot open font {requested}" if requested is not None else "No supported CJK font found"
    raise ValueError(f"{detail}. Install a Chinese font or specify --font PATH to a readable Chinese TTF/TTC file.")


class Figure:
    def __init__(self, height, number, title, subtitle, font_path):
        self.height, self.font_path = height, font_path
        self.image = Image.new("RGB", (W * SCALE, height * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.text(55, 35, number, 24, color="#245788")
        self.text(125, 25, title, 36)
        self.text(58, 85, subtitle, 21, color=MUTED)
        self.line([(56, 120), (1624, 120)], GRID, 1)

    @lru_cache(maxsize=64)
    def font(self, size):
        return ImageFont.truetype(self.font_path, int(size * SCALE))

    def text(self, x, y, value, size=22, *, color=INK, anchor="lt"):
        self.draw.text((int(x * SCALE), int(y * SCALE)), str(value), font=self.font(size), fill=color, anchor=anchor)

    def rect(self, box, fill):
        self.draw.rectangle(tuple(int(v * SCALE) for v in box), fill=fill)

    def line(self, points, color, width=2, pattern=None):
        if not pattern:
            self.draw.line([(int(x * SCALE), int(y * SCALE)) for x, y in points], fill=color, width=max(1, round(width * SCALE)), joint="curve")
            return
        phase, remain = 0, pattern[0]
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            done = 0.0
            while done < length - 1e-9:
                step = min(remain, length - done)
                if phase % 2 == 0:
                    p = [(x0 + (x1-x0)*d/length, y0 + (y1-y0)*d/length) for d in (done, done+step)]
                    self.line(p, color, width)
                done += step
                remain -= step
                if remain < 1e-9:
                    phase = (phase + 1) % len(pattern)
                    remain = pattern[phase]

    def mark(self, x, y, color, r=4, hollow=False):
        self.draw.ellipse(tuple(round(v * SCALE) for v in (x-r, y-r, x+r, y+r)),
                          fill="white" if hollow else color, outline=color, width=2*SCALE if hollow else 1)

    def legend(self, names, x, y, spacing):
        for i, name in enumerate(names):
            left = x + i * spacing
            self.line([(left, y+11), (left+40, y+11)], COLORS[name], 3, PATTERN.get(name))
            self.text(left+49, y, LABEL[name], 19)

    def save(self, path):
        self.image.resize((W, self.height), Image.Resampling.LANCZOS).save(path, dpi=(240, 240))


class Axes:
    def __init__(self, fig, box, xlim, ylim, *, logx=False, logy=False):
        self.fig = fig
        self.l, self.t, self.r, self.b = box
        self.xlog, self.ylog = logx, logy
        self.xlim = tuple(map(math.log10, xlim)) if logx else xlim
        self.ylim = tuple(map(math.log10, ylim)) if logy else ylim

    def x(self, value):
        v = math.log10(value) if self.xlog else value
        return self.l + (self.r-self.l) * (v-self.xlim[0]) / (self.xlim[1]-self.xlim[0])

    def y(self, value):
        v = math.log10(value) if self.ylog else value
        return self.b - (self.b-self.t) * (v-self.ylim[0]) / (self.ylim[1]-self.ylim[0])

    def style(self, xticks, yticks, xlabel="", ylabel="", *, right_axis=False):
        f = self.fig
        for value, label in yticks:
            y = self.y(value)
            f.line([(self.l, y), (self.r, y)], GRID, 1)
            f.text(self.l-11, y, label, 17, anchor="rm", color=MUTED)
        for value, label in xticks:
            x = self.x(value)
            f.line([(x, self.b), (x, self.b+5)], AXIS, 1)
            f.text(x, self.b+14, label, 17, anchor="mt", color=MUTED)
        f.line([(self.l, self.t), (self.l, self.b), (self.r, self.b)], AXIS, 1.2)
        if right_axis:
            f.line([(self.r, self.t), (self.r, self.b)], AXIS, 1.2)
        if ylabel:
            f.text(self.l, self.t-31, ylabel, 18, color=MUTED)
        if xlabel:
            f.text((self.l+self.r)/2, self.b+48, xlabel, 19, anchor="mt", color=MUTED)

    def plot(self, xs, ys, name, *, width=2.6, marks=False, pattern=None):
        points = [(self.x(x), self.y(y)) for x, y in zip(xs, ys)]
        self.fig.line(points, COLORS[name], width, PATTERN.get(name) if pattern is None else pattern)
        if marks:
            for x, y in points:
                self.fig.mark(x, y, COLORS[name], 4)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def log_ticks(*powers):
    return [(10.0**p, f"1e{p:+d}") for p in powers]


def curves(font, output):
    fig = Figure(760, "01", "行为克隆的验证集收敛曲线", "同一 20/5 轨迹划分；纵轴为对数刻度。", font)
    fig.text(110, 151, "A  仅状态策略", 27)
    fig.text(925, 151, "B  同架构视觉消融", 27)
    paths = ("state_mlp_default", "state_mlp_tuned", "state_affine", "blip_vla", "blip_no_image")
    left = Axes(fig, (120, 257, 795, 580), (1, 120), (1e-10, .02), logy=True)
    right = Axes(fig, (927, 257, 1600, 580), (1, 100), (1e-6, 3), logy=True)
    left.style([(1,"1"), (40,"40"), (80,"80"), (120,"120")], log_ticks(-10,-8,-6,-4,-2), "训练轮次", "验证动作 MAE")
    right.style([(1,"1"), (25,"25"), (50,"50"), (75,"75"), (100,"100")], log_ticks(-6,-4,-2,0), "训练轮次", "验证归一化 MSE")
    left_names = tuple(paths)[:3]
    right_names = tuple(paths)[3:]
    for name in paths:
        history = read(Path("checkpoints") / name / "training.json")["history"]
        field = "val_mae" if name in left_names else "val_loss"
        axes = left if name in left_names else right
        axes.plot([r["epoch"] for r in history], [max(r[field], 1e-10) for r in history], name, width=2.0)
        best = min(history, key=lambda r: r["val_loss"])
        fig.mark(axes.x(best["epoch"]), axes.y(max(best[field], 1e-10)), COLORS[name], 5, hollow=True)
    fig.legend(left_names, 120, 189, 200)
    fig.legend(right_names, 927, 189, 280)
    fig.text(58, 721, "空心点：按验证损失选出的 checkpoint；左图低于 1e-10 的值仅在显示时截到轴下限。", 18, color=MUTED)
    fig.save(output / "fig1_training_curves.png")


def benchmark(font, output):
    old = read("results/legacy_v1_comparison.json")["summary"]
    new = read("results/comparison.json")["summary"]
    fig = Figure(825, "02", "闭环成功率与在线推理开销", "左：回报满分 200，点标未失稳跑满率；右：含 env.step 的端到端平均单步耗时。", font)
    fig.text(60, 150, "A  历史结果与阶段三验收", 27)
    fig.text(885, 150, "B  标准复位下的延迟", 27)
    rows = [("zero", "零动作", old["zero"]), ("legacy_expert", "旧控制器", old["expert"]),
            ("state_mlp_default", "旧状态模型", old["state"]), ("legacy_blip", "旧 BLIP", old["blip"])]
    rows += [(k, LABEL[k], v) for k, v in new.items()]
    x0, x1, y0, dy = 292, 743, 246, 45
    fig.text(62, 209, "历史 n=10", 18, color=MUTED)
    fig.text(62, 397, "新版 n=50", 18, color=MUTED)
    for i, (name, label, row) in enumerate(rows):
        y = y0 + i*dy + (19 if i >= 4 else 0)
        if i == 4:
            fig.line([(64,y-24),(805,y-24)], GRID, 1)
        fig.text(68, y, label, 18, anchor="lm")
        fig.rect((x0, y-9, x1, y+9), "#f0f3f7")
        score = row["mean_return"]
        passed = row.get("limit_reached_rate", row.get("full_episodes", 0) / 50)
        fig.rect((x0, y-9, x0 + score/200*(x1-x0), y+9), COLORS[name])
        fig.mark(x0+passed*(x1-x0), y, INK, 5, hollow=True)
        fig.text(800, y, f"{passed:.0%}", 17, anchor="rm")
    fig.text(296, 200, "柱：平均回报 / 200", 18, color=MUTED)
    fig.text(800, 200, "○ 跑满率", 18, anchor="rt", color=MUTED)
    ax = Axes(fig, (1100, 230, 1597, 710), (.008, 160), (0, 8), logx=True)
    ax.style([(x,str(x)) for x in (.01,.1,1,10,100)], [], "平均耗时（ms，log）")
    for value in (.01,.1,1,10,100):
        x = ax.x(value)
        fig.line([(x,230),(x,710)], GRID, 1)
    x40 = ax.x(40)
    fig.line([(x40,230),(x40,710)], "#b55d31", 2, (7, 6))
    fig.text(x40-10, 201, "40 ms 控制周期", 18, anchor="rt", color="#8b4a32")
    for i, (name, r) in enumerate(new.items()):
        y = 265 + i * 65
        x = ax.x(r["mean_step_ms"])
        fig.text(884, y, LABEL[name], 18, anchor="lm")
        fig.line([(1100,y),(x,y)], COLORS[name], 5)
        fig.mark(x,y,COLORS[name],5)
        fig.text(x+10, y, f"{r['mean_step_ms']:.3g}", 16, anchor="lm")
    fig.text(62, 788, "旧版与新版测试样本数不同；带图耗时包含逐步实时渲染和 BLIP 视觉编码。", 17, color=MUTED)
    fig.save(output / "fig2_benchmark_comparison.png")


def trajectories(font, output, payload):
    fig = Figure(1050, "03", "同一初始种子的闭环轨迹", "标准复位，种子 1000。终止曲线不补零；右侧放大稳定策略的前 30 步。", font)
    fig.legend(TRACE_POLICIES, 110, 149, 245)
    for i, (field, title, units) in enumerate((("theta", "A  摆角 θ", "rad"), ("x", "B  小车位移 x", "m"), ("u", "C  驱动控制量 u", "动作单位"))):
        traces = {name: payload["traces"][f"{name}/standard/1000"]["frames"] for name in TRACE_POLICIES}
        values = [r[field] for frames in traces.values() for r in frames if r[field] is not None]
        low, high = min(values), max(values)
        pad = max((high-low)*.13, .005)
        y0 = 240 + i * 248
        ax = Axes(fig, (129,y0,1240,y0+170), (0,200), (low-pad,high+pad))
        yticks = np.linspace(low,high,4)
        ax.style([(x,str(x) if i==2 else "") for x in (0,50,100,150,200)],
                 [(x,f"{x:.3f}") for x in yticks], "仿真步数" if i==2 else "", f"{title}  /  {units}")
        if low <= 0 <= high:
            fig.line([(129,ax.y(0)), (1240,ax.y(0))], AXIS, 1, (5,5))
        for name, frames in traces.items():
            selected = [r for r in frames if r[field] is not None]
            ax.plot([r["step"] for r in selected], [r[field] for r in selected], name, width=2.2)
            last=selected[-1]
            if last["step"]<200:
                fig.mark(ax.x(last["step"]),ax.y(last[field]),COLORS[name],5, hollow=True)
        if i == 0:
            ends = (traces["zero"][-1]["step"], traces["legacy_expert"][-1]["step"])
            fig.text(1240, y0-30, f"终止：零动作 {ends[0]} 步 / 旧控制器 {ends[1]} 步", 16, anchor="rt", color=MUTED)
        # The failed controls set a much wider scale. Show the first 30
        # actual steps of the four stable controls without hiding the full plot.
        stable = ("expert", "state_mlp_tuned", "blip_vla", "blip_no_image")
        zoom = {name: [r for r in traces[name] if r["step"] <= 30 and r[field] is not None] for name in stable}
        yvalues = [r[field] for frames in zoom.values() for r in frames]
        ymin, ymax = min(yvalues), max(yvalues)
        margin = max((ymax-ymin)*.12, 1e-6)
        fig.rect((1265,y0+3,1614,y0+170),"#f3f7fb")
        inset = Axes(fig,(1347,y0+44,1598,y0+136),(0,30),(ymin-margin,ymax+margin))
        fig.text(1278,y0+14,"稳定策略局部放大 · 同单位",15,color=MUTED)
        inset.style([(0,"0"),(30,"30")],[(ymin,f"{ymin:.2g}"),(ymax,f"{ymax:.2g}")])
        for name, frames in zoom.items():
            inset.plot([r['step'] for r in frames],[r[field] for r in frames],name,width=1.4)
    fig.save(output / "fig3_closed_loop_trajectories.png")


def ood(font, output, payload):
    fig = Figure(891, "04", "分布外复位与外部角速度冲击", "五组冻结策略，200 步上限；每档幅值配对测试 10 次，最大角均含最后一帧。", font)
    fig.text(97, 150, "A  初始摆角扫描", 27)
    fig.text(900, 150, "B  第 50 步后注入角速度", 27)
    fig.legend(POLICIES, 103, 201, 295)
    summary = payload["summary"]
    amps = [.03,.06,.09,.12,.15]
    upper = Axes(fig, (124,290,790,474), (0,.155), (0,105))
    lower = Axes(fig, (124,551,790,738), (0,.155), (0,207))
    for ax in (upper,lower):
        fig.rect((ax.x(0),ax.t,ax.x(.01),ax.b), "#e9f1f9")
    upper.style([(x,"") for x in amps],[(x,str(x)) for x in (0,25,50,75,100)],ylabel="跑满率（%）")
    lower.style([(x,f"{x:.2f}") for x in amps],[(x,str(x)) for x in (0,50,100,150,200)],"初始 |θ|（rad）","平均回报")
    for name in POLICIES:
        rows=[summary[f"angle_{x:g}"][name] for x in amps]
        upper.plot(amps,[100*r["pass_rate"] for r in rows],name,marks=True)
        lower.plot(amps,[r["mean_return"] for r in rows],name)
    fig.text(134, 494, "浅蓝区域：训练复位 |θ| ≤ 0.01 rad（未在此图重复扫描）", 17,color=MUTED)
    fig.text(908, 250, "策略 / 扰动幅值", 19)
    fig.text(1218, 250, "+0.3 rad/s", 19, anchor="mt")
    fig.text(1468, 250, "+0.6 rad/s", 19, anchor="mt")
    for i,name in enumerate(POLICIES):
        y=294+i*91
        fig.line([(899,y+78),(1603,y+78)],GRID,1)
        fig.rect((899,y+14,905,y+51),COLORS[name])
        fig.text(916,y+20,LABEL[name],17)
        for kick,x in ((.3,1218),(.6,1468)):
            r=summary[f"shock_{kick:g}"][name]
            recovered=r["median_recovery_seconds"]
            fig.rect((x-112,y,x+112,y+72), "#edf5f2" if r['full_episodes']==10 else "#fbf1ec")
            fig.text(x,y+7,f"跑满 {r['full_episodes']}/10",19,anchor="mt")
            fig.text(x,y+33,f"峰值 {r['post_shock_max_abs_theta']:.3f} rad",16,anchor="mt",color=MUTED)
            fig.text(x,y+53,f"恢复 {recovered:.2f} s" if recovered is not None else "没有观察到恢复",16,anchor="mt",color=MUTED)
    fig.text(58,856,"恢复：|θ| ≤ 0.01 rad、|角速度| ≤ 0.05 rad/s 连续 10 步；表内时间为已恢复回合的中位数。",18,color=MUTED)
    fig.text(125, 818, "跑满率重合：LQR 与仿射两条线、有图与无图两条线分别重合。", 17, color=MUTED)
    fig.save(output / "fig4_ood_robustness.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=None, help="Chinese TTF/TTC file; auto-detected by OS if omitted")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, help="Write figures elsewhere without touching published PNGs")
    parser.add_argument("--base-only", action="store_true", help="Render training and standard benchmark figures only")
    args = parser.parse_args()
    try:
        args.font = resolve_font(args.font)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Using font: {args.font}")
    output = args.output_dir or args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    curves(args.font, output)
    benchmark(args.font, output)
    if not args.base_only:
        trajectories(args.font, output, read(args.results / "trajectories_seed1000.json"))
        ood(args.font, output, read(args.results / "robustness.json"))


if __name__ == "__main__":
    main()
