import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
from scipy import stats
from scipy.stats import wilcoxon, binomtest

# ============================================================
INPUT_JSON_PATH = "./annotated_results.json"
OUTPUT_DIR      = "./analysis_output"
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    "green":  "#1D9E75",
    "blue":   "#378ADD",
    "purple": "#7F77DD",
    "coral":  "#D85A30",
    "amber":  "#EF9F27",
    "gray":   "#B4B2A9",
    "teal":   "#5DCAA5",
}

EXCLUDED_FIELDS = {
    "number_answer", "unit", "auxiliary_type", "problem_text", "problem_text_En",
    "type", "solution", "solution_En", "choices", "step_length", "steps_explanation",
    "original_image_name", "auxiliary_text", "auxiliary_text_eng", "auxiliary_image_name",
}

def detect_models(data):
    s = set()
    for item in data.values():
        for field in item:
            if field in EXCLUDED_FIELDS:
                continue
            if field.endswith("_no_aux_answer"):
                s.add(field.replace("_no_aux_answer", ""))
            elif field.endswith("_aux_answer"):
                s.add(field.replace("_aux_answer", ""))
            elif field.endswith("_answer") and \
                 not field.endswith("_no_aux_answer") and \
                 not field.endswith("_aux_answer"):
                cand = field.replace("_answer", "")
                if cand not in EXCLUDED_FIELDS and cand != "number":
                    s.add(cand)
    return sorted(s)

def short_name(m):
    return m.split("/")[-1] if "/" in m else m

def get_correctness(ans):
    if not isinstance(ans, dict):
        return None
    return ans.get("correctness")

def to_binary(c):
    if c == "correct": return 1
    if c == "wrong":   return 0
    return None

def load_data(data, models):
    calc = {k: v for k, v in data.items() if v.get("type") == "calculation"}
    no_aux_items  = {k: v for k, v in calc.items() if (v.get("auxiliary_type") or 0) == 0}
    has_aux_items = {k: v for k, v in calc.items() if (v.get("auxiliary_type") or 0) > 0}
    print(f"[INFO] 计算题总数: {len(calc)}")
    print(f"[INFO]   无辅助线题: {len(no_aux_items)}")
    print(f"[INFO]   有辅助线题: {len(has_aux_items)}")
    return calc, no_aux_items, has_aux_items

# ── 图1: 三组准确率并排对比 ────────────────────────────────
def plot_three_group_accuracy(no_aux_items, has_aux_items, models):
    """
    三组：
      A - 无辅助线题目的准确率（only _answer）
      B - 有辅助线题目，不给辅助线（_no_aux_answer）
      C - 有辅助线题目，给辅助线（_aux_answer）
    """
    sn = [short_name(m) for m in models]
    x  = np.arange(len(models))
    w  = 0.25

    def group_acc(items, models, suffix):
        accs = []
        for m in models:
            vals = []
            for item in items.values():
                ans = item.get(m + suffix)
                b   = to_binary(get_correctness(ans))
                if b is not None:
                    vals.append(b)
            accs.append(np.mean(vals) * 100 if vals else None)
        return accs

    acc_A = group_acc(no_aux_items,  models, "_answer")
    acc_B = group_acc(has_aux_items, models, "_no_aux_answer")
    acc_C = group_acc(has_aux_items, models, "_aux_answer")

    fig, ax = plt.subplots(figsize=(max(14, len(models) * 1.6), 6))
    fig.patch.set_facecolor("#f5f5f0")
    ax.set_facecolor("#ffffff")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#dddddd")

    b1 = ax.bar(x - w,   [v or 0 for v in acc_A], width=w, color=COLORS["blue"],   zorder=2, label="No-aux-type questions")
    b2 = ax.bar(x,       [v or 0 for v in acc_B], width=w, color=COLORS["purple"], zorder=2, label="Aux-type: no aux line given")
    b3 = ax.bar(x + w,   [v or 0 for v in acc_C], width=w, color=COLORS["teal"],   zorder=2, label="Aux-type: aux line given")

    for bars, accs in [(b1, acc_A), (b2, acc_B), (b3, acc_C)]:
        for bar, val in zip(bars, accs):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                        f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels(sn, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy across three conditions (calculation problems)", fontsize=13, fontweight="normal", pad=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", color="#eeeeee", zorder=1)
    ax.legend(fontsize=10, frameon=False)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "1_three_group_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[OK] {path}")
    return acc_A, acc_B, acc_C

# ── 图2: 有辅助线题目逐题配对对比（散点图）──────────────
def plot_pairwise_scatter(has_aux_items, models):
    """
    每道题：x = no_aux正确率（10个模型的均值），y = aux正确率
    点越靠近对角线说明辅助线无影响，y>x说明有帮助，y<x说明有害
    """
    no_aux_rates = []
    aux_rates    = []
    keys         = []

    for key, item in has_aux_items.items():
        no_aux_scores = []
        aux_scores    = []
        for m in models:
            b_no  = to_binary(get_correctness(item.get(m + "_no_aux_answer")))
            b_aux = to_binary(get_correctness(item.get(m + "_aux_answer")))
            if b_no  is not None: no_aux_scores.append(b_no)
            if b_aux is not None: aux_scores.append(b_aux)
        if no_aux_scores and aux_scores:
            no_aux_rates.append(np.mean(no_aux_scores))
            aux_rates.append(np.mean(aux_scores))
            keys.append(key)

    no_aux_rates = np.array(no_aux_rates)
    aux_rates    = np.array(aux_rates)
    delta        = aux_rates - no_aux_rates

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#f5f5f0")
    ax.set_facecolor("#ffffff")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#dddddd")

    colors = [COLORS["teal"] if d > 0 else COLORS["coral"] if d < 0 else COLORS["gray"]
              for d in delta]
    ax.scatter(no_aux_rates, aux_rates, c=colors, alpha=0.7, s=40, zorder=3)

    lim = [0, 1.05]
    ax.plot(lim, lim, color="#aaa", linewidth=1, linestyle="--", zorder=2, label="y = x (no change)")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Avg correct rate — no aux line", fontsize=11)
    ax.set_ylabel("Avg correct rate — with aux line", fontsize=11)
    ax.set_title("Per-question: no aux vs with aux\n(each dot = one question, avg across models)",
                 fontsize=12, fontweight="normal", pad=10)

    improved  = np.sum(delta > 0)
    degraded  = np.sum(delta < 0)
    unchanged = np.sum(delta == 0)
    ax.text(0.02, 0.97,
            f"Above diagonal (aux helped):  {improved}\n"
            f"Below diagonal (aux harmful): {degraded}\n"
            f"On diagonal (no change):      {unchanged}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(facecolor="white", edgecolor="#ddd", boxstyle="round,pad=0.4"))

    ax.legend(handles=[
        mpatches.Patch(color=COLORS["teal"],  label=f"Aux helped ({improved})"),
        mpatches.Patch(color=COLORS["coral"], label=f"Aux harmful ({degraded})"),
        mpatches.Patch(color=COLORS["gray"],  label=f"No change ({unchanged})"),
    ], fontsize=9, frameon=False)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "2_pairwise_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[OK] {path}")
    return no_aux_rates, aux_rates, keys

# ── 图3: 每个模型的McNemar检验结果可视化 ──────────────────
def plot_statistical_test(has_aux_items, models):
    """
    McNemar检验：对每个模型，配对比较no_aux和aux的答题情况
    四格：(no_aux正确 & aux正确), (no_aux正确 & aux错误),
          (no_aux错误 & aux正确), (no_aux错误 & aux错误)
    """
    results = []
    for m in models:
        n00 = n01 = n10 = n11 = 0  # nij: no_aux=i, aux=j (0=wrong,1=correct)
        for item in has_aux_items.values():
            b_no  = to_binary(get_correctness(item.get(m + "_no_aux_answer")))
            b_aux = to_binary(get_correctness(item.get(m + "_aux_answer")))
            if b_no is None or b_aux is None:
                continue
            if   b_no == 1 and b_aux == 1: n11 += 1
            elif b_no == 1 and b_aux == 0: n10 += 1
            elif b_no == 0 and b_aux == 1: n01 += 1
            else:                          n00 += 1

        # McNemar检验（只看discordant pairs: n10和n01）
        discordant = n10 + n01
        if discordant >= 5:
            # 使用二项检验：H0: p(aux better) = 0.5
            p_val = binomtest(n01, discordant, 0.5, alternative="two-sided").pvalue
        else:
            p_val = None

        acc_no  = (n11 + n10) / (n11 + n10 + n01 + n00) if (n11+n10+n01+n00) > 0 else 0
        acc_aux = (n11 + n01) / (n11 + n10 + n01 + n00) if (n11+n10+n01+n00) > 0 else 0

        results.append({
            "model":      m,
            "n11": n11, "n10": n10, "n01": n01, "n00": n00,
            "acc_no":     acc_no * 100,
            "acc_aux":    acc_aux * 100,
            "delta":      (acc_aux - acc_no) * 100,
            "p_val":      p_val,
            "sig":        p_val is not None and p_val < 0.05,
        })

    # 打印检验结果表
    print("\n" + "=" * 95)
    print(f"{'Model':<35} {'NoAux%':>8} {'Aux%':>8} {'Delta':>8} "
          f"{'n(+-)':>7} {'n(-+)':>7} {'p-value':>10} {'Sig?':>6}")
    print("-" * 95)
    for r in results:
        sig_str = "***" if r["p_val"] is not None and r["p_val"] < 0.001 else \
                  "**"  if r["p_val"] is not None and r["p_val"] < 0.01  else \
                  "*"   if r["p_val"] is not None and r["p_val"] < 0.05  else \
                  "n.s."
        p_str = f"{r['p_val']:.4f}" if r["p_val"] is not None else "N/A"
        print(f"{short_name(r['model']):<35} {r['acc_no']:>7.1f}% {r['acc_aux']:>7.1f}% "
              f"{r['delta']:>+7.1f}% {r['n10']:>7} {r['n01']:>7} {p_str:>10} {sig_str:>6}")
    print("=" * 95)
    print("n(+-): no_aux correct, aux wrong  |  n(-+): no_aux wrong, aux correct")
    print("McNemar test (binomial): H0 = aux line makes no difference")

    # 可视化：每个模型的discordant pairs
    sn = [short_name(r["model"]) for r in results]
    x  = np.arange(len(results))
    w  = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(13, len(models)*1.5), 10))
    fig.patch.set_facecolor("#f5f5f0")
    fig.suptitle("McNemar test: aux line effect per model", fontsize=13, fontweight="normal")

    # 上图：discordant pairs
    ax1.set_facecolor("#ffffff")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#dddddd")

    n10_vals = [r["n10"] for r in results]
    n01_vals = [r["n01"] for r in results]
    b1 = ax1.bar(x - w/2, n10_vals, width=w, color=COLORS["coral"],  zorder=2,
                 label="no_aux✓ → aux✗ (aux harmful)")
    b2 = ax1.bar(x + w/2, n01_vals, width=w, color=COLORS["teal"],   zorder=2,
                 label="no_aux✗ → aux✓ (aux helpful)")
    for bar, v in zip(b1, n10_vals):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 str(v), ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b2, n01_vals):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 str(v), ha="center", va="bottom", fontsize=8)

    # 标注显著性
    for i, r in enumerate(results):
        if r["sig"]:
            ymax = max(r["n10"], r["n01"]) + 2
            ax1.text(i, ymax, "*", ha="center", fontsize=14, color="#a32d2d")

    ax1.set_xticks(x)
    ax1.set_xticklabels(sn, rotation=30, ha="right", fontsize=9)
    ax1.set_ylabel("# questions", fontsize=11)
    ax1.set_title("Discordant pairs (questions where aux line changed the outcome)",
                  fontsize=11, fontweight="normal", pad=8)
    ax1.grid(axis="y", color="#eeeeee", zorder=1)
    ax1.legend(fontsize=9, frameon=False)

    # 下图：p-value
    ax2.set_facecolor("#ffffff")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.spines[["left", "bottom"]].set_color("#dddddd")

    p_vals = [r["p_val"] if r["p_val"] is not None else 1.0 for r in results]
    bar_colors = [COLORS["coral"] if p < 0.05 else COLORS["gray"] for p in p_vals]
    ax2.bar(x, [-np.log10(p) if p > 0 else 0 for p in p_vals],
            color=bar_colors, width=0.5, zorder=2)
    ax2.axhline(-np.log10(0.05), color="#a32d2d", linewidth=1,
                linestyle="--", label="p = 0.05 threshold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sn, rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("-log10(p-value)", fontsize=11)
    ax2.set_title("Statistical significance of aux line effect (McNemar test)",
                  fontsize=11, fontweight="normal", pad=8)
    ax2.grid(axis="y", color="#eeeeee", zorder=1)
    ax2.legend(fontsize=9, frameon=False)

    for i, (p, r) in enumerate(zip(p_vals, results)):
        label = f"{p:.3f}" if r["p_val"] is not None else "N/A"
        ax2.text(i, -np.log10(p) + 0.05 if p > 0 else 0.05,
                 label, ha="center", va="bottom", fontsize=7.5, color="#444")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "3_mcnemar_test.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n[OK] {path}")
    return results

# ── 图4: 整体McNemar（所有模型合并）─────────────────────
def plot_overall_test(has_aux_items, models):
    """把所有模型的配对数据合并，做一次整体检验"""
    n11 = n10 = n01 = n00 = 0
    for m in models:
        for item in has_aux_items.values():
            b_no  = to_binary(get_correctness(item.get(m + "_no_aux_answer")))
            b_aux = to_binary(get_correctness(item.get(m + "_aux_answer")))
            if b_no is None or b_aux is None:
                continue
            if   b_no == 1 and b_aux == 1: n11 += 1
            elif b_no == 1 and b_aux == 0: n10 += 1
            elif b_no == 0 and b_aux == 1: n01 += 1
            else:                          n00 += 1

    discordant = n10 + n01
    p_val = binomtest(n01, discordant, 0.5, alternative="two-sided").pvalue if discordant >= 5 else None
    total = n11 + n10 + n01 + n00

    print("\n" + "=" * 60)
    print("OVERALL McNemar test (all models × all aux-type questions)")
    print("-" * 60)
    print(f"  no_aux✓ & aux✓ (n11): {n11:>6}  ({n11/total*100:.1f}%)")
    print(f"  no_aux✓ & aux✗ (n10): {n10:>6}  ({n10/total*100:.1f}%)  ← aux harmful")
    print(f"  no_aux✗ & aux✓ (n01): {n01:>6}  ({n01/total*100:.1f}%)  ← aux helpful")
    print(f"  no_aux✗ & aux✗ (n00): {n00:>6}  ({n00/total*100:.1f}%)")
    print(f"  Discordant pairs:     {discordant}")
    print(f"  p-value (McNemar):    {p_val:.6f}" if p_val else "  p-value: N/A")
    sig = "***" if p_val and p_val < 0.001 else "**" if p_val and p_val < 0.01 else \
          "*"   if p_val and p_val < 0.05  else "n.s."
    print(f"  Significance:         {sig}")
    print("=" * 60)

    # 饼图
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#f5f5f0")
    labels = [f"Both correct\nn11={n11}", f"Aux harmful\nn10={n10}",
              f"Aux helpful\nn01={n01}", f"Both wrong\nn00={n00}"]
    sizes  = [n11, n10, n01, n00]
    colors = [COLORS["green"], COLORS["coral"], COLORS["teal"], COLORS["gray"]]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5)
    )
    for t in autotexts:
        t.set_fontsize(10)
    p_str  = f"{p_val:.4f}" if p_val else "N/A"
    ax.set_title(f"Overall aux line effect (all models × aux-type questions)\n"
                 f"McNemar p = {p_str}  {sig}  |  n = {total} pairs",
                 fontsize=11, fontweight="normal", pad=12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "4_overall_mcnemar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"[OK] {path}")

# ── Main ───────────────────────────────────────────────────
if __name__ == "__main__":
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = detect_models(data)
    print(f"[INFO] 检测到模型: {[short_name(m) for m in models]}")

    calc, no_aux_items, has_aux_items = load_data(data, models)

    acc_A, acc_B, acc_C = plot_three_group_accuracy(no_aux_items, has_aux_items, models)
    no_aux_rates, aux_rates, keys = plot_pairwise_scatter(has_aux_items, models)
    results = plot_statistical_test(has_aux_items, models)
    plot_overall_test(has_aux_items, models)

    print(f"\n[DONE] 所有图表已保存至 {os.path.abspath(OUTPUT_DIR)}/")