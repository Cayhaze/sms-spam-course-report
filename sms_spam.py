# -*- coding: utf-8 -*-
"""中文垃圾短信识别：数据准备、基线、特征工程、TextCNN 与鲁棒性实验。

用法：
    python sms_spam.py --stage prepare            # 下载/清洗/分词/切分
    python sms_spam.py --stage baseline           # TF-IDF 六组基线
    python sms_spam.py --stage features           # 手工特征、消融、阈值代价
    python sms_spam.py --stage deep               # TextCNN
    python sms_spam.py --stage robust             # 变体鲁棒性、遮挡法、错例
    python sms_spam.py --stage all                # 依次执行全部阶段
加 --fast 可抽样快速验证流程。
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# ---------------- 路径与常量 ----------------
ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
for _d in (DATA_RAW, DATA_PROC, FIGURES, RESULTS, MODELS):
    _d.mkdir(parents=True, exist_ok=True)
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))

SEED = 42
RAW_FILE = DATA_RAW / "spam_labeled.txt"
RAW_URL = "/hrwhisper/SpamMessage/master/data/%E5%B8%A6%E6%A0%87%E7%AD%BE%E7%9F%AD%E4%BF%A1.txt"
MIRRORS = ["https://ghfast.top/https://raw.githubusercontent.com",
           "https://ghproxy.net/https://raw.githubusercontent.com",
           "https://raw.githubusercontent.com"]
RAW_SIZE = 58212042
MIN_LEN, MAX_LEN = 2, 500
_VALID_TOKEN = re.compile(r"^[0-9A-Za-z\u4e00-\u9fff]{2,}$")

_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff]+")
STOPWORDS = set(
    "的 了 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 "
    "自己 这 那 他 她 它 们 与 及 或 而 但 被 把 让 给 对 从 为 以 于 之 其 该 等 "
    "吗 呢 吧 啊 呀 哦 嗯 啦 哈 么 所 并 且 还 又 再 才 只 更 最 已 将 经 您 请 我们 "
    "你们 他们 可以 一些 什么 怎么 如何 这个 那个 这样 那样".split()
)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text).replace("\u3000", " ")
    return _WS.sub(" ", text).strip()


def dedup_key(text):
    return _NON_WORD.sub("", text).lower()


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_split(name):
    path = DATA_PROC / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(f"缺少 {path}，请先运行 --stage prepare")
    return pd.read_parquet(path)


# =====================================================================
# 阶段 1：数据准备
# =====================================================================
def download_raw():
    if RAW_FILE.exists() and RAW_FILE.stat().st_size == RAW_SIZE:
        print(f"原始数据已存在：{RAW_FILE}")
        return
    tmp = RAW_FILE.with_suffix(".tmp")
    for base in MIRRORS:
        try:
            print(f"尝试下载：{base}")
            req = urllib.request.Request(base + RAW_URL,
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            if tmp.stat().st_size == RAW_SIZE:
                tmp.replace(RAW_FILE)
                print(f"下载完成：{RAW_FILE}")
                return
            print(f"大小不符：{tmp.stat().st_size}")
        except Exception as exc:
            print(f"下载失败：{exc}")
    raise SystemExit("所有镜像均下载失败，请手动准备 data/raw/spam_labeled.txt")


def _init_worker():
    import jieba
    jieba.setLogLevel(20)
    jieba.initialize()


def _cut(text):
    import jieba
    return " ".join(jieba.lcut(text))


def read_clean(limit=0):
    key_map = {}
    lengths, label_counts = [], Counter()
    invalid = n = 0
    with open(RAW_FILE, encoding="utf-8") as f:
        for line in f:
            if limit and n >= limit:
                break
            line = line.rstrip("\r\n").lstrip("\ufeff")
            if not line.strip():
                continue
            label, text = line[0], line[1:].strip()
            if label not in ("0", "1"):
                invalid += 1
                continue
            text = normalize_text(text)
            key = dedup_key(text)
            if not key or len(key) < MIN_LEN or len(text) > MAX_LEN:
                invalid += 1
                continue
            n += 1
            label_counts[label] += 1
            lengths.append(len(text))
            rec = key_map.get(key)
            if rec is None:
                key_map[key] = [text, 0, 0, label]
                rec = key_map[key]
            rec[1 if label == "0" else 2] += 1

    texts, labels = [], []
    conflicts = 0
    for text, n0, n1, first in key_map.values():
        if n0 and n1:
            conflicts += 1
        labels.append("1" if n1 > n0 else ("0" if n0 > n1 else first))
        texts.append(text)
    arr = np.array(lengths) if lengths else np.zeros(1)
    stats = {
        "total_records": n,
        "label_counts": {"0": label_counts["0"], "1": label_counts["1"]},
        "duplicate_after_normalize": n - len(key_map),
        "invalid_or_filtered": invalid,
        "conflicting_label_keys": conflicts,
        "clean_records": len(texts),
        "length": {"mean": round(float(arr.mean()), 1),
                   "median": int(np.median(arr)),
                   "p90": int(np.percentile(arr, 90)),
                   "p99": int(np.percentile(arr, 99)),
                   "max": int(arr.max())},
    }
    return pd.DataFrame({"label": labels, "text": texts}), stats


def split_dataset(df):
    train, temp = train_test_split(df, test_size=0.30, stratify=df["label"],
                                   random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["label"],
                                 random_state=SEED)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def tokenize(df, processes):
    texts = df["text"].tolist()
    t0 = time.time()
    if processes <= 1:
        _init_worker()
        tokens = [_cut(t) for t in texts]
    else:
        with Pool(processes=processes, initializer=_init_worker) as pool:
            tokens = pool.map(_cut, texts, chunksize=1000)
    print(f"分词完成：{len(tokens)} 条，用时 {time.time() - t0:.1f}s")
    out = df.copy()
    out["tokens"] = tokens
    out["label"] = out["label"].astype("int8")
    return out


def plot_data_overview(df, stats):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = [stats["label_counts"]["0"], stats["label_counts"]["1"]]
    axes[0].bar(["正常(0)", "垃圾(1)"], counts, color=["#4C78A8", "#E45756"])
    axes[0].set_title("原始数据类别分布")
    axes[0].set_ylabel("短信条数")
    for i, v in enumerate(counts):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    axes[1].hist(df["text"].str.len().clip(upper=150), bins=50,
                 color="#72B7B2", edgecolor="white")
    axes[1].set_title("清洗后短信长度分布（截断到 150）")
    axes[1].set_xlabel("字符数")
    fig.tight_layout()
    out = FIGURES / "s0_data_overview.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"图已保存：{out}")


def plot_split(train, val, test):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    splits = [("训练集", train), ("验证集", val), ("测试集", test)]
    normal = [int((d["label"] == 0).sum()) for _, d in splits]
    spam = [int((d["label"] == 1).sum()) for _, d in splits]
    x = range(len(splits))
    axes[0].bar(x, normal, label="正常(0)", color="#4C78A8")
    axes[0].bar(x, spam, bottom=normal, label="垃圾(1)", color="#E45756")
    axes[0].set_xticks(list(x), [s[0] for s in splits])
    axes[0].set_title("各集合类别分布")
    axes[0].set_ylabel("短信条数")
    axes[0].legend()
    for i, (_, d) in enumerate(splits):
        axes[0].text(i, len(d), f"{len(d):,}", ha="center", va="bottom", fontsize=9)
    axes[1].hist(pd.concat([d["text"].str.len() for _, d in splits]).clip(upper=150),
                 bins=50, color="#72B7B2", edgecolor="white")
    axes[1].set_title("短信长度分布")
    axes[1].set_xlabel("字符数")
    fig.tight_layout()
    out = FIGURES / "s1_split_overview.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"图已保存：{out}")


def plot_top_words(train, topk=15):
    plt = setup_matplotlib()
    panels = []
    for label, name in ((0, "正常短信"), (1, "垃圾短信")):
        c = Counter()
        for toks in train.loc[train["label"] == label, "tokens"].head(50000):
            c.update(w for w in toks.split()
                     if w not in STOPWORDS and _VALID_TOKEN.match(w))
        panels.append((name, c.most_common(topk)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, items) in zip(axes, panels):
        if not items:
            continue
        words, freqs = zip(*items[::-1])
        ax.barh(words, freqs, color="#4C78A8" if name == "正常短信" else "#E45756")
        ax.set_title(f"{name} 高频词 Top{topk}")
        ax.set_xlabel("出现次数（抽样 5 万条）")
    fig.tight_layout()
    out = FIGURES / "s1_top_words.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"图已保存：{out}")


def stage_prepare(args):
    if all((DATA_PROC / f"{n}.parquet").exists() for n in ("train", "val", "test")) \
            and not args.force:
        print("处理后数据已存在，跳过 prepare（加 --force 可重新生成）")
        return
    download_raw()
    print("读取并清洗…")
    df, stats = read_clean(limit=args.limit)
    train, val, test = split_dataset(df)
    print("分词…")
    train, val, test = (tokenize(d, args.processes) for d in (train, val, test))
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_parquet(DATA_PROC / f"{name}.parquet", index=False)
        print(f"已保存：{DATA_PROC / (name + '.parquet')}（{len(part):,} 条）")
    meta = {**stats, "split": {
        n: {"n": len(d), "spam_ratio": round(float(d["label"].mean()), 4)}
        for n, d in (("train", train), ("val", val), ("test", test))},
        "seed": SEED,
        "avg_tokens_train": round(train["tokens"].str.split().str.len().mean(), 2)}
    save_json(RESULTS / "s0_stats.json", stats)
    save_json(RESULTS / "s1_preprocess.json", meta)
    (RESULTS / "s0_stats.txt").write_text(
        "\n".join(f"{k}: {v}" for k, v in stats.items() if k != "length"),
        encoding="utf-8")
    print(meta)
    plot_data_overview(df, stats)
    plot_split(train, val, test)
    plot_top_words(train)


# =====================================================================
# 阶段 2：TF-IDF 基线
# =====================================================================
def score_of(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") \
        else model.decision_function(X)


def metrics_of(y, pred, score):
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
    }


def word_vectorizer(max_features):
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=3, max_features=max_features,
                           sublinear_tf=True, dtype=np.float32)


def char_vectorizer(max_features):
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=5,
                           max_features=max_features, sublinear_tf=True,
                           dtype=np.float32)


def baseline_candidates():
    return {
        "MultinomialNB": [MultinomialNB(alpha=a, class_prior=[0.5, 0.5])
                          for a in (0.1, 0.5, 1.0)],
        "LogisticRegression": [LogisticRegression(C=c, solver="liblinear",
                                                  max_iter=1000,
                                                  class_weight="balanced")
                               for c in (1.0, 4.0)],
        "LinearSVC": [LinearSVC(C=c, dual="auto", max_iter=5000,
                                class_weight="balanced") for c in (0.5, 1.0)],
    }


def plot_baseline(records, best_models, yte):
    plt = setup_matplotlib()
    df = pd.DataFrame(records)
    feats, models = df["features"].unique().tolist(), df["model"].unique().tolist()
    width = 0.8 / max(1, len(feats))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, feat in enumerate(feats):
        sub = df[df["features"] == feat].set_index("model").reindex(models)
        x = np.arange(len(models)) + (i - (len(feats) - 1) / 2) * width
        ax.bar(x, sub["f1"], width, label=f"{feat} 特征")
        for xi, v in zip(x, sub["f1"]):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(models)), models)
    ax.set_ylim(max(0.0, float(df["f1"].min()) - 0.05), 1.01)
    ax.set_ylabel("测试集 F1（垃圾类）")
    ax.set_title("不同特征与模型的 F1 对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "s2_model_comparison.png", dpi=200)
    plt.close(fig)

    chosen = df.sort_values("f1", ascending=False).groupby("features").head(1)
    fig, axes = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 4))
    axes = np.atleast_1d(axes)
    for ax, (_, row) in zip(axes, chosen.iterrows()):
        cm = np.array(row["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{row['features']} / {row['model']}\nF1={row['f1']:.4f}")
        ax.set_xticks([0, 1], ["预测正常", "预测垃圾"])
        ax.set_yticks([0, 1], ["真实正常", "真实垃圾"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(FIGURES / "s2_confusion_matrices.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, model in best_models.items():
        s = score_of(model, model._Xte)
        prec, rec, _ = precision_recall_curve(yte, s)
        fpr, tpr, _ = roc_curve(yte, s)
        axes[0].plot(rec, prec, label=f"{name} (AP={average_precision_score(yte, s):.4f})")
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(yte, s):.4f})")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
    axes[0].set_title("PR 曲线（测试集）"); axes[0].legend()
    axes[1].plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC 曲线（测试集）"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "s2_curves.png", dpi=200)
    plt.close(fig)
    print("阶段2 图已保存")


def stage_baseline(args):
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    if args.fast:
        train = train.sample(min(60000, len(train)), random_state=SEED)
        val = val.sample(min(10000, len(val)), random_state=SEED)
        test = test.sample(min(10000, len(test)), random_state=SEED)
    ytr, yva, yte = train["label"].values, val["label"].values, test["label"].values
    if len(train) > args.tune_size:
        sub = train_test_split(train, train_size=args.tune_size,
                               stratify=train["label"], random_state=SEED)[0]
    else:
        sub = train

    records, best_models = [], {}
    configs = [("word", word_vectorizer(args.word_features), "tokens"),
               ("char", char_vectorizer(args.char_features), "text")]
    for feat, vec, col in configs:
        Xtr = vec.fit_transform(train[col].values)
        Xva = vec.transform(val[col].values)
        Xte = vec.transform(test[col].values)
        Xsub = vec.transform(sub[col].values)
        ysub = sub["label"].values
        best_by_family = {}
        for family, models in baseline_candidates().items():
            best = None
            for model in models:
                model.fit(Xsub, ysub)
                f1 = f1_score(yva, model.predict(Xva), zero_division=0)
                if best is None or f1 > best[0]:
                    best = (f1, model)
            best_by_family[family] = best
            print(f"[{feat}/{family}] val F1={best[0]:.4f}")
        for family, (val_f1, model) in best_by_family.items():
            model.fit(vstack([Xtr, Xva]).tocsr(), np.concatenate([ytr, yva]))
            pred = model.predict(Xte)
            rec = {"features": feat, "model": family, "val_f1": round(float(val_f1), 4),
                   **metrics_of(yte, pred, score_of(model, Xte)),
                   "confusion_matrix": confusion_matrix(yte, pred).tolist()}
            records.append(rec)
            print(f"[test] {feat}/{family}: F1={rec['f1']:.4f}")
        winner = max((r for r in records if r["features"] == feat), key=lambda r: r["f1"])
        bundle = {"vectorizer": vec, "model": best_by_family[winner["model"]][1],
                  "features": feat}
        joblib.dump(bundle, MODELS / f"best_{feat}_{winner['model']}.joblib")
        best_models[feat] = bundle["model"]
        best_models[feat]._Xte = Xte

    save_json(RESULTS / "s2_metrics.json", records)
    pd.DataFrame(records).to_csv(RESULTS / "s2_metrics.csv", index=False,
                                 encoding="utf-8-sig")
    lines = ["阶段2 基线实验结果", "=" * 60]
    for r in records:
        lines.append(f"{r['features']:5s} {r['model']:20s} F1={r['f1']:.4f} "
                     f"P={r['precision']:.4f} R={r['recall']:.4f} "
                     f"Acc={r['accuracy']:.4f} PR-AUC={r['pr_auc']:.4f}")
    (RESULTS / "s2_metrics.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    plot_baseline(records, best_models, yte)


# =====================================================================
# 阶段 3：手工特征、消融与阈值代价
# =====================================================================
_R_URL = re.compile(r"https?://|www\.|\.com|\.cn|\.net|t\.cn", re.I)
_R_PHONE = re.compile(r"1[3-9]\d{9}|400[-\s]?\d{3}[-\s]?\d{4}|95\d{3,5}")
_R_QQ = re.compile(r"qq|扣扣", re.I)
_R_WECHAT = re.compile(r"微信|weixin|wx|vx|加v|薇信", re.I)
_R_AMOUNT = re.compile(r"[¥￥]\s*\d+|\d+(?:\.\d+)?\s*(?:元|块|万)")
_R_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PUNCT = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~，。！？、；：（）【】《》“”‘’…—·")
KEYWORD_GROUPS = {
    "kw_money": ("元", "万", "赚", "收入", "兼职", "日结", "工资", "佣金", "返利",
                 "贷款", "额度", "提现", "红包", "奖金", "中奖", "现金", "投资"),
    "kw_promo": ("免费", "优惠", "活动", "限时", "抢购", "折扣", "特价", "促销",
                 "秒杀", "领取", "赠送", "包邮", "礼包"),
    "kw_urgency": ("立即", "马上", "速来", "紧急", "最后", "仅限", "截止",
                   "今日", "点击", "回复", "抢"),
    "kw_contact": ("微信", "qq", "电话", "咨询", "客服", "联系", "扫码",
                   "关注", "添加", "加v"),
    "kw_risk": ("验证码", "银行卡", "转账", "密码", "身份", "冻结", "安全",
                "登录", "抽奖", "中奖", "返现"),
}
HAND_NAMES = (["len", "n_tokens", "digit_ratio", "chinese_ratio", "letter_ratio",
               "punct_ratio", "space_ratio", "unique_ratio", "max_digit_run",
               "n_upper", "n_exclaim", "n_question", "n_url", "n_phone", "n_qq",
               "n_wechat", "n_amount", "n_email", "ends_punct"]
              + list(KEYWORD_GROUPS) + ["kw_total"])


def hand_features(texts, token_counts):
    rows = np.zeros((len(texts), len(HAND_NAMES)), dtype=np.float32)
    for i, (t, nt) in enumerate(zip(texts, token_counts)):
        n = max(len(t), 1)
        digits = chinese = letters = spaces = puncts = upper = 0
        for ch in t:
            if ch.isdigit():
                digits += 1
            elif "\u4e00" <= ch <= "\u9fff":
                chinese += 1
            elif ch.isalpha():
                letters += 1
                upper += ch.isupper()
            elif ch == " ":
                spaces += 1
            elif ch in _PUNCT:
                puncts += 1
        runs = re.findall(r"\d+", t)
        kw = [sum(t.count(k) for k in g) for g in KEYWORD_GROUPS.values()]
        rows[i] = [len(t), nt, digits / n, chinese / n, letters / n, puncts / n,
                   spaces / n, len(set(t)) / n,
                   max((len(r) for r in runs), default=0), upper,
                   t.count("!") + t.count("！"), t.count("?") + t.count("？"),
                   len(_R_URL.findall(t)), len(_R_PHONE.findall(t)),
                   len(_R_QQ.findall(t)), len(_R_WECHAT.findall(t)),
                   len(_R_AMOUNT.findall(t)), len(_R_EMAIL.findall(t)),
                   int(bool(t) and t[-1] in _PUNCT), *kw, sum(kw)]
    return rows


def evaluate_at(y, score, thr):
    pred = (score >= thr).astype(int)
    return metrics_of(y, pred, score), pred


def stage_features(args):
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    if args.fast:
        train = train.sample(min(80000, len(train)), random_state=SEED)
        val = val.sample(min(20000, len(val)), random_state=SEED)
        test = test.sample(min(20000, len(test)), random_state=SEED)
    ytr, yva, yte = train["label"].values, val["label"].values, test["label"].values
    cnt = lambda df: (df["tokens"].str.count(" ") + 1).values

    scaler = StandardScaler().fit(hand_features(train["text"].values, cnt(train)))
    H = [scaler.transform(hand_features(df["text"].values, cnt(df))).astype(np.float32)
         for df in (train, val, test)]
    Hsp = [csr_matrix(h) for h in H]

    wvec = word_vectorizer(min(args.word_features, 50000))
    Xw = [wvec.fit_transform(train["tokens"].values), wvec.transform(val["tokens"].values),
          wvec.transform(test["tokens"].values)]
    cvec = char_vectorizer(min(args.char_features, 30000))
    Xc = [cvec.fit_transform(train["text"].values), cvec.transform(val["text"].values),
          cvec.transform(test["text"].values)]

    splits = {
        "word": tuple(Xw), "char": tuple(Xc), "hand": tuple(Hsp),
        "word+hand": tuple(hstack([a, b]).tocsr() for a, b in zip(Xw, Hsp)),
        "char+hand": tuple(hstack([a, b]).tocsr() for a, b in zip(Xc, Hsp)),
        "word+char+hand": tuple(hstack([a, b, c]).tocsr()
                                for a, b, c in zip(Xw, Xc, Hsp)),
    }
    ablation, fitted = [], {}
    for name, (Xtr, Xva, Xte) in splits.items():
        clf = LinearSVC(C=1.0, dual="auto", max_iter=5000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        m, _ = evaluate_at(yte, clf.decision_function(Xte), 0.0)
        ablation.append({"config": name, **m})
        fitted[name] = (clf, Xva, Xte)
        print(f"[消融] {name:16s} F1={m['f1']:.4f}")

    best_name = max(ablation, key=lambda r: r["f1"])["config"]
    clf, Xva, Xte = fitted[best_name]
    s_val, s_te = clf.decision_function(Xva), clf.decision_function(Xte)
    thrs = np.linspace(s_val.min(), s_val.max(), 400)
    costs, precs, recs, best_thr, best_cost = [], [], [], 0.0, None
    for t in thrs:
        pred = (s_val >= t).astype(int)
        tp = int(((pred == 1) & (yva == 1)).sum())
        fp = int(((pred == 1) & (yva == 0)).sum())
        fn = int(((pred == 0) & (yva == 1)).sum())
        precs.append(tp / (tp + fp) if tp + fp else 0.0)
        recs.append(tp / (tp + fn) if tp + fn else 0.0)
        c = args.cost_fn * fn + args.cost_fp * fp
        costs.append(c)
        if best_cost is None or c < best_cost:
            best_cost, best_thr = c, float(t)
    default_m, _ = evaluate_at(yte, s_te, 0.0)
    tuned_m, pred_tuned = evaluate_at(yte, s_te, best_thr)
    cost_tuned = (args.cost_fn * int(((pred_tuned == 0) & (yte == 1)).sum())
                  + args.cost_fp * int(((pred_tuned == 1) & (yte == 0)).sum()))
    default_pred = (s_val >= 0).astype(int)
    cost_default = (args.cost_fn * int(((default_pred == 0) & (yva == 1)).sum())
                    + args.cost_fp * int(((default_pred == 1) & (yva == 0)).sum()))
    save_json(RESULTS / "s3_threshold.json", {
        "model": best_name, "best_threshold": round(best_thr, 4),
        "cost_fn": args.cost_fn, "cost_fp": args.cost_fp,
        "val_cost_default": cost_default, "val_cost_tuned": best_cost,
        "test_metrics_default": default_m, "test_metrics_tuned": tuned_m,
        "test_cost_tuned": cost_tuned,
        "test_confusion_tuned": confusion_matrix(yte, pred_tuned).tolist()})

    n_sel = min(300, Xw[0].shape[1])
    sel = SelectKBest(chi2, k=n_sel).fit(Xw[0], ytr)
    dense = [np.hstack([h, s.toarray().astype(np.float32)])
             for h, s in zip(H, [sel.transform(x) for x in Xw])]
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(dense[0]), min(args.tree_sample, len(dense[0])), replace=False)
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=20,
                                               n_jobs=-1, random_state=SEED,
                                               class_weight="balanced_subsample"),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, validation_fraction=0.1, random_state=SEED),
        "LinearSVC": LinearSVC(C=1.0, dual="auto", max_iter=5000,
                               class_weight="balanced"),
    }
    model_records = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(dense[0][idx], ytr[idx])
        score = (model.predict_proba(dense[2])[:, 1]
                 if hasattr(model, "predict_proba") else model.decision_function(dense[2]))
        m, _ = evaluate_at(yte, score, 0.5 if hasattr(model, "predict_proba") else 0.0)
        model_records.append({"model": name, "train_sec": round(time.time() - t0, 1), **m})
        if name == "RandomForest":
            rf = model

    save_json(RESULTS / "s3_ablation.json", ablation)
    pd.DataFrame(ablation).to_csv(RESULTS / "s3_ablation.csv", index=False,
                                  encoding="utf-8-sig")
    save_json(RESULTS / "s3_models.json", model_records)
    pd.DataFrame(model_records).to_csv(RESULTS / "s3_models.csv", index=False,
                                       encoding="utf-8-sig")
    save_json(RESULTS / "s3_threshold_curve.json",
              [{"thr": float(t), "cost": int(c)} for t, c in zip(thrs, costs)])
    lines = ["阶段3 特征工程与模型对比", "=" * 60, "一、特征消融（LinearSVC）"]
    lines += [f"  {r['config']:16s} F1={r['f1']:.4f} P={r['precision']:.4f} "
              f"R={r['recall']:.4f}" for r in ablation]
    lines += ["", "二、手工特征 + 精选 TF-IDF"]
    lines += [f"  {r['model']:20s} F1={r['f1']:.4f} P={r['precision']:.4f} "
              f"R={r['recall']:.4f}" for r in model_records]
    lines += ["", f"三、阈值-代价（{best_name}）：默认 F1={default_m['f1']:.4f}，"
              f"最优阈值 {best_thr:.4f} 时 F1={tuned_m['f1']:.4f}，"
              f"召回 {tuned_m['recall']:.4f}"]
    (RESULTS / "s3_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([r["config"] for r in ablation], [r["f1"] for r in ablation],
           color=["#4C78A8", "#72B7B2", "#F58518", "#E45756", "#B279A2", "#54A24B"])
    ax.set_ylim(max(0.0, min(r["f1"] for r in ablation) - 0.05), 1.01)
    ax.set_ylabel("测试集 F1"); ax.set_title("特征消融实验（LinearSVC）")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(FIGURES / "s3_ablation.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(model_records)); w = 0.25
    for i, key in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (i - 1) * w, [r[key] for r in model_records], w, label=key)
    ax.set_xticks(x, [r["model"] for r in model_records])
    ax.set_ylim(0.85, 1.01); ax.legend(); ax.set_title("三类模型对比")
    fig.tight_layout(); fig.savefig(FIGURES / "s3_model_comparison.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(thrs, precs, label="Precision")
    axes[0].plot(thrs, recs, label="Recall")
    axes[0].axvline(best_thr, color="red", linestyle="--", label="代价最优阈值")
    axes[0].set_xlabel("阈值"); axes[0].legend(); axes[0].set_title("验证集指标随阈值变化")
    axes[1].plot(thrs, costs, color="#E45756")
    axes[1].axvline(best_thr, color="red", linestyle="--")
    axes[1].set_xlabel("阈值"); axes[1].set_title("验证集总代价")
    fig.tight_layout(); fig.savefig(FIGURES / "s3_threshold_cost.png", dpi=200); plt.close(fig)

    imp = rf.feature_importances_
    order = np.argsort(imp)[-20:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([(HAND_NAMES + [f"tfidf_{i}" for i in range(n_sel)])[i] for i in order],
            imp[order], color="#54A24B")
    ax.set_title("随机森林特征重要性 Top20")
    fig.tight_layout(); fig.savefig(FIGURES / "s3_feature_importance.png", dpi=200); plt.close(fig)
    joblib.dump({"scaler": scaler, "selector": sel, "hand_names": HAND_NAMES},
                MODELS / "s3_feature_pipeline.joblib")
    print("阶段3 图已保存")


# =====================================================================
# 阶段 4：TextCNN
# =====================================================================
def build_vocab(token_series, max_vocab, min_freq):
    c = Counter()
    for s in token_series:
        c.update(s.split())
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, freq in c.most_common():
        if len(vocab) >= max_vocab:
            break
        if freq >= min_freq:
            vocab[w] = len(vocab)
    return vocab


def encode(token_series, vocab, max_len):
    arr = np.zeros((len(token_series), max_len), dtype=np.int64)
    for i, s in enumerate(token_series):
        ids = [vocab.get(w, 1) for w in s.split()[:max_len]]
        if ids:
            arr[i, :len(ids)] = ids
    return arr


def make_textcnn(vocab_size, emb_dim, filters, kernels=(3, 4, 5), dropout=0.5):
    import torch
    import torch.nn as nn

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(emb_dim, filters, k, padding=k // 2)
                                        for k in kernels])
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(filters * len(kernels), 1)

        def forward(self, x):
            e = self.emb(x).transpose(1, 2)
            h = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
            return self.fc(self.dropout(torch.cat(h, 1))).squeeze(1)

    return TextCNN()


def stage_deep(args):
    import torch
    import torch.nn as nn

    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    if args.fast:
        train = train.sample(min(30000, len(train)), random_state=SEED)
        val = val.sample(min(8000, len(val)), random_state=SEED)
        test = test.sample(min(8000, len(test)), random_state=SEED)
    if len(train) > args.train_sample:
        train = train.sample(args.train_sample, random_state=SEED).reset_index(drop=True)

    vocab = build_vocab(train["tokens"], args.max_vocab, args.min_freq)
    Xtr, Xva, Xte = (encode(d["tokens"].values, vocab, args.max_len)
                     for d in (train, val, test))
    ytr = train["label"].values.astype(np.float32)
    yva = val["label"].values.astype(np.float32)
    yte = test["label"].values
    pos_weight = torch.tensor([float((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))])
    model = make_textcnn(len(vocab), args.emb_dim, args.filters)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ytr_t = torch.from_numpy(ytr)
    rng = np.random.RandomState(SEED)
    history, best_f1, best_state, bad = [], -1.0, None, 0

    @torch.no_grad()
    def predict(X):
        model.eval()
        out = []
        for i in range(0, len(X), 512):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + 512]))).numpy())
        return np.concatenate(out)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(torch.from_numpy(Xtr[idx])), ytr_t[idx])
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        s_va = predict(Xva)
        va_f1 = float(f1_score(yva, (s_va >= 0.5).astype(int), zero_division=0))
        history.append({"epoch": epoch, "train_loss": round(total / len(Xtr), 5),
                        "val_f1": round(va_f1, 4)})
        print(f"Epoch {epoch}: loss={total / len(Xtr):.5f} val F1={va_f1:.4f}")
        if va_f1 > best_f1:
            best_f1, best_state, bad = va_f1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience:
                print("验证集 F1 未提升，提前停止")
                break
    if best_state:
        model.load_state_dict(best_state)

    s_te = predict(Xte)
    pred = (s_te >= 0.5).astype(int)
    metrics = {**metrics_of(yte, pred, s_te),
               "confusion_matrix": confusion_matrix(yte, pred).tolist(),
               "best_val_f1": round(best_f1, 4), "n_train": len(Xtr),
               "vocab_size": len(vocab)}
    torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                "config": {"max_len": args.max_len, "emb_dim": args.emb_dim,
                           "filters": args.filters, "kernel_sizes": [3, 4, 5]}},
               MODELS / "textcnn.pt")
    save_json(RESULTS / "s4_metrics.json", {"metrics": metrics, "history": history})
    lines = ["阶段4 TextCNN 实验结果", "=" * 60,
             f"训练样本={len(Xtr):,} 词表={len(vocab)}",
             f"测试集 F1={metrics['f1']:.4f} P={metrics['precision']:.4f} "
             f"R={metrics['recall']:.4f} Acc={metrics['accuracy']:.4f}"]
    (RESULTS / "s4_metrics.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ep = [h["epoch"] for h in history]
    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o")
    axes[0].set_title("训练损失曲线"); axes[0].set_xlabel("Epoch")
    axes[1].plot(ep, [h["val_f1"] for h in history], marker="o", color="#E45756")
    axes[1].set_title("验证集 F1 曲线"); axes[1].set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(FIGURES / "s4_training_curve.png", dpi=200); plt.close(fig)
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap="Blues"); ax.set_title("TextCNN 测试集混淆矩阵")
    ax.set_xticks([0, 1], ["预测正常", "预测垃圾"])
    ax.set_yticks([0, 1], ["真实正常", "真实垃圾"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(FIGURES / "s4_confusion.png", dpi=200); plt.close(fig)
    print("阶段4 图已保存")


# =====================================================================
# 阶段 5：鲁棒性与可解释性
# =====================================================================
HOMOPHONE = {
    "奖": "蒋", "钱": "前", "赚": "转", "免": "勉", "费": "废", "链": "连",
    "接": "结", "贷": "带", "款": "宽", "发": "法", "票": "漂", "恭": "公",
    "喜": "洗", "领": "岭", "取": "曲", "微": "威", "信": "新", "加": "家",
    "客": "课", "服": "福", "验": "燕", "证": "正", "码": "马", "银": "寅",
    "行": "航", "账": "帐", "兼": "间", "职": "直", "优": "悠", "惠": "慧",
    "扣": "口", "返": "反", "利": "立", "额": "鹅", "度": "渡", "咨": "姿",
    "询": "寻", "抽": "丑", "转": "赚", "赠": "增", "礼": "里", "包": "胞",
}
SYMBOLS = "·*#.|~-—"
TRAD = {"奖": "獎", "钱": "錢", "发": "發", "费": "費", "优": "優", "领": "領",
        "银": "銀", "转": "轉", "账": "賬", "职": "職", "贷": "貸", "点": "點",
        "击": "擊", "链": "鏈", "网": "網", "购": "購", "买": "買", "卖": "賣",
        "电": "電", "话": "話", "资": "資", "讯": "訊", "车": "車", "时": "時",
        "间": "間", "会": "會", "员": "員", "务": "務", "业": "業", "认": "認",
        "证": "證", "码": "碼", "额": "額", "汇": "匯"}


def v_homophone(texts, rng, p=0.5):
    return ["".join(HOMOPHONE.get(ch, ch) if rng.random() < p else ch for ch in t)
            for t in texts]


def v_symbol(texts, rng, p=0.25):
    out = []
    for t in texts:
        chars = []
        for ch in t:
            chars.append(ch)
            if rng.random() < p:
                chars.append(rng.choice(SYMBOLS))
        out.append("".join(chars))
    return out


def v_split(texts):
    return [" ".join(t.replace(" ", "")) for t in texts]


def v_fullwidth(texts):
    return ["".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in t)
            for t in texts]


def v_trad(texts):
    return ["".join(TRAD.get(c, c) for c in t) for t in texts]


def cut_tokens(texts):
    import jieba
    return [" ".join(jieba.lcut(t)) for t in texts]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class _WordModel:
    name = "word_svc"

    def __init__(self, bundle):
        self.vec, self.clf = bundle["vectorizer"], bundle["model"]

    def scores(self, texts):
        return self.clf.decision_function(self.vec.transform(cut_tokens(texts)))

    def threshold(self):
        return 0.0


class _CharModel:
    name = "char_svc"

    def __init__(self, bundle):
        self.vec, self.clf = bundle["vectorizer"], bundle["model"]

    def scores(self, texts):
        return self.clf.decision_function(self.vec.transform(texts))

    def threshold(self):
        return 0.0


class _CNNModel:
    name = "textcnn"

    def __init__(self, path):
        import torch
        self.torch = torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab, cfg = ckpt["vocab"], ckpt["config"]
        self.model = make_textcnn(len(self.vocab), cfg["emb_dim"], cfg["filters"],
                                  tuple(cfg["kernel_sizes"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.max_len = cfg["max_len"]

    def scores(self, texts):
        X = encode(cut_tokens(texts), self.vocab, self.max_len)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(X), 512):
                out.append(self.torch.sigmoid(
                    self.model(self.torch.from_numpy(X[i:i + 512]))).numpy())
        return np.concatenate(out)

    def threshold(self):
        return 0.5


def load_best(feat):
    path = MODELS / f"best_{feat}_LinearSVC.joblib"
    if not path.exists():
        cand = sorted(MODELS.glob(f"best_{feat}_*.joblib"))
        path = cand[0] if cand else None
    return joblib.load(path) if path else None


def build_variants(texts):
    import random
    return {
        "original": list(texts),
        "homophone": v_homophone(texts, random.Random(SEED)),
        "symbol_insert": v_symbol(texts, random.Random(SEED + 1)),
        "char_split": v_split(texts),
        "fullwidth": v_fullwidth(texts),
        "traditional": v_trad(texts),
        "mixed": v_symbol(v_homophone(texts, random.Random(SEED + 2), p=0.35),
                          random.Random(SEED + 3), p=0.15),
    }


VAR_NAMES = {"original": "原始集", "homophone": "同音字", "symbol_insert": "插入符号",
             "char_split": "逐字空格", "fullwidth": "全角化", "traditional": "繁体化",
             "mixed": "混合攻击"}
VAR_ORDER = list(VAR_NAMES)


def plot_robustness(rows):
    plt = setup_matplotlib()
    df = pd.DataFrame(rows)
    models = df["model"].unique().tolist()
    x = np.arange(len(VAR_ORDER))
    width = 0.8 / max(1, len(models))
    colors = {"word_svc": "#4C78A8", "char_svc": "#72B7B2", "textcnn": "#E45756"}
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, m in enumerate(models):
        sub = df[df["model"] == m].set_index("variant").reindex(VAR_ORDER)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub["f1"], width,
               label=m, color=colors.get(m))
    ax.set_xticks(x, [VAR_NAMES[v] for v in VAR_ORDER], rotation=20)
    ax.set_ylim(max(0.0, float(df["f1"].min()) - 0.1), 1.02)
    ax.set_ylabel("F1（垃圾类）")
    ax.set_title("原始测试集 vs 变体测试集：F1 鲁棒性对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "s5_robustness.png", dpi=200)
    plt.close(fig)


def occlusion(tokens, vec, clf):
    base = clf.decision_function(vec.transform([" ".join(tokens)]))[0]
    drops = []
    for i in range(len(tokens)):
        rest = tokens[:i] + tokens[i + 1:]
        s = clf.decision_function(vec.transform([" ".join(rest)]))[0] if rest else 0.0
        drops.append(base - s)
    return base, np.array(drops)


def plot_occlusion(examples, vec, clf):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (title, tokens) in zip(axes, examples):
        base, drops = occlusion(tokens, vec, clf)
        order = np.argsort(np.abs(drops))[-8:][::-1]
        ax.barh([tokens[i] for i in order][::-1], drops[order][::-1],
                color="#E45756" if title.startswith("垃圾") else "#4C78A8")
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_title(f"{title}（原始决策值={base:.3f}）\n删除该词后决策值变化")
        ax.set_xlabel("决策值下降量（越大越关键）")
    fig.tight_layout()
    fig.savefig(FIGURES / "s5_occlusion.png", dpi=200)
    plt.close(fig)


def stage_robust(args):
    import jieba

    test = load_split("test")
    if args.fast:
        test = test.sample(min(10000, len(test)), random_state=SEED)
    if args.max_test and len(test) > args.max_test:
        test = test.sample(args.max_test, random_state=SEED).reset_index(drop=True)
    texts, yte = test["text"].tolist(), test["label"].values

    models = []
    word_bundle = load_best("word")
    char_bundle = load_best("char")
    if word_bundle:
        models.append(_WordModel(word_bundle))
    if char_bundle:
        models.append(_CharModel(char_bundle))
    if (MODELS / "textcnn.pt").exists():
        models.append(_CNNModel(MODELS / "textcnn.pt"))
    if not models:
        raise SystemExit("没有可用模型，请先运行 baseline / deep 阶段")

    variants = build_variants(texts)
    rows = []
    for model in models:
        base = None
        for v in VAR_ORDER:
            pred = (model.scores(variants[v]) >= model.threshold()).astype(int)
            met = {"f1": round(float(f1_score(yte, pred, zero_division=0)), 4),
                   "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
                   "recall": round(float(recall_score(yte, pred, zero_division=0)), 4)}
            if v == "original":
                base = met["f1"]
            rows.append({"model": model.name, "variant": v, **met,
                         "delta_vs_original": round(base - met["f1"], 4)
                         if base is not None else 0.0})
            print(f"[{model.name:9s}] {v:13s} F1={met['f1']:.4f}")

    save_json(RESULTS / "s5_robustness.json", rows)
    pd.DataFrame(rows).to_csv(RESULTS / "s5_robustness.csv", index=False,
                              encoding="utf-8-sig")

    word_model = models[0]
    s_all = word_model.scores(texts)
    pred_all = (s_all >= word_model.threshold()).astype(int)
    keywords = ("中奖", "领取", "优惠", "活动", "微信", "贷款", "点击", "红包", "兼职", "发票")

    def readable(i):
        t = texts[i].lower()
        return 10 <= len(texts[i]) <= 45 and "xxxx" not in t and "http" not in t

    def toks(t):
        return [w for w in jieba.lcut(t)
                if w.strip() and any(c.isalnum() or "\u4e00" <= c <= "\u9fff" for c in w)]

    spam_idx = [i for i in np.where((yte == 1) & (pred_all == 1))[0]
                if readable(i) and any(k in texts[i] for k in keywords)]
    ham_idx = [i for i in np.where((yte == 0) & (pred_all == 0))[0] if readable(i)]
    examples = []
    if spam_idx:
        examples.append(("垃圾短信", toks(texts[int(spam_idx[0])])))
    if ham_idx:
        examples.append(("正常短信", toks(texts[int(ham_idx[0])])))
    if examples:
        plot_occlusion(examples, word_model.vec, word_model.clf)

    fp = np.where((yte == 0) & (pred_all == 1))[0][:300]
    fn = np.where((yte == 1) & (pred_all == 0))[0][:300]
    pd.DataFrame({"type": ["FP"] * len(fp) + ["FN"] * len(fn),
                  "score": [round(float(s_all[i]), 4) for i in list(fp) + list(fn)],
                  "text": [texts[i] for i in list(fp) + list(fn)]}
                 ).to_csv(RESULTS / "s5_errors.csv", index=False, encoding="utf-8-sig")

    pivot = pd.DataFrame(rows).pivot(index="variant", columns="model",
                                     values="f1").reindex(VAR_ORDER)
    lines = ["阶段5 鲁棒性与可解释性", "=" * 60, "一、变体 F1", pivot.to_string(),
             "", f"二、错例：FP={len(fp)}，FN={len(fn)}，详见 s5_errors.csv"]
    (RESULTS / "s5_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    plot_robustness(rows)


# =====================================================================
# 入口
# =====================================================================
def build_parser():
    p = argparse.ArgumentParser(description="中文垃圾短信识别")
    p.add_argument("--stage", default="all",
                   choices=["prepare", "baseline", "features", "deep", "robust", "all"])
    p.add_argument("--fast", action="store_true")
    p.add_argument("--force", action="store_true", help="prepare 阶段强制重新生成")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--tune-size", type=int, default=200000)
    p.add_argument("--word-features", type=int, default=200000)
    p.add_argument("--char-features", type=int, default=120000)
    p.add_argument("--tree-sample", type=int, default=120000)
    p.add_argument("--cost-fn", type=int, default=10)
    p.add_argument("--cost-fp", type=int, default=1)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--max-vocab", type=int, default=40000)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--filters", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train-sample", type=int, default=250000)
    p.add_argument("--max-test", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    stages = ["prepare", "baseline", "features", "deep", "robust"] \
        if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"\n===== 阶段：{stage} =====")
        {"prepare": stage_prepare, "baseline": stage_baseline,
         "features": stage_features, "deep": stage_deep,
         "robust": stage_robust}[stage](args)


if __name__ == "__main__":
    main()
