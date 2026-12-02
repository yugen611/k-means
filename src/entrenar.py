import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_covtype_compact(csv_path: Path):
    num_cont = 10
    num_bin = 44
    total_feat = num_cont + num_bin

    dtypes = {}
    for i in range(num_cont):
        dtypes[i] = np.float32
    for i in range(num_cont, total_feat):
        dtypes[i] = np.uint8
    dtypes[total_feat] = np.uint8

    df = pd.read_csv(csv_path, header=None, dtype=dtypes)
    X_cont = df.iloc[:, :num_cont].to_numpy(dtype=np.float32, copy=False)
    X_bin = df.iloc[:, num_cont:total_feat].to_numpy(dtype=np.uint8, copy=False)
    X = np.hstack([X_cont.astype(np.float32), X_bin.astype(np.float32)])
    y = df.iloc[:, total_feat].to_numpy(dtype=np.uint8)
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Pipeline Forest CoverType (Integrante 1)")
    parser.add_argument("--data", type=str, default="data/covtype.data")
    parser.add_argument("--sample", type=float, default=1.0, help="Fraccion estratificada (ej. 0.1 para 10%%)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()

    t_start_total = time.perf_counter()
    data_path = Path(args.data)
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_covtype_compact(data_path)

    if 0.0 < args.sample < 1.0:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - args.sample, random_state=args.seed)
        idx_keep, _ = next(sss.split(X, y))
        X = X[idx_keep]
        y = y[idx_keep]

    mem_mb = (X.nbytes + y.nbytes) / (1024 * 1024)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=args.seed,
    )

    models = {
        "SGDClassifier": make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="log_loss", max_iter=500, tol=1e-3, random_state=args.seed),
        ),
        "DecisionTree_d20": DecisionTreeClassifier(max_depth=20, random_state=args.seed),
        "RandomForest_d20_n50": RandomForestClassifier(
            n_estimators=50,
            max_depth=20,
            n_jobs=args.n_jobs,
            random_state=args.seed,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100,
            random_state=args.seed,
        ),
    }

    metrics_rows = []
    cm_rows = []

    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = clf.predict(X_test)
        pred_time = time.perf_counter() - t1

        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        metrics_rows.append({
            "sample_frac": args.sample,
            "n_rows": len(y),
            "n_jobs": args.n_jobs,
            "model": name,
            "accuracy": round(acc, 6),
            "f1_macro": round(f1_macro, 6),
            "f1_weighted": round(f1_weighted, 6),
            "train_time_s": round(train_time, 4),
            "pred_time_s": round(pred_time, 4),
            "total_model_time_s": round(train_time + pred_time, 4),
        })

        cm = confusion_matrix(y_test, y_pred, labels=np.arange(1, 8))
        for r_idx, true_cls in enumerate(range(1, 8)):
            row_dict = {
                "sample_frac": args.sample,
                "model": name,
                "true_class": true_cls,
            }
            for c_idx, pred_cls in enumerate(range(1, 8)):
                row_dict[f"pred_{pred_cls}"] = int(cm[r_idx, c_idx])
            cm_rows.append(row_dict)

        print(
            f"[{name}] Acc={acc:.4f} | F1_macro={f1_macro:.4f} | "
            f"F1_weighted={f1_weighted:.4f} | train={train_time:.2f}s"
        )

    df_metrics = pd.DataFrame(metrics_rows)
    df_cm = pd.DataFrame(cm_rows)

    df_metrics.to_csv(results_dir / "metricas.csv", index=False)
    df_cm.to_csv(results_dir / "confusion.csv", index=False)

    total_elapsed = time.perf_counter() - t_start_total
    print(f"\nFilas usadas: {len(y)} | Memoria X+y: {mem_mb:.2f} MB | Tiempo total: {total_elapsed:.2f}s")
    print("Guardados: results/metricas.csv y results/confusion.csv")


if __name__ == "__main__":
    main()
