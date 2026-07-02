# -*- coding: utf-8 -*-
"""
generate_pseudo_nwp_daily.py

功能：
根据历史真实日级气象数据生成 Pseudo-NWP 数据。

注意：
1. 本脚本只生成 Pseudo-NWP。
2. 不训练模型。
3. 不构造 LSTM、TiDE、TimeXer。
4. 不做模型评估。
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. 参数区：所有关键参数都放在这里，方便修改
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "wind"
DATA_PATH = DATA_DIR / "wind_history_daily.csv"

DATE_COL = "date"

WEATHER_COLS = [
    "fg10", "d2m", "t2m", "blh", "sp", "ws100", "ws10"
]

HISTORY_LEN = 36
PRED_LEN = 12
STRIDE = 1

RANDOM_SEED = 2026
RHO = 0.8

OUTPUT_DIR = DATA_DIR / "pseudo_nwp_daily_h36_p12_s1"

TRAIN_END_DATE = "2024-12-31"

METHOD = "independent_ar1_lead_time_noise"

SAVE_PLOTS = True
PLOT_SAMPLE_ID = 0
PLOT_DPI = 160

# 第 1 天误差比例
SIGMA_START = {
    "fg10": 0.08,
    "d2m": 0.03,
    "t2m": 0.03,
    "blh": 0.10,
    "sp": 0.02,
    "ws100": 0.08,
    "ws10": 0.08,
}

# 第 PRED_LEN 天误差比例
SIGMA_END = {
    "fg10": 0.35,
    "d2m": 0.15,
    "t2m": 0.15,
    "blh": 0.40,
    "sp": 0.10,
    "ws100": 0.35,
    "ws10": 0.35,
}

# 这些变量物理上不能为负
NON_NEGATIVE_COLS = ["fg10", "blh", "ws100", "ws10"]


# ============================================================
# 2. 数据读取与检查
# ============================================================

def load_and_check_data(data_path: str) -> pd.DataFrame:
    """读取 CSV，并完成字段、日期、缺失值、连续性检查。"""

    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"找不到输入文件：{data_path.resolve()}")

    df = pd.read_csv(data_path, encoding="utf-8-sig")

    # 检查日期列
    if DATE_COL not in df.columns:
        raise ValueError(f"缺少日期列：{DATE_COL}")

    # 检查气象字段
    missing_cols = [col for col in WEATHER_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"缺少气象字段：{missing_cols}")

    # 转换日期
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    if df[DATE_COL].isna().any():
        bad_count = df[DATE_COL].isna().sum()
        raise ValueError(f"{DATE_COL} 中有 {bad_count} 个日期无法解析，请检查原始数据。")

    # 按日期排序
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    # 检查重复日期
    duplicated_count = df[DATE_COL].duplicated().sum()
    if duplicated_count > 0:
        print(f"[WARNING] 发现 {duplicated_count} 个重复日期，将保留第一次出现的数据。")
        df = df.drop_duplicates(subset=[DATE_COL], keep="first").reset_index(drop=True)

    # 检查日期是否连续
    date_diff = df[DATE_COL].diff().dropna()
    expected_diff = pd.Timedelta(days=1)

    if not (date_diff == expected_diff).all():
        print("[WARNING] 日期不完全连续，请检查是否存在缺失日期。")
        abnormal_dates = df.loc[df[DATE_COL].diff() != expected_diff, DATE_COL]
        print("[WARNING] 非连续位置附近日期示例：")
        print(abnormal_dates.head(10).to_string(index=False))

    # 检查气象变量是否有缺失
    missing_count = df[WEATHER_COLS].isna().sum()
    total_missing = int(missing_count.sum())

    if total_missing > 0:
        print("[WARNING] 气象变量存在缺失值：")
        print(missing_count[missing_count > 0])
        print("[INFO] 使用前向填充 + 后向填充处理缺失值。")
        df[WEATHER_COLS] = df[WEATHER_COLS].ffill().bfill()

    # 再次检查是否仍有缺失
    if df[WEATHER_COLS].isna().any().any():
        raise ValueError("缺失值填充后仍存在 NaN，请检查数据。")

    return df


# ============================================================
# 3. 计算训练期标准差
# ============================================================

def compute_variable_std(df: pd.DataFrame) -> np.ndarray:
    """
    计算每个气象变量的标准差。

    优先使用训练期：
        date <= 2024-12-31

    如果训练期为空，则使用全数据。
    """

    train_end = pd.Timestamp(TRAIN_END_DATE)
    train_df = df[df[DATE_COL] <= train_end]

    if len(train_df) == 0:
        print("[WARNING] 训练期数据为空，将使用全数据计算标准差。")
        stat_df = df
    else:
        stat_df = train_df

    variable_std = stat_df[WEATHER_COLS].std(ddof=0).values.astype(np.float32)

    # 防止标准差为 0
    variable_std = np.where(variable_std == 0, 1.0, variable_std)

    return variable_std


# ============================================================
# 4. 生成单个预测窗口的 Pseudo-NWP
# ============================================================

def get_sigma_ratio_by_lead_time(lead_time: int, col: str) -> float:
    """
    根据预测提前期 lead_time 计算误差比例。

    lead_time 从 1 到 PRED_LEN。
    """

    sigma_start = SIGMA_START[col]
    sigma_end = SIGMA_END[col]

    if PRED_LEN == 1:
        return sigma_start

    ratio = (lead_time - 1) / (PRED_LEN - 1)

    sigma_ratio = sigma_start + ratio * (sigma_end - sigma_start)

    return sigma_ratio


def generate_one_window_pseudo_nwp(
    true_future_weather: np.ndarray,
    variable_std: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    为单个预测窗口生成 Pseudo-NWP。

    参数：
        true_future_weather:
            shape = [PRED_LEN, num_weather_features]

        variable_std:
            shape = [num_weather_features]

        rng:
            numpy 随机数生成器

    返回：
        pseudo_nwp:
            shape = [PRED_LEN, num_weather_features]

        error:
            shape = [PRED_LEN, num_weather_features]
    """

    num_features = len(WEATHER_COLS)

    error = np.zeros((PRED_LEN, num_features), dtype=np.float32)
    eps_prev = np.zeros(num_features, dtype=np.float32)

    for h in range(PRED_LEN):
        lead_time = h + 1

        # 每个变量单独计算 sigma_h
        sigma_h = np.array(
            [
                get_sigma_ratio_by_lead_time(lead_time, col) * variable_std[i]
                for i, col in enumerate(WEATHER_COLS)
            ],
            dtype=np.float32,
        )

        # 不考虑变量之间相关性，每个变量独立生成噪声
        noise_h = rng.normal(loc=0.0, scale=sigma_h).astype(np.float32)

        # AR(1) 时间相关误差
        eps_h = RHO * eps_prev + np.sqrt(1.0 - RHO ** 2) * noise_h

        error[h, :] = eps_h
        eps_prev = eps_h

    pseudo_nwp = true_future_weather.astype(np.float32) + error

    # 物理约束：部分变量不能为负
    for col in NON_NEGATIVE_COLS:
        if col in WEATHER_COLS:
            idx = WEATHER_COLS.index(col)
            pseudo_nwp[:, idx] = np.maximum(pseudo_nwp[:, idx], 0.0)

    # 截断后重新计算 error
    error = pseudo_nwp - true_future_weather.astype(np.float32)

    return pseudo_nwp.astype(np.float32), error.astype(np.float32)


# ============================================================
# 5. 构造滑动窗口样本
# ============================================================

def build_pseudo_nwp_windows(df: pd.DataFrame):
    """
    基于滑动窗口生成所有样本的 Pseudo-NWP 数据。
    """

    num_rows = len(df)
    num_features = len(WEATHER_COLS)

    num_samples = (num_rows - HISTORY_LEN - PRED_LEN) // STRIDE + 1

    if num_samples <= 0:
        raise ValueError(
            f"生成样本数为 {num_samples}，请检查 HISTORY_LEN={HISTORY_LEN}, "
            f"PRED_LEN={PRED_LEN}, STRIDE={STRIDE}, 数据长度={num_rows}"
        )

    variable_std = compute_variable_std(df)
    rng = np.random.default_rng(RANDOM_SEED)

    X_future_nwp = np.zeros((num_samples, PRED_LEN, num_features), dtype=np.float32)
    X_future_weather_real = np.zeros((num_samples, PRED_LEN, num_features), dtype=np.float32)
    X_future_weather_error = np.zeros((num_samples, PRED_LEN, num_features), dtype=np.float32)

    future_dates = np.empty((num_samples, PRED_LEN), dtype=object)

    sample_ids = np.arange(num_samples, dtype=np.int32)

    hist_start_list = []
    hist_end_list = []
    pred_start_list = []
    pred_end_list = []

    meta_rows = []
    long_rows = []

    sample_id = 0

    for start in range(0, num_rows - HISTORY_LEN - PRED_LEN + 1, STRIDE):
        hist_start_idx = start
        hist_end_idx = start + HISTORY_LEN - 1

        pred_start_idx = start + HISTORY_LEN
        pred_end_idx = start + HISTORY_LEN + PRED_LEN - 1

        hist_start_date = df.loc[hist_start_idx, DATE_COL].strftime("%Y-%m-%d")
        hist_end_date = df.loc[hist_end_idx, DATE_COL].strftime("%Y-%m-%d")
        pred_start_date = df.loc[pred_start_idx, DATE_COL].strftime("%Y-%m-%d")
        pred_end_date = df.loc[pred_end_idx, DATE_COL].strftime("%Y-%m-%d")

        true_future_weather = df.iloc[pred_start_idx:pred_end_idx + 1][WEATHER_COLS].values.astype(np.float32)

        pseudo_nwp, error = generate_one_window_pseudo_nwp(
            true_future_weather=true_future_weather,
            variable_std=variable_std,
            rng=rng,
        )

        X_future_weather_real[sample_id] = true_future_weather
        X_future_nwp[sample_id] = pseudo_nwp
        X_future_weather_error[sample_id] = error

        pred_dates = df.iloc[pred_start_idx:pred_end_idx + 1][DATE_COL].dt.strftime("%Y-%m-%d").values
        future_dates[sample_id, :] = pred_dates

        hist_start_list.append(hist_start_date)
        hist_end_list.append(hist_end_date)
        pred_start_list.append(pred_start_date)
        pred_end_list.append(pred_end_date)

        meta_rows.append(
            {
                "sample_id": sample_id,
                "hist_start": hist_start_date,
                "hist_end": hist_end_date,
                "pred_start": pred_start_date,
                "pred_end": pred_end_date,
            }
        )

        # 构造长表 CSV
        for h in range(PRED_LEN):
            row = {
                "sample_id": sample_id,
                "hist_start": hist_start_date,
                "hist_end": hist_end_date,
                "pred_start": pred_start_date,
                "pred_end": pred_end_date,
                "lead_time": h + 1,
                "date": pred_dates[h],
            }

            for j, col in enumerate(WEATHER_COLS):
                real_value = float(true_future_weather[h, j])
                nwp_value = float(pseudo_nwp[h, j])
                error_value = float(error[h, j])

                row[f"{col}_real"] = real_value
                row[f"{col}_nwp"] = nwp_value
                row[f"{col}_error"] = error_value

            long_rows.append(row)

        sample_id += 1

    arrays = {
        "X_future_nwp": X_future_nwp,
        "X_future_weather_real": X_future_weather_real,
        "X_future_weather_error": X_future_weather_error,
        "future_dates": future_dates.astype(str),
        "sample_id": sample_ids,
        "hist_start": np.array(hist_start_list, dtype=str),
        "hist_end": np.array(hist_end_list, dtype=str),
        "pred_start": np.array(pred_start_list, dtype=str),
        "pred_end": np.array(pred_end_list, dtype=str),
        "weather_cols": np.array(WEATHER_COLS, dtype=str),
        "lead_times": np.arange(1, PRED_LEN + 1, dtype=np.int32),
    }

    meta_df = pd.DataFrame(meta_rows)
    long_df = pd.DataFrame(long_rows)

    return arrays, meta_df, long_df


# ============================================================
# 6. 保存可视化图
# ============================================================

def save_visualizations(arrays: dict, output_dir: Path) -> dict:
    """保存 Pseudo-NWP 生成结果的可视化检查图。"""

    if not SAVE_PLOTS:
        return {}

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weather_cols = [str(col) for col in arrays["weather_cols"]]
    lead_times = arrays["lead_times"]
    errors = arrays["X_future_weather_error"]
    real = arrays["X_future_weather_real"]
    nwp = arrays["X_future_nwp"]

    plot_paths = {}

    # 图 1：各变量误差 RMSE 随预测提前期变化
    rmse_by_lead = np.sqrt(np.mean(errors ** 2, axis=0))
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.ravel()

    for i, col in enumerate(weather_cols):
        axes[i].plot(lead_times, rmse_by_lead[:, i], marker="o", linewidth=1.8)
        axes[i].set_title(f"{col} error RMSE by lead time")
        axes[i].set_xlabel("Lead time")
        axes[i].set_ylabel("RMSE")
        axes[i].grid(True, alpha=0.3)

    for i in range(len(weather_cols), len(axes)):
        axes[i].axis("off")

    fig.tight_layout()
    rmse_path = output_dir / "pseudo_nwp_error_rmse_by_lead_time.png"
    fig.savefig(rmse_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    plot_paths["error_rmse_by_lead_time"] = rmse_path

    # 图 2：指定样本真实气象 vs Pseudo-NWP 对比
    sample_id = min(max(int(PLOT_SAMPLE_ID), 0), real.shape[0] - 1)
    pred_start = str(arrays["pred_start"][sample_id])
    pred_end = str(arrays["pred_end"][sample_id])

    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.ravel()

    for i, col in enumerate(weather_cols):
        axes[i].plot(lead_times, real[sample_id, :, i], marker="o", linewidth=1.8, label="real")
        axes[i].plot(lead_times, nwp[sample_id, :, i], marker="s", linewidth=1.5, label="pseudo nwp")
        axes[i].set_title(f"{col}: sample {sample_id} ({pred_start} to {pred_end})")
        axes[i].set_xlabel("Lead time")
        axes[i].set_ylabel(col)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()

    for i in range(len(weather_cols), len(axes)):
        axes[i].axis("off")

    fig.tight_layout()
    sample_path = output_dir / f"pseudo_nwp_sample_{sample_id}_real_vs_nwp.png"
    fig.savefig(sample_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    plot_paths["sample_real_vs_nwp"] = sample_path

    # 图 3：各变量误差分布
    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    axes = axes.ravel()

    for i, col in enumerate(weather_cols):
        values = errors[:, :, i].reshape(-1)
        axes[i].hist(values, bins=60, alpha=0.75)
        axes[i].axvline(0.0, color="black", linewidth=1.0)
        axes[i].set_title(f"{col} error distribution")
        axes[i].set_xlabel("error")
        axes[i].set_ylabel("count")
        axes[i].grid(True, alpha=0.25)

    for i in range(len(weather_cols), len(axes)):
        axes[i].axis("off")

    fig.tight_layout()
    dist_path = output_dir / "pseudo_nwp_error_distribution.png"
    fig.savefig(dist_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    plot_paths["error_distribution"] = dist_path

    return plot_paths


# ============================================================
# 7. 保存文件
# ============================================================

def save_outputs(arrays: dict, meta_df: pd.DataFrame, long_df: pd.DataFrame):
    """保存 npz、long csv、meta csv、config json 和可视化图。"""

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    arrays_path = output_dir / "pseudo_nwp_arrays.npz"
    long_csv_path = output_dir / "pseudo_nwp_long.csv"
    meta_csv_path = output_dir / "pseudo_nwp_meta.csv"
    config_path = output_dir / "pseudo_nwp_config.json"

    # 保存模型主输入文件
    np.savez_compressed(arrays_path, **arrays)

    # 保存检查用 CSV
    long_df.to_csv(long_csv_path, index=False, encoding="utf-8-sig")

    # 保存样本元信息
    meta_df.to_csv(meta_csv_path, index=False, encoding="utf-8-sig")

    # 保存配置
    config = {
        "DATA_PATH": str(DATA_PATH),
        "DATE_COL": DATE_COL,
        "WEATHER_COLS": WEATHER_COLS,
        "HISTORY_LEN": HISTORY_LEN,
        "PRED_LEN": PRED_LEN,
        "STRIDE": STRIDE,
        "RANDOM_SEED": RANDOM_SEED,
        "RHO": RHO,
        "TRAIN_END_DATE": TRAIN_END_DATE,
        "SIGMA_START": SIGMA_START,
        "SIGMA_END": SIGMA_END,
        "OUTPUT_DIR": str(OUTPUT_DIR),
        "method": METHOD,
        "SAVE_PLOTS": SAVE_PLOTS,
        "PLOT_SAMPLE_ID": PLOT_SAMPLE_ID,
        "PLOT_DPI": PLOT_DPI,
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)

    plot_paths = save_visualizations(arrays, output_dir)

    return arrays_path, long_csv_path, meta_csv_path, config_path, plot_paths


# ============================================================
# 8. 主函数
# ============================================================

def main():
    print("=" * 80)
    print("开始生成 Pseudo-NWP 数据")
    print("=" * 80)

    df = load_and_check_data(DATA_PATH)

    print("\n[原始数据基本信息]")
    print(f"原始数据行数：{len(df)}")
    print(f"原始数据起始日期：{df[DATE_COL].min().strftime('%Y-%m-%d')}")
    print(f"原始数据结束日期：{df[DATE_COL].max().strftime('%Y-%m-%d')}")

    print("\n[窗口参数]")
    print(f"HISTORY_LEN：{HISTORY_LEN}")
    print(f"PRED_LEN：{PRED_LEN}")
    print(f"STRIDE：{STRIDE}")
    print(f"RANDOM_SEED：{RANDOM_SEED}")
    print(f"RHO：{RHO}")

    arrays, meta_df, long_df = build_pseudo_nwp_windows(df)

    arrays_path, long_csv_path, meta_csv_path, config_path, plot_paths = save_outputs(
        arrays=arrays,
        meta_df=meta_df,
        long_df=long_df,
    )

    print("\n[生成结果]")
    print(f"生成样本数：{arrays['X_future_nwp'].shape[0]}")
    print(f"X_future_nwp shape：{arrays['X_future_nwp'].shape}")
    print(f"X_future_weather_real shape：{arrays['X_future_weather_real'].shape}")
    print(f"X_future_weather_error shape：{arrays['X_future_weather_error'].shape}")

    print("\n[输出文件]")
    print(f"输出目录：{Path(OUTPUT_DIR).resolve()}")
    print(f"模型主输入文件：{arrays_path.resolve()}")
    print(f"长表检查文件：{long_csv_path.resolve()}")
    print(f"样本元信息文件：{meta_csv_path.resolve()}")
    print(f"配置文件：{config_path.resolve()}")
    if SAVE_PLOTS:
        print("\n[可视化图]")
        for name, path in plot_paths.items():
            print(f"{name}：{path.resolve()}")

    print("\n[后续模型读取示例]")
    print("import numpy as np")
    print(f'data = np.load("{arrays_path.as_posix()}", allow_pickle=True)')
    print('X_future_nwp = data["X_future_nwp"]')
    print('weather_cols = data["weather_cols"]')
    print('future_dates = data["future_dates"]')
    print("print(X_future_nwp.shape)")
    print("print(weather_cols)")

    print("\n完成。")


if __name__ == "__main__":
    main()
