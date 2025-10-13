import numpy as np
import pandas as pd
import torch  # === 导入 PyTorch ===
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import time
import os
import warnings
import logging
import gc

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# =============================================================================
# --- 辅助函数 (CPU版本，保留用于最后的变换) ---
# =============================================================================
def calculate_sdist(shapelet, time_series):
    """(CPU版本) 计算一个shapelet和一条时间序列之间的最小欧氏距离(sDist)"""
    n_ts = len(time_series)
    n_sh = len(shapelet)
    if n_sh > n_ts:
        return np.inf
    min_dist = np.inf
    for i in range(n_ts - n_sh + 1):
        subsequence = time_series[i:i + n_sh]
        dist = np.linalg.norm(subsequence - shapelet)
        if dist < min_dist:
            min_dist = dist
    return min_dist


# =============================================================================
# --- MODIFICATION 1: 创建 PyTorch 和 GPU 加速的辅助函数 ---
# =============================================================================

def calculate_sdist_torch(shapelet_tensor, time_series_tensor):
    """
    (GPU版本) 使用PyTorch高效计算一个shapelet与一批时间序列的sDist。

    Args:
        shapelet_tensor (torch.Tensor): 单个shapelet，形状为 [shapelet_len]。
        time_series_tensor (torch.Tensor): 一批时间序列，形状为 [num_samples, time_series_len]。

    Returns:
        torch.Tensor: 每个时间序列对应的sDist，形状为 [num_samples]。
    """
    num_samples, ts_len = time_series_tensor.shape
    sh_len = shapelet_tensor.shape[0]

    if sh_len > ts_len:
        return torch.full((num_samples,), float('inf'), device=time_series_tensor.device)

    # 使用 unfold 创建所有子序列的视图，避免显式循环
    # subsequences 的形状为 [num_samples, num_subsequences, shapelet_len]
    subsequences = time_series_tensor.unfold(1, sh_len, 1)

    # 使用广播计算 shapelet 与所有子序列的欧氏距离
    # shapelet_tensor 广播为 [1, 1, shapelet_len]
    # subsequences    形状为 [num_samples, num_subsequences, shapelet_len]
    # dists           形状为 [num_samples, num_subsequences]
    dists = torch.norm(subsequences - shapelet_tensor.view(1, 1, -1), dim=2)

    # 找到每个时间序列的最小距离
    # min_dists 的形状为 [num_samples]
    min_dists, _ = torch.min(dists, dim=1)

    return min_dists


def calculate_f_statistic_torch(shapelet_tensor, channel_data_tensor, labels_tensor, unique_classes_tensor):
    """
    (GPU版本) 计算单个shapelet对于给定单通道数据的F统计量。
    所有输入和计算都在指定的GPU设备上完成。
    """
    V = len(unique_classes_tensor)
    N = len(labels_tensor)

    if V <= 1:
        return 0

    # 1. (GPU) 计算每个样本的 sDist
    all_distances = calculate_sdist_torch(shapelet_tensor, channel_data_tensor)

    # 2. (GPU) 计算全局均值
    d_s = torch.mean(all_distances)

    # 3. (GPU) 计算分子 (Between-Class Variance)
    numerator_sum = 0
    d_s_v = []  # 存储每个类别的均值
    class_counts = []  # 存储每个类别的样本数

    for c in unique_classes_tensor:
        # 使用布尔索引在GPU上直接筛选出属于当前类别的距离
        mask = (labels_tensor == c)
        class_dists = all_distances[mask]

        # 防止类别样本为空
        if len(class_dists) == 0:
            d_s_v.append(0)  # 均值设为0
            class_counts.append(0)
            continue

        d_s_v_c = torch.mean(class_dists)
        d_s_v.append(d_s_v_c)
        class_counts.append(len(class_dists))

    d_s_v = torch.stack(d_s_v)
    class_counts = torch.tensor(class_counts, device=d_s_v.device, dtype=d_s_v.dtype)

    numerator_sum = torch.sum(class_counts * ((d_s_v - d_s) ** 2))

    if (V - 1) == 0: return 0
    numerator = numerator_sum / (V - 1)

    # 4. (GPU) 计算分母 (Within-Class Variance)
    denominator_sum = 0
    for i, c in enumerate(unique_classes_tensor):
        mask = (labels_tensor == c)
        class_dists = all_distances[mask]
        denominator_sum += torch.sum((class_dists - d_s_v[i]) ** 2)

    if (N - V) == 0: return 0
    denominator = denominator_sum / (N - V)

    # 5. (GPU) 计算F值
    if denominator == 0:
        return float('inf')

    f_score = numerator / denominator
    return f_score.item()  # 将最终结果从GPU tensor转为Python float


def shapelet_transform_torch(X_data, shapelet_data_list, shapelet_channel_list, batch_size=256):
    """
    (GPU版本) 使用找到的shapelets将原始数据高效地转换为距离特征向量。

    Args:
        X_data (np.ndarray): 原始时间序列数据，形状为 [num_samples, num_channels, time_series_len]。
        shapelet_data_list (list): 包含所有找到的shapelet (numpy数组) 的列表。
        shapelet_channel_list (list): 每个shapelet对应的通道索引列表。
        batch_size (int): 在处理样本时使用的批量大小，以控制GPU显存使用。

    Returns:
        np.ndarray: 变换后的距离特征矩阵，形状为 [num_samples, num_shapelets]。
    """
    print("--- 开始进行GPU加速的Shapelet变换 ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Transforming on device: {device}")

    num_samples = X_data.shape[0]
    num_shapelets = len(shapelet_data_list)

    # 1. 将所有数据一次性移动到GPU
    X_data_tensor = torch.tensor(X_data, device=device, dtype=torch.float32)

    # 2. 准备一个空的Tensor来存放最终结果
    transformed_X_tensor = torch.zeros((num_samples, num_shapelets), device=device, dtype=torch.float32)

    # 3. 遍历每一个shapelet，计算它与对应通道所有样本的距离
    # 这个循环在CPU上进行，但其内部的计算是大规模并行的
    for j in tqdm(range(num_shapelets), desc="Transforming with shapelets"):
        shapelet = shapelet_data_list[j]
        channel_idx = shapelet_channel_list[j]

        # 将当前shapelet移动到GPU
        shapelet_tensor = torch.tensor(shapelet, device=device, dtype=torch.float32)

        # 从X_data_tensor中提取出对应的通道数据 (这是一个视图，非常快)
        # 形状为 [num_samples, time_series_len]
        time_series_tensor = X_data_tensor[:, channel_idx, :]

        # 调用GPU函数，一次性计算出该shapelet与所有样本的sDist
        # 返回的sdist_vector形状为 [num_samples]
        sdist_vector = calculate_sdist_torch(shapelet_tensor, time_series_tensor)

        # 将计算出的距离向量填入结果矩阵的相应列
        transformed_X_tensor[:, j] = sdist_vector

    print("--- 变换完成，将结果移回CPU ---")
    # 4. 所有计算完成后，将整个结果矩阵从GPU移回CPU并转换为numpy数组
    return transformed_X_tensor.cpu().numpy()





# --- MODIFICATION 2: 修改核心函数以使用GPU ---
def find_best_shapelets(X_train, Y_train, pDic):
    """
    在训练集上根据指定参数寻找最佳shapelets (使用PyTorch在GPU上并行计算).
    """
    # --- 设置设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- 使用设备: {device} ---")

    I, ch, Q = X_train.shape
    unique_classes = np.unique(Y_train)
    stride = pDic.get("stride", 1)

    # 将标签也转换为Tensor并移动到设备
    Y_train_tensor = torch.tensor(Y_train, device=device, dtype=torch.long)
    unique_classes_tensor = torch.tensor(unique_classes, device=device, dtype=torch.long)

    final_shapelet_data = []
    final_shapelet_channels = []

    print(f"--- 开始寻找最佳Shapelets (步长: {stride}, 使用GPU) ---")

    for perc in pDic["target_percentages"]:
        shapelet_len = int(Q * perc)
        if shapelet_len < 1: continue
        print(f"\n处理Shapelet长度: {shapelet_len}")

        for c in range(ch):
            print(f"  处理通道: {c + 1}/{ch}")

            # --- 数据转移到GPU ---
            X_train_channel = X_train[:, c, :]
            X_train_channel_tensor = torch.tensor(X_train_channel, device=device, dtype=torch.float32)

            # 1. 生成候选Shapelets (与原版相同，仍在CPU上操作)
            candidate_shapelets = []
            for class_label in unique_classes:
                class_indices = np.where(Y_train == class_label)[0]
                num_to_sample = min(30, len(class_indices))
                sample_indices = np.random.choice(class_indices, num_to_sample, replace=False)
                for sample_idx in sample_indices:
                    time_series = X_train_channel[sample_idx]
                    stop_position = len(time_series) - shapelet_len + 1
                    for i in range(0, stop_position, stride):
                        candidate_shapelets.append(time_series[i:i + shapelet_len])

            if not candidate_shapelets:
                print(f"    通道 {c + 1} 未生成候选Shapelet，跳过。")
                continue

            print(f"    通道 {c + 1} 生成了 {len(candidate_shapelets)} 个候选Shapelet")

            # === MODIFICATION 3: 使用GPU进行评估，替代多进程 ===
            # 2. 评估所有候选者 (在GPU上串行，但每个评估都是大规模并行的)
            shapelet_scores = []

            # 使用tqdm显示进度条
            for candidate in tqdm(candidate_shapelets, desc=f"    评估通道 {c + 1}"):
                # 将单个候选 shapelet 转为 Tensor 并移到 GPU
                candidate_tensor = torch.tensor(candidate, device=device, dtype=torch.float32)

                # 在 GPU 上计算 F-score
                f_score = calculate_f_statistic_torch(candidate_tensor, X_train_channel_tensor, Y_train_tensor,
                                                      unique_classes_tensor)

                # 将结果和原始的 numpy shapelet 存储起来 (避免GPU内存累积)
                shapelet_scores.append((f_score, candidate))

            # 3. 排序并选择F值最高的 (在CPU上进行)
            shapelet_scores.sort(key=lambda x: x[0], reverse=True)

            # 4. 按顺序存储 (无变化)
            num_to_keep = min(pDic["num_shapelets_per_len"], len(shapelet_scores))
            for i in range(num_to_keep):
                _, shapelet = shapelet_scores[i]
                final_shapelet_data.append(shapelet)
                final_shapelet_channels.append(c)

            # 清理GPU缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"\n--- 寻找结束 ---")
    print(f"总共找到了 {len(final_shapelet_data)} 个Shapelet")
    return final_shapelet_data, final_shapelet_channels


# --- 辅助函数：进行Shapelet变换 (使用原始CPU版本即可) ---
def shapelet_transform(X_data, shapelet_data_list, shapelet_channel_list):
    """使用找到的shapelets将原始数据转换为距离特征向量"""
    num_samples = X_data.shape[0]
    num_shapelets = len(shapelet_data_list)

    transformed_X = np.zeros((num_samples, num_shapelets))

    print("开始进行Shapelet变换...")
    for i in tqdm(range(num_samples), desc="转换样本"):
        for j in range(num_shapelets):
            shapelet = shapelet_data_list[j]
            channel_idx = shapelet_channel_list[j]
            time_series = X_data[i, channel_idx, :]
            # 这里调用原始的CPU版本sdist函数
            transformed_X[i, j] = calculate_sdist(shapelet, time_series)

    return transformed_X


# =============================================================================
# --- 主流程 (与您提供的版本几乎无变化) ---
# =============================================================================

def KFold_train_test_set(sub_data, label, data_index, test_index, n_fold):
    train_index = np.setdiff1d(data_index, test_index[n_fold])
    X_train = sub_data[train_index]
    y_train = label[train_index]
    X_test = sub_data[test_index[n_fold]]
    y_test = label[test_index[n_fold]]
    return X_train, y_train, X_test, y_test


# (UFFT_subject_data 函数无需修改)
def UFFT_subject_data(data_path, subject=1):
    data_file = f'{data_path}/{subject}/{subject}.xls'
    desc_file = f'{data_path}/{subject}/{subject}_desc.xls'
    all_sheets_dict = pd.read_excel(data_file, header=None, sheet_name=None)
    all_trials_list = [sheet.values for sheet in all_sheets_dict.values()]
    data = np.array(all_trials_list)
    data = data.transpose((0, 2, 1))
    desc_df = pd.read_excel(desc_file, header=None)
    label = desc_df.values[:, 0] - 1
    print(f'被试 {subject} 的数据加载完成。')
    return data, label


if __name__ == '__main__':


    for i in range(0, 1):
        fold_num = i

        # MA 数据加载
        data_path = '../fNIRSNet-main/fNIRSNet-main/predata'
        feature = []
        label = []
        for sub in range(1, 30):
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_oxy.xls'
            oxy = pd.read_excel(name, header=None, sheet_name=None)
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_deoxy.xls'
            deoxy = pd.read_excel(name, header=None, sheet_name=None)
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_desc.xls'
            desc = pd.read_excel(name, header=None)
            HbO, HbR = [], []
            for j in range(1, 61):
                name = 'Sheet' + str(j)
                HbO.append(oxy[name].values)
                HbR.append(deoxy[name].values)
            HbO = np.array(HbO).transpose((0, 2, 1))
            HbR = np.array(HbR).transpose((0, 2, 1))
            desc = np.array(desc)
            time_points = HbO.shape[2]
            HbO_MA, HbO_BL, HbR_MA, HbR_BL = [], [], [], []
            for k in range(60):
                if desc[k, 0] == 1:
                    HbO_MA.append(HbO[k, :, :])
                    HbR_MA.append(HbR[k, :, :])
                elif desc[k, 0] == 2:
                    HbO_BL.append(HbO[k, :, :])
                    HbR_BL.append(HbR[k, :, :])
            HbO_MA = np.array(HbO_MA).reshape((30, 1, 36, time_points))
            HbO_BL = np.array(HbO_BL).reshape((30, 1, 36, time_points))
            HbR_MA = np.array(HbR_MA).reshape((30, 1, 36, time_points))
            HbR_BL = np.array(HbR_BL).reshape((30, 1, 36, time_points))
            HbO_MA = np.concatenate((HbO_MA, HbR_MA), axis=1)
            HbO_BL = np.concatenate((HbO_BL, HbR_BL), axis=1)
            for k in range(30):
                feature.append(HbO_MA[k, :, :, :])
                feature.append(HbO_BL[k, :, :, :])
                label.append(0)
                label.append(1)
            print(str(sub) + '  OK')

        feature = np.array(feature)
        label = np.array(label)
        num_samples = feature.shape[0]
        num_time_points = feature.shape[3]
        feature = feature.reshape(num_samples, -1, num_time_points)
        print('feature ', feature.shape)
        print('label ', label.shape)

        data_index = np.arange(1740)
        test_index = [np.arange(348), np.arange(348, 696), np.arange(696, 1044), np.arange(1044, 1392),
                      np.arange(1392, 1740)]
        n_fold = fold_num
        X_train, Y_train, X_val, y_val = KFold_train_test_set(feature, label, data_index, test_index, n_fold)


        """
        #UFFT
        data_path = '../fNIRSNet-main/fNIRSNet-main/UFFT_data'

        #加载从 1 到 num_subjects 的所有被试数据并合并。
        all_data_list = []
        all_labels_list = []

        # 循环加载每个被试的数据
        for subject_id in range(1, 31):
            subject_data, subject_labels = UFFT_subject_data(data_path, subject=subject_id)
            all_data_list.append(subject_data)
            all_labels_list.append(subject_labels)

        # 将所有被试的数据和标签合并成一个大数组
        all_data = np.concatenate(all_data_list, axis=0)
        all_labels = np.concatenate(all_labels_list, axis=0)

        # all_data = all_data[:, :, 20:276]

        data_index = np.arange(2250)
        test_index = [np.arange(450), np.arange(450, 900), np.arange(900, 1350), np.arange(1350, 1800),
                      np.arange(1800, 2250)]

        n_fold = fold_num
        X_train, Y_train, X_val, y_val = KFold_train_test_set(all_data, all_labels, data_index, test_index, n_fold)
        """


        # --- 动态获取维度信息 ---
        I_train, ch, Q = X_train.shape
        print(f"合并后的训练数据维度: (样本数={I_train}, 通道数={ch}, 序列长度={Q})")

        # --- 设置参数字典 (移除了num_processes) ---
        pDic = {
            "target_percentages": [0.1, 0.2, 0.3, 0.4, 0.5],
            "num_shapelets_per_len": 5,
            "stride": 2,
            "randseed": 42,
        }
        np.random.seed(pDic["randseed"])

        # --- 寻找Shapelet (现在将使用GPU执行) ---
        start_time = time.time()
        best_shapelet_data, best_shapelet_channels = find_best_shapelets(X_train, Y_train, pDic)
        end_time = time.time()
        print(f"寻找Shapelet耗时: {end_time - start_time:.2f} 秒")

        # (后续的Shapelet变换和分类器评估部分保持不变)
        print(f"Shapelet数据列表的长度: {len(best_shapelet_data)}")
        print(f"Shapelet通道列表的长度: {len(best_shapelet_channels)}")
        expected_len = len(pDic["target_percentages"]) * ch * pDic["num_shapelets_per_len"]
        print(f"预期的总长度: {expected_len}")

        start_transform_time = time.time()
        X_train_transformed = shapelet_transform_torch(X_train, best_shapelet_data, best_shapelet_channels)
        X_val_transformed = shapelet_transform_torch(X_val, best_shapelet_data, best_shapelet_channels)
        end_transform_time = time.time()
        print(f"Shapelet变换耗时: {end_transform_time - start_transform_time:.2f} 秒")
        print(f"变换后训练集维度: {X_train_transformed.shape}")
        print(f"变换后验证集维度: {X_val_transformed.shape}")

        print("\n--- 开始初步分类验证 ---")
        clf = KNeighborsClassifier(n_neighbors=3)
        print("正在训练KNN分类器...")
        clf.fit(X_train_transformed, Y_train)
        print("正在验证集上进行预测...")
        y_pred = clf.predict(X_val_transformed)
        accuracy = accuracy_score(y_val, y_pred)
        macro_f1 = f1_score(y_val, y_pred, average='macro')

        print("\n--- 初步分类结果 ---")
        print(f"验证集上的准确率 (Accuracy): {accuracy:.4f}")
        print(f"验证集上的宏F1分数 (Macro F1-Score): {macro_f1:.4f}")

        # (文件保存部分保持不变)
        shapelet_output_file = f'./shapeletstore/MA_shapelets_fold{fold_num}.npz'
        shapelets_to_save = np.array(best_shapelet_data, dtype=object)
        channels_to_save = np.array(best_shapelet_channels)
        np.savez_compressed(
            shapelet_output_file,
            shapelets=shapelets_to_save,
            channels=channels_to_save
        )
        print(f"Shapelet数据已保存到: {shapelet_output_file}")
        results_output_file = f'./discovershapelet_result/MA_shapelets_classification_results_fold{fold_num}.txt'
        with open(results_output_file, 'w') as f:
            f.write("Validation Set Classification Results\n")
            f.write("=====================================\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Macro F1-Score: {macro_f1:.4f}\n")
        print(f"分类结果已保存到: {results_output_file}")
        print("--- 保存完毕 ---")

        print(f"\n--- Fold {fold_num} 完成，开始清理内存 ---")
        del X_train, Y_train, X_val, y_val
        del best_shapelet_data, best_shapelet_channels
        del X_train_transformed, X_val_transformed
        del y_pred, clf
        del shapelets_to_save, channels_to_save
        collected = gc.collect()
        print(f"--- 内存清理完毕，回收了 {collected} 个对象 ---\n")