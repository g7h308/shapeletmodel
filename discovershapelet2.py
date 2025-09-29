import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import time
import pandas as pd
import os
import warnings
import logging
import multiprocessing  # === MODIFICATION 1: 导入多进程库 ===
import gc

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


# --- 辅助函数：计算sDist ---
def calculate_sdist(shapelet, time_series):
    """计算一个shapelet和一条时间序列之间的最小欧氏距离(sDist)"""
    n_ts = len(time_series)
    n_sh = len(shapelet)
    min_dist = np.inf

    # 遍历时间序列的所有子序列
    for i in range(n_ts - n_sh + 1):
        subsequence = time_series[i:i + n_sh]
        dist = np.linalg.norm(subsequence - shapelet)
        if dist < min_dist:
            min_dist = dist
    return min_dist


# --- 辅助函数：计算F统计量 ---
def calculate_f_statistic(shapelet, channel_data, labels):
    """计算单个shapelet对于给定单通道数据的F统计量"""
    unique_classes = np.unique(labels)
    V = len(unique_classes)
    N = len(labels)

    if V <= 1:
        return 0  # 无法计算F值如果只有一个类别

    # 1. 计算每个样本的sDist
    class_distances = {c: [] for c in unique_classes}
    all_distances = []
    for i in range(N):
        dist = calculate_sdist(shapelet, channel_data[i])
        class_distances[labels[i]].append(dist)
        all_distances.append(dist)

    # 2. 计算各类均值和全局均值
    d_s = np.mean(all_distances)
    d_s_v = {c: np.mean(dists) for c, dists in class_distances.items()}

    # 3. 计算分子 (Between-Class Variance)
    numerator_sum = 0
    for c in unique_classes:
        # 注意: 论文公式分子中的d_s,v应该是d_s_v[c], N_v应该是len(class_distances[c])
        # 此处使用每个类别的d_s_v与全局d_s的差异，是F统计量的标准形式
        numerator_sum += len(class_distances[c]) * ((d_s_v[c] - d_s) ** 2)

    # 防止V=1的情况
    if (V - 1) == 0: return 0
    numerator = numerator_sum / (V - 1)

    # 4. 计算分母 (Within-Class Variance)
    denominator_sum = 0
    for c in unique_classes:
        for dist in class_distances[c]:
            denominator_sum += ((dist - d_s_v[c]) ** 2)

    # 防止 N <= V 的情况
    if (N - V) == 0: return 0
    denominator = denominator_sum / (N - V)

    # 5. 计算F值
    if denominator == 0:
        return np.inf  # 如果类内方差为0，说明完美分割，给予最高分

    return numerator / denominator

# === MODIFICATION 2: 创建一个顶层的工作函数 ===
def evaluate_candidate_worker(args):
    """
    这个函数将被每个工作进程调用。
    它接收一个元组作为参数，解包后调用核心评估函数。
    """
    candidate, channel_data, labels = args
    f_score = calculate_f_statistic(candidate, channel_data, labels)
    return (f_score, candidate)


# --- 核心函数：寻找最佳Shapelets ---
def find_best_shapelets(X_train, Y_train, pDic):
    """
    在训练集上根据指定参数寻找最佳shapelets (使用多进程并行计算).
    """
    I, ch, Q = X_train.shape
    unique_classes = np.unique(Y_train)
    stride = pDic.get("stride", 1)

    num_processes = pDic.get("num_processes", None)
    final_shapelet_data = []
    final_shapelet_channels = []

    print(f"--- 开始寻找最佳Shapelets (步长: {stride}, 使用多进程) ---")

    for perc in pDic["target_percentages"]:
        shapelet_len = int(Q * perc)
        if shapelet_len < 1: continue
        print(f"\n处理Shapelet长度: {shapelet_len}")

        for c in range(ch):
            print(f"  处理通道: {c + 1}/{ch}")
            X_train_channel = X_train[:, c, :]

            # 1. 生成候选Shapelets (无变化)
            candidate_shapelets = []
            for class_label in unique_classes:
                class_indices = np.where(Y_train == class_label)[0]
                num_to_sample = min(10, len(class_indices))
                sample_indices = np.random.choice(class_indices, num_to_sample, replace=False)
                for sample_idx in sample_indices:
                    time_series = X_train_channel[sample_idx]
                    stop_position = len(time_series) - shapelet_len + 1
                    for i in range(0, stop_position, stride):
                        candidate_shapelets.append(time_series[i:i + shapelet_len])

            print(f"    通道 {c + 1}  生成了 {len(candidate_shapelets)} 个候选Shapelet")

            # === MODIFICATION 3: 使用多进程Pool替换原来的for循环 ===
            # 2. 评估所有候选者 (并行)
            # 准备传递给每个工作进程的任务列表
            # 每个任务是一个元组，包含 (candidate, channel_data, labels)
            tasks = [(candidate, X_train_channel, Y_train) for candidate in candidate_shapelets]

            shapelet_scores = []
            with multiprocessing.Pool(processes=num_processes) as pool:
                # =======================================================
                results_iterator = pool.imap(evaluate_candidate_worker, tasks)
                shapelet_scores = list(tqdm(results_iterator, total=len(tasks), desc=f"    评估通道 {c + 1}"))

            # 3. 排序并选择F值最高的 (无变化)
            shapelet_scores.sort(key=lambda x: x[0], reverse=True)

            # 4. 按顺序存储 (无变化)
            num_to_keep = min(pDic["num_shapelets_per_len"], len(shapelet_scores))
            for i in range(num_to_keep):
                _, shapelet = shapelet_scores[i]
                final_shapelet_data.append(shapelet)
                final_shapelet_channels.append(c)

    print(f"\n--- 寻找结束 ---")
    print(f"总共找到了 {len(final_shapelet_data)} 个Shapelet")
    return final_shapelet_data, final_shapelet_channels

# --- 辅助函数：进行Shapelet变换 (已修改) ---
def shapelet_transform(X_data, shapelet_data_list, shapelet_channel_list):
    """使用找到的shapelets将原始数据转换为距离特征向量"""
    num_samples = X_data.shape[0]
    num_shapelets = len(shapelet_data_list)

    transformed_X = np.zeros((num_samples, num_shapelets))

    print("开始进行Shapelet变换...")
    for i in tqdm(range(num_samples), desc="转换样本"):
        for j in range(num_shapelets):
            # 从两个平行的列表中获取信息
            shapelet = shapelet_data_list[j]
            channel_idx = shapelet_channel_list[j]

            time_series = X_data[i, channel_idx, :]  # 从对应的通道提取数据
            transformed_X[i, j] = calculate_sdist(shapelet, time_series)

    return transformed_X


# =============================================================================
# --- 主流程 ---
# =============================================================================

def KFold_train_test_set(sub_data, label, data_index, test_index, n_fold):
    train_index = np.setdiff1d(data_index, test_index[n_fold])
    X_train = sub_data[train_index]
    y_train = label[train_index]
    X_test = sub_data[test_index[n_fold]]
    y_test = label[test_index[n_fold]]

    return X_train, y_train, X_test, y_test
def UFFT_subject_data(data_path, subject=1):
    """
    从 UFFT 数据集中加载指定被试的完整试次（trial）数据，不进行滑窗切分。

    Args:
        data_path (str): UFFT 数据集的根目录路径。
        subject (int): 要加载的被试编号。

    Returns:
        tuple: 包含两个 NumPy 数组的元组 (data, label)
        - data (np.ndarray): 形状为 (样本数, 通道数, 时间点数) 的数据数组。
          样本数 = sheet的数量, 通道数 = sheet的列数, 时间点数 = sheet的行数。
        - label (np.ndarray): 形状为 (样本数,) 的标签数组。
    """
    # 构建数据和标签文件的路径
    data_file = f'{data_path}/{subject}/{subject}.xls'
    desc_file = f'{data_path}/{subject}/{subject}_desc.xls'

    # --- 数据加载 ---
    # 使用 pandas 一次性读取所有 sheet，返回一个字典 {sheet_name: DataFrame}
    # sheet_name=None 是关键，header=None 表示没有表头
    all_sheets_dict = pd.read_excel(data_file, header=None, sheet_name=None)

    # 将所有 sheet 的数据 (DataFrame) 转换为 NumPy 数组，并放入一个列表中
    # all_sheets_dict.values() 会返回所有 DataFrame
    # 假设每个 sheet 的形状是 (时间点数, 通道数)
    all_trials_list = [sheet.values for sheet in all_sheets_dict.values()]

    # 将列表转换为一个3D NumPy数组
    # 此时的形状是 (样本数, 时间点数, 通道数)
    data = np.array(all_trials_list)

    # 进行维度转置，以满足 (样本数, 通道数, 时间点数) 的要求
    # 交换第1和第2个维度（从0开始计数）
    data = data.transpose((0, 2, 1))

    # --- 标签加载 ---
    # 读取描述文件
    desc_df = pd.read_excel(desc_file, header=None)

    # 提取第一列作为标签，并减1（通常标签从1开始，模型需要从0开始）
    # .values 将 DataFrame 转换为 NumPy 数组，[:, 0] 选择第一列
    label = desc_df.values[:, 0] - 1

    print(f'被试 {subject} 的数据加载完成。')
    # print(f'Data shape: {data.shape}')
    # print(f'Label shape: {label.shape}')

    return data, label

if __name__ == '__main__':

    for i in range(0, 2):
        fold_num = i

        """
        # VFT
        npy_path = f'../TSCModel/RankSCL/RankSCL/ADHD/VFT/VFT_n2_fold{fold_num}.npy'

        # 检查是否已存在预处理数据
        if os.path.exists(npy_path):
            logger.info("Loading preprocessed data ...")
            Data_npy = np.load(npy_path, allow_pickle=True)

            # 从加载的数据中获取各个部分
            X_train_raw = Data_npy.item().get('X_train')
            y_train_raw = Data_npy.item().get('y_train')
            X_val = Data_npy.item().get('X_val')
            y_val = Data_npy.item().get('y_val')
            X_test = Data_npy.item().get('X_test')
            # 将 y_test 重命名以匹配后续代码的变量名 Y_test
            Y_test = Data_npy.item().get('y_test')
        X_train = np.concatenate((X_train_raw, X_test), axis=0)
        # 将 y_train 重命名以匹配函数参数 Y
        Y_train = np.concatenate((y_train_raw, Y_test), axis=0)
        """


        #MA
        data_path = '../fNIRSNet-main/fNIRSNet-main/predata'
        feature = []
        label = []
        for sub in range(1, 30):
            # --- 代码前面部分保持不变 ---
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_oxy.xls'
            oxy = pd.read_excel(name, header=None, sheet_name=None)
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_deoxy.xls'
            deoxy = pd.read_excel(name, header=None, sheet_name=None)
            name = data_path + '/' + str(sub) + '/' + str(sub) + '_desc.xls'
            desc = pd.read_excel(name, header=None)
    
            HbO = []
            HbR = []
            for j in range(1, 61):
                name = 'Sheet' + str(j)
                HbO.append(oxy[name].values)
                HbR.append(deoxy[name].values)
    
            HbO = np.array(HbO).transpose((0, 2, 1))
            HbR = np.array(HbR).transpose((0, 2, 1))
            desc = np.array(desc)
    
            # --- 修改开始 ---
            # 动态获取时间点的数量 (原始长度)
            time_points = HbO.shape[2]
    
            HbO_MA = []
            HbO_BL = []
            HbR_MA = []
            HbR_BL = []
            for i in range(60):
                # 移除 [start:end] 切片，保留完整数据
                if desc[i, 0] == 1:
                    HbO_MA.append(HbO[i, :, :])
                    HbR_MA.append(HbR[i, :, :])
                elif desc[i, 0] == 2:
                    HbO_BL.append(HbO[i, :, :])
                    HbR_BL.append(HbR[i, :, :])
    
            # 使用动态获取的 time_points 变量进行 reshape
            HbO_MA = np.array(HbO_MA).reshape((30, 1, 36, time_points))
            HbO_BL = np.array(HbO_BL).reshape((30, 1, 36, time_points))
            HbR_MA = np.array(HbR_MA).reshape((30, 1, 36, time_points))
            HbR_BL = np.array(HbR_BL).reshape((30, 1, 36, time_points))
            # --- 修改结束 ---
    
            HbO_MA = np.concatenate((HbO_MA, HbR_MA), axis=1)
            HbO_BL = np.concatenate((HbO_BL, HbR_BL), axis=1)
    
            for i in range(30):
                feature.append(HbO_MA[i, :, :, :])
                feature.append(HbO_BL[i, :, :, :])
                label.append(0)
                label.append(1)
    
            print(str(sub) + '  OK')
    
        feature = np.array(feature)
        label = np.array(label)
    
        num_samples = feature.shape[0]
        num_time_points = feature.shape[3]
        feature = feature.reshape(num_samples, -1, num_time_points)  # -1 会自动计算为 2 * 36 = 72
    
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
    
        n_fold = 0
        X_train, Y_train, X_val, y_val = KFold_train_test_set(all_data, all_labels, data_index, test_index, n_fold)
        """



        # --- 动态获取维度信息 ---
        I_train, ch, Q = X_train.shape
        print(f"合并后的训练数据维度: (样本数={I_train}, 通道数={ch}, 序列长度={Q})")

        # --- 设置参数字典 ---
        pDic = {
            "target_percentages": [0.1, 0.2, 0.3, 0.4, 0.5],
            "num_shapelets_per_len": 5,
            "stride": 20,
            "randseed": 42,
            "num_processes": 8,
        }
        np.random.seed(pDic["randseed"])

        # --- 寻找Shapelet (现在将并行执行) ---
        start_time = time.time()
        best_shapelet_data, best_shapelet_channels = find_best_shapelets(X_train, Y_train, pDic)
        end_time = time.time()
        print(f"寻找Shapelet耗时: {end_time - start_time:.2f} 秒")

        # (后续的Shapelet变换和分类器评估部分保持不变)
        print(f"Shapelet数据列表的长度: {len(best_shapelet_data)}")
        print(f"Shapelet通道列表的长度: {len(best_shapelet_channels)}")
        expected_len = len(pDic["target_percentages"]) * ch * pDic["num_shapelets_per_len"]
        print(f"预期的总长度: {expected_len}")

        X_train_transformed = shapelet_transform(X_train, best_shapelet_data, best_shapelet_channels)
        X_val_transformed = shapelet_transform(X_val, best_shapelet_data, best_shapelet_channels)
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

        shapelet_output_file = f'./shapeletstore/MA_shapelets_fold{fold_num}.npz'
        shapelets_to_save = np.array(best_shapelet_data, dtype=object)

        # 2. channels列表通常包含的是整数，可以被正常转换为标准NumPy数组，但为了代码稳健性，也可以显式转换
        channels_to_save = np.array(best_shapelet_channels)

        # 3. 使用转换后的object数组进行保存
        np.savez_compressed(
            shapelet_output_file,
            shapelets=shapelets_to_save,
            channels=channels_to_save
        )
        print(f"Shapelet数据已保存到: {shapelet_output_file}")

        # 2. 保存分类结果到文本文件
        results_output_file = f'./discovershapelet_result/MA_shapelets_classification_results_fold{fold_num}.txt'
        with open(results_output_file, 'w') as f:
            f.write("Validation Set Classification Results\n")
            f.write("=====================================\n")
            f.write(f"Accuracy: {accuracy:.4f}\n")
            f.write(f"Macro F1-Score: {macro_f1:.4f}\n")
        print(f"分类结果已保存到: {results_output_file}")
        print("--- 保存完毕 ---")

    print(f"\n--- Fold {fold_num} 完成，开始清理内存 ---")

    # 1. 显式删除本次循环中创建的所有大型变量
    #    这会减少它们的引用计数，帮助Python的垃圾回收器回收内存
    # del Data_npy
    # del X_train_raw, y_train_raw, X_val, y_val, X_test, Y_test
    del X_train, Y_train
    del best_shapelet_data, best_shapelet_channels
    del X_train_transformed, X_val_transformed
    del y_pred, clf
    del shapelets_to_save, channels_to_save

    # 2. 手动触发垃圾回收
    #    这是一个好习惯，可以强制清理可能存在的循环引用或未及时释放的内存
    collected = gc.collect()
    print(f"--- 内存清理完毕，回收了 {collected} 个对象 ---\n")





