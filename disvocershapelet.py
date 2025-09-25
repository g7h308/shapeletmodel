import numpy as np
import random
import copy
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from numba import njit, prange
from tqdm import tqdm
# 新增的 import 语句
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from collections import Counter
import os
import warnings
import logging
import pandas as pd

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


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


# --- 以下所有函数 (isNovelSegSimple, _genSegments, 等) 保持不变 ---
# ... (此处省略所有未改变的函数定义，与原文件一致) ...
@njit(fastmath=True, cache=True, nogil=False)
def isNovelSegSimple(seg, cands, th):
    """
    检查一个新片段(seg)是否与候选集(cands)中的任何片段过于相似。
    """
    I_, L = cands.shape
    th *= L  # 将平均距离阈值转换为总距离阈值
    for i in prange(I_):
        tmp = 0.0
        for l in range(L):
            tmp += (seg[l] - cands[i, l]) ** 2
        if tmp <= th:
            return False  # 不新颖 (冗余)
    return True  # 新颖


# 用于从时间序列中提取所有片段
@njit(fastmath=True, cache=True, nogil=False)
def _genSegments(x, L, eps, dilation, scale_type):
    """
    从一个通道的时间序列数据中提取所有可能的片段。
    """
    assert (len(x.shape) == 2)
    I, Q = x.shape
    J = Q - (L - 1) * dilation
    if J <= 0:  # 避免因长度过长导致J为负数
        return np.empty((I, 0, L)), np.empty((I, 0)), np.empty((I, 0))

    S = np.empty((I, J, L))
    means = np.empty((I, J))
    stds = np.empty((I, J))
    for i in prange(I):
        for j in prange(J):
            # 提取带扩张的片段
            seg = x[i, j:j + (L - 1) * dilation + 1:dilation]
            means[i, j] = seg.mean()
            stds[i, j] = seg.std() + eps
            if scale_type == 2:  # Z-Normalization
                seg = (seg - means[i, j]) / stds[i, j]
            elif scale_type == 1:  # Centering
                seg = (seg - means[i, j])
            elif scale_type == 0:  # No normalization
                pass
            S[i, j, :] = seg
    return S, means, stds


# 计算距离和特征 (独立函数，不需要self)
@njit(fastmath=True, cache=True, nogil=False)
def seg2dst(T_all, s):
    I, J, L = T_all.shape
    result = np.empty((I, J))
    for i in prange(I):
        for j, v in enumerate(T_all[i]):
            tmp = 0.0
            for l in range(L):
                tmp += (v[l] - s[l]) ** 2
            result[i, j] = tmp / L
    return result


@njit(fastmath=True, cache=True, nogil=False)
def dst2ftr(distMat):
    I, J = distMat.shape
    result = np.empty((I, 1))
    for i in prange(I):
        result[i, 0] = np.min(distMat[i, :])
    return result


def discover_shapelets_structured(X, Y, pDic, show_progress=True):
    """
    发现结构化的多尺度Shapelet (修改版: 严格保证每个通道有固定数量的Shapelet)。

    Args:
        X (np.ndarray): 输入时间序列数据，维度 (I, ch, Q)。
        Y (np.ndarray): 类别标签，维度 (I,)。
        pDic (dict): 包含所有超参数的字典。
        show_progress (bool): 是否显示进度条。

    Returns:
        tuple: (all_shapelets, all_shapelets_info, final_scaler, final_classifier, final_fX)
    """
    simplefilter("ignore", category=ConvergenceWarning)

    I, ch, Q = X.shape

    # --- 1. 确定目标长度和数量 ---
    target_percentages = pDic.get("target_percentages", [0.1, 0.2, 0.3, 0.4, 0.5])
    num_shapelets_per_len = pDic.get("num_shapelets_per_len", 5)

    target_lengths = [int(Q * p) for p in target_percentages]
    target_lengths = [max(1, l) for l in target_lengths if l > 0]

    if show_progress:
        print(
            f"Targeting {num_shapelets_per_len} shapelets for each of {len(target_lengths)} lengths, for EACH of the {ch} channels.")
        print(
            f"Total target shapelets: {num_shapelets_per_len} * {len(target_lengths)} * {ch} = {num_shapelets_per_len * len(target_lengths) * ch}")

    # --- 2. 预计算相似性阈值 (此部分逻辑不变) ---
    thSimilarSegDic = {}
    if show_progress:
        print("Pre-calculating similarity thresholds...")
        pbar_thresh = tqdm(target_lengths, desc="Thresholds")
    else:
        pbar_thresh = target_lengths

    for L in pbar_thresh:
        for iSt, vSt in enumerate(pDic["scale_types"]):
            if vSt <= 0: continue
            tmp = []
            for _ in range(100):
                m = np.random.randint(0, ch)
                T_all, _, _ = _genSegments(X[:, m, :], L, pDic["scale_epsilon"], 1, iSt)
                if T_all.shape[1] == 0: continue
                i, i_ = np.random.randint(0, T_all.shape[0], 2)
                j, j_ = np.random.randint(0, T_all.shape[1], 2)
                tmp.append(np.mean((T_all[i, j, :] - T_all[i_, j_, :]) ** 2, axis=0))
            if tmp:
                thSimilarSegDic[(L, iSt)] = np.percentile(tmp, pDic["similarSegPercentile"], axis=0)

    # --- 3. 初始化总的结果列表 ---
    all_shapelets = []
    all_shapelets_info = []

    # --- 4. NEW: 核心逻辑重构 - 逐个通道、逐个长度进行发现 ---

    # 临时逻辑回归类，用于在每个通道内部进行筛选
    class TempLRFS(LogisticRegression):
        def fit(self, fX, Y, num_to_select):
            super().fit(fX, Y)
            magnitude = (self.coef_ ** 2).mean(axis=0)
            self.idxs = np.argsort(magnitude)[::-1][:num_to_select]
            return self

    # 外层循环遍历每个目标长度
    for target_L in target_lengths:
        if show_progress:
            print(f"\n--- Processing Length {target_L} ---")

        # 内层循环遍历每一个通道，为每个通道独立寻找 shapelets
        pbar_channel = range(ch)
        if show_progress:
            pbar_channel = tqdm(range(ch), desc=f"Channels for L={target_L}", leave=False)

        for m in pbar_channel:
            # --- a. 为当前通道和长度生成候选池 ---
            n_candidates = pDic["maxFSInnerItr"]

            candidateSDic = {}
            acceptS_channel, fX_channel = [], np.empty([I, 0])

            for n in range(n_candidates):
                L, dilation = target_L, 1  # 固定长度和扩张
                scaleType = random.choices([0, 1, 2], weights=pDic["scale_types"], k=1)[0]
                thSimilarSeg = thSimilarSegDic.get((L, scaleType), 0)

                T_all, means, stds = _genSegments(X[:, m, :], L, pDic["scale_epsilon"], dilation, scaleType)
                if T_all.shape[1] == 0: continue

                i, j = np.random.randint(0, T_all.shape[0]), np.random.randint(0, T_all.shape[1])
                key = (m, dilation, scaleType, L)

                if key not in candidateSDic:
                    candidateSDic[key] = np.empty([0, L], dtype=np.float64)

                if isNovelSegSimple(T_all[i, j, :], candidateSDic[key], thSimilarSeg):
                    seg = T_all[i, j, :].copy()
                    candidateSDic[key] = np.vstack([candidateSDic[key], seg])

                    start, end = 0, Q - (L - 1) * dilation
                    newX = dst2ftr(seg2dst(T_all[:, start:end + 1, :], seg))

                    acceptS_channel.append((seg, dilation, scaleType, i, m, j, means[i, j], stds[i, j], start, end))
                    fX_channel = np.hstack([fX_channel, newX])

            if fX_channel.shape[1] == 0:
                if show_progress:
                    print(f"WARNING: No candidates found for L={target_L}, Channel={m}. Skipping.")
                continue

            # --- b. 在当前通道的候选池内进行筛选，选出最好的 num_shapelets_per_len 个 ---
            if fX_channel.shape[1] < num_shapelets_per_len:
                if show_progress:
                    print(
                        f"WARNING: Found only {fX_channel.shape[1]} candidates for L={target_L}, Channel={m}. Taking all.")
                num_to_select = fX_channel.shape[1]
            else:
                num_to_select = num_shapelets_per_len

            scaler_channel = StandardScaler().fit(fX_channel)
            clf_channel = TempLRFS(C=1.0, penalty='l1', solver='liblinear').fit(
                scaler_channel.transform(fX_channel), Y, num_to_select)

            # --- c. 将选出的Shapelet添加到总列表中 ---
            final_indices_channel = clf_channel.idxs
            for idx in final_indices_channel:
                v1, dilation, scaleType, i, _, j, mean, std, start, end = acceptS_channel[idx]
                all_shapelets_info.append({
                    "pos": (i, m, j), "dilation": dilation, "scaleType": scaleType,
                    "mean": mean, "std": std, "start": start, "end": end, "L": len(v1),
                })
                all_shapelets.append(v1)

    # --- 5. 最终检查和报告 ---
    if show_progress:
        print(f"\nDiscovered a total of {len(all_shapelets)} shapelets.")
        if all_shapelets_info:
            channel_counts = Counter([info['pos'][1] for info in all_shapelets_info])
            print("Final shapelet counts per channel:", channel_counts)

    # --- 6. 为所有最终的Shapelet计算特征矩阵并训练最终的分类器 (此部分逻辑不变) ---
    if not all_shapelets:
        print("WARNING: No shapelets were found in the entire process. Returning None.")
        return None, None, None, None, None

    final_fX = np.empty([I, 0])
    for k, info in enumerate(all_shapelets_info):
        s = all_shapelets[k]
        # info["pos"][1] 正确地指向了 shapelet 来源的通道 m
        T_all, _, _ = _genSegments(X[:, info["pos"][1], :], s.shape[-1], pDic["scale_epsilon"], info["dilation"],
                                   info["scaleType"])
        tmp = dst2ftr(seg2dst(T_all[:, info["start"]:info["end"] + 1, :], s))
        final_fX = np.hstack([final_fX, tmp])

    if final_fX.shape[1] == 0:
        print("WARNING: Feature matrix is empty. Cannot train classifier.")
        return None, None, None, None, None

    final_scaler = StandardScaler().fit(final_fX)
    final_classifier = LogisticRegression(C=1.0, penalty='l1', solver='liblinear',
                                          random_state=pDic.get("randseed")).fit(final_scaler.transform(final_fX), Y)

    return all_shapelets, all_shapelets_info, final_scaler, final_classifier, final_fX


def KFold_train_test_set(sub_data, label, data_index, test_index, n_fold):
    train_index = np.setdiff1d(data_index, test_index[n_fold])
    X_train = sub_data[train_index]
    y_train = label[train_index]
    X_test = sub_data[test_index[n_fold]]
    y_test = label[test_index[n_fold]]

    return X_train, y_train, X_test, y_test

# --- 以下是修改后的主执行部分 ---
if __name__ == '__main__':

    """
    #VFT

        Data = {}
    fold_num = 1

    npy_path ='../TSCModel/RankSCL/RankSCL/ADHD/VFT\\VFT_n2_fold1.npy'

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
        for i in range(1, 61):
            name = 'Sheet' + str(i)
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
    n_fold = 0
    X_train, Y_train, X_val, y_val = KFold_train_test_set(feature, label, data_index, test_index, n_fold)
    """


    #UFFT
    data_path = '../fNIRSNet-main/fNIRSNet-main/UFFT_data'
    """
    加载从 1 到 num_subjects 的所有被试数据并合并。
    """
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




    # 从加载的真实数据中动态获取维度信息
    I_train, ch, Q = X_train.shape
    print(f"合并后的训练数据维度: (样本数={I_train}, 通道数={ch}, 序列长度={Q})")


    # --- 3. 设置参数字典 pDic ---
    # 现在我们可以基于真实数据的长度 Q 来设置参数
    pDic_params = {
        "target_percentages": [0.1, 0.2, 0.3, 0.4, 0.5],  # 将根据 Q 动态计算目标长度
        "num_shapelets_per_len": 5,
        "maxFSOuterItr": 5,
        "maxFSInnerItr": 200,
        "similarSegPercentile": 25,
        "scale_types": (1, 1, 1),
        "scale_epsilon": 1e-8,
        "randseed": 42,
    }

    # 设置随机种子
    if pDic_params.get("randseed") is not None:
        random.seed(pDic_params["randseed"])
        np.random.seed(pDic_params["randseed"])

    # --- 4. 在（合并后的）训练集上调用函数进行发现和训练 ---
    print("\n--- 开始在您的真实训练数据上进行Shapelet发现 ---")
    results = discover_shapelets_structured(
        X=X_train,
        Y=Y_train,
        pDic=pDic_params,
        show_progress=True
    )

    if results and results[0] is not None:
        shapelets, shapelets_info, final_scaler, final_classifier, final_fX_train = results
    else:
        shapelets, final_classifier = None, None

    # --- 5. 查看发现结果 ---
    if shapelets:
        print("\n--- 发现完成 ---")
        print(f"总共发现Shapelet数量: {len(shapelets)}")
        lengths = [info['L'] for info in shapelets_info]
        print(f"各长度Shapelet的统计: {Counter(lengths)}")

    # --- 6. 在独立的测试集上验证最终性能 ---
    if final_classifier:
        print("\n--- 开始在独立的测试集上评估性能 ---")
        print("正在使用发现的Shapelet转换测试数据...")

        I_test = X_val.shape[0]
        final_fX_test = np.empty([I_test, 0])

        for k, info in enumerate(shapelets_info):
            s = shapelets[k]
            T_all_test, _, _ = _genSegments(X_val[:, info["pos"][1], :], s.shape[-1], pDic_params["scale_epsilon"],
                                            info["dilation"],
                                            info["scaleType"])
            tmp = dst2ftr(seg2dst(T_all_test[:, info["start"]:info["end"] + 1, :], s))
            final_fX_test = np.hstack([final_fX_test, tmp])

        # 1. 使用在训练集上训练好的 scaler 来标准化测试集的特征
        final_fX_test_scaled = final_scaler.transform(final_fX_test)

        # 2. 使用在训练集上训练好的 classifier 来进行预测
        test_predictions = final_classifier.predict(final_fX_test_scaled)

        # 3. 计算并报告在测试集上的准确率和分类报告
        test_accuracy = accuracy_score(y_val, test_predictions)
        print(f"\n在测试集上的准确率: {test_accuracy:.4f}")

        print("\n测试集分类报告:")
        print(classification_report(y_val, test_predictions))
    else:
        print("\n由于发现过程未能产出结果，跳过所有验证步骤。")

    # 定义要保存的文件名
    output_filename = 'UFFT_shapelets_fold0.npz'

    try:
        # 使用 np.savez_compressed 来保存并压缩文件
        # 注意：因为 shapelet 长度不同，需要使用 dtype=object 显式转换
        np.savez_compressed(
            output_filename,
            shapelets=np.array(shapelets, dtype=object),
            shapelets_info=shapelets_info
        )
        print(f"成功将 shapelets 和 shapelets_info 保存到文件: {output_filename}")

    except Exception as e:
        print(f"保存失败: {e}")