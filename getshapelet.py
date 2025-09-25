import numpy as np

# 定义之前保存的文件名
input_filename = 'VFT_shapelets.npz'

try:
    # 加载 .npz 文件
    # allow_pickle=True 是必需的，因为我们保存了对象数组
    data = np.load(input_filename, allow_pickle=True)

    # 通过键来提取数据
    loaded_shapelets = data['shapelets']
    loaded_info = data['shapelets_info']

    # 检查加载后的数据
    print(f"成功从 {input_filename} 加载数据。")
    print(f"Shapelet 数量: {len(loaded_shapelets)}")
    print(f"第一个 Shapelet 的长度: {len(loaded_shapelets[0])}")
    print("\n第一个 Shapelet 的信息:")
    print(loaded_shapelets[0])

    # 验证数据类型
    # loaded_shapelets 会是一个 NumPy 对象数组，通常可以直接使用，
    # 或者如果需要，可以转回 Python 列表
    loaded_shapelets_list = list(loaded_shapelets)
    print(f"\n加载后的 shapelets 类型: {type(loaded_shapelets)}")
    print(f"加载后的 shapelets_info 类型: {type(loaded_info)}")

    j=0
    for i in loaded_info:
        j +=1
        print(j)

        print(i)

except FileNotFoundError:
    print(f"错误: 文件 {input_filename} 未找到。")
except Exception as e:
    print(f"加载失败: {e}")

