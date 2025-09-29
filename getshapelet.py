import numpy as np



fold_num = 0
loaded_data = np.load(f'./VFT_shapelets_fold{fold_num}.npz', allow_pickle=True)

# 像之前一样通过键来访问数据
loaded_shapelets = loaded_data['shapelets']
loaded_channels = loaded_data['channels']
for i in loaded_shapelets:
    print(len(i))
print(loaded_channels)
# 您可以验证一下，loaded_shapelets现在是一个object数组，其每个元素是原本的shapelet
print(f"加载后的shapelets数组类型: {type(loaded_shapelets)}")
print(f"其中第一个元素的类型: {type(loaded_shapelets[0])}")
print(f"第一个shapelet的长度: {len(loaded_shapelets[0])}")
print(f"第二个shapelet的长度: {len(loaded_shapelets[1])}") # 会和第一个不同
