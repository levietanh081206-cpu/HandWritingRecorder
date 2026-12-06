import numpy as np
import trainSet;

def stratified_train_val_split(x_train, y_train, val_ratio=0.15, seed=42):
    """
    Tách train / validation giữ nguyên tỷ lệ số mẫu ở từng nhãn lớp.
    """
    rng = np.random.default_rng(seed)
    train_idx_list = []
    val_idx_list = []
    
    unique_classes = np.unique(y_train)
    for cls in unique_classes:
        cls_indices = np.where(y_train == cls)[0]
        shuffled_cls = rng.permutation(cls_indices)
        
        n_val_cls = int(len(shuffled_cls) * val_ratio)
        val_idx_list.append(shuffled_cls[:n_val_cls])
        train_idx_list.append(shuffled_cls[n_val_cls:])
    
    # Gộp và xáo trộn lại thứ tự giữa các lớp
    train_idx = rng.permutation(np.concatenate(train_idx_list))
    val_idx = rng.permutation(np.concatenate(val_idx_list))
    
    return x_train[train_idx], y_train[train_idx], x_train[val_idx], y_train[val_idx]

x_tr, y_tr, x_val, y_val = stratified_train_val_split(trainSet.x_train, trainSet.y_train, val_ratio=0.15, seed=42)
