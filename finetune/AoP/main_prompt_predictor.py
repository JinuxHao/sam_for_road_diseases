"""训练 Prompt Predictor 的主脚本"""
import torch
from torch.utils.data import DataLoader
import yaml
import os
import sys
# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root) # 添加sam_for_road_diseases 目录到系统路径

# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from finetune.dataset import SAMDataset
from trainer_aop import AoPTrainer

from segment_anything import sam_model_registry #type: ignore

def create_dataloaders(config):
    """创建训练、验证和测试数据加载器"""
    data_config = config['data']
    
    # 训练集
    train_dataset = SAMDataset(
        annotation_file=data_config['annotations']['train'],
        image_dir=data_config['image_dir'],
        split='train',
        image_size=data_config['image_size']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config['batch_size'],
        shuffle=True,
        num_workers=data_config['num_workers'],
        pin_memory=True,
        drop_last=True  # 丢弃不完整的批次
    )
    
    # 验证集
    val_loader = None
    if os.path.exists(data_config['annotations']['val']):
        val_dataset = SAMDataset(
            annotation_file=data_config['annotations']['val'],
            image_dir=data_config['image_dir'],
            split='val',
            image_size=data_config['image_size']
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,  # 验证时使用批大小为1
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=True
        )
    
    # 测试集
    test_loader = None
    if os.path.exists(data_config['annotations']['test']):
        test_dataset = SAMDataset(
            annotation_file=data_config['annotations']['test'],
            image_dir=data_config['image_dir'],
            split='test',
            image_size=data_config['image_size']
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=True
        )
    
    print(f"Train: {len(train_dataset)} images")
    print(f"Val: {len(val_dataset) if val_loader else 0} images") # type: ignore #
    print(f"Test: {len(test_dataset) if test_loader else 0} images") # type: ignore
    
    return train_loader, val_loader, test_loader



if __name__ == "__main__":
    # 加载配置
    config = yaml.load(open("config.yaml", "r"), Loader=yaml.FullLoader)

    # 加载sam模型
    sam_model = sam_model_registry[config["model_type"]](checkpoint=config["checkpoint_path"])

    # 创建训练器
    trainer = AoPTrainer(sam_model, config)

    # 创建数据加载器
    train_loader, val_loader,test_loader = create_dataloaders(config)

    # 进行训练
    trainer.train(train_loader, val_loader)



