"""训练 Prompt Predictor 的脚本"""
import torch
from torch.utils.data import DataLoader
import yaml
import os
import sys
# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # segment_anything_main 目录
sys.path.insert(0, project_root)

from trainer import SAMTrainer
from dataset import SAMDataset
from segment_anything import sam_model_registry


def create_dataloaders(config):
    """创建训练和验证数据加载器
    
    Args:
        config: 配置字典
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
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
        drop_last=True
    )
    
    # 验证集
    val_loader = None
    val_dataset_len = 0
    if os.path.exists(data_config['annotations']['val']):
        val_dataset = SAMDataset(
            annotation_file=data_config['annotations']['val'],
            image_dir=data_config['image_dir'],
            split='val',
            image_size=data_config['image_size']
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=data_config['num_workers'],
            pin_memory=True
        )
        val_dataset_len = len(val_dataset)
    
    print(f"✓ Training data: {len(train_dataset)} images")
    print(f"✓ Validation data: {val_dataset_len} images")
    
    return train_loader, val_loader


def main():
    """主函数"""
    # 加载配置
    config_path = 'segment_anything_main/finetune/config/train_config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 检查是否启用 AoP-SAM 模式
    if not config.get('use_aop_sam', False):
        print("警告：use_aop_sam 未启用，将在配置中自动启用...")
        config['use_aop_sam'] = True
    
    # 加载 SAM 模型（作为基础）
    model_type = config['model']['model_type']
    sam_checkpoint = config['model']['checkpoint']
    
    print(f"\nLoading SAM model ({model_type}) from {sam_checkpoint}...")
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    
    # 创建训练器（会自动初始化 Prompt Predictor）
    trainer = SAMTrainer(model=sam, config_path=config)
    
    # 准备数据集
    print("\nLoading datasets...")
    train_loader, val_loader = create_dataloaders(config)
    
    # 打印配置信息
    print(f"\n{'='*50}")
    print(f"AoP-SAM mode: {config.get('use_aop_sam', False)}")
    
    if trainer.prompt_predictor is not None:
        num_params = sum(p.numel() for p in trainer.prompt_predictor.parameters())
        print(f"✓ Prompt Predictor parameters: {num_params:,}")
    else:
        print("✗ Prompt Predictor not initialized")
    
    print(f"✓ Batch size: {config['data']['batch_size']}")
    print(f"✓ Epochs: {config['train']['epochs']}")
    print(f"✓ Learning rate: {config['optimizer']['learning_rate']}")
    print(f"{'='*50}\n")
    
    # 开始训练
    print("Starting training...\n")
    trainer.train(train_loader, val_loader)
    
    print("\n🎉 Training completed!")


if __name__ == "__main__":
    main()
