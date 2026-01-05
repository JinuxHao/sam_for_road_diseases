"""主训练脚本"""
import torch
from torch.utils.data import DataLoader
import yaml
import os
import sys
from segment_anything import sam_model_registry
import argparse
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from finetune.dataset import SAMDataset
from finetune.trainer import SAMTrainer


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


def load_sam_model(config):
    """加载SAM模型"""
    model_config = config['model']
    checkpoint_path = model_config['checkpoint']
    model_type = model_config['model_type']
        
    # 加载模型
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    print(f"Loaded SAM {model_type} from {checkpoint_path}")
    
    return sam




def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Fine-tune SAM model')
    parser.add_argument('--config', type=str, default='config/train_config.yaml',
                       help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--eval-only', action='store_true',
                       help='Only evaluate on test set')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test on test set')
    
    return parser.parse_args()


def main(params):
    
    # 加载配置
    with open(params.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(config)
    
    # 加载模型
    sam = load_sam_model(config)
    
    # 创建训练器
    trainer = SAMTrainer(sam, params.config)
    
    # 恢复检查点
    if params.resume:
        trainer.load_checkpoint(params.resume)
        print(f"Resumed from checkpoint: {params.resume}")

    if params.eval_only:
        if val_loader: 

            print("\nEvaluating on validation set...")
            val_loss, val_dice = trainer.validate(val_loader)
            print(f"Validation Loss: {val_loss:.4f}, Dice: {val_dice:.4f}")
        else:
            print("No validation set provided")
        return
    
    # 仅测试模式
    if params.test_only:
        if test_loader:
            print("\nTesting on test set...")
            test_loss, test_dice = trainer.test(test_loader)
            print(f"Test Loss: {test_loss:.4f}, Dice: {test_dice:.4f}")
        else:
            print("No test set provided")
        return
    
    # 正常训练模式
    print("开始训练...")
    trainer.train(train_loader, val_loader)
    
    # 训练完成后在测试集上评估
    if test_loader:
        print("\n评估测试集...")
        test_loss, test_dice = trainer.test(test_loader)
        print(f"最终测试结果 - Loss: {test_loss:.4f}, Dice: {test_dice:.4f}")
    
    print("训练和评估完成！")



if __name__ == "__main__":
    # 构造参数
    params= argparse.Namespace(
        config='segment_anything_main/finetune/config/train_config.yaml',
        resume=None,
        eval_only=False,
        test_only=False
    )

    main(params=params)