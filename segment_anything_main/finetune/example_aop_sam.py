"""AoP-SAM 训练示例脚本

此脚本演示如何使用 AoP-SAM 的自动 prompt 生成功能进行训练
"""
import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segment_anything_main.segment_anything import sam_model_registry
from finetune.trainer import SAMTrainer
from finetune.dataset import SAMDataset


def train_original_mode():
    """原始训练模式 - 使用手动提示"""
    print("=" * 60)
    print("原始训练模式（手动 prompt）")
    print("=" * 60)
    
    # 加载配置
    config_path = 'config/train_config.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 确保使用原始模式
    config['use_aop_sam'] = False
    
    # 构建 SAM 模型
    model_type = config['model']['model_type']
    checkpoint = config['model']['checkpoint']
    
    if not os.path.exists(checkpoint):
        print(f"警告：SAM 预训练权重不存在：{checkpoint}")
        print("请先下载 SAM 预训练权重")
        return
    
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    
    # 创建训练器
    trainer = SAMTrainer(sam, config)
    
    # 准备数据集
    train_dataset = SAMDataset(
        annotation_file=config['data']['annotations']['train'],
        image_dir=config['data']['image_dir'],
        split='train',
        image_size=config['data']['image_size']
    )
    
    val_dataset = SAMDataset(
        annotation_file=config['data']['annotations']['val'],
        image_dir=config['data']['image_dir'],
        split='val',
        image_size=config['data']['image_size']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers']
    )
    
    # 开始训练
    trainer.train(train_loader, val_loader)


def train_aop_sam_mode():
    """AoP-SAM 训练模式 - 自动 prompt 生成"""
    print("=" * 60)
    print("AoP-SAM 训练模式（自动 prompt 生成）")
    print("=" * 60)
    
    # 加载配置
    config_path = 'config/train_config_aop.yaml'  # 使用 AoP-SAM 专用配置文件
    
    if not os.path.exists(config_path):
        print(f"配置文件不存在：{config_path}")
        print("请复制 train_config.yaml 并修改 use_aop_sam: true")
        return
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 确保启用 AoP-SAM 模式
    config['use_aop_sam'] = True
    
    # 构建 SAM 模型
    model_type = config['model']['model_type']
    checkpoint = config['model']['checkpoint']
    
    if not os.path.exists(checkpoint):
        print(f"警告：SAM 预训练权重不存在：{checkpoint}")
        print("请先下载 SAM 预训练权重")
        return
    
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    
    # 创建训练器（会自动初始化 Prompt Predictor）
    trainer = SAMTrainer(sam, config)
    
    # 准备数据集
    train_dataset = SAMDataset(
        annotation_file=config['data']['annotations']['train'],
        image_dir=config['data']['image_dir'],
        split='train',
        image_size=config['data']['image_size']
    )
    
    val_dataset = SAMDataset(
        annotation_file=config['data']['annotations']['val'],
        image_dir=config['data']['image_dir'],
        split='val',
        image_size=config['data']['image_size']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers']
    )
    
    # 开始训练（只训练 Prompt Predictor）
    trainer.train(train_loader, val_loader)
    
    print("\n训练完成！")
    print(f"Prompt Predictor 保存在：{config['train']['checkpoint_dir']}")


def inference_example():
    """推理示例"""
    print("=" * 60)
    print("推理示例")
    print("=" * 60)
    
    from finetune.inference import SAMInference
    import cv2
    
    # 1. 手动 prompt 推理
    print("\n1. 手动 prompt 推理")
    inference = SAMInference(
        checkpoint_path="runs/sam_b1/checkpoints/best_model.pth",
        model_type="vit_b"
    )
    
    # 加载测试图像
    image_path = "test_image.jpg"
    if not os.path.exists(image_path):
        print(f"测试图像不存在：{image_path}")
        return
    
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 手动指定 prompt 点
    input_point = [[500, 300], [600, 400]]
    input_label = [1, 0]  # 第一个是前景，第二个是背景
    
    masks, scores, _ = inference.predict(
        image=image,
        input_point=input_point,
        input_label=input_label
    )
    
    print(f"生成了 {len(masks)} 个 mask")
    print(f"最佳分数：{scores.max():.3f}")
    
    # 2. 自动 prompt 推理（需要先训练 Prompt Predictor）
    print("\n2. 自动 prompt 推理（AoP-SAM 模式）")
    pp_path = "runs/sam_b1/checkpoints/best_prompt_predictor.pth"
    
    if os.path.exists(pp_path):
        inference.load_aop_sam(prompt_predictor_path=pp_path)
        
        masks_auto, scores_auto, prompt_info = inference.predict_auto(
            image,
            num_prompts=5,
            use_asf=True
        )
        
        print(f"自动生成了 {len(masks_auto)} 个 mask")
        print(f"最佳分数：{scores_auto.max():.3f}")
        print(f"使用的 prompt 位置：{prompt_info[:3]}")
    else:
        print(f"Prompt Predictor 权重不存在：{pp_path}")
        print("请先训练 Prompt Predictor")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='AoP-SAM 训练和推理示例')
    parser.add_argument('--mode', type=str, default='all', 
                       choices=['original', 'aop_sam', 'inference', 'all'],
                       help='运行模式：original（原始训练）/ aop_sam（AoP-SAM 训练）/ inference（推理）/ all（全部）')
    
    args = parser.parse_args()
    
    if args.mode == 'original' or args.mode == 'all':
        train_original_mode()
    
    if args.mode == 'aop_sam' or args.mode == 'all':
        train_aop_sam_mode()
    
    if args.mode == 'inference' or args.mode == 'all':
        inference_example()
