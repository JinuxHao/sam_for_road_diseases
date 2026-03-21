"""主训练脚本"""
from torch.utils.data import DataLoader
import yaml
import os
import sys
# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # sam_for_road_diseases 目录
sys.path.insert(0, project_root) # 添加项目根目录到系统路径
# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from segment_anything import sam_model_registry # type: ignore

from dataset import SAMDataset  # 导入数据集
from trainer import SAMTrainer  # 导入训练器

CONFIG_PATH = 'sam_for_road_diseases/finetune/config/train_config.yaml'


def create_dataloaders(config, sam_model):
    """创建训练、验证和测试数据加载器"""
    data_config = config['data']
    
    # 训练集
    train_dataset = SAMDataset(
        annotation_file=data_config['annotations']['train'],
        image_dir=data_config['image_dir'],
        split='train',
        image_size=data_config['image_size'],
        sam_model=sam_model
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
            image_size=data_config['image_size'],
            sam_model=sam_model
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
            image_size=data_config['image_size'],
            sam_model=sam_model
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


if __name__ == "__main__":
    # 构造参数
    config=CONFIG_PATH
    resume=None
    eval_only=False
    test_only=False
    
    #主训练和评估流程
    # 加载配置
    with open(config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    sam = load_sam_model(config)
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(config,sam_model = sam)
    
    # 创建训练器
    trainer = SAMTrainer(sam, config)
    
    # 恢复检查点
    if resume:
        trainer.load_checkpoint(resume)
        print(f"Resumed from checkpoint: {resume}")
    
    # 正常训练模式
    print("开始训练...")
    trainer.train(train_loader, val_loader)
    
    # 训练完成后在测试集上评估
    if test_loader:
        print("\n评估测试集...")
        test_loss, test_dice = trainer.test(test_loader)
        print(f"最终测试结果 - Loss: {test_loss:.4f}, Dice: {test_dice:.4f}")
    


    # 仅评估模式
    elif eval_only:
        if val_loader: 
            print("\nEvaluating on validation set...")
            val_loss, val_dice = trainer.validate(val_loader)
            print(f"Validation Loss: {val_loss:.4f}, Dice: {val_dice:.4f}")
        else:
            print("No validation set provided")

    # 仅测试模式
    elif test_only:
        if test_loader:
            print("\nTesting on test set...")
            test_loss, test_dice = trainer.test(test_loader)
            print(f"Test Loss: {test_loss:.4f}, Dice: {test_dice:.4f}")
        else:
            print("No test set provided")
    

