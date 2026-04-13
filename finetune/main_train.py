"""主训练脚本"""
from torch.utils.data import DataLoader
import yaml
import os
import torch
import sys
# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # sam_for_road_diseases 目录
sys.path.insert(0, project_root) # 添加项目根目录到系统路径
# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from segment_anything import sam_model_registry # type: ignore

from Dataset import SAMDataset  # 导入数据集
from Trainer import SAMTrainer  # 导入训练器
from crack_hq_decoder import (
    get_use_hq_decoder,
    load_sam_state_dict_with_optional_hq,
    state_dict_has_hq_decoder,
)


CONFIG_PATH = 'sam_for_road_diseases/finetune/config/train_config.yaml'

def create_dataloaders(config,sam_model):
    """创建训练、验证和测试数据加载器"""
    data_config = config['data']
    
    # 加载训练集
    train_dataset = SAMDataset(
        annotation_file=data_config['annotations']['train'],
        image_dir=data_config['image_dir'],
        split='train',
        image_size=data_config['image_size'],
        sam_model=sam_model
    )
    # 构造训练数据加载器 
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config['batch_size'],
        shuffle=True, # 训练时打乱数据
        num_workers=data_config['num_workers'], # 使用配置中的工作线程数
        pin_memory=True, # 加速数据传输到GPU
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
    print(f"Val: {len(val_dataset) if val_loader else 0} images") # type: ignore 
    print(f"Test: {len(test_dataset) if test_loader else 0} images") # type: ignore
    
    return train_loader, val_loader, test_loader



def load_model(config):
    """根据配置加载 SAM 模型，并按 use_hq_decoder 决定是否使用 CrackHQ decoder。"""
    model_config = config['model']

    model_type = model_config.get('model_type', 'vit_b')
    ckpt_path = model_config['checkpoint']
    use_hq_decoder = get_use_hq_decoder(config, False)

    payload = torch.load(ckpt_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    if 'model_state_dict' in payload:
        state_dict = payload['model_state_dict']
    else:
        state_dict = payload
    has_hq = state_dict_has_hq_decoder(state_dict)

    sam_model = sam_model_registry[model_type](checkpoint=None) # 先创建基础 SAM 模型，不加载权重

    sam_model, load_info, dropped_hq_keys = load_sam_state_dict_with_optional_hq(
        sam_model,
        state_dict,
        use_hq_decoder=use_hq_decoder,
        strict=True,
    )

    ckpt_kind = 'HQ-decoder' if has_hq else 'SAM'
    decoder_kind = 'CrackHQMaskDecoder' if use_hq_decoder else 'SAM MaskDecoder'
    print(f'Loaded {ckpt_kind} weights from: {ckpt_path}')
    print(f'Using {decoder_kind} (use_hq_decoder={use_hq_decoder})')
    if dropped_hq_keys:
        print(f'Ignored {dropped_hq_keys} HQ decoder keys because use_hq_decoder=False')

    if load_info.missing_keys or load_info.unexpected_keys:
        print(
            'Checkpoint load info - '
            f'missing: {len(load_info.missing_keys)}, '
            f'unexpected: {len(load_info.unexpected_keys)}'
        )

    return sam_model

if __name__ == "__main__":
    # 构造参数
    config=CONFIG_PATH
    resume = None  # 可以设置为某个检查点路径以恢复训练，例如 'checkpoints/best_checkpoint.pth'
    
    # 加载配置
    with open(config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    sam = load_model(config)
    if sam is None:
        raise ValueError("Failed to load the SAM model. Please check the checkpoint path and configuration.")

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(config,sam)
        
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
        test_loss = trainer.test(test_loader)
        print(f"最终测试结果 - Loss: {test_loss:.4f}")

    

