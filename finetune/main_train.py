"""主训练脚本"""
import yaml
import os

from trainer import SAMTrainer  # 导入训练器
from finetune.components.runtime import create_standard_dataloaders, ensure_project_imports, load_sam_model

ensure_project_imports(__file__)

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "config",
    "train_config.yaml",
)

if __name__ == "__main__":
    # 构造参数
    config=CONFIG_PATH
    resume = None  # 可以设置为某个检查点路径以恢复训练，例如 'checkpoints/best_checkpoint.pth'
    
    # 加载配置
    with open(config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载模型
    sam = load_sam_model(config, strict=True, allow_pretrained_fallback=False)
    if sam is None:
        raise ValueError("Failed to load the SAM model. Please check the checkpoint path and configuration.")

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_standard_dataloaders(config, sam)
        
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

    