"""
环境验证脚本
运行此脚本以验证所有依赖是否正确安装
"""

import sys


def check_python_version():
    """检查Python版本"""
    print("检查Python版本...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"  ✗ Python版本过低: {version.major}.{version.minor}.{version.micro}")
        print(f"  需要Python 3.8或更高版本")
        return False


def check_torch():
    """检查PyTorch"""
    print("\n检查PyTorch...")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")

        # 检查CUDA
        if torch.cuda.is_available():
            print(f"  ✓ CUDA可用: {torch.version.cuda}")
            print(f"  ✓ GPU数量: {torch.cuda.device_count()}")
            print(f"  ✓ GPU名称: {torch.cuda.get_device_name(0)}")
        else:
            print(f"  ⚠ CUDA不可用（将使用CPU训练，速度较慢）")
        return True
    except ImportError as e:
        print(f"  ✗ PyTorch未安装: {e}")
        return False


def check_packages():
    """检查其他依赖包"""
    print("\n检查其他依赖包...")
    packages = {
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'scipy': 'SciPy',
        'tqdm': 'tqdm'
    }

    all_ok = True
    for module, name in packages.items():
        try:
            if module == 'sklearn':
                import sklearn
                version = sklearn.__version__
            else:
                mod = __import__(module)
                version = mod.__version__
            print(f"  ✓ {name} {version}")
        except ImportError:
            print(f"  ✗ {name}未安装")
            all_ok = False

    return all_ok


def check_directories():
    """检查项目目录结构"""
    print("\n检查项目目录...")
    import os

    required_dirs = [
        'models',
        'utils',
        'data',
        'checkpoints',
        'logs'
    ]

    all_ok = True
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"  ✓ {dir_name}/")
        else:
            print(f"  ✗ {dir_name}/ 不存在")
            all_ok = False

    return all_ok


def check_modules():
    """检查项目模块"""
    print("\n检查项目模块...")
    modules = [
        ('config', '配置文件'),
        ('models', '模型模块'),
        ('utils', '工具模块'),
        ('train', '训练脚本'),
        ('test', '测试脚本')
    ]

    all_ok = True
    for module, desc in modules:
        try:
            __import__(module)
            print(f"  ✓ {desc} ({module}.py)")
        except ImportError as e:
            print(f"  ✗ {desc}导入失败: {e}")
            all_ok = False

    return all_ok


def test_model_creation():
    """测试模型创建"""
    print("\n测试模型创建...")
    try:
        import torch
        from models import FLSPPMRXt

        model = FLSPPMRXt(groups=32, width_per_group=4, num_classes=1)
        total_params = sum(p.numel() for p in model.parameters())

        print(f"  ✓ FLSPPMRXt模型创建成功")
        print(f"  ✓ 参数量: {total_params:,}")

        # 测试前向传播
        x = torch.randn(2, 1, 14, 14)
        out = model(x)
        print(f"  ✓ 前向传播测试通过 (输入: {x.shape}, 输出: {out.shape})")

        return True
    except Exception as e:
        print(f"  ✗ 模型创建失败: {e}")
        return False


def main():
    """主函数"""
    print("="*60)
    print("FLSPPMRXt 环境验证")
    print("="*60)

    results = []

    # 检查各项
    results.append(("Python版本", check_python_version()))
    results.append(("PyTorch", check_torch()))
    results.append(("依赖包", check_packages()))
    results.append(("目录结构", check_directories()))
    results.append(("项目模块", check_modules()))
    results.append(("模型创建", test_model_creation()))

    # 总结
    print("\n" + "="*60)
    print("验证总结")
    print("="*60)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name:20s}: {status}")
        if not passed:
            all_passed = False

    print("="*60)

    if all_passed:
        print("\n✓ 所有检查通过！环境配置正确。")
        print("\n下一步:")
        print("  1. 准备数据集（参考README.md）")
        print("  2. 配置数据集路径（修改config.py）")
        print("  3. 运行训练: python train.py")
    else:
        print("\n✗ 部分检查未通过，请根据上述提示修复问题。")
        print("\n建议:")
        print("  1. 安装缺失的依赖包: pip install -r requirements.txt")
        print("  2. 检查Python版本是否 >= 3.8")
        print("  3. 确保所有项目文件都已下载")

    print("="*60)


if __name__ == '__main__':
    main()
