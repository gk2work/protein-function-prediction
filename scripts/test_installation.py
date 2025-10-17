"""
Test script to verify installation and basic functionality
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('Bio', 'Biopython'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
        ('networkx', 'NetworkX'),
        ('fastapi', 'FastAPI'),
        ('streamlit', 'Streamlit'),
    ]
    
    failed = []
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT FOUND")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages found\n")
    return True


def test_cuda():
    """Test CUDA availability"""
    print("Testing CUDA...")
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"  ✓ CUDA version: {torch.version.cuda}")
            print(f"  ✓ GPU: {torch.cuda.get_device_name(0)}")
            print(f"  ✓ GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("  ⚠ CUDA not available - will use CPU (slower)")
    except Exception as e:
        print(f"  ✗ Error checking CUDA: {e}")
        return False
    
    print()
    return True


def test_modules():
    """Test if custom modules can be imported"""
    print("Testing custom modules...")
    
    try:
        from src.utils.config import Config
        print("  ✓ Config")
        
        from src.utils.sequence_utils import validate_sequence
        print("  ✓ Sequence utilities")
        
        from src.utils.go_utils import GOGraph
        print("  ✓ GO utilities")
        
        from src.models.hierarchical_classifier import HierarchicalGOPredictor
        print("  ✓ Model architecture")
        
        from src.data_preprocessing import DataPreprocessor
        print("  ✓ Data preprocessing")
        
        from src.embedding_generator import EmbeddingGenerator
        print("  ✓ Embedding generator")
        
        from src.training_pipeline import TrainingPipeline
        print("  ✓ Training pipeline")
        
        from src.evaluation_metrics import CAFAEvaluator
        print("  ✓ Evaluation metrics")
        
        print("✅ All custom modules loaded successfully\n")
        return True
        
    except Exception as e:
        print(f"  ✗ Error loading modules: {e}")
        print("\nMake sure you've installed the package:")
        print("  pip install -e .")
        return False


def test_sequence_utils():
    """Test sequence utility functions"""
    print("Testing sequence utilities...")
    
    try:
        from src.utils.sequence_utils import (
            validate_sequence,
            clean_sequence,
            calculate_sequence_properties,
            extract_kmers
        )
        
        # Test sequence
        test_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
        
        # Validate
        assert validate_sequence(test_seq), "Sequence validation failed"
        print("  ✓ Sequence validation")
        
        # Clean
        cleaned = clean_sequence(test_seq)
        assert len(cleaned) > 0, "Sequence cleaning failed"
        print("  ✓ Sequence cleaning")
        
        # Properties
        props = calculate_sequence_properties(test_seq)
        assert 'length' in props, "Property calculation failed"
        assert props['length'] == len(test_seq), "Length mismatch"
        print("  ✓ Property calculation")
        
        # K-mers
        kmers = extract_kmers(test_seq, k=3)
        assert len(kmers) > 0, "K-mer extraction failed"
        print("  ✓ K-mer extraction")
        
        print("✅ Sequence utilities working correctly\n")
        return True
        
    except Exception as e:
        print(f"  ✗ Error testing sequence utilities: {e}")
        return False


def test_model_creation():
    """Test model creation"""
    print("Testing model creation...")
    
    try:
        import torch
        from src.models.hierarchical_classifier import HierarchicalGOPredictor
        
        # Create small model for testing
        model = HierarchicalGOPredictor(
            esm_dim=128,
            kmer_dim=100,
            prop_dim=30,
            hidden_dim=64,
            fusion_dim=32,
            num_mf_terms=50,
            num_bp_terms=100,
            num_cc_terms=30,
            dropout=0.3
        )
        
        print("  ✓ Model created")
        
        # Test forward pass
        batch_size = 2
        esm_emb = torch.randn(batch_size, 128)
        kmer_emb = torch.randn(batch_size, 100)
        prop_emb = torch.randn(batch_size, 30)
        
        outputs = model(esm_emb, kmer_emb, prop_emb)
        
        assert 'MF' in outputs, "MF predictions missing"
        assert 'BP' in outputs, "BP predictions missing"
        assert 'CC' in outputs, "CC predictions missing"
        assert outputs['MF'].shape == (batch_size, 50), "MF shape mismatch"
        
        print("  ✓ Forward pass successful")
        print("✅ Model creation working correctly\n")
        return True
        
    except Exception as e:
        print(f"  ✗ Error testing model: {e}")
        return False


def test_directory_structure():
    """Test if required directories exist"""
    print("Testing directory structure...")
    
    required_dirs = [
        'src',
        'src/utils',
        'src/models',
        'scripts',
        'configs',
        'data',
        'models',
        'ui'
    ]
    
    missing = []
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            print(f"  ✓ {dir_path}/")
        else:
            print(f"  ✗ {dir_path}/ - NOT FOUND")
            missing.append(dir_path)
    
    if missing:
        print(f"\n⚠ Missing directories: {', '.join(missing)}")
        print("Creating missing directories...")
        for dir_path in missing:
            os.makedirs(dir_path, exist_ok=True)
        print("✅ Directories created\n")
    else:
        print("✅ All required directories exist\n")
    
    return True


def main():
    """Run all tests"""
    print("="*60)
    print("Protein Function Prediction - Installation Test")
    print("="*60)
    print()
    
    results = []
    
    # Run tests
    results.append(("Directory Structure", test_directory_structure()))
    results.append(("Package Imports", test_imports()))
    results.append(("CUDA Support", test_cuda()))
    results.append(("Custom Modules", test_modules()))
    results.append(("Sequence Utilities", test_sequence_utils()))
    results.append(("Model Creation", test_model_creation()))
    
    # Summary
    print("="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:.<40} {status}")
    
    print("="*60)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Installation is successful.")
        print("\nNext steps:")
        print("  1. Download data: python scripts/download_data.py --sample")
        print("  2. See QUICKSTART.md for usage instructions")
        return 0
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
        print("Make sure you've installed all dependencies:")
        print("  pip install -r requirements.txt")
        print("  pip install -e .")
        return 1


if __name__ == '__main__':
    sys.exit(main())
