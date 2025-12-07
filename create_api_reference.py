# create_api_reference.py
"""
Creates a basic API reference dataset from Python standard library
and common data science packages.

Run this if you don't have an existing API benchmark dataset.
"""

from datasets import Dataset, DatasetDict
from pathlib import Path
import json

def create_basic_api_reference():
    """
    Create a minimal API reference with common Python APIs.
    This includes standard library and popular packages.
    """
    
    # Common APIs from popular packages
    common_apis = [
        # Pandas
        "pandas.DataFrame", "pandas.Series", "pandas.read_csv", 
        "pandas.read_json", "pandas.concat", "pandas.merge",
        "pandas.to_datetime", "pandas.get_dummies",
        
        # NumPy
        "numpy.array", "numpy.zeros", "numpy.ones", "numpy.arange",
        "numpy.linspace", "numpy.mean", "numpy.std", "numpy.sum",
        "numpy.reshape", "numpy.transpose", "numpy.dot",
        
        # PyTorch
        "torch.tensor", "torch.nn.Linear", "torch.nn.Conv2d",
        "torch.nn.ReLU", "torch.nn.Module", "torch.optim.Adam",
        "torch.optim.SGD", "torch.utils.data.DataLoader",
        "torch.save", "torch.load",
        
        # Transformers
        "transformers.AutoModel", "transformers.AutoTokenizer",
        "transformers.Trainer", "transformers.TrainingArguments",
        
        # Datasets (HuggingFace)
        "datasets.load_dataset", "datasets.Dataset", "datasets.DatasetDict",
        
        # SciPy
        "scipy.stats.norm", "scipy.optimize.minimize",
        "scipy.sparse.csr_matrix",
        
        # Scikit-learn
        "sklearn.model_selection.train_test_split",
        "sklearn.preprocessing.StandardScaler",
        "sklearn.linear_model.LogisticRegression",
        "sklearn.ensemble.RandomForestClassifier",
        "sklearn.metrics.accuracy_score",
        
        # Matplotlib
        "matplotlib.pyplot.plot", "matplotlib.pyplot.figure",
        "matplotlib.pyplot.show", "matplotlib.pyplot.savefig",
        
        # Standard library
        "json.loads", "json.dumps", "json.load", "json.dump",
        "os.path.join", "os.path.exists", "os.makedirs",
        "pathlib.Path",
        "itertools.chain", "itertools.product",
        "collections.Counter", "collections.defaultdict",
        "functools.reduce", "functools.partial",
        "typing.List", "typing.Dict", "typing.Optional",
        "dataclasses.dataclass",
        "abc.ABC", "abc.abstractmethod",
        
        # Requests
        "requests.get", "requests.post", "requests.put", "requests.delete",
        
        # Flask
        "flask.Flask", "flask.request", "flask.jsonify",
        
        # FastAPI
        "fastapi.FastAPI", "fastapi.HTTPException",
        
        # SQLAlchemy
        "sqlalchemy.create_engine", "sqlalchemy.Column",
        "sqlalchemy.Integer", "sqlalchemy.String",
        
        # Pytest
        "pytest.fixture", "pytest.mark.parametrize",
        
        # Logging
        "logging.getLogger", "logging.info", "logging.error",
        "logging.warning", "logging.debug",
    ]
    
    # Create dataset
    api_dict = {"api_call": common_apis}
    ds = Dataset.from_dict(api_dict)
    
    # Wrap in DatasetDict with single split
    ds_dict = DatasetDict({"train": ds})
    
    # Save locally
    output_path = Path("data/raw/python_api_reference")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating API reference with {len(common_apis)} APIs...")
    ds_dict.save_to_disk(str(output_path))
    print(f"✓ Saved to: {output_path}")
    
    # Also save as JSON for reference
    json_path = output_path.parent / "python_api_reference.json"
    with open(json_path, "w") as f:
        json.dump(common_apis, f, indent=2)
    print(f"✓ Also saved as JSON: {json_path}")
    
    return ds_dict


def update_config_to_use_local():
    """
    Print instructions for updating config.py to use the local API reference.
    """
    print("\n" + "=" * 60)
    print("To use this local API reference, update your code:")
    print("=" * 60)
    print("""
In utils/api_utils.py, modify load_api_reference_from_hf():

from datasets import load_dataset, load_from_disk
from pathlib import Path

def load_api_reference_from_hf(dataset_name: str, split: str = "train") -> Set[str]:
    # Check if it's a local path
    if Path(dataset_name).exists():
        ds_dict = load_from_disk(dataset_name)
        ds = ds_dict[split]
    else:
        ds = load_dataset(dataset_name, split=split)
    
    # Rest of the function stays the same...
    
Then in config.py:
APIBENCH_HF_NAME = "data/raw/python_api_reference"
""")


if __name__ == "__main__":
    api_ref = create_basic_api_reference()
    
    print("\nAPI Reference Summary:")
    print(f"Total APIs: {len(api_ref['train'])}")
    print(f"\nFirst 10 APIs:")
    for api in api_ref['train']['api_call'][:10]:
        print(f"  - {api}")
    
    update_config_to_use_local()
