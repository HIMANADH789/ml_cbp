from src.models.baselines import get_baselines
from src.models.kernel_svm import WACSKSVM

def get_model(name, **kwargs):
    baselines = get_baselines()
    if name in baselines:
        model = baselines[name]
        # Update kwargs if possible
        for k, v in kwargs.items():
            if hasattr(model, k):
                setattr(model, k, v)
        return model
    elif name == "wacsk_svm":
        return WACSKSVM(**kwargs)
    else:
        raise ValueError(f"Model {name} not found.")
        
def get_all_models():
    models = get_baselines()
    models["wacsk_svm"] = WACSKSVM()
    return models
