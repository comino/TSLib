import os
import torch
from tslib import registry
from tslib.utils import recipe
import importlib
import pkgutil  


# Just put your model files under models/ folder
# e.g., models/Transformer.py, models/LSTM.py, etc.
# All models will be automatically detected and can be used by specifying their names.

class Exp_Basic(object):
    RECIPE = False  # True: the experiment trains with tslib.utils.recipe; a name: only with this schedule of it
    AMP = False  # it runs the model in mixed precision
    LOSSES = ('MSE',)  # the values of --loss; classification trains with cross-entropy and takes the default only

    def __init__(self, args):
        self.args = args
        recipe.check(args, self.RECIPE)
        if args.is_training and args.loss not in self.LOSSES:
            choice = f'take one of {", ".join(self.LOSSES)}' if len(self.LOSSES) > 1 else 'leave --loss out'
            raise ValueError(f'--loss {args.loss}: {args.task_name} does not train with it, {choice}')
        if args.use_amp and not self.AMP and args.model != 'WPMixer':  # whose wavelet layers read it themselves
            raise ValueError(f'--use_amp: {args.task_name} has no mixed precision, leave it out')
        registry.check(args.model, args.task_name)  # a clear refusal before anything is built
        registry.fit_state(args)

        
        # -------------------------------------------------------
        #  Automatically generate model map
        # -------------------------------------------------------
        model_map = self._scan_models_directory()

        # Use smart dictionary
        self.model_dict = LazyModelDict(model_map)

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _scan_models_directory(self):
        """
        Automatically scan all .py files in the models folder
        """
        model_map = {}
        models_dir = 'models'
        # next to this package, not in the working directory: run.py may be started from anywhere
        models_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), models_dir)

        # Iterate through all files in 'models' directory
        if os.path.exists(models_path):
            for filename in os.listdir(models_path):
                # Ignore __init__.py and non-.py files
                if filename.endswith('.py') and filename != '__init__.py':
                    # Remove .py extension to get module name
                    module_name = filename[:-3]
                    
                    # Build full import path
                    full_path = f"tslib.{models_dir}.{module_name}"
                    
                    # loading dict: {'Transformer': 'tslib.models.Transformer'}
                    model_map[module_name] = full_path
        
        return model_map

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda':
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass


class LazyModelDict(dict):
    """
    Smart Lazy-Loading Dictionary
    """
    def __init__(self, model_map):
        self.model_map = model_map
        super().__init__()

    def __getitem__(self, key):
        if key in self:
            return super().__getitem__(key)
        
        if key not in self.model_map:
            raise NotImplementedError(f"Model [{key}] not found in 'models' directory.")
            
        module_path = self.model_map[key]
        try:
            print(f"🚀 Lazy Loading: {key} ...") 
            module = importlib.import_module(module_path)
        except ImportError as e:
            print(f"❌ Error: Failed to import model [{key}]. Dependencies missing?")
            raise e

        # Try to find the model class
        if hasattr(module, 'Model'):
            model_class = module.Model
        elif hasattr(module, key):
            model_class = getattr(module, key)
        else:
            raise AttributeError(f"Module {module_path} has no class 'Model' or '{key}'")

        self[key] = model_class
        return model_class

