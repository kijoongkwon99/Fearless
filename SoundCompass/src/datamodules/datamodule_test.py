
from typing import Dict, List, Optional, NoReturn
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader
import importlib    

def initialize_config(module_cfg):
    module = importlib.import_module(module_cfg["module"])
    if 'args' in module_cfg.keys(): return getattr(module, module_cfg["main"])(**module_cfg["args"])
    else: return getattr(module, module_cfg["main"])()

class DataModule(pl.LightningDataModule):
    def __init__(
        self,
        test_dataloader: dict = None,
    ):
        super().__init__()
        self.test_config = test_dataloader

        if test_dataloader is not None:            
            self.test_dataset = initialize_config(self.test_config['dataset'])
        else:
            self.test_dataset = None


    def prepare_data(self):
        pass

    def setup(self, stage: Optional[str] = None) -> NoReturn:
        pass
        
        
    def train_dataloader(self) -> torch.utils.data.DataLoader:
        pass

    def val_dataloader(self):
        pass

    def test_dataloader(self):
        if self.test_dataset is not None:
            test_dataloder = DataLoader(
                dataset=self.test_dataset,
                batch_size=self.test_config['batch_size'],
                collate_fn=self.test_dataset.collate_fn,
                num_workers=self.test_config['num_workers'],
                pin_memory=True,
                persistent_workers=self.test_config['persistent_workers'],
                shuffle=False
            )
            return test_dataloder

    def teardown(self, stage=None):
        pass
