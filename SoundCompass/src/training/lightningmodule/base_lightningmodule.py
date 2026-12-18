from typing import Any, Callable, Dict
import lightning.pytorch as pl
import torch
from huggingface_hub import PyTorchModelHubMixin
import importlib

from src.utils import initialize_config
from torchinfo import summary
from functools import partial

from pytorch_lightning.utilities.rank_zero import rank_zero_only



class TSEModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, mixture, anechoic, reverb, \
            cls_label, xyz_label, direction_label, azim_label, elev_label, sh_label, \
            time_cls_label, time_coord_label, time_doa_label, time_sh_label, \
            env_label, detailed_env_label):
        input_dict = {
            'mixture': mixture,
            'anechoic': anechoic,
            'reverb': reverb,

            'cls_label': cls_label,
            'xyz_label': xyz_label,
            'direction_label': direction_label,
            'azim_label': azim_label,
            'elev_label': elev_label,
            'sh_label': sh_label,
            
            'time_cls_label': time_cls_label,
            'time_coord_label': time_coord_label,
            'time_doa_label': time_doa_label,
            'time_sh_label': time_sh_label,

            'env_label': env_label,
            'detailed_env_label': detailed_env_label
        }
        return self.model(input_dict)


def load_pretrained_model(model, pretrain_cfg):
    """Load pretrained model weights."""
    ckpt_path = pretrain_cfg["path"]
    strict = pretrain_cfg.get("strict", False)
    prefix = pretrain_cfg.get("prefix_to_strip", "")
    if rank_zero_only.rank == 0:
        print(f"Loading from {ckpt_path} with strict={strict} and prefix={prefix}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = {
        k.replace(f"{prefix}", ""): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(prefix)
    }
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
    if rank_zero_only.rank == 0:
        if missing_keys:
            print(f"- Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"- Unexpected keys: {unexpected_keys}")
        if not missing_keys and not unexpected_keys:
            print("- All keys loaded successfully!")

    freeze_list = pretrain_cfg.get("freeze_modules", [])
    all_modules = dict(model.named_modules())
    for name in freeze_list:
        module = all_modules.get(name, None)
        if module is not None:
            for param in module.parameters():
                param.requires_grad = False
            if rank_zero_only.rank == 0:
                print(f"Module '{name}' frozen.")
        else:
            if rank_zero_only.rank == 0:
                print(f"Warning: Module '{name}' not found in model.named_modules()")
    
    return model


class BaseLightningModule(pl.LightningModule, PyTorchModelHubMixin):
    def __init__(
        self,
        model:Dict=None,
        model_iter:Dict=None,
        loss:Dict=None,
        optimizer: Dict=None,
        lr_scheduler:Dict=None,
        is_validation=False,
        metric:Dict=None,
        pretrain:Dict=None,
        pretrain_iter:Dict=None,
    ):

        super().__init__()
        self.model_config = model
        self.model = initialize_config(self.model_config)
        if model_iter is not None and pretrain_iter is not None:
            self.model_iter_config = model_iter
            self.model_iter = initialize_config(self.model_iter_config)
        
        self.model = load_pretrained_model(self.model, pretrain) if pretrain is not None else self.model
        if model_iter is not None and pretrain_iter is not None:
            self.model_iter = load_pretrained_model(self.model_iter, pretrain_iter)
        #if rank_zero_only.rank == 0:
        #    B, M, N = 1, 4, 4 * 16000
        #    S, C, D, o, L = 1, 13, 36, 5, 40
        #    summary(TSEModelWrapper(self.model),
        #            input_size=[(B, M, N), (B, M, N), (B, M, N), \
        #                (B, S, C), (B, S, 3), (B, S, 2), (B, S, D), (B, S, D), (B, S, 2*(o+1)**2), \
        #                (B, S, L, C), (B, S, L, 3), (B, S, L, 2, D), (B, S, L, 2*(o+1)**2), \
        #                (B, S, L), (B, S, 5 * L + 1)],
        #            col_names=["input_size", "output_size", "num_params", "mult_adds", "trainable"],
        #            depth=3
        #        )

        self.loss_config = loss
        self.loss_func = initialize_config(self.loss_config)

        self.optimizer_config = optimizer
        # self.optimizer_config['args']['params'] = self.model.parameters() # modify if some parts are frozen
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer_config['args']['params'] = trainable_params
        self.optimizer = initialize_config(self.optimizer_config)

        self.lr_scheduler_config = lr_scheduler
        if self.lr_scheduler_config: # can be optional
            self.lr_scheduler_config['scheduler']['args']['optimizer'] = self.optimizer
            # if scheduler is LambdaLR, initialize the lambda function
            if self.lr_scheduler_config['scheduler']['main'] == 'LambdaLR':
                self.lr_lamda_config = self.lr_scheduler_config['scheduler']['args']['lr_lambda']
                self.lr_lambda = initialize_config(self.lr_lamda_config)
                self.lr_scheduler_config['scheduler']['args']['lr_lambda'] = self.lr_lambda
            self.scheduler = initialize_config(self.lr_scheduler_config['scheduler'])

        if is_validation:
            self.validation_step = self._validation_step
            if metric:
                self.metric_config = metric
                self.metric_func = initialize_config(self.metric_config)
            else:
                self.metric_func = None
        
        self.is_validation = is_validation

    def on_load_checkpoint(self, checkpoint):
        print("on_load_checkpoint called")
        print("Checkpoint keys:", checkpoint.keys())
        
        # checkpoint["optimizer_states"] is the list of optimizer state_dict
        for i, opt_state in enumerate(checkpoint.get("optimizer_states", [])):
            for j, group in enumerate(opt_state.get("param_groups", [])):
                lr = group.get("lr", None)
                if isinstance(lr, str):
                    try:
                        group["lr"] = float(lr)
                        print(f"[fix] optimizer_states[{i}]['param_groups'][{j}]['lr'] fixed to float")
                    except ValueError:
                        raise ValueError(f"Invalid lr string: {lr}")

    def forward(self, x):
        pass
    
    def set_train_mode(self):
        self.model.train()

    def training_step_processing(self, batch_data_dict, batch_idx):
        raise NotImplementedError

        batchsize = batch_data_dict['mixture'].shape[0]

        input_dict = {
            'mixture': batch_data_dict['mixture'], # [bs, nch, wlen]
            'label_vector': batch_data_dict['label_vector'] # [bs, label_len]
            }
        output_dict = self.model(input_dict) # {'waveform': [bs, nch, wlen]}
        target_dict = {'waveform': batch_data_dict['ground_truth']}
        loss_dict = self.loss_func(input_dict, output_dict, target_dict) ### input_dict added

        return batchsize, loss_dict

    def training_step(self, batch_data_dict, batch_idx):
        self.set_train_mode()

        batchsize, loss_dict = self.training_step_processing(batch_data_dict, batch_idx)

        loss = loss_dict['loss'] # for back propagation

        # log all items in loss_dict
        step_dict = {f'step_train/{name}': val.item() for name, val in loss_dict.items()}
        self.log_dict(step_dict, prog_bar=False, logger=True, on_epoch=False, on_step=True, sync_dist=True, batch_size=batchsize)
        epoc_dict = {f'epoch_train/{name}': val.item() for name, val in loss_dict.items()}
        self.log_dict(epoc_dict, prog_bar=True, logger=True, on_epoch=True, on_step=False, sync_dist=True, batch_size=batchsize)
        
        self.log_dict({"epoch/lr": self.optimizer.param_groups[0]['lr']},)

        return loss


    def validation_step_processing(self, batch_data_dict, batch_idx):
        raise NotImplementedError
        batchsize = batch_data_dict['mixture'].shape[0]

        input_dict = {
            'mixture': batch_data_dict['mixture'], # [bs, nch, wlen]
            'label_vector': batch_data_dict['label_vector'] # [bs, label_len]
            }
        output_dict = self.model(input_dict) # {'waveform': [bs, nch, wlen]}
        target_dict = {'waveform': batch_data_dict['ground_truth']}
        loss_dict = self.loss_func(input_dict, output_dict, target_dict)

        loss_dict = {k: v.item() for k,v in loss_dict.items()}
        if self.metric_func: # add metrics
            metric = self.metric_func(input_dict, output_dict, target_dict)
            for k,v in metric.items():
                loss_dict[k] = v.mean().item() # torch tensor size [bs]

        return batchsize, loss_dict

    def _validation_step(self, batch_data_dict, batch_idx):
        self.model.eval()

        batchsize, loss_dict = self.validation_step_processing(batch_data_dict, batch_idx)

        # log all items in loss_dict
        step_dict = {f'step_val/{name}': metric for name, metric in loss_dict.items()}
        self.log_dict(step_dict, prog_bar=False, logger=True, on_epoch=False, on_step=True, sync_dist=True, batch_size=batchsize)
        epoc_dict = {f'epoch_val/{name}': metric for name, metric in loss_dict.items()}
        self.log_dict(epoc_dict, prog_bar=True, logger=True, on_epoch=True, on_step=False, sync_dist=True, batch_size=batchsize)
        
        # for name, metric in loss_dict.items():
        #     self.logger.experiment.add_scalar(f'epoch_val_by_epoch/{name}', metric, self.current_epoch)
        
        return loss_dict
        
    def _validation_epoch_end(self, outputs):
        # outputs: list of loss_dict from each validation_step
        loss_keys = outputs[0].keys()

        loss_dict = {
            key: torch.stack([x[key] for x in outputs]).mean()
            for key in loss_keys
        }

        for name, metric in loss_dict.items():
            self.logger.experiment.add_scalar(f'epoch_val_by_epoch/{name}', metric, self.current_epoch)
    
    def configure_optimizers(self):
        r"""Configure optimizer.
            will be called automatically
        """        
        if self.lr_scheduler_config:
            return {
                "optimizer": self.optimizer,
                "lr_scheduler": {
                    'scheduler': self.scheduler,
                    'interval': self.lr_scheduler_config['interval'],
                    'frequency': self.lr_scheduler_config['frequency'],
                    'monitor': self.lr_scheduler_config['monitor'] if 'monitor' in self.lr_scheduler_config else None,
                }
            }
        else:
            return self.optimizer
