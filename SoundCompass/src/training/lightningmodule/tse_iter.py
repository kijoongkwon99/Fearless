from .base_lightningmodule import BaseLightningModule
import torch
import torch.nn.functional as F

class TSE(BaseLightningModule):
    def training_step_processing(self, batch_data_dict, batch_idx):
        batchsize = batch_data_dict['mixture'].shape[0]

        input_dict = {
            'mixture': batch_data_dict['mixture'],   # [B, M, N]
            'anechoic': batch_data_dict['anechoic'], # [B, M, N]
            'reverb': batch_data_dict['reverb'],     # [B, M, N]

            'cls_label': batch_data_dict['cls_label'],   # [B, S, C]
            'xyz_label': batch_data_dict['xyz_label'],   # [B, S, 3]
            'direction_label': batch_data_dict['direction_label'], # [B, S, 2]
            'azim_label': batch_data_dict['azim_label'], # [B, S, D]
            'elev_label': batch_data_dict['elev_label'], # [B, S, D]
            'sh_label': batch_data_dict['sh_label'],     # [B, S, 2*(N+1)^2]

            'time_cls_label': batch_data_dict['time_cls_label'],     # [B, S, L, C] (sed)
            'time_coord_label': batch_data_dict['time_coord_label'], # [B, S, L, 3]
            'time_doa_label': batch_data_dict['time_doa_label'],     # [B, S, L, 2, D]
            'time_sh_label': batch_data_dict['time_sh_label'],       # [B, S, L, 2*(N+1)^2]

            'env_label': batch_data_dict['env_label'],                  # [B, S, L]
            'detailed_env_label': batch_data_dict['detailed_env_label'] # [B, S, 5L+1]
        }
        output_dict = self.model(input_dict)
        target_dict = {
            'anechoic': batch_data_dict['anechoic'],
            'reverb': batch_data_dict['reverb'],
            'env': batch_data_dict['detailed_env_label'],
            'doa': batch_data_dict['time_coord_label'],
            'onoff': (torch.norm(batch_data_dict['time_coord_label'], dim=-1) > 0.5).float()
        }
        loss_dict, _ = self.loss_func(input_dict, output_dict, target_dict)

        return batchsize, loss_dict

    def validation_step_processing(self, batch_data_dict, batch_idx):
        batchsize = batch_data_dict['mixture'].shape[0]

        input_dict = {
            'mixture': batch_data_dict['mixture'],   # [B, M, N]
            'anechoic': batch_data_dict['anechoic'], # [B, M, N]
            'reverb': batch_data_dict['reverb'],     # [B, M, N]

            'cls_label': batch_data_dict['cls_label'],   # [B, S, C]
            'xyz_label': batch_data_dict['xyz_label'],   # [B, S, 3]
            'direction_label': batch_data_dict['direction_label'], # [B, S, 2]
            'azim_label': batch_data_dict['azim_label'], # [B, S, D]
            'elev_label': batch_data_dict['elev_label'], # [B, S, D]
            'sh_label': batch_data_dict['sh_label'],     # [B, S, 2*(N+1)^2]

            'time_cls_label': batch_data_dict['time_cls_label'],     # [B, S, L, C] (sed)
            'time_coord_label': batch_data_dict['time_coord_label'], # [B, S, L, 3]
            'time_doa_label': batch_data_dict['time_doa_label'],     # [B, S, L, 2, D]
            'time_sh_label': batch_data_dict['time_sh_label'],       # [B, S, L, 2*(N+1)^2]
            
            'env_label': batch_data_dict['env_label'],                  # [B, S, L]
            'detailed_env_label': batch_data_dict['detailed_env_label'] # [B, S, 5L+1]
        }
        output_dict = self.model(input_dict)
        target_dict = {
            'anechoic': batch_data_dict['anechoic'],
            'reverb': batch_data_dict['reverb'],
            'env': batch_data_dict['detailed_env_label'],
            'doa': batch_data_dict['time_coord_label'],
            'onoff': (torch.norm(batch_data_dict['time_coord_label'], dim=-1) > 0.5).float()
        }
        loss_dict, perm_dict = self.loss_func(input_dict, output_dict, target_dict)
        loss_dict = {k: v.item() for k,v in loss_dict.items()}

        if self.metric_func: # add metrics
            metric = self.metric_func(input_dict, perm_dict, target_dict)
            for k,v in metric.items(): # metric return [bs] for better calculation of mean
                loss_dict[k] = v.mean().item() # torch tensor size [bs]

        return batchsize, loss_dict
    
    def test_step_processing(self, batch_data_dict, batch_idx):
        device = next(self.model.parameters()).device
        batch_data_dict = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch_data_dict.items()
        }
        
        batchsize = batch_data_dict['mixture'].shape[0]

        input_dict = {
            'mixture': batch_data_dict['mixture'],   # [B, M, N]
            'anechoic': batch_data_dict['anechoic'], # [B, M, N]
            'reverb': batch_data_dict['reverb'],     # [B, M, N]

            'cls_label': batch_data_dict['cls_label'],   # [B, S, C]
            'xyz_label': batch_data_dict['xyz_label'],   # [B, S, 3]
            'direction_label': batch_data_dict['direction_label'], # [B, S, 2]
            'azim_label': batch_data_dict['azim_label'], # [B, S, D]
            'elev_label': batch_data_dict['elev_label'], # [B, S, D]
            'sh_label': batch_data_dict['sh_label'],     # [B, S, 2*(N+1)^2]

            'time_cls_label': batch_data_dict['time_cls_label'],     # [B, S, L, C] (sed)
            'time_coord_label': batch_data_dict['time_coord_label'], # [B, S, L, 3]
            'time_doa_label': batch_data_dict['time_doa_label'],     # [B, S, L, 2, D]
            'time_sh_label': batch_data_dict['time_sh_label'],       # [B, S, L, 2*(N+1)^2]
            
            'env_label': batch_data_dict['env_label'],                  # [B, S, L]
            'detailed_env_label': batch_data_dict['detailed_env_label'] # [B, S, 5L+1]
        }
        output_dict = self.model(input_dict)
        num_iteration = 1
        for i in range(num_iteration):
            onoff_all = F.sigmoid(output_dict['onoff_all']) # [B, S, L]
            onoff_all = (onoff_all > 0.1).float() # [B, S, L]
            input_dict['time_sh_label'] = onoff_all.unsqueeze(-1) * input_dict['sh_label'].unsqueeze(-2) # [B, S, L, 2*(N+1)^2] = [B, S, L, 1] * [B, S, 1, 2*(N+1)^2]
            output_dict = self.model_iter(input_dict)
        target_dict = {
            'anechoic': batch_data_dict['anechoic'],
            'reverb': batch_data_dict['reverb'],
            'anechoic_all': batch_data_dict['anechoic_all'],
            'reverb_all': batch_data_dict['reverb_all'],
            'cls_label': batch_data_dict['cls_label'],
            'env': batch_data_dict['detailed_env_label'],
            'doa': batch_data_dict['time_coord_label'],
            'onoff': (torch.norm(batch_data_dict['time_coord_label'], dim=-1) > 0.5).float()
        }
        loss_dict, perm_dict = self.loss_func(input_dict, output_dict, target_dict)
        loss_dict = {k: v.item() for k,v in loss_dict.items()}

        if self.metric_func: # add metrics
            metric = self.metric_func(input_dict, perm_dict, target_dict)
            for k,v in metric.items(): # metric return [bs] for better calculation of mean
                loss_dict[k] = v.mean().item() # torch tensor size [bs]

        return batchsize, loss_dict, output_dict, target_dict
