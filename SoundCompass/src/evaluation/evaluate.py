import os
os.environ["CUDA_VISIBLE_DEVICES"]= '0,1,2,3'

import sys
import yaml
import scipy
import random
import argparse
import numpy as np
from tqdm import tqdm

import torch
from torchmetrics.functional import(
    scale_invariant_signal_noise_ratio as si_snr,
    signal_noise_ratio as snr)
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.utils import initialize_config



random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from src.training.metric.utils import (signal_noise_ratio as snr, 
                   scale_invariant_signal_noise_ratio as si_snr,
                   delta_ILD as ild, delta_IPD as ipd, delta_ITD_cc as itd_cc, delta_ITD_gccphat as itd_gccphat
                   )


def createDirectory(directory):
    try:
        if not os.path.exists(directory):
            os.makedirs(directory)
    except OSError:
        print("Error: Failed to create the directory.")



class Evaluator:
    def __init__(self, config_path):
        self.config_path = config_path

        with open(self.config_path) as f:
            config = yaml.safe_load(f)

        val_ds_cfg = {
            'module': 'src.datamodules.dataset.tse.tse',
            'main': 'AuditorySceneAnalysisDataset',
            'args': {
                'asa_dir': '../ASA_dataset/ASA',
                'dataset': 'overlap_fix_dev',
                'sample_rate': 16000,
                'num_speakers': 5,
                'audio_time_len': 4.0,
                'n_classes': 13,
                'd_model': 36,
                'alpha': 18,
                'sh_order': 5,
                'n_select': 5
            }
        }
        val_dataset = initialize_config(val_ds_cfg, reload=False)
        self.dataloader = DataLoader(dataset=val_dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=val_dataset.collate_fn)

        model_cfg = config['lightning_module']
        model = initialize_config(model_cfg, reload=True)
        model.eval(); torch.set_grad_enabled(False)
        self.model = model.to('cuda')

        self.sr = val_ds_cfg['args']['sample_rate']
        self.loss_config = config['lightning_module']['args']['loss']
        self.loss_func = initialize_config(self.loss_config)
        self.metric_config = config['lightning_module']['args']['metric']
        self.metric_func = initialize_config(self.metric_config)
        
        self.model_dir = os.path.join(os.getcwd(), config['lightning_module']['args']['pretrain']['path'])

    def evaluate(self):
        save_fig_dir = os.path.join("/".join(self.model_dir.split('/')[:-2]), 'fig_results_audio')
        createDirectory(save_fig_dir)
        
        total_num = len(self.dataloader.dataset)
        print(f'Total number of samples: {total_num}')

        print('Evaluating TSE metrics...')
        metric_keys = ['SNR', 'SNRi', 'SI-SNR', 'SI-SNRi', 'ILD_avg', 'IPD_avg', 'ITD_gccphat_avg'] # 'ITD_cc_avg'
        metrics = {key: [] for key in metric_keys}

        for idx, batch_data_dict in tqdm(enumerate(self.dataloader), total=len(self.dataloader)):
            batchsize, loss_dict, output_dict, target_dict = self.model.test_step_processing(batch_data_dict, idx)
            for key in metric_keys:
                if key in loss_dict:
                    metrics[key].append(loss_dict[key])

        def safe_mean(values):
            return sum(values) / len(values) if values else float('nan')

        print(f"SNR:    {safe_mean(metrics['SNR']):.4f}\tSNRi:    {safe_mean(metrics['SNRi']):.4f}")
        print(f"SI-SNR: {safe_mean(metrics['SI-SNR']):.4f}\tSI-SNRi: {safe_mean(metrics['SI-SNRi']):.4f}")

        print(f"ILD_avg: {safe_mean(metrics['ILD_avg']):.4f}")
        print(f"IPD_avg: {safe_mean(metrics['IPD_avg']):.4f}")
        # print(f"ITD_cc_avg: {safe_mean(metrics['ITD_cc_avg']):.4f}")
        print(f"ITD_gccphat_avg: {safe_mean(metrics['ITD_gccphat_avg']):.4f}")
    
    def save_audio(self):
        save_audio_dir = os.path.join("/".join(self.model_dir.split('/')[:-2]), 'audio_results_iter')
        createDirectory(save_audio_dir)
        
        total_num = len(self.dataloader.dataset)
        print(f'Total number of samples: {total_num}')

        print('Saving audios for TSE model...')

        for idx, batch_data_dict in tqdm(enumerate(self.dataloader), total=len(self.dataloader)):
            batchsize, loss_dict, output_dict, target_dict = self.model.test_step_processing(batch_data_dict, idx)
            
            mix = batch_data_dict['mixture'].squeeze(0).transpose(0, 1).cpu().numpy()  # [N, M]
            gt_dir = batch_data_dict['anechoic_all'].squeeze(0).transpose(1, 2).cpu().numpy()  # [S, N, M]
            gt_rev = batch_data_dict['reverb_all'].squeeze(0).transpose(1, 2).cpu().numpy()  # [S, N, M]
            est_dir = output_dict['anechoic_all'].squeeze(0).transpose(1, 2).cpu().numpy()  # [S, N, M]
            est_rev = output_dict['reverb_all'].squeeze(0).transpose(1, 2).cpu().numpy()  # [S, N, M]
            gt = gt_dir + gt_rev  # [S, N, M]
            est = est_dir + est_rev  # [S, N, M]

            save_sample_dir = os.path.join(save_audio_dir, f'sample_{idx}')
            createDirectory(save_sample_dir)
            
            scipy.io.wavfile.write(os.path.join(save_sample_dir, 'mix.wav'), self.sr, np.array(mix, dtype='float32'))
            for src_idx in range(gt.shape[0]):
                if int(batch_data_dict['paras'][0]['cls_label'][src_idx]) == -1:
                    continue
                scipy.io.wavfile.write(os.path.join(save_sample_dir, f'src{src_idx}_gt.wav'), self.sr, np.array(gt[src_idx], dtype='float32'))
                scipy.io.wavfile.write(os.path.join(save_sample_dir, f'src{src_idx}_est.wav'), self.sr, np.array(est[src_idx], dtype='float32'))
                scipy.io.wavfile.write(os.path.join(save_sample_dir, f'src{src_idx}_gt_direct.wav'), self.sr, np.array(gt_dir[src_idx], dtype='float32'))
                scipy.io.wavfile.write(os.path.join(save_sample_dir, f'src{src_idx}_est_direct.wav'), self.sr, np.array(est_dir[src_idx], dtype='float32'))
            
            with open(os.path.join(save_sample_dir, 'info.txt'), 'w', encoding='utf-8') as f:
                f.write(f'File name: {batch_data_dict["paras"][0]["wavname"]}\n')
                f.write(f'Class label: {batch_data_dict["paras"][0]["cls_label"]}\n')
                f.write(f'Azimuth label: {batch_data_dict["paras"][0]["azim_label"]}\n')
                f.write(f'Elevation label: {batch_data_dict["paras"][0]["elev_label"]}\n')
                f.write('\n')
                f.write(f'SNR: {loss_dict["SNR"]:.2f}\n')
                f.write(f'SNRi: {loss_dict["SNRi"]:.2f}\n')
                f.write(f'SI-SNR: {loss_dict["SI-SNR"]:.2f}\n')
                f.write(f'SI-SNRi: {loss_dict["SI-SNRi"]:.2f}\n')
                f.write('\n')

def main(args):
    evalobj = Evaluator(args.config)
    if args.eval_or_save == 'eval':
        evalobj.evaluate()
    elif args.eval_or_save == 'save':
        evalobj.save_audio()
    else:
        print("`eval_or_save` should be 'eval' or 'save' !!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True)
    parser.add_argument("--eval_or_save", "-e", type=str, required=True)

    args = parser.parse_args()
    print('START')
    main(args)
