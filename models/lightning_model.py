import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

import numpy as np
import os
import pickle
import scipy
import time

import torchmetrics
import torchmetrics.classification
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, MulticlassAccuracy, MulticlassAUROC
from torchmetrics import  PearsonCorrCoef # Accuracy,
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_curve
import monai.transforms as monai_t
import monai.utils.misc
import monai.transforms.transform
import monai.transforms.compose
monai.utils.misc.MAX_SEED = 2**32 - 1
monai.transforms.transform.MAX_SEED = 2**32 - 1
monai.transforms.compose.MAX_SEED = 2**32 - 1

from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import nibabel as nb


from .load_model import load_model
from utils.metrics import Metrics
from utils.parser import str2bool
from utils.losses import NTXentLoss, global_local_temporal_contrastive
from utils.lr_scheduler import WarmupCosineSchedule, CosineAnnealingWarmUpRestarts

from einops import rearrange
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, KBinsDiscretizer


class LightningModel(pl.LightningModule):
    def __init__(self, data_module, **kwargs):
        super().__init__()
        self.save_hyperparameters(kwargs) # save hyperparameters except data_module (data_module cannot be pickled as a checkpoint)
       
        # you should define target_values at the Dataset classes
        if data_module is not None:
            target_values = data_module.train_dataset.target_values
            if self.hparams.label_scaling_method == 'standardization':
                scaler = StandardScaler()
                normalized_target_values = scaler.fit_transform(target_values)
            elif self.hparams.label_scaling_method == 'minmax':
                scaler = MinMaxScaler()
                normalized_target_values = scaler.fit_transform(target_values)
            self.scaler = scaler
        else:
            self.scaler = None
        self.model = load_model(self.hparams.model, self.hparams)
        self.start_time_data = time.time()

        if self.hparams.print_flops:
            from torchsummary import summary
            from thop import profile

            img_size = self.hparams.img_size    
            input = torch.randn([1, 1] + img_size).cuda()
            
            flops, params = profile(self.model.cuda(), inputs=(input, ))
            print('FLOPs = ' + str(flops/1000**3) + 'G')
            print('Params = ' + str(params/1000**2) + 'M')
            import ipdb; ipdb.set_trace()

        # Heads
        if not self.hparams.pretraining and self.hparams.model in ('brainjepa', 'band', 'brainlm', 'tff'):
            self.output_head = nn.Identity()  # These models include their task head.
        elif not self.hparams.pretraining:
            if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
                self.output_head = load_model("clf_mlp", self.hparams)
            elif self.hparams.downstream_task_type == 'regression':
                self.output_head = load_model("reg_mlp", self.hparams)
        elif self.hparams.use_contrastive:
            self.output_head = load_model("emb_mlp", self.hparams)
        elif self.hparams.use_mae:
            self.output_head = None
        else:
            raise NotImplementedError("output head should be defined")

        self.metric = Metrics()

    def on_save_checkpoint(self, checkpoint):
        # Per-run knobs that should not pin a future resume to the value used here.
        for hp_key in ("hyper_parameters", "datamodule_hyper_parameters"):
            if hp_key in checkpoint and isinstance(checkpoint[hp_key], dict):
                checkpoint[hp_key].pop("topk", None)
                checkpoint[hp_key].pop("max_epochs", None)
        self._diag_ckpt('SAVE_CKPT', checkpoint)

    def on_load_checkpoint(self, checkpoint):
        self._diag_ckpt('LOAD_CKPT', checkpoint)

    def on_train_epoch_start(self):
        self._diag_train_epoch('TRAIN_EPOCH_START')

    def on_train_epoch_end(self):
        self._diag_train_epoch('TRAIN_EPOCH_END', include_last=True)

    def on_validation_start(self):
        self._diag(f'VAL_START epoch={self.current_epoch} global_step={self.global_step}')

    def on_validation_end(self):
        self._diag(f'VAL_END epoch={self.current_epoch} global_step={self.global_step}')

    def _diag(self, msg):
        try:
            rank = self.trainer.global_rank
        except Exception:
            rank = 0
        print(f'[diag][rank{rank}] {msg}', flush=True)

    def _diag_train_epoch(self, label, include_last=False):
        try:
            bp = self.trainer.fit_loop.epoch_loop.batch_progress
            cur, tot = bp.current.completed, bp.total.completed
        except Exception as e:
            cur = tot = f'<err:{e}>'
        try:
            sampler = self.trainer.train_dataloader.loaders.sampler if hasattr(self.trainer, 'train_dataloader') else None
            slen = len(sampler) if sampler is not None else '?'
        except Exception as e:
            slen = f'<err:{e}>'
        extra = f' is_last_batch={getattr(self.trainer, "is_last_batch", "?")}' if include_last else ''
        self._diag(f'{label} epoch={self.current_epoch} global_step={self.global_step} '
                   f'batch_cur_completed={cur} batch_tot_completed={tot} '
                   f'train_sampler_len={slen}{extra}')

    def _diag_ckpt(self, label, checkpoint):
        ep = checkpoint.get('epoch') if isinstance(checkpoint, dict) else None
        gs = checkpoint.get('global_step') if isinstance(checkpoint, dict) else None
        bp = {}
        try:
            bp = checkpoint.get('loops', {}).get('fit_loop', {}).get('epoch_loop.batch_progress', {})
        except Exception:
            pass
        self._diag(f'{label} ckpt_epoch={ep} ckpt_global_step={gs} ckpt_batch_progress={bp}')

    def forward(self, x):
        return self.output_head(self.model(x))
    
    def augment(self, img):
        B, C, H, W, D, T = img.shape

        device = img.device
        orig_dtype = img.dtype
        if img.dtype not in (torch.float32, torch.float64):
            img = img.float()

        with torch.autocast(device_type=device.type if device.type != "cpu" else "cpu", enabled=False):
            img = rearrange(img, 'b c h w d t -> b t c h w d')

            rand_affine = monai_t.RandAffine(
                prob=1.0,
                # 0.175 rad = 10 degrees
                rotate_range=(0.175, 0.175, 0.175),
                scale_range = (0.1, 0.1, 0.1),
                mode = "bilinear",
                padding_mode = "border",
                device = device
            )
            rand_noise = monai_t.RandGaussianNoise(prob=0.3, std=0.1)
            rand_smooth = monai_t.RandGaussianSmooth(sigma_x=(0.0, 0.5), sigma_y=(0.0, 0.5), sigma_z=(0.0, 0.5), prob=0.1)
            if self.hparams.augment_only_intensity:
                comp = monai_t.Compose([rand_noise, rand_smooth])
            else:
                comp = monai_t.Compose([rand_affine, rand_noise, rand_smooth])

            for b in range(B):
                aug_seed = torch.randint(0, 10000000, (1,)).item()
                # set augmentation seed to be the same for all time steps
                for t in range(T):
                    if self.hparams.augment_only_affine:
                        rand_affine.set_random_state(seed=aug_seed)
                        img[b, t, :, :, :, :] = rand_affine(img[b, t, :, :, :, :])
                    else:
                        comp.set_random_state(seed=aug_seed)
                        img[b, t, :, :, :, :] = comp(img[b, t, :, :, :, :])

            img = rearrange(img, 'b t c h w d -> b c h w d t')
        if img.dtype != orig_dtype:
            img = img.to(orig_dtype)

        return img
    
    def _compute_logits(self, batch, augment_during_training=None):
        if self.hparams.model in ('brainjepa', 'band', 'brainlm', 'tff'):
            roi_input = self.hparams.model in ('brainjepa', 'brainlm')
            fmri = batch['roi_sequence' if roi_input else 'fmri_sequence']
            if augment_during_training:
                if roi_input:
                    raise ValueError("Voxel spatial augmentation cannot be applied to ROI signals")
                fmri = self.augment(fmri)
            features = None
            if self.hparams.task_name == 'fmri_reid':
                logits, features = self.model.forward_with_features(fmri)
            else:
                logits = self.model(fmri)
            target = batch['target'].float().reshape(-1)
            if self.hparams.downstream_task_type == 'classification':
                if self.hparams.num_classes == 2:
                    logits = logits.reshape(-1)
            else:
                logits = logits.reshape(-1)
                if self.hparams.label_scaling_method == 'standardization':
                    target = (target - self.scaler.mean_[0]) / self.scaler.scale_[0]
                else:
                    target = (target - self.scaler.data_min_[0]) / (self.scaler.data_max_[0] - self.scaler.data_min_[0])
            return batch['subject_name'], logits, target, features, None

        # Handle PyG graph batch (BrainGNN, LG-GNN, etc.)
        if hasattr(batch, 'edge_index'):
            model_name = getattr(self.hparams, 'model', '')
            if model_name == 'braingnn':
                out = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.pos)
            elif model_name == 'ibgnn':
                out = self.model(batch.x, batch.edge_index, None, batch.batch)
            else:
                out = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            if isinstance(out, tuple):
                logits = out[0]
            else:
                logits = out
            subj = batch.subject_name if hasattr(batch, 'subject_name') else None
            target_value = batch.y.float()
            head_features = None
            if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
                logits = logits.squeeze()
                target = target_value.squeeze()
            else:
                unnormalized_target = target_value
                if self.hparams.label_scaling_method == 'standardization':
                    target = (unnormalized_target - self.scaler.mean_[0]) / (self.scaler.scale_[0])
                elif self.hparams.label_scaling_method == 'minmax':
                    target = (unnormalized_target - self.scaler.data_min_[0]) / (self.scaler.data_max_[0] - self.scaler.data_min_[0])
            return subj, logits, target, head_features, None

        # Handle FC/BNT dict batch (4 keys: node_feature/fc_matrix, subject_name, target, sex)
        if isinstance(batch, dict) and ('node_feature' in batch or 'fc_matrix' in batch):
            fmri = batch.get('node_feature', batch.get('fc_matrix'))
            subj = batch['subject_name']
            target_value = batch['target']
            out = self.model(fmri)
            assignments = None
            if isinstance(out, tuple):
                logits = out[0]
                if len(out) > 1:
                    assignments = out[1]
            else:
                logits = out
            head_features = None
            if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
                logits = logits.squeeze()
                target = target_value.float().squeeze()
            else:
                unnormalized_target = target_value.float()
                if self.hparams.label_scaling_method == 'standardization':
                    target = (unnormalized_target - self.scaler.mean_[0]) / (self.scaler.scale_[0])
                elif self.hparams.label_scaling_method == 'minmax':
                    target = (unnormalized_target - self.scaler.data_min_[0]) / (self.scaler.data_max_[0] - self.scaler.data_min_[0])
            return subj, logits, target, head_features, assignments

        fmri, subj, target_value, tr, sex = batch.values()

        if (
            self.hparams.model == 'swift'
            and getattr(self.hparams, 'temporal_normalization', 'none') == 'zscore'
        ):
            centered = fmri - fmri.mean(dim=-1, keepdim=True)
            scale = fmri.std(dim=-1, keepdim=True, unbiased=False)
            fmri = torch.where(
                scale > 1e-6,
                centered / scale.clamp_min(1e-6),
                torch.zeros_like(centered),
            )
            fmri = fmri - fmri.mean(dim=-1, keepdim=True)

        if augment_during_training:
            fmri = self.augment(fmri)

        feature = self.model(fmri)
        if type(feature) == tuple:
            feature = feature[0]

        head_features = None

        # Classification task
        if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
            if self.hparams.task_name == 'fmri_reid' and hasattr(self.output_head, "forward_with_features"):
                logits, head_features = self.output_head.forward_with_features(feature)
            else:
                logits = self.output_head(feature)
            logits = logits.squeeze()
            target = target_value.float().squeeze()
        # Regression task
        elif self.hparams.downstream_task_type == 'regression':
            logits = self.output_head(feature) # (batch,1) or # tuple((batch,1), (batch,1))
            unnormalized_target = target_value.float() # (batch,1)
            if self.hparams.label_scaling_method == 'standardization': # default
                target = (unnormalized_target - self.scaler.mean_[0]) / (self.scaler.scale_[0])
            elif self.hparams.label_scaling_method == 'minmax':
                target = (unnormalized_target - self.scaler.data_min_[0]) / (self.scaler.data_max_[0] - self.scaler.data_min_[0])

        return subj, logits, target, head_features, None

    def _calculate_loss(self, batch, mode):
        if self.hparams.pretraining:
            start_time_data_read = time.time()
            fmri, subj, target_value, tr, sex = batch.values()
            end_time_data_read = time.time()
            
            cond1 = (self.hparams.in_chans == 1 and not self.hparams.with_voxel_norm)
            assert cond1, "Wrong combination of options"
            loss = 0

            if self.hparams.use_contrastive:
                assert self.hparams.contrastive_type != "none", "Contrastive type not specified"

                # B, C, H, W, D, T = image shape
                y, diff_y = fmri

                batch_size = y.shape[0]
                if (len(subj) != len(tuple(subj))) and mode == 'train':
                    print('Some sub-sequences in a batch came from the same subject!')
                criterion = NTXentLoss(device='cuda', batch_size=batch_size,
                                        temperature=self.hparams.temperature,
                                        use_cosine_similarity=True).cuda()
                criterion_ll = NTXentLoss(device='cuda', batch_size=2,
                                            temperature=self.hparams.temperature,
                                            use_cosine_similarity=True).cuda()
                
                # type 1: IC
                # type 2: LL
                # type 3: IC + LL
                if self.hparams.contrastive_type in [1, 3]:
                    out_global_1 = self.output_head(self.model(self.augment(y)),"g")
                    out_global_2 = self.output_head(self.model(self.augment(diff_y)),"g")
                    ic_loss = criterion(out_global_1, out_global_2)
                    loss += ic_loss

                if self.hparams.contrastive_type in [2, 3]:
                    out_local_1 = []
                    out_local_2 = []
                    out_local_swin1 = self.model(self.augment(y))
                    out_local_swin2 = self.model(self.augment(y))
                    out_local_1.append(self.output_head(out_local_swin1, "l"))
                    out_local_2.append(self.output_head(out_local_swin2, "l"))

                    out_local_swin1 = self.model(self.augment(diff_y))
                    out_local_swin2 = self.model(self.augment(diff_y))
                    out_local_1.append(self.output_head(out_local_swin1, "l"))
                    out_local_2.append(self.output_head(out_local_swin2, "l"))

                    ll_loss = 0
                    # loop over batch size
                    for i in range(out_local_1[0].shape[0]):
                        # out_local shape should be: BS, n_local_clips, D
                        ll_loss += criterion_ll(torch.stack(out_local_1, dim=1)[i],
                                                torch.stack(out_local_2, dim=1)[i])
                    loss += ll_loss

                result_dict = {
                    f"{mode}_loss": loss,
                }
            elif self.hparams.use_mae:
                # B, C, H, W, D, T = image shape
                y, diff_y = fmri

                batch_size = y.shape[0]
                if (len(subj) != len(tuple(subj))) and mode == 'train':
                    print('Some sub-sequences in a batch came from the same subject!')
                
                if mode == 'train':
                    augment_y = self.augment(y)
                else:
                    augment_y = y

                start_time_model = time.time()
                pred_list, loss = self.model(augment_y)
                pred = pred_list[0]
                mask = pred_list[1]
                end_time_model = time.time()
                
                result_dict = {
                    f"{mode}_loss": loss
                }
        else:
            self.end_time_data = time.time()
            data_time = self.end_time_data - self.start_time_data
            # print(f"Data time: {data_time:.6f} seconds")

            start_time_model = time.time()
            subj, logits, target, _, assignments = self._compute_logits(batch, augment_during_training=self.hparams.augment_during_training)
            end_time_model = time.time()
            model_time = end_time_model - start_time_model
            # print(f"Model time: {model_time:.6f} seconds")
            self.start_time_data = time.time()

            if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
                if self.hparams.num_classes == 2 and logits.dim() == 1:
                    loss = F.binary_cross_entropy_with_logits(logits, target)
                    acc = self.metric.get_accuracy_binary(logits, target.float().squeeze())
                else:
                    loss = F.cross_entropy(logits, target.long().reshape(-1))
                    acc = self.metric.get_accuracy(logits, target.float().squeeze())

                if assignments is not None and hasattr(self.model, 'compute_pooling_loss'):
                    dec_loss = self.model.compute_pooling_loss(assignments)
                    loss = loss + dec_loss

                result_dict = {
                    f"{mode}_loss": loss,
                    f"{mode}_acc": acc,
                }

            elif self.hparams.downstream_task_type == 'regression':
                loss = F.mse_loss(logits.squeeze(), target.squeeze())
                l1 = F.l1_loss(logits.squeeze(), target.squeeze())
                result_dict = {
                    f"{mode}_loss": loss,
                    f"{mode}_mse": loss,
                    f"{mode}_l1_loss": l1
                }
        
        self.log_dict(result_dict, prog_bar=True, sync_dist=(mode != 'train'), add_dataloader_idx=False, on_step=(mode == 'train'), on_epoch=(mode != 'train'), batch_size=self.hparams.batch_size)
        
        return loss

    def _evaluate_metrics(self, subj_array, total_out_logits, total_out_target, mode):
        subjects = np.unique(subj_array)
        
        subj_avg_logits = []
        subj_targets = []
        # if mode == 'test':
        #     import ipdb; ipdb.set_trace()

        if self.hparams.task_name == 'movie_classification':
            acc_func = MulticlassAccuracy(num_classes=self.hparams.num_classes).to(total_out_logits.device)
            auroc_func = MulticlassAUROC(num_classes=self.hparams.num_classes).to(total_out_logits.device)

            acc = acc_func(total_out_logits, total_out_target.long())

            self.log(f"{mode}_acc", acc, sync_dist=True)
            return

        if self.hparams.num_classes == 1:
            for subj in subjects:
                subj_logits = total_out_logits[subj_array == subj]
                subj_avg_logits.append(torch.mean(subj_logits).item())
                subj_targets.append(total_out_target[subj_array == subj][0].item())
            subj_avg_logits = torch.tensor(subj_avg_logits, device=total_out_logits.device)
            subj_targets = torch.tensor(subj_targets, device=total_out_target.device)
        elif self.hparams.num_classes == 2:
            for subj in subjects:
                subj_logits = total_out_logits[subj_array == subj]
                subj_avg_logits.append(torch.mean(subj_logits).item())
                subj_targets.append(total_out_target[subj_array == subj][0].item())
            subj_avg_logits = torch.tensor(subj_avg_logits, device = total_out_logits.device)
            subj_targets = torch.tensor(subj_targets, device = total_out_target.device)
        elif self.hparams.num_classes > 2:
            for subj in subjects:
                subj_logits = total_out_logits[subj_array == subj]
                subj_avg_logits.append(torch.mean(subj_logits, dim=0))
                subj_targets.append(total_out_target[subj_array == subj][0].item())
            subj_avg_logits = torch.stack(subj_avg_logits)
            subj_targets = torch.tensor(subj_targets, device = total_out_target.device)

        if self.hparams.downstream_task_type == 'classification' or self.hparams.scalability_check:
            if self.hparams.num_classes == 2:
                acc_func = BinaryAccuracy().to(total_out_logits.device)
            elif self.hparams.num_classes > 2:
                acc_func = MulticlassAccuracy(num_classes=self.hparams.num_classes).to(total_out_logits.device)

            if self.hparams.num_classes == 2:
                auroc_func = BinaryAUROC().to(total_out_logits.device)
                acc = acc_func((subj_avg_logits >= 0).int(), subj_targets)
                # bal_acc_sk = balanced_accuracy_score(subj_targets.cpu(), (subj_avg_logits>=0).int().cpu())
                auroc = auroc_func(torch.sigmoid(subj_avg_logits), subj_targets)
            elif self.hparams.num_classes > 2:
                auroc_func = MulticlassAUROC(num_classes=self.hparams.num_classes).to(total_out_logits.device)
                acc = acc_func(subj_avg_logits, subj_targets.long())
                auroc = auroc_func(subj_avg_logits, subj_targets.long())

            self.log(f"{mode}_acc", acc, sync_dist=True)
            # self.log(f"{mode}_balacc", bal_acc_sk, sync_dist=True)
            self.log(f"{mode}_AUROC", auroc, sync_dist=True)

        # regression target is normalized
        elif self.hparams.downstream_task_type == 'regression':          
            mse = F.mse_loss(subj_avg_logits, subj_targets)
            mae = F.l1_loss(subj_avg_logits, subj_targets)
            
            # reconstruct to original scale
            if self.hparams.label_scaling_method == 'standardization': # default
                adjusted_mse = F.mse_loss(subj_avg_logits * self.scaler.scale_[0] + self.scaler.mean_[0], subj_targets * self.scaler.scale_[0] + self.scaler.mean_[0])
                adjusted_mae = F.l1_loss(subj_avg_logits * self.scaler.scale_[0] + self.scaler.mean_[0], subj_targets * self.scaler.scale_[0] + self.scaler.mean_[0])
            elif self.hparams.label_scaling_method == 'minmax':
                adjusted_mse = F.mse_loss(subj_avg_logits * (self.scaler.data_max_[0] - self.scaler.data_min_[0]) + self.scaler.data_min_[0], subj_targets * (self.scaler.data_max_[0] - self.scaler.data_min_[0]) + self.scaler.data_min_[0])
                adjusted_mae = F.l1_loss(subj_avg_logits * (self.scaler.data_max_[0] - self.scaler.data_min_[0]) + self.scaler.data_min_[0], subj_targets * (self.scaler.data_max_[0] - self.scaler.data_min_[0]) + self.scaler.data_min_[0])
            pearson = PearsonCorrCoef().to(total_out_logits.device)
            prearson_coef = pearson(subj_avg_logits, subj_targets)
            
            self.log(f"{mode}_corrcoef", prearson_coef, sync_dist=True)
            self.log(f"{mode}_mse", mse, sync_dist=True)
            self.log(f"{mode}_mae", mae, sync_dist=True)
            self.log(f"{mode}_adjusted_mse", adjusted_mse, sync_dist=True) 
            self.log(f"{mode}_adjusted_mae", adjusted_mae, sync_dist=True) 

    def _evaluate_reid(self, subj_array, features, targets, mode):
        """Compute re-identification metrics (top1, mAP) using head features.

        Args:
            subj_array (np.ndarray): subject ids per sample (strings or ints).
            features (Tensor): pooled features before final FC, shape (N, D).
            targets (Tensor): target labels (same ordering as subj_array).
        """
        if features.numel() == 0:
            self.log(f"{mode}_reid_top1", torch.tensor(0.0, device=features.device), sync_dist=True)
            self.log(f"{mode}_reid_mAP", torch.tensor(0.0, device=features.device), sync_dist=True)
            return

        # Map subject ids to contiguous labels for retrieval evaluation
        unique_subj = {s: idx for idx, s in enumerate(np.unique(subj_array))}
        labels = torch.tensor([unique_subj[s] for s in subj_array], device=features.device)

        feats = torch.nn.functional.normalize(features, dim=1)
        sim_matrix = torch.matmul(feats, feats.t())
        N = sim_matrix.size(0)
        gallery_size = getattr(self.hparams, "reid_gallery_size", None)

        top1_correct = 0.0
        ap_sum = 0.0

        for i in range(N):
            sims = sim_matrix[i].clone()
            sims[i] = -float('inf')

            if gallery_size is not None and gallery_size > 0:
                k = min(int(gallery_size), N - 1)
                indices = torch.topk(sims, k=k, largest=True).indices
            else:
                indices = torch.argsort(sims, descending=True)

            retrieved_labels = labels[indices]
            matches = (retrieved_labels == labels[i]).float()

            if matches.numel() == 0:
                continue

            top1_correct += matches[0].item()

            # Average Precision for this query
            cumsum = torch.cumsum(matches, dim=0)
            precision = cumsum / torch.arange(1, matches.numel() + 1, device=matches.device, dtype=torch.float)
            ap = (precision * matches).sum() / matches.sum()
            ap_sum += ap.item()

        top1 = top1_correct / max(N, 1)
        mAP = ap_sum / max(N, 1)

        self.log(f"{mode}_reid_top1", torch.tensor(top1, device=features.device), sync_dist=True)
        self.log(f"{mode}_reid_mAP", torch.tensor(mAP, device=features.device), sync_dist=True)

    def training_step(self, batch, batch_idx):
        loss = self._calculate_loss(batch, mode="train")

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx):
        if self.hparams.pretraining:
            if dataloader_idx == 0:
                self._calculate_loss(batch, mode="valid")
            else:
                self._calculate_loss(batch, mode="test")
        else:
            subj, logits, target, head_features, _ = self._compute_logits(batch)
            if self.hparams.downstream_task_type == 'multi_task':
                output = torch.stack([logits[1].squeeze(), target], dim=1)
                output = output.detach().cpu()
            else:
                output = self._detach_predictions(logits, target, head_features)
            
            return (subj, output)

    def validation_epoch_end(self, outputs):
        if not self.hparams.pretraining:
            outputs_valid = outputs[0]
            outputs_test = outputs[1]
            subj_valid = []
            subj_test = []
            out_valid_logits_list, out_valid_target_list, out_valid_feat_list = [], [], []
            out_test_logits_list, out_test_target_list, out_test_feat_list = [], [], []
            for subj, out in outputs_valid:
                subj_valid += subj
                out_valid_logits_list.append(out[0])
                out_valid_target_list.append(out[1])
                out_valid_feat_list.append(out[2])
            for subj, out in outputs_test:
                subj_test += subj
                out_test_logits_list.append(out[0])
                out_test_target_list.append(out[1])
                out_test_feat_list.append(out[2])
            subj_valid = np.array(subj_valid)
            subj_test = np.array(subj_test)
            total_out_valid_logits = torch.cat(out_valid_logits_list, dim=0)
            total_out_valid_target = torch.cat(out_valid_target_list, dim=0)
            self._write_task5_predictions(subj_valid, total_out_valid_logits, total_out_valid_target, "valid")

            if self.hparams.task_name == 'fmri_reid':
                valid_feat_list = [f for f in out_valid_feat_list if f is not None]
                if len(valid_feat_list) > 0:
                    total_out_valid_feat = torch.cat(valid_feat_list, dim=0)
                    self._evaluate_reid(subj_valid, total_out_valid_feat, total_out_valid_target, mode="valid")
            else:
                self._evaluate_metrics(subj_valid, total_out_valid_logits, total_out_valid_target, mode="valid")

            if len(out_test_logits_list) > 0:
                total_out_test_logits = torch.cat(out_test_logits_list, dim=0)
                total_out_test_target = torch.cat(out_test_target_list, dim=0)
                self._write_task5_predictions(subj_test, total_out_test_logits, total_out_test_target, "test")
                if self.hparams.task_name == 'fmri_reid':
                    test_feat_list = [f for f in out_test_feat_list if f is not None]
                    if len(test_feat_list) > 0:
                        total_out_test_feat = torch.cat(test_feat_list, dim=0)
                        self._evaluate_reid(subj_test, total_out_test_feat, total_out_test_target, mode="test")
                else:
                    self._evaluate_metrics(subj_test, total_out_test_logits, total_out_test_target, mode="test")
            
    # If you use loggers other than Neptune you may need to modify this
    def _save_predictions(self,total_subjs,total_out, mode):
        self.subject_accuracy = {}
        for subj, output in zip(total_subjs,total_out):
            if self.hparams.task_name == 'sex':
                score = torch.sigmoid(output[0]).item()
            else:
                score = output[0].item()

            if subj not in self.subject_accuracy:
                self.subject_accuracy[subj] = {'score': [score], 'mode':mode, 'truth':output[1], 'count':1}
            else:
                self.subject_accuracy[subj]['score'].append(score)
                self.subject_accuracy[subj]['count'] += 1
        
        if self.hparams.strategy == None: 
            pass
        elif 'ddp' in self.hparams.strategy and len(self.subject_accuracy) > 0:
            world_size = torch.distributed.get_world_size()
            total_subj_accuracy = [None for _ in range(world_size)]
            torch.distributed.all_gather_object(total_subj_accuracy, self.subject_accuracy) # gather and broadcast to whole ranks     
            accuracy_dict = {}
            for dct in total_subj_accuracy:
                for subj, metric_dict in dct.items():
                    if subj not in accuracy_dict:
                        accuracy_dict[subj] = metric_dict
                    else:
                        accuracy_dict[subj]['score']+=metric_dict['score']
                        accuracy_dict[subj]['count']+=metric_dict['count']
            self.subject_accuracy = accuracy_dict
        if self.trainer.is_global_zero:
            for subj_name,subj_dict in self.subject_accuracy.items():
                subj_pred = np.mean(subj_dict['score'])
                subj_error = np.std(subj_dict['score'])
                subj_truth = subj_dict['truth'].item()
                subj_count = subj_dict['count']
                subj_mode = subj_dict['mode'] # train, val, test

                # only save samples at rank 0 (total iterations/world_size numbers are saved) 
                os.makedirs(os.path.join('predictions',self.hparams.id), exist_ok=True)
                with open(os.path.join('predictions',self.hparams.id,'iter_{}.txt'.format(self.current_epoch)),'a+') as f:
                    f.write('subject:{} ({})\ncount: {} outputs: {:.4f}\u00B1{:.4f}  -  truth: {}\n'.format(subj_name,subj_mode,subj_count,subj_pred,subj_error,subj_truth))

            with open(os.path.join('predictions',self.hparams.id,'iter_{}.pkl'.format(self.current_epoch)),'wb') as fw:
                pickle.dump(self.subject_accuracy, fw)

    def _detach_predictions(self, logits, target, head_features):
        if self.hparams.downstream_task_id == 5 and self.hparams.dataset_name == "HCPTASK":
            target = target.reshape(-1)
            logits = logits.reshape(-1, self.hparams.num_classes)
            return [logits.detach().cpu(), target.detach().cpu(),
                    None if head_features is None else head_features.detach().cpu()]
        if self.hparams.model in ('brainjepa', 'band', 'brainlm', 'tff'):
            # Keep the leading batch dimension, including a final batch of one.
            target = target.reshape(-1)
        else:
            logits, target = logits.squeeze(), target.squeeze()
        return [logits.detach().cpu(), target.detach().cpu(),
                None if head_features is None else head_features.detach().cpu()]

    def _write_task5_predictions(self, subjects, logits, targets, mode):
        if (
            self.hparams.downstream_task_id != 5
            or self.hparams.dataset_name != "HCPTASK"
            or getattr(self.hparams, "pretraining", False)
            or self.trainer.sanity_checking
        ):
            return
        rows = (np.asarray(subjects, dtype=str), logits.detach().cpu().numpy(),
                targets.detach().cpu().numpy())
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, rows)
            rows = tuple(np.concatenate([item[i] for item in gathered]) for i in range(3))
        if not self.trainer.is_global_zero:
            return
        root = getattr(self.logger, "log_dir", None) or self.trainer.default_root_dir
        directory = os.path.join(root, "predictions")
        os.makedirs(directory, exist_ok=True)
        np.savez_compressed(os.path.join(directory, f"{mode}_epoch_{self.current_epoch:04d}.npz"),
                            subjects=rows[0], logits=rows[1], targets=rows[2])

    def test_step(self, batch, batch_idx):
        if self.hparams.pretraining:
            self._calculate_loss(batch, mode="test")
        else:
            subj, logits, target, head_features, _ = self._compute_logits(batch)
            output = self._detach_predictions(logits, target, head_features)

            return (subj, output)

    def test_epoch_end(self, outputs):
        if not self.hparams.pretraining:
            subj_test = []
            out_test_logits_list, out_test_target_list, out_test_feat_list = [], [], []
            for subj, out in outputs:
                subj_test += subj
                out_test_logits_list.append(out[0])
                out_test_target_list.append(out[1])
                out_test_feat_list.append(out[2])
            subj_test = np.array(subj_test)
            total_out_test_logits = torch.cat(out_test_logits_list, dim=0)
            total_out_test_target = torch.cat(out_test_target_list, dim=0)
            self._write_task5_predictions(subj_test, total_out_test_logits, total_out_test_target, "test")

            if self.hparams.task_name == 'fmri_reid':
                feat_list = [f for f in out_test_feat_list if f is not None]
                if len(feat_list) == 0:
                    self._evaluate_reid(subj_test, torch.empty((0, 0), device=total_out_test_target.device), total_out_test_target, mode="test")
                else:
                    total_out_test_feat = torch.cat(feat_list, dim=0)
                    self._evaluate_reid(subj_test, total_out_test_feat, total_out_test_target, mode="test")
            else:
                self._evaluate_metrics(subj_test, total_out_test_logits, total_out_test_target, mode="test")
    
    def on_train_epoch_start(self) -> None:
        if self.hparams.scalability_check:
            if self.device.type != 'cuda':
                raise ValueError("--scalability_check requires CUDA timing events")
            self.starter, self.ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.total_time = 0
        self.repetitions = 200
        self.gpu_warmup = 50
        self.timings=np.zeros((self.repetitions,1))
        return super().on_train_epoch_start()
    
    def on_train_batch_start(self, batch, batch_idx):
        if self.hparams.scalability_check:
            if batch_idx < self.gpu_warmup:
                pass
            elif (batch_idx-self.gpu_warmup) < self.repetitions:
                self.starter.record()
        return super().on_train_batch_start(batch, batch_idx)
    
    def on_train_batch_end(self, out, batch, batch_idx):
        if self.hparams.scalability_check:
            if batch_idx < self.gpu_warmup:
                pass
            elif (batch_idx-self.gpu_warmup) < self.repetitions:
                self.ender.record()
                torch.cuda.synchronize()
                curr_time = self.starter.elapsed_time(self.ender) / 1000
                self.total_time += curr_time
                self.timings[batch_idx-self.gpu_warmup] = curr_time
            elif (batch_idx-self.gpu_warmup) == self.repetitions:
                mean_syn = np.mean(self.timings)
                std_syn = np.std(self.timings)
                
                Throughput = (self.repetitions*self.hparams.batch_size*int(self.hparams.num_nodes) * int(self.hparams.devices))/self.total_time
                
                self.log(f"Throughput", Throughput, sync_dist=False)
                self.log(f"mean_time", mean_syn, sync_dist=False)
                self.log(f"std_time", std_syn, sync_dist=False)
                print('mean_syn:',mean_syn)
                print('std_syn:',std_syn)
                
        return super().on_train_batch_end(out, batch, batch_idx)


    # def on_before_optimizer_step(self, optimizer, optimizer_idx: int) -> None:

    def configure_optimizers(self):
        if self.hparams.optimizer == "AdamW":
            optim = torch.optim.AdamW(
                self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay
            )
        elif self.hparams.optimizer == "Adam":
            optim = torch.optim.Adam(
                self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay
            )
        elif self.hparams.optimizer == "SGD":
            optim = torch.optim.SGD(
                self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay, momentum=self.hparams.momentum
            )
        else:
            print("Error: Input a correct optimizer name (default: AdamW)")
        
        if self.hparams.use_scheduler:
            print()
            print("training steps: " + str(self.trainer.estimated_stepping_batches))
            print("using scheduler")
            print()
            total_iterations = self.trainer.estimated_stepping_batches # ((number of samples/batch size)/number of gpus) * num_epochs
            gamma = self.hparams.gamma
            base_lr = self.hparams.learning_rate
            warmup = int(total_iterations * 0.05) # adjust the length of warmup here.
            T_0 = int(self.hparams.cycle * total_iterations)
            T_mult = 1
            
            sche = CosineAnnealingWarmUpRestarts(optim, first_cycle_steps=T_0, cycle_mult=T_mult, max_lr=base_lr,min_lr=1e-9, warmup_steps=warmup, gamma=gamma)
            print('total iterations:', self.trainer.estimated_stepping_batches * self.hparams.max_epochs)

            scheduler = {
                "scheduler": sche,
                "name": "lr_history",
                "interval": "step",
            }

            return [optim], [scheduler]
        else:
            return optim

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False, formatter_class=ArgumentDefaultsHelpFormatter)
        group = parser.add_argument_group("Default classifier")
        # training related
        group.add_argument("--grad_clip", action='store_true', help="whether to use gradient clipping")
        group.add_argument("--optimizer", type=str, default="AdamW", help="which optimizer to use [AdamW, SGD]")
        group.add_argument("--use_scheduler", action='store_true', help="whether to use scheduler")
        group.add_argument("--weight_decay", type=float, default=0.01, help="weight decay for optimizer")
        group.add_argument("--learning_rate", type=float, default=1e-3, help="learning rate for optimizer")
        group.add_argument("--momentum", type=float, default=0, help="momentum for SGD")
        group.add_argument("--gamma", type=float, default=1.0, help="decay for exponential LR scheduler")
        group.add_argument("--cycle", type=float, default=0.3, help="cycle size for CosineAnnealingWarmUpRestarts")
        group.add_argument("--milestones", nargs="+", default=[100, 150], type=int, help="lr scheduler")

        # pretraining-related
        group.add_argument("--use_contrastive", action='store_true', help="whether to use contrastive learning (specify --contrastive_type argument as well)")
        group.add_argument("--contrastive_type", default=0, type=int, help="combination of contrastive losses to use [1: Use the Instance contrastive loss function, 2: Use the local-local temporal contrastive loss function, 3: Use the sum of both loss functions]")
        group.add_argument("--use_mae", action='store_true', help="whether to use mae")
        group.add_argument("--spatial_mask", type=str, default="random", help="spatial mae strategy")
        group.add_argument("--time_mask", type=str, default="random", help="time mae strategy")
        group.add_argument("--mask_ratio", type=float, default=0.1, help="mae masking ratio")
        group.add_argument("--atlas_map_path", type=str, default=None, help="path to precomputed atlas patch map (.pt) for atlas-based masking")
        group.add_argument("--pretraining", action='store_true', help="whether to use pretraining")
        group.add_argument("--augment_during_training", action='store_true', help="whether to augment input images during training")
        group.add_argument("--augment_only_affine", action='store_true', help="whether to only apply affine augmentation")
        group.add_argument("--augment_only_intensity", action='store_true', help="whether to only apply intensity augmentation")
        group.add_argument("--temperature", default=0.1, type=float, help="temperature for NTXentLoss")
        
        # model related
        group.add_argument("--model", type=str, default="none", help="which model to be used")
        group.add_argument("--bnt_mixup_alpha", type=float, default=0.0)
        group.add_argument("--in_chans", type=int, default=1, help="Channel size of input image")
        group.add_argument("--num_classes", type=int, default=2)
        group.add_argument("--embed_dim", type=int, default=24, help="embedding size (recommend to use 24, 36, 48)")
        group.add_argument("--window_size", nargs="+", default=[4, 4, 4, 4], type=int, help="window size from the second layers")
        group.add_argument("--first_window_size", nargs="+", default=[2, 2, 2, 2], type=int, help="first window size")
        group.add_argument("--patch_size", nargs="+", default=[6, 6, 6, 1], type=int, help="patch size")
        group.add_argument("--depths", nargs="+", default=[2, 2, 6, 2], type=int, help="depth of layers in each stage")
        group.add_argument("--num_heads", nargs="+", default=[3, 6, 12, 24], type=int, help="The number of heads for each attention layer")
        group.add_argument("--c_multiplier", type=int, default=2, help="channel multiplier for Swin Transformer architecture")
        group.add_argument("--last_layer_full_MSA", type=str2bool, default=False, help="whether to use full-scale multi-head self-attention at the last layers")
        group.add_argument("--clf_head_version", type=str, default="v1", help="clf head version, v2 has a hidden layer")
        group.add_argument("--attn_drop_rate", type=float, default=0, help="dropout rate of attention layers")
        group.add_argument("--reid_gallery_size", type=int, default=None, help="Limit gallery size when evaluating re-identification (use all if unset)")

        # Brain-JEPA and BAnD supervised backbones.
        group.add_argument("--brainjepa_checkpoint_path", type=str, default=None,
                           help="Optional original Brain-JEPA target_encoder initializer; omit for scratch or restoring a framework checkpoint")
        group.add_argument("--brainjepa_gradient_path", type=str, default=None,
                           help="Optional [450,30] gradient CSV with the input ROI order")
        group.add_argument("--brainjepa_gradient_checkpointing", type=str2bool, default=True)
        group.add_argument("--brainjepa_window_length", type=int, default=480,
                           help="Full-scan normalized ROI crop length before selecting 160 time points")
        group.add_argument("--band_base_channels", type=int, default=64)
        group.add_argument("--temporal_normalization", choices=("none", "zscore"), default="none")
        group.add_argument("--band_transformer_layers", type=int, default=2)
        group.add_argument("--band_num_heads", type=int, default=8)
        group.add_argument("--band_feedforward_dim", type=int, default=2048)
        group.add_argument("--band_dropout", type=float, default=0.2)
        group.add_argument("--band_frame_chunk_size", type=int, default=4)
        group.add_argument("--band_max_sequence_length", type=int, default=40)

        # BrainLM and TFF supervised encoder initialization and architecture.
        group.add_argument("--brainlm_checkpoint_path", type=str, default=None,
                           help="Optional local BrainLM encoder initializer; framework restores do not require it")
        group.add_argument("--brainlm_stats_path", type=str, default=None,
                           help="Optional training-derived median/IQR/roi_order NPZ; otherwise robust-scale each scan")
        group.add_argument("--brainlm_num_rois", type=int, default=424)
        group.add_argument("--brainlm_image_size", type=int, default=432)
        group.add_argument("--brainlm_patch_size", type=int, default=16)
        group.add_argument("--brainlm_hidden_size", type=int, default=768)
        group.add_argument("--brainlm_num_layers", type=int, default=12)
        group.add_argument("--brainlm_num_heads", type=int, default=12)
        group.add_argument("--brainlm_intermediate_size", type=int, default=3072)
        group.add_argument("--brainlm_dropout", type=float, default=0.1)
        group.add_argument("--brainlm_readout", choices=("cls", "foreground_mean"), default="cls")
        group.add_argument("--tff_checkpoint_path", type=str, default=None,
                           help="Optional local TFF CNN/bottleneck/Transformer initializer; decoder and task head are omitted")
        group.add_argument("--tff_hidden_size", type=int, default=2640)
        group.add_argument("--tff_num_layers", type=int, default=2)
        group.add_argument("--tff_num_heads", type=int, default=16)
        group.add_argument("--tff_intermediate_size", type=int, default=3072)
        group.add_argument("--tff_max_sequence_length", type=int, default=29,
                           help="Maximum clip frames; one extra position is reserved for the CLS token")

        # Task-specific Parameter-efficient Tuning (NeuroSTORM only)
        group.add_argument("--tpt_strategy", type=str, default="none",
                           choices=["none", "prompt", "ln", "linear", "prompt_ln"],
                           help="PEFT strategy: 'none' = full fine-tune; "
                                "'prompt' = VPT-Deep per-block prompts + head; "
                                "'ln' = LayerNorm gamma/beta + head; "
                                "'linear' = head only; "
                                "'prompt_ln' = prompt + LayerNorm + head.")
        group.add_argument("--prompt_len", type=int, default=50,
                           help="Per-block prompt token length k. Only used when "
                                "--tpt_strategy=prompt.")

        # Spatiotemporal Redundancy Dropout (NeuroSTORM MAE pretraining only)
        group.add_argument("--use_strd", action='store_true',
                           help="Enable STRD during MAE pretraining (--use_mae --model neurostorm).")
        group.add_argument("--strd_l_spat", type=int, default=5,
                           help="STRD spatial neighborhood edge length (default 5).")
        group.add_argument("--strd_l_temp", type=int, default=5,
                           help="STRD temporal neighborhood edge length (default 5).")

        # graph/FC model related
        group.add_argument("--num_rois", type=int, default=200, help="number of ROIs for graph/FC models")
        group.add_argument("--pooling_ratio", type=float, default=0.5, help="pooling ratio for BrainGNN")
        group.add_argument("--num_communities", type=int, default=8, help="number of communities for BrainGNN/Com-BrainTF")
        group.add_argument("--hidden_dims", nargs="+", default=[128, 64], type=int, help="hidden dimensions for GNN layers")
        group.add_argument("--pooling_sizes", nargs="+", default=[100, 50, 25], type=int, help="pooled node sizes for BNT")
        group.add_argument("--do_pooling", nargs="+", default=[True, True, False], type=str2bool, help="whether to pool at each BNT layer")
        group.add_argument("--hidden_size", type=int, default=1024, help="feedforward hidden size for BNT")
        group.add_argument("--d_model", type=int, default=128, help="transformer hidden dim for Com-BrainTF")
        group.add_argument("--nhead", type=int, default=4, help="number of attention heads for Com-BrainTF")
        group.add_argument("--num_layers", type=int, default=3, help="number of transformer layers for Com-BrainTF")
        group.add_argument("--dim_feedforward", type=int, default=512, help="feedforward dim for Com-BrainTF")
        group.add_argument("--pos_encoding", type=str, default="identity", choices=["identity", "none"], help="position encoding type for BNT")
        group.add_argument("--pos_embed_dim", type=int, default=32, help="position embedding dimension for BNT")
        group.add_argument("--k_neighbors", type=int, default=10, help="number of neighbors for LG-GNN graph learning")
        group.add_argument("--learn_graph", type=str2bool, default=True, help="whether to learn graph structure in LG-GNN")
        group.add_argument("--graph_metric", type=str, default="cosine", choices=["cosine", "euclidean", "attention"], help="similarity metric for LG-GNN")
        group.add_argument("--use_edge_attr", type=str2bool, default=True, help="whether to use edge attributes in IBGNN")
        group.add_argument("--use_community_mask", type=str2bool, default=True, help="whether to use community mask in Com-BrainTF")
        group.add_argument("--dropout", type=float, default=0.5, help="dropout rate for graph/FC models")
        group.add_argument("--brainnetcnn_variant", type=str, default="standard", choices=["standard", "deep"], help="BrainNetCNN variant")
        group.add_argument("--e2e_channels", nargs="+", default=[32, 64, 64], type=int, help="E2E conv channels for BrainNetCNN")
        group.add_argument("--e2n_channels", type=int, default=128, help="E2N conv channels for BrainNetCNN")
        group.add_argument("--n2g_channels", type=int, default=256, help="N2G conv channels for BrainNetCNN")
        group.add_argument("--fc_channels", nargs="*", default=[128, 64], type=int, help="FC layer channels for BrainNetCNN (empty = direct n2g->output)")

        # others
        group.add_argument("--scalability_check", action='store_true', help="whether to check scalability")
        group.add_argument("--process_code", default=None, help="Slurm code/PBS code. Use this argument if you want to save process codes to your log")
        
        return parser
