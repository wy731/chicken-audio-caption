import logging
import math
import os
import json
import sys
from pathlib import Path
from random import randint
from functools import partial
import datasets
import pandas as pd
from datasets import Dataset
import numpy as np
import matplotlib.pyplot as plt
import torch
import transformers
from evaluate import evaluate
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_inverse_sqrt_schedule, get_scheduler

from data.collator import DataCollatorForEnClapBart, EvalDataCollatorForEnClapBart
from modeling.enclap_bart import EnClapBartForConditionalGeneration, EnClapBartConfig
from scipy.ndimage import gaussian_filter1d  
from scipy.interpolate import interp1d
from sklearn.model_selection import KFold
import copy

#from transformers.generation.logits_process import LogitsProcessor
#from transformers import LogitsProcessorList

logger = get_logger(__name__)
metric_list = ["meteor","spice","spider","bleu_1","bleu_2","bleu_3","bleu_4","rouge_l","cider"]

def save_training_records(output_dir, train_records, eval_records):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "epoch_train_records.json"), "w") as f:
        json.dump(train_records, f, indent=2)
    with open(os.path.join(output_dir, "epoch_eval_records.json"), "w") as f:
        json.dump(eval_records, f, indent=2)
# ---------------------------
# 完整 Preprocessor 支持 train/val/test
# ---------------------------
class Preprocessor:
    def __init__(
        self,
        encodec_train_path: str,
        encodec_val_path: str,
        encodec_test_path: str,
        clap_train_path: str,
        clap_val_path: str,
        clap_test_path: str,
        tokenizer,
        max_length: int = 1024,
        mcm_masking_prob: float = 0.15,
        mcm_masking_span: int = 10,
        label_pad_token_id: int = -100,
        mask_token_id: int = 1024,
        num_train_captions: int = 1,
        num_eval_captions: int = 5,
    ):
        self.encodec_train_path = Path(encodec_train_path)
        self.encodec_val_path = Path(encodec_val_path)
        self.encodec_test_path = Path(encodec_test_path)

        self.clap_train_path = Path(clap_train_path)
        self.clap_val_path = Path(clap_val_path)
        self.clap_test_path = Path(clap_test_path)

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mcm_masking_prob = mcm_masking_prob
        self.mcm_masking_span = mcm_masking_span
        self.label_pad_token_id = label_pad_token_id
        self.mask_token_id = mask_token_id
        self.num_train_captions = num_train_captions
        self.num_eval_captions = num_eval_captions
    # --------------------------------------------------------
    # 读取 encodec & clap
    # --------------------------------------------------------
    def _load_encodec_clap(self, filename: str, mode: str):
        if mode == "train":
            encodec_path = self.encodec_train_path / filename
            clap_path = self.clap_train_path / filename
        elif mode == "val":
            encodec_path = self.encodec_val_path / filename
            clap_path = self.clap_val_path / filename
        elif mode == "test":
            encodec_path = self.encodec_test_path / filename
            clap_path = self.clap_test_path / filename
        else:
            raise ValueError(f"Unknown mode: {mode}")

        encodec = np.load(encodec_path)
        clap_embedding = np.load(clap_path)
        return encodec, clap_embedding
    # --------------------------------------------------------
    # 自动收集 caption_1 / caption1 / caption / text 等
    # --------------------------------------------------------
    def _collect_captions(self, example):
        caps = []

        # 统一查找所有可能命名
        for key in example:
            if key.lower().startswith("caption"):
                caps.append(example[key])
            if key.lower() in ["text", "description"]:
                caps.append(example[key])

        return caps
    # --------------------------------------------------------
    # train preprocess
    # --------------------------------------------------------
    def preprocess_train(self, example, mode="train"):
        filename = Path(example["file_path"]).name
        encodec, clap_embedding = self._load_encodec_clap(filename, mode)

        # 截断到 max_length - 3（加 BOS,BOS 和 EOS）
        if encodec.shape[0] + 3 > self.max_length:
            start = randint(0, encodec.shape[0] - (self.max_length - 3))
            encodec = encodec[start : start + (self.max_length - 3)]

        # encodec mask
        encodec_mask = np.array(
            [0, 0] + [1] * encodec.shape[0] + [0],
            dtype=np.int64,
        )
        attention_mask = np.ones(len(encodec_mask), dtype=np.int64)

        # caption
        captions = self._collect_captions(example)
        if len(captions) == 0:
            raise ValueError(f"No caption found for sample: {example['file_path']}")
        #selected_caption = np.random.choice(captions)
        #target_text = self.tokenizer(text_target=selected_caption)
        # 固定使用 caption_1（如果存在）
        if "caption_1" in example and example["caption_1"] is not None and str(example["caption_1"]).strip() != "":
            selected_caption = example["caption_1"]
        else:
            # 兜底：用收集到的第一条
            selected_caption = captions[0]

        target_text = self.tokenizer(text_target=selected_caption)
        # ------------------------
        # MCM Masking
        # ------------------------
        num_rvq = encodec.shape[-1]   # 先取一次，后面都用这个
        mcm_labels = None

        if self.mcm_masking_prob and self.mcm_masking_prob > 0:
            # 生成 mask：shape = (T, num_rvq)
            mcm_mask = (np.random.rand(*encodec.T.shape) < self.mcm_masking_prob).T

            # 只在 mask 的位置监督，其他位置用 ignore(-100)
            mcm_labels = np.where(mcm_mask, encodec, self.label_pad_token_id).astype(np.int64)

            # 给 mcm_labels 也 pad BOS BOS EOS 的占位（都是 ignore）
            mcm_labels = np.concatenate(
                [
                    np.ones((2, num_rvq), dtype=np.int64) * self.label_pad_token_id,
                    mcm_labels,
                    np.ones((1, num_rvq), dtype=np.int64) * self.label_pad_token_id,
                ],
                axis=0,
            )

            # 把被 mask 的 encodec token 替换成 mask_token_id
            encodec = encodec.astype(np.int64, copy=False)
            encodec[mcm_mask] = self.mask_token_id
        else:
            # ✅ masking 关闭时：也要给一个合法的 mcm_labels（全 ignore）
            # 注意：此时 encodec 还没 pad BOS BOS EOS，因此先按 (T, num_rvq) 做，
            # 等会儿加 BOS/EOS 后再一起 pad 一次即可（下面会处理）
            mcm_labels = np.ones_like(encodec, dtype=np.int64) * self.label_pad_token_id

        # ------------------------
        # 增加 BOS BOS EOS
        # ------------------------
        encodec = np.concatenate(
            [
                np.ones((2, num_rvq), dtype=np.int64) * self.tokenizer.bos_token_id,
                encodec,
                np.ones((1, num_rvq), dtype=np.int64) * self.tokenizer.eos_token_id,
            ],
            axis=0,
        ).astype(np.int64)

        # ✅ 确保 mcm_labels 和 encodec 形状一致（masking=0 的分支需要补 BOS/EOS）
        # 如果上面 masking>0 已经 pad 过了，这里形状会一致；如果没有 pad，这里补一次
        if mcm_labels is None:
            mcm_labels = np.ones_like(encodec, dtype=np.int64) * self.label_pad_token_id
        else:
            # 若 mcm_labels 还是原始长度（未 pad），补 BOS/BOS/EOS
            if mcm_labels.shape[0] == encodec.shape[0] - 3:
                mcm_labels = np.concatenate(
                    [
                        np.ones((2, num_rvq), dtype=np.int64) * self.label_pad_token_id,
                        mcm_labels,
                        np.ones((1, num_rvq), dtype=np.int64) * self.label_pad_token_id,
                    ],
                    axis=0,
                )
            # 最后兜底：形状不一致就强制对齐（理论上不会发生，但更稳）
            if mcm_labels.shape != encodec.shape:
                mcm_labels = np.ones_like(encodec, dtype=np.int64) * self.label_pad_token_id

        return {
            "input_ids": encodec,
            "clap_embedding": clap_embedding,
            "encodec_mask": encodec_mask,
            "attention_mask": attention_mask,
            "mcm_labels": mcm_labels,  # ✅ 永远不是 None
            "labels": target_text["input_ids"],
            "decoder_attention_mask": target_text["attention_mask"],
        }

    # --------------------------------------------------------
    # eval preprocess
    # --------------------------------------------------------
    def preprocess_eval(self, example, mode="val"):
        filename = Path(example["file_path"]).name
        encodec, clap_embedding = self._load_encodec_clap(filename, mode)

        # 截断
        if encodec.shape[0] + 3 > self.max_length:
            encodec = encodec[: self.max_length - 3]

        encodec_mask = np.array(
            [0, 0] + [1] * encodec.shape[0] + [0],
            dtype=np.int64,
        )
        attention_mask = np.ones(len(encodec_mask), dtype=np.int64)

        # 增加 BOS BOS EOS
        num_rvq = encodec.shape[-1]
        encodec = np.concatenate(
            [
                np.ones((2, num_rvq), dtype=np.int64) * self.tokenizer.bos_token_id,
                encodec,
                np.ones((1, num_rvq), dtype=np.int64) * self.tokenizer.eos_token_id,
            ],
            axis=0,
        )

        captions = self._collect_captions(example)
        if len(captions) == 0:
            raise ValueError(f"No caption found for sample: {example['file_path']}")

        # eval 返回全部 captions 用于 BLEU/METEOR 计算
        return {
            "input_ids": encodec,
            "encodec_mask": encodec_mask,
            "attention_mask": attention_mask,
            "clap_embedding": clap_embedding,
            "captions": captions[: self.num_eval_captions],       
        }

def main():
    # Load Configuration
    cfg_path = sys.argv[1]
    args = OmegaConf.load(cfg_path)
    # Initialize Logging
    accelerator_log_kwargs = {}
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    if args.with_tracking:
        accelerator_log_kwargs["log_with"] = args.report_to
        accelerator_log_kwargs["project_dir"] = args.output_dir
    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        split_batches=args.split_batches,
        kwargs_handlers=[ddp_kwargs],
        **accelerator_log_kwargs,
    )
    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "args.yaml"), "w") as f:
            OmegaConf.save(args, f)
    accelerator.wait_for_everyone()
    # Logging setup
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    file_handler = logging.FileHandler(os.path.join(args.output_dir, "train_log.txt"))
    logger.logger.addHandler(file_handler)
    logger.info(accelerator.state, main_process_only=False)
    if args.seed is not None:
        set_seed(args.seed)
    # Load CSV datasets
    train_df = pd.read_csv(args.train_file)
    raw_datasets = Dataset.from_pandas(train_df)
    raw_datasets_eval = None
    if args.validation_file is not None:
        val_df = pd.read_csv(args.validation_file)
        raw_datasets_eval = Dataset.from_pandas(val_df)
    print("训练集样本数量:", len(raw_datasets))
    if raw_datasets_eval is not None:
        print("验证集样本数量:", len(raw_datasets_eval))
    # Load pretrained model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    config = (
        EnClapBartConfig.from_pretrained(args.config_name_or_path)
        if args.config_name_or_path
        else None
    )
    model = (
        EnClapBartForConditionalGeneration.from_pretrained(
            args.model_name_or_path, config=config
        )
        if args.model_name_or_path
        else EnClapBartForConditionalGeneration(config=config)
    )
    max_encodec_length = model.config.max_position_embeddings - 2
    label_pad_token_id = -100 if args.ignore_pad_token_for_loss else tokenizer.pad_token_id

    preprocessor = Preprocessor(
        encodec_train_path=args.encodec_train_path,
        encodec_val_path=args.encodec_val_path,
        encodec_test_path=args.encodec_test_path,
        clap_train_path=args.clap_train_path,
        clap_val_path=args.clap_val_path,
        clap_test_path=args.clap_test_path,
        tokenizer=tokenizer,
        max_length=max_encodec_length,
        mcm_masking_prob=args.encodec_masking_prob,
        mcm_masking_span=args.encodec_masking_span,
        label_pad_token_id=label_pad_token_id,
        mask_token_id=model.config.encodec_vocab_size,
        num_train_captions=args.train_num_captions,
        num_eval_captions=args.eval_num_captions,

    )

    with accelerator.main_process_first():
        train_dataset = raw_datasets.map(
            lambda x: preprocessor.preprocess_train(x),
            num_proc=args.preprocessing_num_workers,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on train dataset",
        )
        train_dataset.set_format(
            "pt",
            columns=[
                "input_ids",
                "clap_embedding",
                "encodec_mask",
                "attention_mask",
                "mcm_labels",
                "labels",
                "decoder_attention_mask",
            ],
        )

        if raw_datasets_eval is not None:
            eval_dataset = raw_datasets_eval.map(
               preprocessor.preprocess_eval,  # 直接传函数，不用 lambda
               num_proc=args.preprocessing_num_workers,
               load_from_cache_file=not args.overwrite_cache,
               desc="Running tokenizer on validation dataset",
            )

            eval_dataset.set_format(
                "pt",
                columns=["input_ids", "attention_mask", "encodec_mask","clap_embedding", "captions" ],
            )

    train_data_collator = DataCollatorForEnClapBart(
        tokenizer=preprocessor.tokenizer,
        model=model,
        return_tensors="pt",
        label_pad_token_id=label_pad_token_id,
        max_length=max_encodec_length,
        num_rvq=config.num_rvq,
        input_pad_token_id=config.encodec_pad_token_id,
    )
    valid_data_collator = EvalDataCollatorForEnClapBart(
        tokenizer=tokenizer,
        model=model,
        return_tensors="pt",
        label_pad_token_id=label_pad_token_id,
        max_length=max_encodec_length,
        num_rvq=config.num_rvq,
        input_pad_token_id=config.encodec_pad_token_id,
    )

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=train_data_collator,
        batch_size=args.per_device_train_batch_size,
    )
    eval_dataloader = DataLoader(
        eval_dataset,
        collate_fn=valid_data_collator,
        batch_size=args.per_device_eval_batch_size,
    )

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    if args.lr_scheduler_type == "inverse_sqrt" and hasattr(args, "time_scale"):
        lr_scheduler = get_inverse_sqrt_schedule(
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            timescale=args.time_scale,
        )
    else:
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps,
            num_training_steps=args.max_train_steps,
        )

    # Prepare everything with our `accelerator`.
    (
        model,
        optimizer,
        train_dataloader,
        eval_dataloader,
        lr_scheduler,
    ) = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        accelerator.init_trackers(args.logging_dir)

    # Train!
    total_batch_size = (
        args.per_device_train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )
    if args.split_batches:
        total_batch_size = int(total_batch_size / accelerator.num_processes)

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(
        f"  Instantaneous batch size per device = {args.per_device_train_batch_size}"
    )
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    completed_steps = 0
    # ================= Curve Recording =================
    epoch_train_records = []   # 保存 epoch-level train loss
    epoch_eval_records = []    # 保存 epoch-level eval metrics
    # ================= Early Stopping & Best Epoch =================
    monitor_metric = "eval/spider"   # 你evaluate里返回的指标名
    best_metric = None
    best_epoch = None
    patience_counter = 0
    early_stop_patience = 50  
    # ================== 加载历史训练记录 ==================
    epoch_train_records_file = os.path.join(args.output_dir, "epoch_train_records.json")
    epoch_eval_records_file = os.path.join(args.output_dir, "epoch_eval_records.json")

    if os.path.exists(epoch_train_records_file):
        with open(epoch_train_records_file, "r") as f:
            epoch_train_records = json.load(f)
    if os.path.exists(epoch_eval_records_file):
        with open(epoch_eval_records_file, "r") as f:
            epoch_eval_records = json.load(f)
    # =====================================================
    starting_epoch = 0
    # Potentially load in the weights and states from a previous save
    if not args.overwrite_output_dir and os.path.exists(
        os.path.join(args.output_dir, "checkpoints")
    ):
        if args.resume_from_checkpoint is not None:
            accelerator.print(f"Resumed from checkpoint: {args.resume_from_checkpoint}")
            accelerator.load_state(args.resume_from_checkpoint)
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [
                f
                for f in os.scandir(os.path.join(args.output_dir, "checkpoints"))
                if f.is_dir()
            ]
            dirs.sort(key=os.path.getctime)
            path = dirs[
                -1
            ].name  # Sorts folders by date modified, most recent checkpoint is the last
            accelerator.print(f"Resumed from checkpoint: {dirs[-1]}")
            accelerator.load_state(dirs[-1])
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            resume_step = (
                int(training_difference.replace("step_", ""))
                * args.gradient_accumulation_steps
            )
            starting_epoch = resume_step // len(train_dataloader)
            resume_step -= starting_epoch * len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps

    # update the progress_bar if load from checkpoint
    if args.with_tracking:
        total_loss = 0
        logging_loss = 0
        before_epoch_loss = 0

        if args.encodec_masking_prob > 0:
            total_mcm_loss = 0
            logging_mcm_loss = 0
            before_epoch_mcm_loss = 0

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        if (
            args.resume_from_checkpoint
            and epoch == starting_epoch
            and resume_step is not None
        ):
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(
                train_dataloader, resume_step
            )
        else:
            active_dataloader = train_dataloader
        logger.info(f"***** Running epoch {epoch} *****")
        epoch_iterator = tqdm(
            active_dataloader,
            desc="Training",
            disable=not accelerator.is_local_main_process,
            dynamic_ncols=True,
            colour="CYAN",
        )
        for step, batch in enumerate(epoch_iterator):
            with accelerator.accumulate(model):
                outputs = model(**batch)
                loss = outputs.loss
                # We keep track of the loss at each epoch
                if args.with_tracking:
                    total_loss += outputs.lm_loss.item()
                    if args.encodec_masking_prob > 0:
                        if outputs.mcm_loss is not None:
                            total_mcm_loss += outputs.mcm_loss.item()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(), max_norm=args.max_grad_norm
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if accelerator.sync_gradients:
                    completed_steps += 1
                    # Add loss information to tqdm
                    epoch_iterator.set_postfix(loss=total_loss / completed_steps)

                    if completed_steps % args.logging_steps == 0:
                        train_log = {
                            "train/learning_rate": lr_scheduler.get_last_lr()[0]
                        }
                        train_log["train/loss"] = (
                            total_loss - logging_loss
                        ) / args.logging_steps
                        logging_loss = total_loss
                        if args.encodec_masking_prob > 0:
                            train_log["train/mcm_loss"] = (
                                total_mcm_loss - logging_mcm_loss
                            ) / args.logging_steps
                            logging_mcm_loss = total_mcm_loss
                        accelerator.log(train_log, step=completed_steps)

            if isinstance(checkpointing_steps, int):
                if completed_steps % checkpointing_steps == 0:
                    output_dir = f"step_{completed_steps }"
                    if args.output_dir is not None:
                        output_dir = os.path.join(
                            args.output_dir, "checkpoints", output_dir
                        )
                    accelerator.save_state(output_dir)

            if completed_steps >= args.max_train_steps:
                break

        model.eval()
        gen_kwargs = {
            "max_length": 64,
            "min_length":1,
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.15,
            "length_penalty": 1.1,
        }
        predictions = []
        references = []
        eval_iterator = tqdm(
            eval_dataloader,
            desc="Validation",
            disable=not accelerator.is_local_main_process,
            dynamic_ncols=True,
            colour="MAGENTA",
        )
        for step, batch in enumerate(eval_iterator):
            with torch.no_grad():
                """logits_processor = LogitsProcessorList([
                    UnigramBlockingLogitsProcessor(tokenizer)
                ])"""
                generated_tokens = accelerator.unwrap_model(model).generate(
                    batch["input_ids"],
                    clap_embedding=batch["clap_embedding"],
                    encodec_mask=batch["encodec_mask"],
                    attention_mask=batch["attention_mask"],
                    #logits_processor=logits_processor,
                    **gen_kwargs,
                )

                generated_tokens = accelerator.pad_across_processes(
                    generated_tokens, dim=1, pad_index=tokenizer.pad_token_id
                )
                generated_tokens = generated_tokens.cpu().numpy()
                captions = batch["captions"]
                #file_paths = batch["file_path"]

                if isinstance(generated_tokens, tuple):
                    generated_tokens = generated_tokens[0]
                decoded_preds = tokenizer.batch_decode(
                    generated_tokens, skip_special_tokens=True
                )

                predictions.extend(decoded_preds)
                references.extend(captions)
        # 在 loop 之后统一整理格式
        references = [
            r if isinstance(r, (list, tuple)) else [r]
            for r in references
        ]

        logger.info("Evaluating predictions...")
        logger.info("Evaluating predictions...")

        # 这里插入
        print("\n===== DEBUG: TYPE & STRUCTURE =====")
        print("predictions type:", type(predictions))
        if len(predictions) > 0:
            print("predictions[0] type:", type(predictions[0]), "value:", predictions[0])

        print("references type:", type(references))
        if len(references) > 0:
            print("references[0] type:", type(references[0]), "value:", references[0])
        print("===================================\n")

        #result = evaluate(predictions, references, metrics=metric_list)
        if accelerator.is_main_process:
            result = evaluate(predictions, references, metrics=metric_list)
           
        else:
            result = None

        accelerator.wait_for_everyone()

        if result is None:
           result = {}

        if accelerator.is_main_process:
            gen_file = os.path.join(
                args.output_dir, f"eval_generations_epoch_{epoch}.txt"
            )
            with open(gen_file, "w", encoding="utf-8") as f:
                for i, (pred, ref) in enumerate(zip(predictions, references)):
                    f.write(f"[{i}]\n")
                    f.write(f"Prediction:\n{pred}\n")
                    f.write("References:\n")
                    if isinstance(ref, (list, tuple)):
                        for r in ref:
                            f.write(f"- {r}\n")
                    else:
                        f.write(f"- {ref}\n")
                    f.write("\n" + "-" * 80 + "\n\n")

            logger.info(f"Saved generated captions to {gen_file}")


        # Gather Result
        result = {
            k: torch.tensor(v, device=accelerator.device)
            for k, v in result.items()
        }

        result = accelerator.gather_for_metrics(result)
        # Log the average of metrics among the processes
        if accelerator.num_processes > 1:
            result = {f"eval/{k}": round(v.mean().item(), 4) for k, v in result.items()}
        else:
            result = {f"eval/{k}": round(v.item(), 4) for k, v in result.items()}
        logger.info(result)

        if accelerator.is_main_process:
            epoch_eval_records.append({
                "epoch": epoch,
                "meteor": result.get("eval/meteor", None),
                "spice": result.get("eval/spice", None),
                "spider": result.get("eval/spider", None),
                "bleu_1": result.get("eval/bleu_1", None),
                "bleu_2": result.get("eval/bleu_2", None),
                "bleu_3": result.get("eval/bleu_3", None),
                "bleu_4": result.get("eval/bleu_4", None),
                "rouge_l": result.get("eval/rouge_l", None),
                "cider": result.get("eval/cider", None),
         })

        # ================= Best Epoch & Early Stopping =================
        current_metric = result[monitor_metric]

        if best_metric is None or current_metric > best_metric:
            best_metric = current_metric
            best_epoch = epoch
            patience_counter = 0

            if accelerator.is_main_process:
                logger.info(
                    f"[BEST] Epoch {epoch}: {monitor_metric} improved to "
                    f"{current_metric:.4f}"
                )
        else:
            patience_counter += 1
            if accelerator.is_main_process:
                logger.info(
                    f"[NO IMPROVEMENT] Epoch {epoch}: {monitor_metric}="
                    f"{current_metric:.4f} "
                    f"(patience {patience_counter}/{early_stop_patience})"
                )

        if patience_counter >= early_stop_patience:
            if accelerator.is_main_process:
                logger.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best epoch was {best_epoch} "
                    f"with {monitor_metric}={best_metric:.4f}"
                )
            break
        # ===============================================================

        epoch_train_loss = (total_loss - before_epoch_loss) / len(train_dataloader)

        if accelerator.is_main_process:
            epoch_train_records.append({
                "epoch": epoch,
                "train_loss": epoch_train_loss,
            })

        if args.with_tracking:
            result["train/epoch_train_loss"] = epoch_train_loss
            result["train/steps"] = completed_steps

        before_epoch_loss = total_loss
           
        if args.encodec_masking_prob > 0:
            result["train/epoch_mcm_loss"] = (
                total_mcm_loss - before_epoch_mcm_loss
            ) / len(train_dataloader)
            before_epoch_mcm_loss = total_mcm_loss
        accelerator.log(result, step=epoch)

        if args.checkpointing_steps == "epoch":
            output_dir = f"epoch_{epoch}"
            if args.output_dir is not None:
                output_dir = os.path.join(args.output_dir, "checkpoints", output_dir)
            accelerator.save_state(output_dir)
            if accelerator.is_main_process:
                unwrapped_model = accelerator.unwrap_model(model)
                unwrapped_model.config.save_pretrained(output_dir)
        # ================== 保存训练记录 ==================
        if accelerator.is_main_process:
            save_training_records(args.output_dir, epoch_train_records, epoch_eval_records)
        # ===== 绘制训练 loss 曲线 =====
        if len(epoch_train_records) > 0:
            plt.figure()
            train_epochs = [rec["epoch"] for rec in epoch_train_records]  # 使用训练记录的 epoch
            train_losses = [rec["train_loss"] for rec in epoch_train_records]
            # ===== 可选高斯平滑 =====
            sigma = 1.5  # 平滑程度，可调，越大越平滑
            train_losses_smooth = gaussian_filter1d(train_losses, sigma=sigma)

            plt.plot(train_epochs, train_losses_smooth, label="Train Loss", color="blue")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Training Loss Curve")
            plt.grid(True)
            plt.legend()
            loss_fig_file = os.path.join(args.output_dir, "train_loss_curve.png")
            plt.savefig(loss_fig_file)
            plt.close()
            logger.info(f"Saved training loss curve to {loss_fig_file}")

            # ==== 评估指标曲线 ====
            if len(epoch_eval_records) > 0:
                plt.figure(figsize=(8, 5))
                metrics_colors = {
                    "meteor": "red",
                    "spice": "orange",
                    "spider": "green",
                    "bleu_1": "blue",
                    "bleu_2": "purple",
                    "bleu_3": "brown",
                    "bleu_4": "pink",
                    "rouge_l": "gray",
                    "cider": "cyan"
                }
                for metric_name in [
                    "meteor", "spice", "spider",
                    "bleu_1", "bleu_2", "bleu_3", "bleu_4",
                    "rouge_l", "cider"
                ]:
                    # ---- 取真实评估值（不补 0）----
                    epochs = []
                    values = []
                    for rec in epoch_eval_records:
                        if metric_name in rec and rec[metric_name] is not None:
                            epochs.append(rec["epoch"])
                            values.append(rec[metric_name])
                    if len(values) < 2:
                        continue  # 插值至少需要两个点
                    epochs = np.array(epochs)
                    values = np.array(values)
                    color = metrics_colors.get(metric_name, "black")
                    # ---- 2. 插值平滑曲线（只改变线型，不改变点）----
                    interp_fn = None
                    if len(values) >= 4:
                        # cubic 三次样条
                        interp_fn = interp1d(epochs, values, kind="cubic", bounds_error=False)
                    elif len(values) >= 2:
                        # 点少时用线性插值
                        interp_fn = interp1d(epochs, values, kind="linear", bounds_error=False)
                    # 绘制插值平滑曲线
                    if interp_fn is not None:
                        x_dense = np.linspace(epochs.min(), epochs.max(), 300)
                        y_dense = interp_fn(x_dense)
                        plt.plot(
                            x_dense, y_dense,
                            linewidth=2.0,
                            color=color,
                            linestyle="-",
                            alpha=0.7,
                            label=f"{metric_name.upper()} (smooth)"
                        )
                    # 绘制原始散点
                    plt.scatter(epochs, values, color=color, marker='o', label=f"{metric_name.upper()} (raw)")
                plt.xlabel("Epoch")
                plt.ylabel("Metric Value")
                plt.title("Evaluation Metric Curve ")
                plt.grid(True)
                # 避免 legend 重叠
                handles, labels = plt.gca().get_legend_handles_labels()
                by_label = dict(zip(labels, handles))
                plt.legend(by_label.values(), by_label.keys(), loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
                plt.tight_layout()
                metric_fig_file = os.path.join(args.output_dir, "eval_metric_curve.png")
                plt.savefig(metric_fig_file, dpi=300)
                plt.close()
                logger.info(f"Saved eval metric curve to {metric_fig_file}")

        if accelerator.is_main_process:
            logger.info("===== Training Finished =====")
            logger.info(f"Best epoch = {best_epoch}")
            if best_metric is not None:
                logger.info(f"Best {monitor_metric} = {best_metric:.4f}")
            else:
                logger.info(f"Best {monitor_metric} has not been computed yet")
            #logger.info(f"Best {monitor_metric} = {best_metric:.4f}")
        
if __name__ == "__main__":
    main()