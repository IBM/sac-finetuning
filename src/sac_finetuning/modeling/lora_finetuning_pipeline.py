import contextlib
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, TextIO, cast

import coloredlogs
import numpy as np
import torch
from accelerate import PartialState
from datasets import Dataset, load_dataset
from deepspeed.runtime.zero.stage3 import estimate_zero3_model_states_mem_needs_all_live
from loguru import logger
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback
from transformers.models.auto.auto_factory import _BaseAutoModelClass
from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

from sac_finetuning.modeling.datasets.dataset_utils import DATA_AUGMENTATION_GENERATORS_FACTORY
from sac_finetuning.modeling.utils import StreamToLogger

IS_CUDA_AVAILABLE = torch.cuda.is_available()


device_string = PartialState().process_index


class TrainPipeline:
    """Class to finetune CausalLMs with LoRA.

    Attributes
    ----------
    model_name: str
        Model name on HF.
    dataset_location: str
        Either local or HF dataset location.
    lora_config: Dict[str, Any]
        Configuration for LoRA adapter.
    training_args: Dict[str, Any]
        Training Arguments for HF Trainer.
    **kwargs


    Methods
    -------
    create_prompt()
        Generate the instruction tuning prompt.
    get_dataset()
        Load the instruction tuning dataset.
    load_model()
        Load the HF model from the hub.
    setup_lora()
        Setup the LoRA adapter.
    run_training_pipeline()
        Setup and run the training pipeline.
    """

    def __init__(
        self,
        model_name: str,
        dataset_location: str,
        lora_config: Dict[str, Any],
        training_args: Dict[str, Any],
        dataset_generator_args: Dict[str, Any],
        val_generator_args: Dict[str, Any],
        seed: int,
        **kwargs,
    ):
        """Initialise configs for training pipeline."""
        self.model_name = model_name
        self.dataset_location = dataset_location
        self.lora_config = lora_config
        self.training_args = training_args
        self.dataset_generator_args = dataset_generator_args
        self.val_generator_args = val_generator_args
        self.seed = seed
        self.kwargs = kwargs
        if torch.distributed.get_rank() == 0:
            self.date = [datetime.now().strftime("%Y-%m-%d-%H-%M-%S")]
        else:
            self.date = [None]

        torch.distributed.broadcast_object_list(self.date, 0)

        self.date = self.date[0]

        # logger.info(f"Rank [{torch.distributed.get_rank()}]: date: {self.date}")

        self.keep_in_memory = False
        if IS_CUDA_AVAILABLE and torch.cuda.device_count() > 1:
            self.keep_in_memory = True

        logger.remove()
        logger.add(cast(TextIO, sys.__stderr__), enqueue=True)
        if self.training_args["logging_dir"]:
            logger.add(
                Path(self.training_args["logging_dir"])
                / f"{self.model_name.split('/')[-1]}-{self.date}.log",
                enqueue=True,  # NOTE: added to ensure log file is written with no lock during distributed training
            )
        self.stream = StreamToLogger(level="INFO")
        # logger = self.init_logger()

        if not IS_CUDA_AVAILABLE:
            torch.backends.mps.is_available = lambda: False  # type:ignore

    def init_logger(self) -> logging.Logger:
        """
        Initialize `~logger.Logger` instance.
        """
        __logger = logging.getLogger(__name__)
        __logger.setLevel("INFO")

        coloredlogs.install(level="INFO", logger=__logger)

        return __logger

    def fail_safe_conditional_distributed_barrier(self, condition_fn: Callable[[], bool]) -> None:
        """Apply a distributed barrier in a fail-safe way.

        Args:
            condition_fn: callable to define condition for the barrier.
        """
        try:
            if condition_fn():
                logger.info("Distributed barrier applied")
                torch.distributed.barrier()
                logger.info("Barrier ended.")
        except ValueError:
            # NOTE: catching errors due to uninitialized distributed process group.
            # Never active when running without torchrun. In this case a barrier is never needed.
            logger.info("No distributed barrier applied")

    def create_prompt(self, sample):
        """Generate the instruction tuning prompt."""
        prompts = []
        for i in range(len(sample["input"])):
            system = "<|system|>\nYou are a helpful assistant. Given the following information, provide the user with a procedure to synthesise a Single Atom Catalyst (SAC).\n"
            user = sample["input"][i]
            assistant = sample["output"][i]
            eos_token = "<|endoftext|>"
            prompts.append(system + user + assistant + eos_token)
        return prompts

    def get_dataset(self):
        """Load the instruction tuning dataset."""
        dataset = load_dataset(self.dataset_location)
        logger.info("Dataset successfully initialised.")
        return dataset

    def load_model(self):
        """Load the HF model from the hub."""
        model = AutoModelForCausalLM.from_pretrained(self.model_name)
        logger.info("Number of trainable params before LoRA")
        self.print_trainable_parameters(model)
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokenizer.max_length = self.training_args["max_seq_length"]
        logger.info(f"Model: {self.model_name} successfully initialised for rank: {device_string}.")
        estimate_zero3_model_states_mem_needs_all_live(model)

        return model, tokenizer

    def setup_lora(self, model: _BaseAutoModelClass):  # NOQA
        """Setup the LoRA adapter."""
        peft_config = LoraConfig(**self.lora_config)
        lora_model = get_peft_model(model=model, peft_config=peft_config)
        logger.info(f"Lora for {self.model_name} successfully initialised.")
        logger.info("Number of trainable params LoRA")
        self.print_trainable_parameters(model)

        return peft_config, lora_model

    def print_trainable_parameters(self, model):
        """
        Prints the number of trainable parameters in the model.
        """
        trainable_params = 0
        all_param = 0
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        logger.info(
            f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
        )

    def run_training_pipeline(self):
        """Setup and run the training pipeline."""
        with contextlib.redirect_stderr(self.stream):  # type:ignore
            try:
                if not torch.distributed.is_initialized():
                    try:
                        torch.distributed.init_process_group(
                            backend="nccl" if IS_CUDA_AVAILABLE else "gloo",
                            timeout=timedelta(
                                minutes=float(
                                    os.getenv("TORCH_PROCESS_GROUP_TIMEOUT_IN_MINUTES", 30)
                                )
                            ),
                        )
                        logger.info("Process group has been initialized successfully")
                    except ValueError:
                        logger.warning(
                            "Initializing the process group from the environment was not possible!"
                        )

                instruct_tune_dataset = self.get_dataset()
                model, tokenizer = self.load_model()
                if self.lora_config:
                    peft_config, lora_model = self.setup_lora(model)

                response_template_ids = tokenizer.encode(
                    "\n<|assistant|>\n", add_special_tokens=False
                )[2:]
                collator = DataCollatorForCompletionOnlyLM(
                    response_template_ids, tokenizer=tokenizer
                )

                self.fail_safe_conditional_distributed_barrier(
                    lambda: torch.distributed.get_rank() > 0
                )

                if self.training_args["resume_from_checkpoint"] is not None:
                    model_identifier = Path(self.training_args["resume_from_checkpoint"]).name
                else:
                    model_identifier = f"{self.model_name.split('/')[-1]}-{self.date}"

                logger.info(f"Model id: {model_identifier}")

                self.training_args["output_dir"] = (
                    f"{self.training_args['output_dir']}/{model_identifier}"
                )
                self.training_args["logging_dir"] = (
                    f"{self.training_args['logging_dir']}/{model_identifier}"
                )

                def get_generators():
                    for augment in self.dataset_generator_args:
                        yield from DATA_AUGMENTATION_GENERATORS_FACTORY[augment["generator_type"]](
                            dataset=instruct_tune_dataset["train"],
                            **{k: v for k, v in augment.items() if k != "generator_type"},
                        )

                def get_val_generators():
                    for augment in self.val_generator_args:
                        yield from DATA_AUGMENTATION_GENERATORS_FACTORY[augment["generator_type"]](
                            dataset=instruct_tune_dataset["validation"],
                            **{k: v for k, v in augment.items() if k != "generator_type"},
                        )

                train_dataset = Dataset.from_generator(
                    get_generators, keep_in_memory=self.keep_in_memory
                )

                # DEDUPLICATE DATA if duplicated by different generators! only if the dataset is small, need to find an optimised way to do this
                logger.info(f"Len of the dataset before deduplication: {len(train_dataset)}")
                initial_list = list(map(lambda x: x["input"] + x["output"], train_dataset))
                _, unique_indices = np.unique(
                    initial_list, return_index=self.keep_in_memory, axis=0
                )

                # self.fail_safe_conditional_distributed_barrier(
                #     lambda: torch.distributed.get_rank() > 0
                # )
                train_dataset = train_dataset.select(
                    unique_indices.tolist(), keep_in_memory=self.keep_in_memory
                )
                logger.info(f"Len of the dataset after deduplication: {len(train_dataset)}")

                train_dataset = train_dataset.shuffle(
                    seed=self.seed, keep_in_memory=self.keep_in_memory
                )

                # logger.info(f"Len of the dataset after deduplication: {len(train_dataset)}")
                validation_set = Dataset.from_generator(
                    get_val_generators, keep_in_memory=self.keep_in_memory
                )

                self.fail_safe_conditional_distributed_barrier(
                    lambda: torch.distributed.get_rank() == 0 and IS_CUDA_AVAILABLE
                )

                # self.fail_safe_conditional_distributed_barrier(
                #     lambda: torch.distributed.get_rank() == 0 and IS_CUDA_AVAILABLE
                # )

                logger.info("Initialise trainer")
                trainer = SFTTrainer(
                    model=lora_model if self.lora_config else model,
                    peft_config=peft_config if self.lora_config else None,
                    processing_class=tokenizer,
                    formatting_func=self.create_prompt,
                    data_collator=collator,
                    args=SFTConfig(**self.training_args),
                    train_dataset=train_dataset,
                    eval_dataset=validation_set,
                    callbacks=[
                        EarlyStoppingCallback(
                            early_stopping_patience=self.kwargs["early_stopping_patience"]
                        )
                    ],
                )

                self.fail_safe_conditional_distributed_barrier(lambda: True)
                logger.info("Starting training")
                trainer.train()
                logger.info("Saving best model.")

                trainer.save_model(f"{self.training_args['output_dir']}/{model_identifier}-final")
            except Exception:
                logger.exception("Pipeline execution failed!")
