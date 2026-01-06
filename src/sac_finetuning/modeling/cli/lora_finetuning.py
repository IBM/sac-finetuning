"""Run the training pipeline."""

from pathlib import Path

import click
from omegaconf import OmegaConf

from sac_finetuning.modeling.lora_finetuning_pipeline import TrainPipeline
from sac_finetuning.modeling.utils import seed_everything


@click.command()
@click.option(
    "--pipeline_configuration_path",
    help="path to the yaml file defining the pipeline to be executed",
    required=True,
    type=click.Path(path_type=Path, exists=True),
)
@click.option(
    "--seed",
    help="Seed for randomicity",
    default=42,
    type=int,
)
def execute_training_pipeline(pipeline_configuration_path: Path, seed: int) -> None:
    """Execute the training pipeline."""

    seed_everything(seed)

    config = OmegaConf.load(pipeline_configuration_path)
    model_name = config["model_name"]
    dataset_location = config["dataset_location"]
    lora_config = (
        OmegaConf.to_container(config["lora_config"], resolve=True)
        if config["lora_config"]
        else None
    )
    training_args = OmegaConf.to_container(config["training_args"], resolve=True)
    kwargs = config["kwargs"]

    train_pipeline = TrainPipeline(
        model_name=model_name,
        dataset_location=dataset_location,
        lora_config=lora_config,
        training_args=training_args,
        dataset_generator_args=config["generators"],
        val_generator_args=config["val_generators"],
        seed=seed,
        **kwargs,
    )
    train_pipeline.run_training_pipeline()


if __name__ == "__main__":
    execute_training_pipeline()
